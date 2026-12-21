//! The serial part of an H.265 decoder on Vulkan compute, measured alone.
//!
//! [`EntropyParser`] parses the slice segment data of whole pictures to the end of every
//! substream. The host reads parameter sets and slice segment headers, entry points
//! included; one shader invocation per substream does the rest (`shader/h265_entropy.comp`,
//! written from Rec. ITU-T H.265). A substream is what an encoder lets a decoder start at: a
//! slice, a tile, or a row of coding tree blocks under wavefront parallel processing, where
//! a row still waits for the one above it. The parser reconstructs nothing and keeps no
//! coefficient: a decoder built on it can only be slower. A batch is one submission, so its
//! pictures are parsed side by side and are all ready together.
//!
//! 4:0:0, 4:2:0 and 4:2:2 at any depth. 4:4:4, the coding tools of the Range Extensions that
//! the 4:2:2 profiles of A.3.5 do not have, later extensions, and dependent slice segments
//! that start inside a row or tile are refused.

mod spec_tables;
mod tables;

use super::{
    parser::{self, NalType, NalUnit, Reader},
    pps::Pps,
    slice::{self, SliceHeader, SliceType},
    sps::{Sps, SpsRangeExtension},
};
use crate::{
    VideoContext,
    decoder::entropy::{self, Gpu, Job},
    error::{PixelForgeError, Result},
};
use std::{collections::HashMap, fmt};

/// Words of a substream record, of the header before the records, of a result and of the
/// state a wavefront row saves. The shader has the same numbers.
const SLICE_WORDS: usize = 16;
const SLICE_HEADER: usize = 4;
const RESULT_WORDS: usize = 5;
const SAVE_WORDS: usize = 100;
/// How many times a row looks again for the unit above it before it leaves the rest to the
/// next dispatch. Too few and the rows run one after another: the top row does its whole
/// length in the dispatch in which the others give up. On an RTX 4080 SUPER 4K rows run side
/// by side from this many, and more changes nothing.
const LOOKS: u32 = 1_000_000;

fn invalid(message: impl fmt::Display) -> PixelForgeError {
    PixelForgeError::InvalidInput(format!("H.265 slice data: {message}"))
}
fn unsupported(message: &str) -> PixelForgeError {
    PixelForgeError::Unsupported(format!("H.265 entropy parser: {message}"))
}

/// The coded pictures of an Annex B stream, each with the parameter sets before it.
pub fn access_units(stream: &[u8]) -> Vec<&[u8]> {
    let starts = super::picture_starts(stream);
    let ends = starts.iter().skip(1).copied().chain([stream.len()]);
    starts
        .iter()
        .zip(ends)
        .map(|(&a, b)| &stream[a..b])
        .collect()
}

/// What the shader found in one picture. It displays as the line that
/// `tools/entropy_host.cpp` prints of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedPicture {
    /// Substreams: slices, tiles or wavefront rows.
    pub slices: u32,
    /// Coding tree blocks.
    pub blocks: u32,
    /// An intra random access point.
    pub key: bool,
    /// Bins decoded in all its substreams.
    pub symbols: u64,
    /// A hash of what was parsed, apart from the coefficients. Two parses that differ, differ
    /// in it.
    pub checksum: u32,
    /// A sum over every coefficient, of its level with its place in the picture. It does not
    /// depend on the order, so another decoder's can be compared.
    pub coefficients: u32,
}

impl fmt::Display for ParsedPicture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            slices,
            blocks,
            checksum,
            symbols,
            coefficients,
            ..
        } = self;
        write!(
            f,
            "{slices} {blocks} {checksum:08x} {symbols} {coefficients:08x}"
        )
    }
}

/// What a batch expects of one picture.
struct Expected {
    substreams: usize,
    /// PicSizeInCtbsY.
    size: u32,
    key: bool,
}

/// One submission: the slice bytes, a record per substream and what to expect of each.
pub struct Batch {
    bytes: Vec<u8>,
    /// The record header, then `SLICE_WORDS` per substream.
    records: Vec<u32>,
    /// CtbAddrInTs of the first block of each substream.
    first: Vec<u32>,
    scratch_words: usize,
    /// The dispatches that finish the longest wavefront if no row ever waits.
    steps: u32,
    pictures: Vec<Expected>,
}

impl Batch {
    /// The buffers as `tools/entropy_host.cpp` reads them.
    pub fn host_image(&self) -> Vec<u32> {
        entropy::host_image(
            &tables::build(),
            &self.records,
            &self.bytes,
            self.scratch_words,
        )
    }

    /// Check every substream's result and add them up per picture.
    fn check(&self, results: &[u32]) -> Result<Vec<ParsedPicture>> {
        let mut results = results.chunks_exact(RESULT_WORDS).zip(&self.first);
        let mut out = Vec::new();
        for (index, expected) in self.pictures.iter().enumerate() {
            let mut picture = ParsedPicture {
                slices: expected.substreams as u32,
                blocks: 0,
                key: expected.key,
                symbols: 0,
                checksum: 0,
                coefficients: 0,
            };
            for (r, &first) in results.by_ref().take(expected.substreams) {
                if r[0] != 0 {
                    let reason = match r[0] & 0xff {
                        1 => "a value out of range",
                        2 => "it does not end at the last bit of the substream",
                        3 => "the slice ends in another substream than the entry points say",
                        _ => "its wavefront did not finish",
                    };
                    return Err(invalid(format_args!(
                        "picture {index}, substream at block {first}: {reason}, after {} blocks",
                        r[0] >> 8
                    )));
                }
                if first != picture.blocks {
                    return Err(invalid(format_args!(
                        "picture {index}: a substream starts at block {first} after {} blocks",
                        picture.blocks
                    )));
                }
                picture.blocks += r[1];
                picture.checksum = picture.checksum.rotate_left(1) ^ r[2];
                picture.symbols += u64::from(r[3]);
                picture.coefficients = picture.coefficients.wrapping_add(r[4]);
            }
            if picture.blocks != expected.size {
                return Err(invalid(format_args!(
                    "picture {index} has {} coding tree blocks in its slices, not {}",
                    picture.blocks, expected.size
                )));
            }
            out.push(picture);
        }
        Ok(out)
    }
}

/// Tiles in coding tree blocks, in tile scan order: first and end column, first and end row,
/// and CtbAddrInTs of the first block. One tile without tiles.
fn tiles(sps: &Sps, pps: &Pps) -> Result<Vec<[u32; 5]>> {
    let (width, height) = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
    let (columns, rows) = (pps.tile_column_widths(width), pps.tile_row_heights(height));
    let sums = |sizes: &[u32]| sizes.iter().map(|&s| u64::from(s)).sum::<u64>();
    if columns.contains(&0)
        || rows.contains(&0)
        || sums(&columns) != width.into()
        || sums(&rows) != height.into()
    {
        return Err(invalid("the tiles do not divide the picture"));
    }
    let (mut out, mut y, mut address) = (Vec::new(), 0, 0);
    for h in rows {
        let mut x = 0;
        for &w in &columns {
            out.push([x, x + w, y, y + h, address]);
            address += w * h;
            x += w;
        }
        y += h;
    }
    Ok(out)
}

/// What a slice segment header says that its substreams' records share. A dependent slice
/// segment takes it from the independent one before it.
#[derive(Clone, Copy)]
struct SliceState {
    /// Record words 2, 3 and 14: the flags the shader unpacks.
    flags: [u32; 3],
    /// SliceAddrRs.
    address: u32,
}

/// The parameter-set half of record word 2.
fn sequence_flags(sps: &Sps, pps: &Pps) -> Result<u32> {
    if sps.chroma_format_idc == 3 {
        return Err(unsupported("4:4:4"));
    }
    // What may be set changes the reconstruction and not the syntax, or is parsed.
    let sps_tools = SpsRangeExtension {
        intra_smoothing_disabled_flag: false,
        high_precision_offsets_enabled_flag: false,
        ..sps.range_extension.clone()
    };
    if sps_tools != SpsRangeExtension::default()
        || pps
            .range_extension
            .log2_max_transform_skip_block_size_minus2
            != 0
        || pps.range_extension.cross_component_prediction_enabled_flag
    {
        return Err(unsupported("a coding tool of the Range Extensions"));
    }
    if sps.sps_multilayer_extension_flag
        || sps.sps_3d_extension_flag
        || sps.sps_scc_extension_flag
        || pps.pps_multilayer_extension_flag
        || pps.pps_3d_extension_flag
        || pps.pps_scc_extension_flag
    {
        return Err(unsupported("extensions after the Range Extensions"));
    }
    let ctb = sps.ctb_log2_size();
    let min_cb = u32::from(sps.log2_min_luma_coding_block_size_minus3) + 3;
    let min_tb = u32::from(sps.log2_min_luma_transform_block_size_minus2) + 2;
    let max_tb = min_tb + u32::from(sps.log2_diff_max_min_luma_transform_block_size);
    let depths = [
        sps.max_transform_hierarchy_depth_inter,
        sps.max_transform_hierarchy_depth_intra,
    ];
    // 7.4.3.2.1. The shader's loops over blocks rely on it.
    if ctb < 4
        || min_tb >= min_cb
        || max_tb > ctb.min(5)
        || depths.iter().any(|&d| u32::from(d) > ctb - min_tb)
        || u32::from(pps.diff_cu_qp_delta_depth) > ctb - min_cb
        || u32::from(pps.range_extension.diff_cu_chroma_qp_offset_depth) > ctb - min_cb
    {
        return Err(invalid("block sizes that no picture can have"));
    }
    Ok(u32::from(sps.chroma_format_idc) << 4
        | ctb << 6
        | min_cb << 9
        | min_tb << 12
        | max_tb << 15
        | u32::from(depths[0]) << 18
        | u32::from(depths[1]) << 21
        | u32::from(pps.sign_data_hiding_enabled_flag) << 24
        | u32::from(pps.transform_skip_enabled_flag) << 25
        | u32::from(pps.transquant_bypass_enabled_flag) << 26
        | u32::from(sps.amp_enabled_flag) << 27
        | u32::from(pps.cu_qp_delta_enabled_flag) << 28
        | u32::from(pps.entropy_coding_sync_enabled_flag) << 29)
}

/// Record word 13: pcm_flag's block sizes and the sample depths.
fn pcm_word(sps: &Sps) -> u32 {
    if !sps.pcm_enabled_flag {
        return 0;
    }
    let min = u32::from(sps.log2_min_pcm_luma_coding_block_size_minus3) + 3;
    1 | min << 1
        | (min + u32::from(sps.log2_diff_max_min_pcm_luma_coding_block_size)) << 4
        | (u32::from(sps.pcm_sample_bit_depth_luma_minus1) + 1) << 8
        | (u32::from(sps.pcm_sample_bit_depth_chroma_minus1) + 1) << 16
}

/// `pred_weight_table()`, 7.3.6.3. Every reference picture is another picture of the same
/// layer, so each has its flags.
fn skip_weights(r: &mut Reader, chroma: bool, lists: &[u32]) -> Result<()> {
    r.ue()?;
    if chroma {
        r.se()?;
    }
    for &count in lists {
        let luma = r.bits(count)?;
        let both = if chroma { r.bits(count)? } else { 0 };
        for i in (0..count).rev() {
            for _ in 0..2 * (luma >> i & 1) + 4 * (both >> i & 1) {
                r.se()?;
            }
        }
    }
    Ok(())
}

/// The rest of an independent slice segment header, from `slice_sao_luma_flag` to
/// `slice_loop_filter_across_slices_enabled_flag` (7.3.6.1).
fn slice_flags(r: &mut Reader, h: &SliceHeader, sps: &Sps, pps: &Pps) -> Result<[u32; 3]> {
    let chroma = sps.chroma_format_idc != 0;
    let (mut sao_luma, mut sao_chroma) = (false, false);
    if sps.sample_adaptive_offset_enabled_flag {
        sao_luma = r.flag()?;
        sao_chroma = chroma && r.flag()?;
    }
    let (kind, b) = match h.slice_type {
        SliceType::P => (0, false),
        SliceType::B => (1, true),
        SliceType::I => (2, false),
    };
    let (mut init_type, mut mvd_l1_zero, mut merge) = (0, false, 0);
    let mut active = [0, 0];
    if kind != 2 {
        active = [
            u32::from(pps.num_ref_idx_l0_default_active_minus1),
            u32::from(pps.num_ref_idx_l1_default_active_minus1),
        ];
        if r.flag()? {
            active[0] = r.ue_max(14, "num_ref_idx_l0_active_minus1")?;
            if b {
                active[1] = r.ue_max(14, "num_ref_idx_l1_active_minus1")?;
            }
        }
        let lists = if b { 2 } else { 1 };
        let used = |flags: &[bool]| flags.iter().filter(|&&f| f).count();
        let short = h
            .short_term_ref_pic_set(sps)
            .map_or(0, |set| used(&set.rps.used_s0) + used(&set.rps.used_s1));
        let long = h.long_term_refs.iter().filter(|l| l.used_by_curr_pic_lt);
        let total = (short + long.count()) as u32;
        if pps.lists_modification_present_flag && total > 1 {
            for &last in &active[..lists] {
                if r.flag()? {
                    r.skip((last + 1) * parser::ceil_log2(total))?;
                }
            }
        }
        mvd_l1_zero = b && r.flag()?;
        let init_flag = pps.cabac_init_present_flag && r.flag()?;
        // 9-7
        init_type = if b != init_flag { 2 } else { 1 };
        if h.slice_temporal_mvp_enabled_flag {
            let from_l0 = !b || r.flag()?;
            if active[usize::from(!from_l0)] > 0 {
                r.ue()?;
            }
        }
        if (pps.weighted_pred_flag && !b) || (pps.weighted_bipred_flag && b) {
            skip_weights(r, chroma, &active.map(|last| last + 1)[..lists])?;
        }
        merge = 5 - r.ue_max(4, "five_minus_max_num_merge_cand")?;
    }
    let qp = 26 + i32::from(pps.init_qp_minus26) + r.se_range(-128, 128, "slice_qp_delta")?;
    if pps.pps_slice_chroma_qp_offsets_present_flag {
        let (_cb, _cr) = (r.se()?, r.se()?);
    }
    let extension = &pps.range_extension;
    let mut chroma_qp = 0;
    if extension.chroma_qp_offset_list_enabled_flag && r.flag()? {
        let group = sps.ctb_log2_size() - u32::from(extension.diff_cu_chroma_qp_offset_depth);
        chroma_qp = 1 | group << 1 | u32::from(extension.chroma_qp_offset_list_len_minus1) << 4;
    }
    let mut deblocking_disabled = pps.pps_deblocking_filter_disabled_flag;
    if pps.deblocking_filter_override_enabled_flag && r.flag()? {
        deblocking_disabled = r.flag()?;
        if !deblocking_disabled {
            let (_beta, _tc) = (r.se()?, r.se()?);
        }
    }
    if pps.pps_loop_filter_across_slices_enabled_flag
        && (sao_luma || sao_chroma || !deblocking_disabled)
    {
        r.flag()?;
    }
    // cMax of sao_offset_abs, Table 9-43.
    let sao_most = |minus8: u8| (1u32 << (minus8.min(2) + 3)) - 1;
    Ok([
        sequence_flags(sps, pps)? | kind | init_type << 2 | u32::from(mvd_l1_zero) << 31,
        qp.clamp(0, 51) as u32
            | (sps.ctb_log2_size() - u32::from(pps.diff_cu_qp_delta_depth)) << 6
            | u32::from(sao_luma) << 9
            | u32::from(sao_chroma) << 10
            | sao_most(sps.bit_depth_luma_minus8) << 11
            | sao_most(sps.bit_depth_chroma_minus8) << 16
            | merge << 21
            | active[0] << 24
            | active[1] << 28,
        chroma_qp,
    ])
}

/// The host's share: parameter sets and slice segment headers.
#[derive(Default)]
pub struct Headers {
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
}

impl Headers {
    /// Read the headers of whole pictures, each an Annex B access unit, and lay out their
    /// slice data for the shader. Parameter sets are kept for later pictures.
    pub fn prepare(&mut self, pictures: &[&[u8]]) -> Result<Batch> {
        let mut batch = Batch {
            bytes: Vec::new(),
            records: vec![0; SLICE_HEADER],
            first: Vec::new(),
            scratch_words: 0,
            steps: 1,
            pictures: Vec::new(),
        };
        batch.records[1] = LOOKS;
        for unit in pictures {
            let mut picture = Expected {
                substreams: 0,
                size: 0,
                key: false,
            };
            // The words the blocks of this picture publish start here.
            let top = batch.scratch_words;
            let mut state = None;
            for nal in parser::iter_nal_units(unit) {
                if nal.header.layer_id != 0 {
                    continue;
                }
                match nal.nal_type() {
                    NalType::Sps => {
                        let sps = super::sps::parse_sps(nal.payload())?;
                        self.sps.insert(sps.sps_seq_parameter_set_id, sps);
                    }
                    NalType::Pps => {
                        let pps = super::pps::parse_pps(nal.payload())?;
                        self.pps.insert(pps.pps_pic_parameter_set_id, pps);
                    }
                    kind if kind.is_vcl() && !matches!(kind, NalType::Other(_)) => {
                        let (pps, sps) = self.parameters(&nal)?;
                        if picture.size == 0 {
                            picture.size = sps.pic_size_in_ctbs();
                            batch.scratch_words += picture.size as usize;
                        } else if picture.size != sps.pic_size_in_ctbs() {
                            return Err(invalid("a picture whose slices differ in size"));
                        }
                        picture.key = kind.is_irap();
                        picture.substreams += batch.slice(&nal, sps, pps, &mut state, top)?;
                    }
                    _ => {}
                }
            }
            if picture.substreams == 0 {
                return Err(invalid("an access unit without a slice"));
            }
            batch.pictures.push(picture);
        }
        batch.records[0] = batch.first.len() as u32;
        debug_assert_eq!(
            batch.records.len(),
            SLICE_HEADER + SLICE_WORDS * batch.first.len()
        );
        Ok(batch)
    }

    fn parameters(&self, nal: &NalUnit) -> Result<(&Pps, &Sps)> {
        let id = slice::slice_pps_id(nal)?;
        let pps = self.pps.get(&id);
        let pps = pps.ok_or_else(|| {
            invalid(format_args!(
                "a slice names picture parameter set {id}, which was not sent"
            ))
        })?;
        let sps = self.sps.get(&pps.pps_seq_parameter_set_id);
        let sps = sps.ok_or_else(|| {
            invalid("a picture parameter set names a sequence parameter set that was not sent")
        })?;
        Ok((pps, sps))
    }
}

impl Batch {
    /// Add the substreams of one slice segment and return how many it has.
    fn slice(
        &mut self,
        nal: &NalUnit,
        sps: &Sps,
        pps: &Pps,
        state: &mut Option<SliceState>,
        top: usize,
    ) -> Result<usize> {
        let (header, mut r) = slice::parse_slice_header_reader(nal, sps, pps)?;
        let slice = if header.dependent_slice_segment_flag {
            state.ok_or_else(|| invalid("a picture starts with a dependent slice segment"))?
        } else {
            SliceState {
                flags: slice_flags(&mut r, &header, sps, pps)?,
                address: header.slice_segment_address,
            }
        };
        *state = Some(slice);
        let wavefront = pps.entropy_coding_sync_enabled_flag;
        let mut sizes = Vec::new();
        if pps.tiles_enabled_flag || wavefront {
            // At most one to a block.
            let count = r.ue_max(sps.pic_size_in_ctbs() - 1, "num_entry_point_offsets")?;
            if count > 0 {
                let bits = r.ue_max(31, "offset_len_minus1")? + 1;
                for _ in 0..count {
                    sizes.push(r.bits(bits)? as usize + 1);
                }
            }
        }
        if pps.slice_segment_header_extension_present_flag {
            let bytes = r.ue_max(256, "slice_segment_header_extension_length")?;
            r.skip(8 * bytes)?;
        }
        // byte_alignment()
        r.bit()?;
        while r.byte_position().1 != 0 {
            r.bit()?;
        }
        let payload = nal.payload();
        let base = self.bytes.len();
        let mut start = r.byte_position().0;
        // trailing_zero_8bits belong to the byte stream, not to the slice.
        let end = payload.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);

        let width = sps.pic_width_in_ctbs();
        let tiles = tiles(sps, pps)?;
        let find = |address: u32| {
            let (x, y) = (address % width, address / width);
            let holds = |t: &[u32; 5]| (t[0]..t[1]).contains(&x) && (t[2]..t[3]).contains(&y);
            // The tiles cover the picture, and the address is in the picture.
            (tiles.iter().position(holds).expect("a tile"), x, y)
        };
        let (slice_tile, slice_x, slice_y) = find(slice.address);
        let (mut tile, mut x, mut y) = find(header.slice_segment_address);
        if header.dependent_slice_segment_flag
            && (x != tiles[tile][0] || (!wavefront && y != tiles[tile][2]))
        {
            return Err(unsupported(
                "a dependent slice segment that starts inside a row or tile",
            ));
        }
        for index in 0..=sizes.len() {
            let Some(&[x0, x1, y0, y1, address]) = tiles.get(tile) else {
                return Err(invalid("more entry points than the picture has"));
            };
            let last = index == sizes.len();
            let stop = if last {
                end
            } else {
                start.saturating_add(sizes[index])
            };
            if start >= stop || stop > end {
                return Err(invalid("an entry point outside the slice segment"));
            }
            // Where the slice starts in this tile.
            let (sx, sy) = if tile == slice_tile {
                (slice_x, slice_y)
            } else {
                (x0, y0)
            };
            self.first.push(address + (y - y0) * (x1 - x0) + x - x0);
            self.records.extend([
                (base + start) as u32,
                (base + stop) as u32,
                slice.flags[0] | u32::from(last) << 30,
                slice.flags[1],
                0,
                y * width + x,
                x0 | x1 << 16,
                y0 | y1 << 16,
                sx | sy << 16,
                sps.pic_width_in_luma_samples | sps.pic_height_in_luma_samples << 16,
                top as u32,
                self.scratch_words as u32,
                width,
                pcm_word(sps),
                slice.flags[2],
                0,
            ]);
            start = stop;
            (x, y) = (x0, y + 1);
            if wavefront {
                self.scratch_words += SAVE_WORDS;
            }
            if !wavefront || y == y1 {
                tile += 1;
                if let Some(next) = tiles.get(tile) {
                    (x, y) = (next[0], next[2]);
                }
            }
        }
        if wavefront {
            // A row starts two blocks after the one above it.
            self.steps = self.steps.max(width + 2 * (sps.pic_height_in_ctbs() - 1));
        }
        self.bytes.extend(payload);
        // Each slice starts on a word, and the shader may load the word after the last byte
        // it needs.
        self.bytes
            .resize(self.bytes.len().next_multiple_of(4) + 4, 0);
        Ok(sizes.len() + 1)
    }
}

/// Parses batches of pictures on the context's compute queue, one batch at a time.
pub struct EntropyParser {
    headers: Headers,
    gpu: Gpu,
    pending: Option<Batch>,
}

impl EntropyParser {
    pub fn new(context: VideoContext) -> Result<Self> {
        Ok(Self {
            headers: Headers::default(),
            gpu: Gpu::new(
                context,
                include_bytes!("../../../../shader/h265_entropy.spv"),
                tables::build(),
                RESULT_WORDS,
            )?,
            pending: None,
        })
    }

    /// Read the headers of `pictures`, each an Annex B access unit, and submit their slice
    /// data together. [`receive`](Self::receive) the result before the next batch.
    pub fn submit(&mut self, pictures: &[&[u8]]) -> Result<()> {
        if self.pending.is_some() {
            return Err(invalid("receive the pending batch before the next"));
        }
        let batch = self.headers.prepare(pictures)?;
        self.submit_batch(batch)
    }

    fn submit_batch(&mut self, batch: Batch) -> Result<()> {
        self.gpu.submit(&Job {
            bytes: &batch.bytes,
            records: &batch.records,
            slices: batch.first.len(),
            scratch_words: batch.scratch_words,
            wavefront: Some(batch.steps),
        })?;
        self.pending = Some(batch);
        Ok(())
    }

    /// Wait for the batch and check it: every substream parsed to its last bit, and the
    /// slices of each picture hold exactly its coding tree blocks.
    pub fn receive(&mut self) -> Result<Vec<ParsedPicture>> {
        let Some(batch) = &self.pending else {
            return Err(invalid("no batch is pending"));
        };
        // Keep the batch on a host wait failure. A later receive can retry.
        self.gpu.wait()?;
        let results = self.gpu.results(batch.first.len())?;
        let batch = self.pending.take().expect("checked above");
        batch.check(&results)
    }
}

impl Drop for EntropyParser {
    fn drop(&mut self) {
        // The command buffer and its buffers must outlive the submission.
        if self.pending.is_some()
            && !matches!(self.gpu.wait(), Ok(()) | Err(PixelForgeError::DeviceLost))
        {
            tracing::error!(
                "an H.265 entropy batch did not complete; the device will wait on destruction"
            );
        }
    }
}

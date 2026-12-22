//! The reconstruction passes of `shader/h265_hybrid.comp`, one after another for the pictures of
//! a submission.

use super::{
    EntropyDecoder, Picture, Sao, invalid,
    plan::{self, RESIDUAL as RESIDUAL_WORDS},
    tables, unsupported,
};
use crate::{
    decoder::hybrid::{self, Codec, Layout, Target, gpu::Slot},
    error::Result,
};
use std::num::NonZeroUsize;

/// H.265 at 4:2:0 and 4:2:2 with 8, 10 or 12 bits, without the tools of the Range Extensions
/// that the 4:2:2 profiles do not have.
///
/// Pictures of I slices so far. They come out in decoding order.
pub type HybridDecoder = hybrid::HybridDecoder<EntropyDecoder>;

/// Of 4x4 blocks; the larger ones follow.
const RESIDUAL: usize = 0;
const INTRA: usize = 4;
/// For vertical edges, then for horizontal ones.
const DEBLOCK: usize = 5;
const OUTPUT: usize = 7;

const RESIDUAL_SHADER: &[u8] = include_bytes!("../../../../shader/h265_residual.spv");
const DEBLOCK_SHADER: &[u8] = include_bytes!("../../../../shader/h265_deblock.spv");

/// The places of `wave`, `first` and `count` in the push constants.
const WAVE: usize = 5;
const FIRST: usize = 8;
const COUNT: usize = 9;
/// Its `flags`.
const SMOOTH: u32 = 1;
const STRONG: u32 = 2;
const EXEMPT: u32 = 4;

/// Workgroups of a row of the residual pass's dispatch. There can be more than fit one row.
const ROW: u32 = 128;

impl Codec for EntropyDecoder {
    type Picture = Picture;
    const NAME: &'static str = "H.265";
    const PASSES: &'static [(&'static [u8], Option<u32>)] = &[
        (RESIDUAL_SHADER, Some(2)),
        (RESIDUAL_SHADER, Some(3)),
        (RESIDUAL_SHADER, Some(4)),
        (RESIDUAL_SHADER, Some(5)),
        (include_bytes!("../../../../shader/h265_intra.spv"), None),
        (DEBLOCK_SHADER, Some(0)),
        (DEBLOCK_SHADER, Some(1)),
        (include_bytes!("../../../../shader/h265_output.spv"), None),
    ];

    /// Of the intra pass: tile, edge, plan, references and sums.
    const SHARED_MEMORY: u32 = 4 * (4096 + 451 + 1024 + 2048 + 256);
    /// The waves of one picture leave most of a GPU idle.
    const TOGETHER: usize = 4;

    fn new(threads: NonZeroUsize) -> Result<Self> {
        Self::new(threads, false)
    }
    fn submit(&mut self, access_unit: &[u8]) -> Result<()> {
        self.submit_if(access_unit, admit)
    }
    fn ready(&mut self) -> bool {
        self.ready()
    }
    fn receive(&mut self) -> Option<Result<Picture>> {
        self.receive()
    }
    fn recycle(&mut self, picture: Picture) {
        self.recycle(picture);
    }
    fn reset(&mut self) {
        self.reset();
    }

    fn layout(picture: &Picture) -> Layout {
        let sps = &picture.sps;
        let (width, height) = sps.display_dimensions();
        let rows = if sps.chroma_format_idc == 1 { 2 } else { 1 };
        let chroma = (width / 2, height / rows);
        Layout {
            planes: [(width, height), chroma, chroma],
            bit_depth: depths(picture),
            // No picture is predicted from.
            region: 1,
            regions: 1,
            order: (0, 0),
            reorder: 0,
        }
    }

    fn reconstruct(slot: &mut Slot, targets: Vec<Target<Picture>>) -> Result<()> {
        slot.begin()?;
        let mut jobs = Vec::new();
        for (index, target) in targets.into_iter().enumerate() {
            jobs.push(upload(slot, index, target)?);
        }
        // Each step for all of them, so that their dispatches run side by side.
        for (index, job) in jobs.iter().enumerate() {
            slot.select(index);
            let mut constants = job.constants;
            for (size, &count) in job.residuals.iter().enumerate() {
                if count > 0 {
                    constants[COUNT] = count;
                    slot.push(0, &constants);
                    slot.run(RESIDUAL + size, [ROW, groups(size, count).div_ceil(ROW)]);
                }
                constants[FIRST] += count * RESIDUAL_WORDS as u32;
            }
        }
        let waves = |job: &Job| job.blocks[0] + 2 * (job.blocks[1] - 1);
        for wave in 0..jobs.iter().map(waves).max().unwrap_or(0) {
            slot.barrier();
            for (index, job) in jobs.iter().enumerate().filter(|(_, job)| wave < waves(job)) {
                slot.select(index);
                let mut constants = job.constants;
                constants[WAVE] = wave;
                constants[FIRST] = job.residuals.iter().sum::<u32>() * RESIDUAL_WORDS as u32;
                slot.push(0, &constants);
                // The rows y of the wave's tree blocks (wave - 2 * y, y).
                let first = (wave + 1).saturating_sub(job.blocks[0]).div_ceil(2);
                let last = (wave / 2).min(job.blocks[1] - 1);
                slot.run(INTRA, [last + 1 - first, 1]);
            }
        }
        for direction in 0..2 {
            slot.barrier();
            for (index, job) in jobs.iter().enumerate().filter(|(_, job)| job.deblock) {
                slot.select(index);
                slot.push(0, &job.constants);
                let [width, height, ..] = job.constants;
                let groups = [width.div_ceil(64), height.div_ceil(64)];
                slot.run(DEBLOCK + direction, groups);
            }
        }
        slot.barrier();
        for (index, job) in jobs.iter().enumerate() {
            slot.select(index);
            slot.push(0, &job.constants);
            slot.run(OUTPUT, job.output);
        }
        Ok(())
    }
}

/// A picture of a submission.
struct Job {
    constants: [u32; 14],
    /// Transform blocks of each size.
    residuals: [u32; 4],
    /// Columns and rows of coding tree blocks.
    blocks: [u32; 2],
    deblock: bool,
    /// Workgroups of the output pass.
    output: [u32; 2],
}

/// Workgroups for `count` transform blocks: 16 of 4x4 samples to one, and so on.
fn groups(size: usize, count: u32) -> u32 {
    count.div_ceil(16 >> size)
}

/// Upload what the passes read of a picture.
fn upload(slot: &mut Slot, index: usize, target: Target<Picture>) -> Result<Job> {
    let Target {
        picture,
        pictures,
        planes,
    } = target;
    let (sps, width, height) = (&picture.sps, picture.width, picture.height);
    let mut records = records(picture);
    let stride = records.len() / picture.blocks as usize;
    // One list of each kind for the whole picture.
    let (mut coefficients, mut blocks) = (0, 0);
    for part in &mut picture.substreams {
        for list in &mut part.plan.residuals {
            for residual in list.as_chunks_mut::<RESIDUAL_WORDS>().0 {
                residual[1] += coefficients;
            }
        }
        for (block, [start, levels]) in part.tree_blocks.iter().zip(&part.plan.tree_blocks) {
            let at = block.address as usize * stride;
            records[at..at + 2].copy_from_slice(&[start + blocks, *levels]);
        }
        coefficients += part.coefficients.len() as u32;
        blocks += part.plan.blocks.len() as u32;
    }
    let parts = &picture.substreams;
    let counts: [u32; 4] = std::array::from_fn(|size| {
        let words = parts.iter().map(|p| p.plan.residuals[size].len());
        (words.sum::<usize>() / RESIDUAL_WORDS) as u32
    });
    let scales = tables::scaling_factors(&picture.sps, &picture.pps);
    let residuals = counts.iter().sum::<u32>() * RESIDUAL_WORDS as u32;
    // Two to a word.
    let luma = width * height;
    let samples = match sps.chroma_format_idc {
        1 => luma / 4 * 3,
        _ => luma,
    };
    let words = [
        scales.len() + records.len(),
        // A picture without a coefficient still needs a buffer to bind.
        coefficients.max(1) as usize,
        samples as usize,
        (residuals + blocks).max(1) as usize,
    ];
    let lists = (0..4).flat_map(|size| parts.iter().map(move |p| &p.plan.residuals[size][..]));
    let uploads = [
        (0, vec![&scales[..], &records[..]]),
        (1, parts.iter().map(|p| &p.coefficients[..]).collect()),
        (
            3,
            lists
                .chain(parts.iter().map(|p| &p.plan.blocks[..]))
                .collect(),
        ),
    ];
    let ctb_log2 = sps.ctb_log2_size();
    let (columns, rows) = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
    let [luma_depth, chroma_depth] = depths(picture);
    let (left, top) = sps.display_offset();
    let flag = |set: bool, flag: u32| if set { flag } else { 0 };
    let flags = flag(!sps.range_extension.intra_smoothing_disabled_flag, SMOOTH)
        | flag(sps.strong_intra_smoothing_enabled_flag, STRONG)
        | flag(
            sps.pcm_loop_filter_disabled_flag || picture.pps.transquant_bypass_enabled_flag,
            EXEMPT,
        );
    let most = (0..4).map(|size| groups(size, counts[size])).max();
    let most = most.unwrap_or(0).div_ceil(ROW);
    slot.add(
        index,
        words,
        [ROW.max(rows), most],
        uploads,
        pictures,
        &planes,
    )?;
    let extent = planes[0].extent();
    Ok(Job {
        constants: [
            width,
            height,
            sps.chroma_format_idc.into(),
            luma_depth,
            chroma_depth,
            0,
            left,
            top,
            0,
            0,
            ctb_log2,
            flags,
            i32::from(picture.pps.pps_cb_qp_offset) as u32,
            i32::from(picture.pps.pps_cr_qp_offset) as u32,
        ],
        residuals: counts,
        blocks: [columns, rows],
        deblock: picture.filters.iter().any(|f| f.deblock),
        output: [extent.width.div_ceil(8), extent.height.div_ceil(8)],
    })
}

/// Of every tree block what the shader has under `records`, but for the first two words.
fn records(picture: &Picture) -> Vec<u32> {
    let (sps, pps) = (&picture.sps, &picture.pps);
    let (columns, rows) = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
    let filter_words = plan::filter_words(sps.ctb_log2_size());
    let stride = RECORD + filter_words;
    let blocks = picture.blocks as usize;
    let mut records = vec![0; blocks * stride];
    let (mut slices, mut offsets) = (vec![0; blocks], vec![Sao::default(); blocks]);
    for part in &picture.substreams {
        let filters = part.plan.filters.chunks_exact(filter_words);
        for (block, filters) in part.tree_blocks.iter().zip(filters) {
            let address = block.address as usize;
            records[address * stride + RECORD..][..filter_words].copy_from_slice(filters);
            slices[address] = part.transforms[block.first_transform as usize].slice as usize;
            offsets[address] = block.sao;
        }
    }
    // The column and the row of tiles that each column and row of blocks is in.
    let tiles = |sizes: Vec<u32>| -> Vec<usize> {
        let each = sizes.into_iter().enumerate();
        each.flat_map(|(tile, size)| (0..size).map(move |_| tile))
            .collect()
    };
    let tile_columns = tiles(pps.tile_column_widths(columns));
    let tile_rows = tiles(pps.tile_row_heights(rows));
    let scales = [
        pps.range_extension.log2_sao_offset_scale_luma,
        pps.range_extension.log2_sao_offset_scale_chroma,
        pps.range_extension.log2_sao_offset_scale_chroma,
    ];
    let (columns, rows) = (columns as usize, rows as usize);
    for address in 0..blocks {
        let (x, y) = (address % columns, address / columns);
        let slice = &picture.filters[slices[address]];
        let [beta, tc] = slice.offsets.map(|offset| (offset + 6) as u32);
        let mut filter = u32::from(slice.deblock) | beta << 16 | tc << 20;
        for (dy, dx) in (0..3).flat_map(|dy| (0..3).map(move |dx| (dy, dx))) {
            let (nx, ny) = ((x + dx).wrapping_sub(1), (y + dy).wrapping_sub(1));
            if nx >= columns || ny >= rows {
                continue;
            }
            let other = slices[ny * columns + nx];
            // The flag of the later slice counts.
            let across =
                other == slices[address] || picture.filters[other.max(slices[address])].across;
            let tile = (tile_columns[nx], tile_rows[ny]) == (tile_columns[x], tile_rows[y]);
            if across && (tile || pps.loop_filter_across_tiles_enabled_flag) {
                filter |= 1 << (4 * dy + dx + 1);
            }
        }
        // The blocks to the left and above have theirs by now.
        offsets[address] = match offsets[address].merge {
            1 => offsets[address - 1],
            2 => offsets[address - columns],
            _ => offsets[address],
        };
        let sao = &offsets[address];
        let record = &mut records[address * stride..];
        record[2] = filter;
        for c in 0..3 {
            record[3 + 2 * c] = u32::from(sao.kind[c]) | u32::from(sao.class[c]) << 2;
            let scaled = sao.offsets[c].map(|offset| (offset << scales[c]) as u8);
            record[4 + 2 * c] = u32::from_le_bytes(scaled);
        }
    }
    records
}

/// Words of a record before those of [`Plan::filters`](super::Plan::filters).
const RECORD: usize = 9;

/// BitDepthY and BitDepthC.
fn depths(picture: &Picture) -> [u32; 2] {
    let sps = &picture.sps;
    [sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8].map(|minus8| 8 + u32::from(minus8))
}

fn admit(picture: &Picture) -> Result<()> {
    let sps = &picture.sps;
    if sps.chroma_format_idc == 0 {
        return Err(unsupported("monochrome"));
    }
    if picture.inter {
        return Err(unsupported("P and B slices"));
    }
    if !matches!(depths(picture), [8, 8] | [10, 10] | [12, 12]) {
        return Err(unsupported("samples of other than 8, 10 or 12 bits"));
    }
    // The lists have twelve bits for a place in 4x4 blocks. Level 6.2 allows 16,888 samples.
    if picture.width.max(picture.height) > 4 << 12 {
        return Err(unsupported("more than 16,384 samples on a side"));
    }
    let (width, height) = sps.display_dimensions();
    if width == 0 || height == 0 {
        return Err(invalid("its conformance window leaves nothing"));
    }
    Ok(())
}

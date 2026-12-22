//! The reconstruction passes of `shader/h265_hybrid.comp`, one after another for the pictures of
//! a submission.

use super::{
    Dpb, EntropyDecoder, Picture, Sao, Sps, invalid, motion,
    plan::{self, RESIDUAL as RESIDUAL_WORDS},
    regions, tables, unsupported,
};
use crate::{
    decoder::hybrid::{self, Codec, Layout, Target, gpu::Slot},
    error::Result,
};
use std::num::NonZeroUsize;

/// H.265 at 4:2:0 and 4:2:2 with 8, 10 or 12 bits, without the tools of the Range Extensions
/// that the 4:2:2 profiles do not have.
///
/// Pictures come out by picture order count, and every picture before an IDR or BLA picture, or a
/// CRA picture that starts a sequence, first. Those that no_output_of_prior_pics_flag would drop
/// come out as well.
pub type HybridDecoder = hybrid::HybridDecoder<EntropyDecoder>;

/// Of 4x4 blocks; the larger ones follow.
const RESIDUAL: usize = 0;
const INTRA: usize = 4;
/// For vertical edges, then for horizontal ones.
const DEBLOCK: usize = 5;
const OUTPUT: usize = 7;
const INTER: usize = 8;
/// Under constrained_intra_pred_flag.
const CONSTRAINED: usize = 9;

const RESIDUAL_SHADER: &[u8] = include_bytes!("../../../../shader/h265_residual.spv");
const INTRA_SHADER: &[u8] = include_bytes!("../../../../shader/h265_intra.spv");
const DEBLOCK_SHADER: &[u8] = include_bytes!("../../../../shader/h265_deblock.spv");

/// The places of `first` and `count` in the push constants.
const FIRST: usize = 7;
const COUNT: usize = 8;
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
        (INTRA_SHADER, Some(0)),
        (DEBLOCK_SHADER, Some(0)),
        (DEBLOCK_SHADER, Some(1)),
        (include_bytes!("../../../../shader/h265_output.spv"), None),
        (include_bytes!("../../../../shader/h265_inter.spv"), None),
        (INTRA_SHADER, Some(1)),
    ];

    /// Of the intra pass: tile, edge, plan, references and sums.
    const SHARED_MEMORY: u32 = 4 * (4096 + 451 + 1024 + 2048 + 256);
    /// The waves of one picture leave most of a GPU idle.
    const TOGETHER: usize = 4;

    fn new(threads: NonZeroUsize) -> Result<Self> {
        let mut entropy = Self::new(threads, false)?;
        entropy.dpb = Some(Dpb::default());
        Ok(entropy)
    }
    fn submit(&mut self, access_unit: &[u8]) -> Result<bool> {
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
        // A sequence that keeps no picture has no use for the picture buffer.
        let regions = regions(sps);
        Layout {
            planes: [(width, height), chroma, chroma],
            bit_depth: depths(sps),
            region: if regions > 1 { samples(picture) } else { 1 } as usize,
            regions,
            order: picture.place.order,
            // No more than a DPB holds (C.5.2.2).
            reorder: sps.reorder_depth().min(regions),
            shown: picture.place.shown,
        }
    }

    fn independent(picture: &Picture, before: &Picture) -> bool {
        picture.place.independent(&before.place)
    }

    fn reconstruct(slot: &mut Slot, mut targets: Vec<Target<Picture>>) -> Result<()> {
        slot.begin()?;
        // Only the last picture of a region is stored there.
        let regions: Vec<_> = targets.iter().map(|t| t.picture.place.region).collect();
        for (index, target) in targets.iter_mut().enumerate() {
            if regions[index + 1..].contains(&regions[index]) {
                target.picture.place.region = None;
            }
        }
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
        if jobs.iter().any(|job| job.inter) {
            slot.barrier();
            for (index, job) in jobs.iter().enumerate().filter(|(_, job)| job.inter) {
                slot.select(index);
                slot.push(0, &job.constants);
                slot.run(INTER, job.cells);
            }
        }
        for wave in 0..jobs.iter().map(|job| job.waves.len()).max().unwrap_or(0) {
            slot.barrier();
            for (index, job) in jobs.iter().enumerate() {
                let Some(&[first, count]) = job.waves.get(wave) else {
                    continue;
                };
                slot.select(index);
                let mut constants = job.constants;
                constants[FIRST] = first;
                slot.push(0, &constants);
                slot.run(job.intra, [count, 1]);
            }
        }
        for direction in 0..2 {
            slot.barrier();
            for (index, job) in jobs.iter().enumerate().filter(|(_, job)| job.deblock) {
                slot.select(index);
                slot.push(0, &job.constants);
                slot.run(DEBLOCK + direction, job.cells.map(|n| n.div_ceil(8)));
            }
        }
        slot.barrier();
        for (index, job) in jobs.iter().enumerate() {
            slot.select(index);
            slot.push(0, &job.constants);
            slot.run(OUTPUT, [job.cells[0].div_ceil(2), job.cells[1]]);
        }
        Ok(())
    }
}

/// A picture of a submission.
struct Job {
    constants: [u32; 14],
    /// Transform blocks of each size.
    residuals: [u32; 4],
    /// Columns and rows of 8x8 luma samples. The smallest coding units fill the picture.
    cells: [u32; 2],
    inter: bool,
    /// The pass for its intra blocks.
    intra: usize,
    /// Where each wave of coding tree blocks with intra blocks starts in the lists, and their
    /// number.
    waves: Vec<[u32; 2]>,
    deblock: bool,
}

/// Words of the samples of a picture, two to a word.
fn samples(picture: &Picture) -> u32 {
    let luma = picture.width * picture.height;
    match picture.sps.chroma_format_idc {
        1 => luma / 4 * 3,
        _ => luma,
    }
}

/// The coding tree blocks with intra blocks in waves: each is one after the last of those that
/// it can read, to its left and above. Returns them in order, and the end of each wave.
fn waves(levels: impl Iterator<Item = bool>, columns: usize) -> (Vec<u32>, Vec<u32>) {
    let mut own: Vec<u32> = Vec::new();
    let mut ends: Vec<u32> = Vec::new();
    for (address, intra) in levels.enumerate() {
        let x = address % columns;
        let mut wave = 0;
        if intra {
            let left = (x > 0).then(|| own[address - 1]);
            let above = address.checked_sub(columns).map(|above| {
                let row =
                    above.saturating_sub(usize::from(x > 0))..=above + usize::from(x + 1 < columns);
                own[row].iter().copied().max().unwrap_or(0)
            });
            wave = 1 + left.max(above).unwrap_or(0);
            if ends.len() < wave as usize {
                ends.push(0);
            }
            ends[wave as usize - 1] += 1;
        }
        own.push(wave);
    }
    let mut end = 0;
    let mut next = Vec::with_capacity(ends.len());
    for count in &mut ends {
        next.push(end as usize);
        end += *count;
        *count = end;
    }
    let mut order = vec![0; end as usize];
    for (address, &wave) in own.iter().enumerate().filter(|(_, wave)| **wave > 0) {
        let at = &mut next[wave as usize - 1];
        order[*at] = address as u32;
        *at += 1;
    }
    (order, ends)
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
    let counts: [u32; 4] = std::array::from_fn(|size| {
        let parts = picture.substreams.iter();
        let words = parts.map(|p| p.plan.residuals[size].len());
        (words.sum::<usize>() / RESIDUAL_WORDS) as u32
    });
    let mut records = records(picture);
    let stride = records.len() / picture.blocks as usize;
    // The lists: residuals, blocks, waves, motion and weights, each of the whole picture.
    let mut blocks = counts.iter().sum::<u32>() * RESIDUAL_WORDS as u32;
    let first_wave = blocks
        + picture
            .substreams
            .iter()
            .map(|p| p.plan.blocks.len() as u32)
            .sum::<u32>();
    let mut coefficients = 0;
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
    let intra = records.chunks_exact(stride).map(|r| r[1] & 0xffff != 0);
    let (order, ends) = waves(intra, sps.pic_width_in_ctbs() as usize);
    let mut motion = first_wave + order.len() as u32;
    let mut next = 0;
    let waves: Vec<_> = ends
        .iter()
        .map(|&end| [first_wave + next, end - std::mem::replace(&mut next, end)])
        .collect();
    if picture.inter {
        for part in &picture.substreams {
            for block in &part.tree_blocks {
                let first = block.first_prediction * motion::WORDS as u32;
                records[block.address as usize * stride + MOTION] = motion + first;
            }
            motion += part.plan.motion.len() as u32;
        }
        // Where each slice's weights start.
        let mut starts = Vec::new();
        for weights in &picture.weights {
            starts.push(if weights.is_empty() { 0 } else { motion });
            motion += weights.len() as u32;
        }
        for (block, slice) in slices(picture) {
            records[block * stride + WEIGHTS] = starts[slice];
        }
    }
    let parts = &picture.substreams;
    let scales = tables::scaling_factors(&picture.sps, &picture.pps);
    let words = [
        scales.len() + records.len(),
        // A picture without a coefficient still needs a buffer to bind.
        coefficients.max(1) as usize,
        samples(picture) as usize,
        motion.max(1) as usize,
    ];
    let mut lists: Vec<&[u32]> = Vec::new();
    for size in 0..4 {
        lists.extend(parts.iter().map(|p| &p.plan.residuals[size][..]));
    }
    lists.extend(parts.iter().map(|p| &p.plan.blocks[..]));
    lists.push(&order);
    if picture.inter {
        lists.extend(parts.iter().map(|p| &p.plan.motion[..]));
        lists.extend(picture.weights.iter().map(|w| &w[..]));
    }
    let uploads = [
        (0, vec![&scales[..], &records[..]]),
        (1, parts.iter().map(|p| &p.coefficients[..]).collect()),
        (3, lists),
    ];
    let [luma_depth, chroma_depth] = depths(sps);
    let (left, top) = sps.display_offset();
    let flag = |set: bool, flag: u32| if set { flag } else { 0 };
    let flags = flag(!sps.range_extension.intra_smoothing_disabled_flag, SMOOTH)
        | flag(sps.strong_intra_smoothing_enabled_flag, STRONG)
        | flag(
            sps.pcm_loop_filter_disabled_flag || picture.pps.transquant_bypass_enabled_flag,
            EXEMPT,
        );
    let cells = [width / 8, height / 8];
    let rows = (0..4).map(|size| groups(size, counts[size]).div_ceil(ROW));
    let most = [
        waves
            .iter()
            .map(|[_, count]| *count)
            .chain([ROW, cells[0]])
            .max(),
        rows.chain([cells[1]]).max(),
    ]
    .map(|n| n.expect("not empty"));
    slot.add(index, words, most, uploads, pictures, &planes)?;
    Ok(Job {
        constants: [
            width,
            height,
            left,
            top,
            sps.chroma_format_idc.into(),
            luma_depth,
            chroma_depth,
            0,
            0,
            sps.ctb_log2_size(),
            flags,
            i32::from(picture.pps.pps_cb_qp_offset) as u32,
            i32::from(picture.pps.pps_cr_qp_offset) as u32,
            picture.place.region.map_or(u32::MAX, u32::from),
        ],
        residuals: counts,
        cells,
        inter: picture.inter,
        intra: match picture.inter && picture.pps.constrained_intra_pred_flag {
            true => CONSTRAINED,
            false => INTRA,
        },
        waves,
        deblock: picture.filters.iter().any(|f| f.deblock),
    })
}

/// The address of every coding tree block, and the index of its slice.
fn slices(picture: &Picture) -> impl Iterator<Item = (usize, usize)> {
    picture.substreams.iter().flat_map(|part| {
        part.tree_blocks.iter().map(|block| {
            let first = &part.transforms[block.first_transform as usize];
            (block.address as usize, first.slice as usize)
        })
    })
}

/// Of every tree block what the shader has under `records`, but for the words that say where its
/// parts of the lists start.
fn records(picture: &Picture) -> Vec<u32> {
    let (sps, pps) = (&picture.sps, &picture.pps);
    let (columns, rows) = (sps.pic_width_in_ctbs(), sps.pic_height_in_ctbs());
    let words = plan::cell_words(sps.ctb_log2_size());
    let stride = RECORD + words;
    let blocks = picture.blocks as usize;
    let mut records = vec![0; blocks * stride];
    let (mut slices, mut offsets) = (vec![0; blocks], vec![Sao::default(); blocks]);
    for part in &picture.substreams {
        let cells = part.plan.cells.chunks_exact(words);
        for (block, cells) in part.tree_blocks.iter().zip(cells) {
            let address = block.address as usize;
            records[address * stride + RECORD..][..words].copy_from_slice(cells);
            offsets[address] = block.sao;
        }
    }
    for (address, slice) in self::slices(picture) {
        slices[address] = slice;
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

/// Words of a record before those of [`Plan::cells`](super::Plan::cells), and the last two of
/// them.
const RECORD: usize = 11;
const MOTION: usize = 9;
const WEIGHTS: usize = 10;

/// BitDepthY and BitDepthC.
fn depths(sps: &Sps) -> [u32; 2] {
    [sps.bit_depth_luma_minus8, sps.bit_depth_chroma_minus8].map(|minus8| 8 + u32::from(minus8))
}

fn admit(sps: &Sps) -> Result<()> {
    if sps.chroma_format_idc == 0 {
        return Err(unsupported("monochrome"));
    }
    if !matches!(depths(sps), [8, 8] | [10, 10] | [12, 12]) {
        return Err(unsupported("samples of other than 8, 10 or 12 bits"));
    }
    // The lists have twelve bits for a place in 4x4 blocks. Level 6.2 allows 16,888 samples.
    let side = sps
        .pic_width_in_luma_samples
        .max(sps.pic_height_in_luma_samples);
    if side > 4 << 12 {
        return Err(unsupported("more than 16,384 samples on a side"));
    }
    let (width, height) = sps.display_dimensions();
    if width == 0 || height == 0 {
        return Err(invalid("its conformance window leaves nothing"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::waves;

    /// All of a picture 4 wide and 3 high goes as a wavefront; without the blocks between them
    /// all go at once.
    #[test]
    fn tree_blocks_wait_for_their_neighbours() {
        let (order, ends) = waves([true; 12].into_iter(), 4);
        assert_eq!(ends, [1, 2, 4, 6, 8, 10, 11, 12]);
        assert_eq!(order, [0, 1, 2, 4, 3, 5, 6, 8, 7, 9, 10, 11]);
        let apart = [0, 2, 8, 10];
        let (order, ends) = waves((0..12).map(|i| apart.contains(&i)), 4);
        assert_eq!((order, ends), (apart.map(|i| i as u32).to_vec(), vec![4]));
    }
}

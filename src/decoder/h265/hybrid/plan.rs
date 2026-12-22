//! What the GPU passes of `shader/h265_hybrid.comp` read, laid out by the thread that has
//! parsed the blocks.
//!
//! A block is predicted from samples around it, so blocks of one coding tree block go in
//! levels: each is one level after the last of the blocks that it reads. The tree blocks
//! themselves go in waves, and what a block reads outside its own is finished before.

use super::slice::{BYPASS, INTRA, PCM, Prediction, Transform};

/// The passes' input from one substream. Places have twelve bits, for the 16,384 samples on a
/// side that [`HybridDecoder`](super::HybridDecoder) takes at most.
#[derive(Debug, Default)]
pub struct Plan {
    /// The transform blocks with coefficients, by size from 4x4: [`RESIDUAL`] words each.
    pub residuals: [Vec<u32>; 4],
    /// Of every tree block: a word for each level, with the number of its blocks of each size,
    /// then the intra predicted blocks by level, the large ones first. A level with more blocks
    /// than the shader has memory for is several.
    pub blocks: Vec<u32>,
    /// Of every tree block: where that starts, and the number of levels with that of all its
    /// words from bit 16 on.
    pub tree_blocks: Vec<[u32; 2]>,
    /// Of every tree block, [`cell_words`]: a word for each 8x8 luma samples in raster order,
    /// [`cells`]; then a word for each 8 columns and 8 rows, whose lower bits are the parts of
    /// 4 samples of the edge at the left of the columns that a transform block starts at, and
    /// the upper bits those above the rows; then the same for prediction blocks.
    pub cells: Vec<u32>,
    /// Of the inter prediction units, [`motion::WORDS`](super::motion::WORDS) each.
    pub motion: Vec<u32>,
}

impl Plan {
    pub fn clear(&mut self) {
        self.residuals.iter_mut().for_each(Vec::clear);
        self.blocks.clear();
        self.tree_blocks.clear();
        self.cells.clear();
        self.motion.clear();
    }
}

/// Words of a transform block: its place, the first of its coefficients, their number and
/// quantizer.
pub const RESIDUAL: usize = 3;

/// Words of [`Plan::cells`] for a tree block.
pub(super) fn cell_words(ctb_log2: u32) -> usize {
    let across = 1 << (ctb_log2 - 3);
    across * across + 2 * across
}

/// Reference samples, four times its side for a block, that the shader holds for a level.
const REFERENCES: u32 = 2048;

/// The samples around a block that are available (6.4.1): to the left, above, both, further to
/// the right above and further below at the left.
const LEFT: u32 = 1;
const ABOVE: u32 = 2;
const CORNER: u32 = 4;
const RIGHT: u32 = 8;
const BELOW: u32 = 16;

/// Which of the tree blocks around one are available.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Around {
    pub left: bool,
    pub above: bool,
    pub above_left: bool,
    pub above_right: bool,
}

/// What a tree block has of the parameter sets.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shape {
    /// ChromaArrayType.
    pub chroma: u32,
    pub ctb_log2: u32,
    /// How far PCM samples of luma and chroma are below their bit depth.
    pub pcm_shift: [u32; 2],
    /// pcm_loop_filter_disabled_flag.
    pub pcm_unfiltered: bool,
    /// constrained_intra_pred_flag.
    pub constrained: bool,
}

/// Levels of the 4x4 blocks of luma or chroma samples, with a row above and a column to the
/// left that stay 0.
type Levels = [[u16; 17]; 17];

/// The memory to plan a tree block in.
#[derive(Default)]
pub(super) struct Planner {
    levels: [Levels; 2],
    /// Each block's level and size as one number, and its word.
    found: Vec<(u32, u32)>,
    /// How many blocks have each number.
    counts: Vec<u32>,
}

impl Planner {
    /// Plan one tree block from its transform units.
    pub fn tree_block(
        &mut self,
        units: &[Transform],
        predictions: &[Prediction],
        around: Around,
        shape: Shape,
        out: &mut Plan,
    ) {
        self.levels = [[[0; 17]; 17]; 2];
        self.found.clear();
        self.counts.clear();
        cells(units, predictions, shape, out);
        let mask = (1 << (shape.ctb_log2 - 2)) - 1;
        for unit in units {
            residuals(unit, shape, out);
            if unit.flags & INTRA == 0 {
                continue;
            }
            let pcm = unit.flags & PCM != 0;
            // From here on in 4x4 blocks.
            let (x, y) = (u32::from(unit.x) >> 2 & mask, u32::from(unit.y) >> 2 & mask);
            let size = 1 << (unit.log2_size - 2);
            let available = available(x, y, size, mask + 1, around);
            let mode = u32::from(unit.luma_mode);
            let level = self.level(0, [x, y, size], mode, available, pcm, shape.constrained);
            let coded = u32::from(unit.coded);
            self.push(level, [x, y, size], 0, mode, available, coded & 1, pcm);
            let (x, y, size, available) = match size {
                _ if shape.chroma == 0 => continue,
                // The last of four units has the chroma of all of them.
                1 if x & y & 1 == 0 => continue,
                1 => {
                    let (x, y) = (x - 1, y - 1);
                    (x, y, 2, self::available(x, y, 2, mask + 1, around))
                }
                _ => (x, y, size, available),
            };
            let mode = u32::from(unit.chroma_mode);
            let half = size / 2;
            let mut block = |y: u32, available: u32, second: u32| {
                let at = [x / 2, y, half];
                let level = self.level(1, at, mode, available, pcm, shape.constrained);
                for c in 0..2 {
                    let coded = coded >> (1 + 2 * c + second) & 1;
                    self.push(level, at, 1 + c, mode, available, coded, pcm);
                }
            };
            if shape.chroma == 1 {
                block(y / 2, available, 0);
                continue;
            }
            // Two square blocks: the left neighbours of the lower one are further down for the
            // upper one, and the upper one is above the lower one.
            let left = available & LEFT;
            let upper = available & !BELOW | if left != 0 { BELOW } else { 0 };
            let lower = left | ABOVE | if left != 0 { CORNER } else { 0 } | available & BELOW;
            block(y, upper, 0);
            block(y + half, lower, 1);
        }
        self.write(out);
    }

    /// The level of a block of `size` at (x, y), all in 4x4 blocks of its component.
    #[allow(clippy::too_many_arguments)]
    fn level(
        &mut self,
        chroma: usize,
        [x, y, size]: [u32; 3],
        mode: u32,
        available: u32,
        pcm: bool,
        constrained: bool,
    ) -> u32 {
        let levels = &mut self.levels[chroma];
        let (x, y, n) = (x as usize, y as usize, size as usize);
        let mut level = 0;
        if !pcm {
            // How far the mode reads down and to the right. Smoothing, which chroma and 4x4
            // blocks do not have, and planar prediction read one sample more.
            let (mut down, mut right) = match mode {
                // The nearest intra predicted sample stands in for others, however far.
                _ if constrained => (2 * n, 2 * n),
                1 | 10 | 26 => (n, n),
                // It may be the strong smoothing.
                _ if n == 8 => (2 * n, 2 * n),
                2..=9 => (2 * n, 0),
                27.. => (0, 2 * n),
                11..=25 if chroma == 1 || n == 1 => (n, n),
                _ => (n + 1, n + 1),
            };
            // One side stands in for the other.
            if available & (LEFT | ABOVE) != LEFT | ABOVE {
                (down, right) = (down.max(n), right.max(n));
            }
            if available & BELOW == 0 {
                down = down.min(n);
            }
            if available & RIGHT == 0 {
                right = right.min(n);
            }
            // The picture can end before the samples do.
            let (down, right) = ((y + down).min(16), (x + right).min(16));
            level = levels[y][x];
            for row in &levels[y + 1..down + 1] {
                level = level.max(row[x]);
            }
            for above in &levels[y][x + 1..right + 1] {
                level = level.max(*above);
            }
        }
        for row in &mut levels[y + 1..=y + n] {
            row[x + 1..=x + n].fill(level + 1);
        }
        level.into()
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        level: u32,
        [x, y, size]: [u32; 3],
        component: u32,
        mode: u32,
        available: u32,
        coded: u32,
        pcm: bool,
    ) {
        let log2 = size.ilog2();
        let word = x
            | y << 4
            | log2 << 8
            | component << 10
            | mode << 12
            | available << 18
            | coded << 23
            | u32::from(pcm) << 24;
        let key = 4 * level + 3 - log2;
        if self.counts.len() <= key as usize {
            self.counts.resize(4 * level as usize + 4, 0);
        }
        self.counts[key as usize] += 1;
        self.found.push((key, word));
    }

    fn write(&mut self, out: &mut Plan) {
        let start = out.blocks.len();
        for &level in self.counts.as_chunks::<4>().0 {
            let mut left = level;
            while left != [0; 4] {
                // As many as the shader has memory for, the large ones first.
                let mut room = REFERENCES;
                let [n32, n16, n8, n4] = std::array::from_fn(|i| {
                    let each = 128 >> i;
                    let now = left[i].min(room / each);
                    room -= now * each;
                    left[i] -= now;
                    now
                });
                out.blocks.push(n4 | n8 << 10 | n16 << 18 | n32 << 24);
            }
        }
        let levels = out.blocks.len() - start;
        let mut next = out.blocks.len();
        for count in &mut self.counts {
            next += std::mem::replace(count, next as u32) as usize;
        }
        out.blocks.resize(next, 0);
        let words = next - start;
        out.tree_blocks
            .push([start as u32, (levels | words << 16) as u32]);
        for &(key, word) in &self.found {
            let at = &mut self.counts[key as usize];
            out.blocks[*at as usize] = word;
            *at += 1;
        }
    }
}

/// What inter prediction and the filters need of a tree block. The word of 8x8 luma samples has
/// Qp'Y; at bit 7 whether the filters leave them alone; at bit 8 their prediction unit, counted
/// in the tree block, and at bit 15 a 1 if the next unit has the lower half, or a 2 for the
/// right half; at bit 17 whether they are intra predicted; and from bit 18 on whether there is a
/// residual for each 4x4 luma samples, and for the upper and the lower 4 rows of Cb and of Cr.
///
/// The edges within a PCM block larger than the largest transform are left out. By 7.4.9.8 its
/// split_transform_flag is inferred to be 1, which makes them transform edges to filter (8.7.2.2),
/// but neither FFmpeg, whose samples these have to be, nor NVIDIA's decoder filters them.
fn cells(units: &[Transform], predictions: &[Prediction], shape: Shape, out: &mut Plan) {
    let start = out.cells.len();
    out.cells.resize(start + cell_words(shape.ctb_log2), 0);
    let across = 1 << (shape.ctb_log2 - 3);
    let (cells, edges) = out.cells[start..].split_at_mut(across * across);
    let (transforms, others) = edges.split_at_mut(across);
    let mask = (1 << (shape.ctb_log2 - 2)) - 1;
    // Places and sizes in 4x4 blocks.
    let place = |x: u16, y: u16| (usize::from(x) >> 2 & mask, usize::from(y) >> 2 & mask);
    let edge = |edges: &mut [u32], (x, y): (usize, usize), (w, h): (usize, usize)| {
        if x % 2 == 0 {
            edges[x / 2] |= ((1 << h) - 1) << y;
        }
        if y % 2 == 0 {
            edges[y / 2] |= ((1 << w) - 1) << (16 + x);
        }
    };
    for unit in units {
        let (x, y) = place(unit.x, unit.y);
        let size = 1 << (unit.log2_size - 2);
        edge(transforms, (x, y), (size, size));
        let coded = u32::from(unit.coded);
        if size == 1 {
            // The last of four units has the chroma of all of them.
            let cell = &mut cells[y / 2 * across + x / 2];
            *cell |= (coded & 1) << (18 + x % 2 + 2 * (y % 2)) | (coded >> 1) << 22;
            if (x | y) % 2 != 0 {
                continue;
            }
        }
        let exempt = unit.flags & BYPASS != 0 || shape.pcm_unfiltered && unit.flags & PCM != 0;
        let word = u32::from(unit.qp[0])
            | u32::from(exempt) << 7
            | u32::from(unit.flags & INTRA != 0) << 17;
        if size == 1 {
            cells[y / 2 * across + x / 2] |= word;
            continue;
        }
        let word = word | ((coded & 1) * 15) << 18;
        for row in 0..size / 2 {
            // Of a larger block each 8 rows are in the upper or in the lower chroma block.
            let chroma = match coded >> 1 {
                chroma if size == 2 => chroma,
                chroma if shape.chroma == 2 && row >= size / 4 => (chroma >> 1 & 5) * 3,
                chroma => (chroma & 5) * 3,
            };
            let first = (y / 2 + row) * across + x / 2;
            for cell in &mut cells[first..first + size / 2] {
                *cell |= word | chroma << 22;
            }
        }
    }
    for (index, unit) in predictions.iter().enumerate() {
        let (x, y) = place(unit.x, unit.y);
        let (w, h) = (usize::from(unit.width) / 4, usize::from(unit.height) / 4);
        edge(others, (x, y), (w, h));
        // Two units that share 8x8 samples come one after the other.
        for row in y.div_ceil(2)..(y + h).div_ceil(2) {
            for column in x.div_ceil(2)..(x + w).div_ceil(2) {
                let split = u32::from(2 * row + 2 > y + h) | u32::from(2 * column + 2 > x + w) << 1;
                cells[row * across + column] |= (index as u32) << 8 | split << 15;
            }
        }
    }
}

/// The transform blocks of a unit that have coefficients.
fn residuals(unit: &Transform, shape: Shape, out: &mut Plan) {
    let mut first = unit.first_coefficient;
    let (exact, pcm) = (unit.flags & (BYPASS | PCM) != 0, unit.flags & PCM != 0);
    let intra = unit.flags & INTRA != 0;
    for block in 0..5usize {
        if unit.coded >> block & 1 == 0 {
            continue;
        }
        // Luma, or the first or second block of Cb or Cr.
        let (component, second) = ((block as u32).div_ceil(2), block > 0 && block % 2 == 0);
        let (mut x, mut y) = (u32::from(unit.x) >> 2, u32::from(unit.y) >> 2);
        let mut log2 = u32::from(unit.log2_size);
        if block > 0 {
            if log2 == 2 {
                (x, y) = (x - 1, y - 1);
            } else {
                log2 -= 1;
            }
            x /= 2;
            if shape.chroma == 1 {
                y /= 2;
            }
            if second {
                y += 1 << (log2 - 2);
            }
        }
        let count = u32::from(unit.counts[block]);
        // The blocks of 4x4 luma samples of intra units have a transform of their own.
        let sine = intra && block == 0 && log2 == 2;
        let shift = if pcm {
            shape.pcm_shift[component.min(1) as usize]
        } else {
            0
        };
        out.residuals[log2 as usize - 2].extend([
            x | y << 12
                | component << 24
                | u32::from(unit.skipped >> block & 1) << 26
                | u32::from(exact) << 27
                | u32::from(sine) << 28
                | u32::from(!intra) << 29,
            first,
            count | u32::from(unit.qp[component as usize]) << 11 | shift << 18,
        ]);
        first += count;
    }
}

/// What is available around the block of `size` at (x, y) in a tree block of side `all`, in
/// 4x4 blocks of luma samples. The same of its chroma blocks in 4:2:0. The end of the picture is
/// left to the shader.
fn available(x: u32, y: u32, size: u32, all: u32, around: Around) -> u32 {
    let left = x > 0 || around.left;
    let above = y > 0 || around.above;
    let corner = match (x > 0, y > 0) {
        (true, true) => true,
        (true, false) => around.above,
        (false, true) => around.left,
        (false, false) => around.above_left,
    };
    // A block of the same size in the tree block is parsed whole before this one or after it.
    let right = match y {
        0 if x + size < all => around.above,
        0 => around.above_right,
        _ => x + size < all && before([x + size, y - size], [x, y]),
    };
    let below = y + size < all
        && match x {
            0 => around.left,
            _ => before([x - size, y + size], [x, y]),
        };
    let flag = |set: bool, flag: u32| if set { flag } else { 0 };
    flag(left, LEFT)
        | flag(above, ABOVE)
        | flag(corner, CORNER)
        | flag(right, RIGHT)
        | flag(below, BELOW)
}

/// Whether `a` comes before `b` in the z-scan order (6.5.2), where bits of y count for more
/// than the same bits of x.
fn before(a: [u32; 2], b: [u32; 2]) -> bool {
    let [dx, dy] = [a[0] ^ b[0], a[1] ^ b[1]];
    match dy < dx && dy < dx ^ dy {
        true => a[0] < b[0],
        false => a[1] < b[1],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_come_in_z_scan_order() {
        let mut places: Vec<[u32; 2]> = (0..256).map(|i| [i % 16, i / 16]).collect();
        let spread = |v: u32| (0..4).fold(0, |all, i| all | (v >> i & 1) << (2 * i));
        places.sort_by_key(|&[x, y]| spread(x) | spread(y) << 1);
        for pair in places.windows(2) {
            assert!(before(pair[0], pair[1]) && !before(pair[1], pair[0]));
        }
    }

    /// 256 I_PCM blocks of one level, which the shader takes 128 at a time.
    #[test]
    fn a_large_level_is_split() {
        let units: Vec<_> = (0..64 * 64 / 16)
            .map(|i| Transform {
                x: i % 16 * 4,
                y: i / 16 * 4,
                log2_size: 2,
                flags: INTRA | PCM,
                ..Transform::default()
            })
            .collect();
        let shape = Shape {
            chroma: 0,
            ctb_log2: 6,
            pcm_shift: [0; 2],
            pcm_unfiltered: false,
            constrained: false,
        };
        let mut plan = Plan::default();
        Planner::default().tree_block(&units, &[], Around::default(), shape, &mut plan);
        assert_eq!(plan.tree_blocks, [[0, 2 | (2 + 256) << 16]]);
        assert_eq!(plan.blocks[..2], [128, 128]);
        assert_eq!(plan.blocks.len(), 2 + 256);
    }

    /// Every block of a level reads only blocks of lower levels, of its own tree block or none.
    #[test]
    fn a_block_waits_for_what_it_reads() {
        // 4x4 blocks of a mode that reads above and to the right: one after another along the
        // z-scan where that is the block before it.
        let unit = |x: u16, y: u16| Transform {
            x: 4 * x,
            y: 4 * y,
            log2_size: 2,
            flags: INTRA,
            luma_mode: 34,
            chroma_mode: 34,
            ..Transform::default()
        };
        let units = [unit(0, 0), unit(1, 0), unit(0, 1), unit(1, 1)];
        let shape = Shape {
            chroma: 2,
            ctb_log2: 4,
            pcm_shift: [0; 2],
            pcm_unfiltered: false,
            constrained: false,
        };
        let mut plan = Plan::default();
        Planner::default().tree_block(&units, &[], Around::default(), shape, &mut plan);
        // Nothing is around the first one, so each side stands in for the other. The third
        // reads the second, and the fourth nothing of the third. Two chroma blocks of each
        // component, one below the other.
        assert_eq!(plan.tree_blocks, [[0, 3 | (3 + 8) << 16]]);
        let words = &plan.blocks;
        assert_eq!(words[..3], [1 + 2, 1 + 2, 2]);
        let luma: Vec<_> = words[3..].iter().filter(|&w| w >> 10 & 3 == 0).collect();
        let places: Vec<_> = luma.iter().map(|&w| (w & 15, w >> 4 & 15)).collect();
        assert_eq!(places, [(0, 0), (1, 0), (0, 1), (1, 1)]);
        // The third has a block above and to the right, the fourth has none.
        let sides: Vec<_> = luma.iter().map(|&w| w >> 18 & 31).collect();
        assert_eq!(sides[2], ABOVE | RIGHT);
        assert_eq!(sides[3], LEFT | ABOVE | CORNER);
    }
}

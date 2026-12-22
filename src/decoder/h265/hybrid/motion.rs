//! The motion of inter predicted blocks (8.5.3.2): vectors and reference indices, derived on
//! the CPU as each prediction unit is parsed, and the words that the GPU predicts from.
//!
//! A slice can take vectors from a picture before it. It follows that picture's parse one
//! coding tree block behind, so that pictures are still parsed side by side.

use super::{
    plan::Around,
    slice::{Prediction, Substream},
};
use crate::decoder::parse_pool::{Shared, Task};
use std::sync::{
    Arc, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicBool, AtomicU32, Ordering},
};

/// The motion of a block of 4x4 luma samples. A list that it does not use has reference -1 and
/// a zero vector. One without a reference is intra predicted or not available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Block {
    mv: [[i16; 2]; 2],
    refs: [i8; 2],
}

const NONE: Block = Block {
    mv: [[0; 2]; 2],
    refs: [-1; 2],
};

/// Words of a prediction unit for the GPU: its two vectors, then the regions of its two
/// pictures, five bits each and 31 for none, and its two reference indices, four bits each.
pub(super) const WORDS: usize = 3;

/// A picture in a reference list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Reference {
    /// Its region of the GPU's picture buffer.
    pub region: u8,
    pub poc: i32,
    pub long_term: bool,
}

/// What the motion of a P or B slice is derived from, beside its syntax.
#[derive(Debug)]
pub(super) struct SliceInter {
    /// RefPicList0 and RefPicList1, the latter empty in a P slice.
    pub lists: [Vec<Reference>; 2],
    pub poc: i32,
    /// ColPic, its picture order count, and the list it is not from: collocated_from_l0_flag.
    pub collocated: Option<(Arc<Field>, i32, usize)>,
    /// Log2ParMrgLevel.
    pub merge_log2: u32,
}

impl SliceInter {
    fn reference(&self, list: usize, index: i8) -> &Reference {
        // Parsed or derived to be below the length of the list.
        &self.lists[list][index as usize]
    }

    /// NoBackwardPredFlag.
    fn forward(&self) -> bool {
        self.lists.iter().flatten().all(|r| r.poc <= self.poc)
    }
}

/// The motion of a picture that later ones may take, of each 16x16 luma samples (8.5.3.2.8).
pub(super) struct Field {
    /// In 16x16 blocks, and in coding tree blocks.
    width: usize,
    columns: usize,
    /// The vectors; the picture order counts of the pictures they point to; and bits 0 and 1
    /// for the lists used, 2 and 3 for a long-term picture.
    motion: Vec<[AtomicU32; 5]>,
    /// Of each coding tree block.
    done: Vec<AtomicBool>,
    /// A substream failed, so that some blocks never will be.
    failed: AtomicBool,
    /// Tasks of later pictures and the block that each waits for.
    waiting: Mutex<Vec<(usize, Task<Substream>)>>,
}

impl std::fmt::Debug for Field {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Field({} tree blocks)", self.done.len())
    }
}

/// Whether the motion that a coding tree block may take is there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Progress {
    Done,
    Pending,
    Failed,
}

impl Field {
    /// `size` in luma samples and `blocks` in coding tree blocks.
    pub fn new(size: (u32, u32), blocks: (u32, u32)) -> Self {
        let (width, height) = (size.0.div_ceil(16) as usize, size.1.div_ceil(16) as usize);
        let each = |count: usize| std::iter::repeat_with(Default::default).take(count);
        Self {
            width,
            columns: blocks.0 as usize,
            motion: each(width * height).collect(),
            done: std::iter::repeat_with(Default::default)
                .take((blocks.0 * blocks.1) as usize)
                .collect(),
            failed: AtomicBool::new(false),
            waiting: Mutex::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Vec<(usize, Task<Substream>)>> {
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Of the block at `address` and the one to its right, which hold every 16x16 block that
    /// the one at `address` in a later picture may take.
    pub fn progress(&self, address: usize) -> Progress {
        let last = (address + 1).is_multiple_of(self.columns);
        let blocks = &self.done[address..=address + usize::from(!last)];
        if blocks.iter().all(|done| done.load(Ordering::Acquire)) {
            Progress::Done
        } else if self.failed.load(Ordering::Acquire) {
            Progress::Failed
        } else {
            Progress::Pending
        }
    }

    /// Keep `task` while the block at `address` is pending. It comes back if it is not.
    pub fn wait(&self, address: usize, task: Task<Substream>) -> Option<Task<Substream>> {
        let mut waiting = self.lock();
        if self.progress(address) != Progress::Pending {
            return Some(task);
        }
        waiting.push((address, task));
        None
    }

    /// The block at `address` has its motion. Go on with the tasks that waited for it.
    pub fn complete(&self, address: usize, shared: &Shared<Substream>) {
        self.done[address].store(true, Ordering::Release);
        // A task that looked before that is in the list once the lock is ours.
        let mut waiting = self.lock();
        let ready = |at: &mut (usize, _)| self.progress(at.0) != Progress::Pending;
        let released: Vec<_> = waiting.extract_if(.., ready).collect();
        drop(waiting);
        for (_, task) in released {
            shared.push(task);
        }
    }

    fn set(&self, x: usize, y: usize, block: &Block, inter: &SliceInter) {
        let mut words = [pack(block.mv[0]), pack(block.mv[1]), 0, 0, 0];
        for l in 0..2 {
            if block.refs[l] >= 0 {
                let reference = inter.reference(l, block.refs[l]);
                words[2 + l] = reference.poc as u32;
                words[4] |= 1 << l | u32::from(reference.long_term) << (2 + l);
            }
        }
        for (to, word) in self.motion[y * self.width + x].iter().zip(words) {
            to.store(word, Ordering::Relaxed);
        }
    }

    /// Whoever reads has seen [`Progress::Done`].
    fn get(&self, x: usize, y: usize) -> [u32; 5] {
        let block = &self.motion[y * self.width + x];
        std::array::from_fn(|i| block[i].load(Ordering::Relaxed))
    }
}

/// The part of a [`Field`] that one substream sets. If it is dropped before that is whole, so
/// are the tasks that wait for the field: their pictures fail too.
pub(super) struct OwnField {
    pub field: Arc<Field>,
    pub whole: bool,
}

impl Drop for OwnField {
    fn drop(&mut self) {
        if self.whole {
            return;
        }
        let waiting = {
            let mut waiting = self.field.lock();
            self.field.failed.store(true, Ordering::Release);
            std::mem::take(&mut *waiting)
        };
        // Dropped after the lock is released, as they have fields of their own.
        drop(waiting);
    }
}

fn pack(mv: [i16; 2]) -> u32 {
    mv[0] as u16 as u32 | (mv[1] as u16 as u32) << 16
}

fn unpack(word: u32) -> [i16; 2] {
    [word as i16, (word >> 16) as i16]
}

/// The lowest row of 4x4 blocks of every coding tree block of a picture, for the row below.
/// The rows of a wavefront pass it from thread to thread.
pub(super) struct Lines {
    /// In 4x4 blocks.
    width: usize,
    blocks: Vec<[AtomicU32; 3]>,
}

impl Lines {
    pub fn new(columns: u32, rows: u32, ctb_log2: u32) -> Self {
        let width = (columns << (ctb_log2 - 2)) as usize;
        let blocks = std::iter::repeat_with(Default::default);
        Self {
            width,
            blocks: blocks.take(width * rows as usize).collect(),
        }
    }

    fn set(&self, x: usize, row: usize, block: &Block) {
        let refs = u32::from(block.refs[0] as u8) | u32::from(block.refs[1] as u8) << 8;
        let words = [pack(block.mv[0]), pack(block.mv[1]), refs];
        for (to, word) in self.blocks[row * self.width + x].iter().zip(words) {
            to.store(word, Ordering::Relaxed);
        }
    }

    fn get(&self, x: usize, row: usize) -> Block {
        let block = &self.blocks[row * self.width + x];
        let [mv0, mv1, refs] = [0, 1, 2].map(|i: usize| block[i].load(Ordering::Relaxed));
        Block {
            mv: [unpack(mv0), unpack(mv1)],
            refs: [refs as i8, (refs >> 8) as i8],
        }
    }
}

/// A place and size in 4x4 blocks, the place in the coding tree block.
type Rect = [i32; 4];

/// Blocks in a row of [`Motion::grid`]: a column to the left and one to the right.
const STRIDE: usize = 18;

/// The motion of a substream as it is parsed.
pub(super) struct Motion {
    lines: Arc<Lines>,
    ctb_log2: u32,
    /// In luma samples.
    size: (u32, u32),
    /// The current coding tree block, and its place in the picture.
    at: (usize, usize),
    /// The blocks of the coding tree block, those to its left and those above it with one more
    /// at each end. What is not available, or not yet, has no motion.
    grid: [Block; STRIDE * 17],
}

impl Motion {
    pub fn new(lines: Arc<Lines>, ctb_log2: u32, size: (u32, u32)) -> Self {
        Self {
            lines,
            ctb_log2,
            size,
            at: (0, 0),
            grid: [NONE; STRIDE * 17],
        }
    }

    /// 4x4 blocks along a coding tree block.
    fn side(&self) -> usize {
        1 << (self.ctb_log2 - 2)
    }

    /// Start the coding tree block at column `x` and row `y`. The one before it is the one to
    /// its left if that is available.
    pub fn enter(&mut self, x: usize, y: usize, around: Around) {
        let side = self.side();
        for row in self.grid.as_chunks_mut::<STRIDE>().0[1..=side].iter_mut() {
            row[0] = if around.left { row[side] } else { NONE };
            row[1..].fill(NONE);
        }
        self.grid[..STRIDE].fill(NONE);
        let first = x * side;
        let above = |x: usize| self.lines.get(x, y - 1);
        if around.above_left {
            self.grid[0] = above(first - 1);
        }
        if around.above {
            for i in 0..side {
                self.grid[1 + i] = above(first + i);
            }
        }
        if around.above_right {
            self.grid[1 + side] = above(first + side);
        }
        self.at = (x, y);
    }

    /// The coding tree block is parsed: keep what others take of it. `inter` is that of its
    /// slice, None for an I slice.
    pub fn leave(&self, inter: Option<&SliceInter>, field: Option<&Field>) {
        let side = self.side();
        let (x, y) = self.at;
        for i in 0..side {
            self.lines
                .set(x * side + i, y, &self.grid[side * STRIDE + 1 + i]);
        }
        let (Some(inter), Some(field)) = (inter, field) else {
            return;
        };
        let (width, height) = (self.size.0.div_ceil(16), self.size.1.div_ceil(16));
        for (row, column) in (0..side / 4).flat_map(|r| (0..side / 4).map(move |c| (r, c))) {
            let to = (x * side / 4 + column, y * side / 4 + row);
            let block = &self.grid[(4 * row + 1) * STRIDE + 1 + 4 * column];
            if to.0 < width as usize && to.1 < height as usize && *block != NONE {
                field.set(to.0, to.1, block, inter);
            }
        }
    }

    /// Derive the motion of a prediction unit of the coding unit at `unit` with `unit_size`,
    /// in luma samples, and append its words.
    pub fn predict(
        &mut self,
        inter: &SliceInter,
        unit: &Prediction,
        [unit_x, unit_y, unit_size]: [u32; 3],
        most_merged: u32,
        words: &mut Vec<u32>,
    ) {
        let mask = (1 << self.ctb_log2) - 1;
        let within = |x: u32, y: u32| [(x & mask) >> 2, (y & mask) >> 2].map(|v| v as i32);
        let [x, y] = within(unit.x.into(), unit.y.into());
        let rect = [
            x,
            y,
            i32::from(unit.width >> 2),
            i32::from(unit.height >> 2),
        ];
        let block = if unit.merge != 255 {
            // The units of the smallest coding unit share the candidates of the whole one
            // (8-110 to 8-113).
            let (of, second) = match inter.merge_log2 > 2 && unit_size == 8 {
                true => {
                    let [x, y] = within(unit_x, unit_y);
                    ([x, y, 2, 2], 0)
                }
                // Of PartMode, those one above the other and those side by side.
                false => match (unit.part, unit.part_mode) {
                    (1, 1 | 4 | 5) => (rect, 1),
                    (1, 2 | 6 | 7) => (rect, 2),
                    _ => (rect, 0),
                },
            };
            let mut block = self.merge(inter, of, second, unit.merge.into(), most_merged as usize);
            if unit.width + unit.height == 12 && block.refs[0] >= 0 && block.refs[1] >= 0 {
                (block.refs[1], block.mv[1]) = (-1, [0; 2]);
            }
            block
        } else {
            let mut block = NONE;
            for l in 0..2 {
                if unit.lists >> l & 1 == 0 {
                    continue;
                }
                let reference = unit.references[l] as i8;
                let second = unit.lists >> (2 + l) & 1 != 0;
                let [px, py] = self.predictor(inter, rect, l, reference, second);
                let [dx, dy] = unit.differences[l];
                // 8-94 to 8-97: modulo 2^16.
                block.mv[l] = [px.wrapping_add(dx), py.wrapping_add(dy)];
                block.refs[l] = reference;
            }
            block
        };
        let [x, y, w, h] = rect.map(|v| v as usize);
        for row in self.grid.as_chunks_mut::<STRIDE>().0[y + 1..=y + h].iter_mut() {
            row[x + 1..=x + w].fill(block);
        }
        let [(r0, i0), (r1, i1)] = [0, 1].map(|l| match block.refs[l] {
            ..0 => (31, 0),
            index => (inter.reference(l, index).region.into(), index as u32),
        });
        words.extend([
            pack(block.mv[0]),
            pack(block.mv[1]),
            r0 | r1 << 5 | i0 << 10 | i1 << 14,
        ]);
    }

    /// The block at (x, y), each from -1 up to the coding tree block's side. None if it has no
    /// motion or is not available (6.4.2).
    fn get(&self, x: i32, y: i32) -> Option<Block> {
        let side = self.side() as i32;
        if y >= side || (x >= side && y >= 0) {
            return None;
        }
        let block = self.grid[(y + 1) as usize * STRIDE + (x + 1) as usize];
        (block != NONE).then_some(block)
    }

    /// Candidate `index` of the merging candidate list, 8.5.3.2.2 to 8.5.3.2.5. `second` is 1
    /// for the lower and 2 for the right one of two prediction units.
    fn merge(
        &self,
        inter: &SliceInter,
        rect: Rect,
        second: u32,
        index: usize,
        most: usize,
    ) -> Block {
        let [x, y, w, h] = rect;
        // Those of one merge estimation region do not see each other.
        let region = |v: i32| v >> (inter.merge_log2 - 2);
        let get = |nx: i32, ny: i32| match (region(x), region(y)) == (region(nx), region(ny)) {
            true => None,
            false => self.get(nx, ny),
        };
        let mut list = [NONE; 5];
        let mut count = 0;
        let a1 = get(x - 1, y + h - 1).filter(|_| second != 2);
        push(a1, &mut list, &mut count);
        let b1 = get(x + w - 1, y - 1).filter(|_| second != 1);
        push(b1.filter(|_| b1 != a1), &mut list, &mut count);
        let b0 = get(x + w, y - 1);
        push(b0.filter(|_| b0 != b1), &mut list, &mut count);
        let a0 = get(x - 1, y + h);
        push(a0.filter(|_| a0 != a1), &mut list, &mut count);
        if count < 4 {
            let b2 = get(x - 1, y - 1);
            push(b2.filter(|_| b2 != a1 && b2 != b1), &mut list, &mut count);
        }
        if index < count {
            return list[index];
        }
        let b = !inter.lists[1].is_empty();
        let mut temporal = NONE;
        for l in 0..1 + usize::from(b) {
            if let Some(mv) = self.temporal(inter, rect, l, 0) {
                temporal.mv[l] = mv;
                temporal.refs[l] = 0;
            }
        }
        push(
            (temporal != NONE).then_some(temporal),
            &mut list,
            &mut count,
        );
        if b && count > 1 && count < most {
            // Table 8-7.
            const PAIRS: [(usize, usize); 12] = [
                (0, 1),
                (1, 0),
                (0, 2),
                (2, 0),
                (1, 2),
                (2, 1),
                (0, 3),
                (3, 0),
                (1, 3),
                (3, 1),
                (2, 3),
                (3, 2),
            ];
            for &(first, other) in &PAIRS[..count * (count - 1)] {
                let (first, other) = (list[first], list[other]);
                let [r0, r1] = [first.refs[0], other.refs[1]];
                if r0 >= 0
                    && r1 >= 0
                    && (inter.reference(0, r0).poc != inter.reference(1, r1).poc
                        || first.mv[0] != other.mv[1])
                {
                    list[count] = Block {
                        mv: [first.mv[0], other.mv[1]],
                        refs: [r0, r1],
                    };
                    count += 1;
                    if count == most {
                        break;
                    }
                }
            }
        }
        if index < count {
            return list[index];
        }
        // 8.5.3.2.5
        let references = match b {
            true => inter.lists[0].len().min(inter.lists[1].len()),
            false => inter.lists[0].len(),
        };
        let zero = index - count;
        let reference = if zero < references { zero as i8 } else { 0 };
        Block {
            mv: [[0; 2]; 2],
            refs: [reference, if b { reference } else { -1 }],
        }
    }

    /// mvpLX for reference `r` of list `l`, 8.5.3.2.6 and 8.5.3.2.7: the first or the `second`
    /// candidate.
    fn predictor(&self, inter: &SliceInter, rect: Rect, l: usize, r: i8, second: bool) -> [i16; 2] {
        let [x, y, w, h] = rect;
        let target = inter.reference(l, r);
        let used = |block: &Block, k: usize| {
            let index = block.refs[k];
            (index >= 0).then(|| (inter.reference(k, index), block.mv[k]))
        };
        // A vector of a neighbour to the same picture, in this list or else the other one.
        let same = |block: &Block| {
            let mut found = [l, 1 - l].into_iter().filter_map(|k| used(block, k));
            found.find(|(r, _)| r.poc == target.poc).map(|(_, mv)| mv)
        };
        // One to any picture, scaled by the distances.
        let scaled = |block: &Block| {
            let mut found = [l, 1 - l].into_iter().filter_map(|k| used(block, k));
            let (r, mv) = found.find(|(r, _)| r.long_term == target.long_term)?;
            Some(match r.poc == target.poc || r.long_term {
                true => mv,
                false => scale(
                    mv,
                    distance(inter.poc, r.poc),
                    distance(inter.poc, target.poc),
                ),
            })
        };
        let left = [self.get(x - 1, y + h), self.get(x - 1, y + h - 1)];
        let above = [
            self.get(x + w, y - 1),
            self.get(x + w - 1, y - 1),
            self.get(x - 1, y - 1),
        ];
        let find = |blocks: &[Option<Block>], how: &dyn Fn(&Block) -> Option<[i16; 2]>| {
            blocks.iter().flatten().find_map(how)
        };
        let mut a = find(&left, &same).or_else(|| find(&left, &scaled));
        let mut b = find(&above, &same);
        // isScaledFlagLX is 0
        if left == [None; 2] {
            a = b;
            b = find(&above, &scaled);
        }
        let spatial = [a, b.filter(|_| a != b)];
        let mut spatial = spatial.into_iter().flatten();
        let skipped = match (spatial.next(), second) {
            (Some(mv), false) => return mv,
            (Some(_), true) => 1,
            (None, _) => 0,
        };
        if let Some(mv) = spatial.next() {
            return mv;
        }
        // The temporal one is next in the list, and zeros follow.
        match skipped == usize::from(second) {
            true => self.temporal(inter, rect, l, r).unwrap_or_default(),
            false => [0; 2],
        }
    }

    /// mvLXCol, 8.5.3.2.8 and 8.5.3.2.9.
    fn temporal(&self, inter: &SliceInter, rect: Rect, l: usize, r: i8) -> Option<[i16; 2]> {
        let (field, poc, not_from) = inter.collocated.as_ref()?;
        let target = inter.reference(l, r);
        let side = self.side();
        let [x, y, w, h] = rect.map(|v| v as usize);
        let (left, top) = (self.at.0 * side, self.at.1 * side);
        // In 4x4 blocks of the picture.
        let take = |x: usize, y: usize| {
            let [mv0, mv1, poc0, poc1, flags] = field.get(x / 4, y / 4);
            let k = match flags & 3 {
                0 => return None,
                1 => 0,
                2 => 1,
                _ if inter.forward() => l,
                _ => *not_from,
            };
            if (flags >> (2 + k) & 1 != 0) != target.long_term {
                return None;
            }
            let mv = unpack([mv0, mv1][k]);
            let from = distance(*poc, [poc0, poc1][k] as i32);
            let to = distance(inter.poc, target.poc);
            Some(match target.long_term || from == to {
                true => mv,
                false => scale(mv, from, to),
            })
        };
        let (right, below) = (left + x + w, top + y + h);
        let inside = 4 * right < self.size.0 as usize && 4 * below < self.size.1 as usize;
        let corner = (y + h < side && inside).then(|| take(right, below));
        corner
            .flatten()
            .or_else(|| take(left + x + w / 2, top + y + h / 2))
    }
}

fn push(block: Option<Block>, list: &mut [Block; 5], count: &mut usize) {
    if let Some(block) = block {
        list[*count] = block;
        *count += 1;
    }
}

/// DiffPicOrderCnt( a, b ). Only a damaged stream has counts too far apart.
fn distance(a: i32, b: i32) -> i32 {
    a.saturating_sub(b)
}

/// A vector over the distance `td` as one over `tb`, 8-179 to 8-183.
fn scale(mv: [i16; 2], td: i32, tb: i32) -> [i16; 2] {
    let (td, tb) = (td.clamp(-128, 127), tb.clamp(-128, 127));
    if td == 0 {
        // A picture is not its own reference but in a damaged stream.
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let factor = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    mv.map(|v| {
        let product = factor * i32::from(v);
        let size = (product.abs() + 127) >> 8;
        (product.signum() * size).clamp(-32768, 32767) as i16
    })
}

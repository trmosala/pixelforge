//! The motion of inter macroblocks (8.4.1): the vectors and reference indices of every 4x4
//! block, derived on the CPU from the parsed syntax as each macroblock is parsed, and the
//! words the GPU predicts from.

use crate::decoder::h264::parser::PredWeights;
use std::sync::{Arc, OnceLock};

/// The motion of one 4x4 luma block. A list it does not use has reference -1 and a zero
/// vector, and an intra block uses neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Block {
    pub mv: [[i16; 2]; 2],
    pub refs: [i8; 2],
}

pub(super) const INTRA: Block = Block {
    mv: [[0; 2]; 2],
    refs: [-1; 2],
};

/// The motion of one picture, for the direct prediction of later ones. The thread that
/// parses a slice sets its part once, to None when the slice fails.
pub(super) struct Field {
    /// The first macroblock of each slice.
    firsts: Vec<usize>,
    slices: Vec<OnceLock<Option<SliceField>>>,
}

pub(super) struct SliceField {
    /// From the slice's first macroblock. Empty for a slice of intra macroblocks.
    pub blocks: Vec<[Block; 16]>,
    /// The picture of each reference index, per list.
    pub ids: [Vec<u32>; 2],
}

impl std::fmt::Debug for Field {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Field({} slices)", self.firsts.len())
    }
}

impl Field {
    pub fn new(firsts: Vec<usize>) -> Self {
        let slices = firsts.iter().map(|_| OnceLock::new()).collect();
        Self { firsts, slices }
    }

    /// The motion of the slice holding macroblock `address`, and the macroblock's index
    /// in it. Waits for the slice; None if it failed.
    fn get(&self, address: usize) -> Option<(&SliceField, usize)> {
        let slice = self.firsts.partition_point(|&first| first <= address) - 1;
        let field = self.slices[slice].wait().as_ref()?;
        Some((field, address - self.firsts[slice]))
    }
}

/// Sets one slice's part of a [`Field`]: to the motion given to [`done`](Self::done), or,
/// dropped without it, to None, so that no later picture waits for it in vain.
pub(super) struct Publish {
    pub field: Arc<Field>,
    pub slice: usize,
}

impl Publish {
    pub fn done(self, field: SliceField) {
        let _ = self.field.slices[self.slice].set(Some(field));
    }
}

impl Drop for Publish {
    fn drop(&mut self) {
        let _ = self.field.slices[self.slice].set(None);
    }
}

/// A picture in a slice's reference list.
#[derive(Debug, Clone)]
pub(super) struct Reference {
    /// Its region of the GPU's picture buffer. While one picture is decoded no two of its
    /// references share a region, so it also tells them apart.
    pub region: u8,
    /// Unique among the decoder's pictures.
    pub id: u32,
    /// PicOrderCnt( ) of the frame.
    pub poc: i32,
    pub long_term: bool,
    pub field: Arc<Field>,
}

#[derive(Debug, Clone)]
pub(super) enum Weighting {
    Default,
    Explicit(PredWeights),
    Implicit,
}

/// What the motion of a P or B slice is derived from, beside its syntax.
#[derive(Debug)]
pub(super) struct SliceInter {
    /// RefPicList0 and RefPicList1, None where the list has no picture.
    pub lists: [Vec<Option<Reference>>; 2],
    pub direct_spatial: bool,
    /// PicOrderCnt( CurrPic ).
    pub poc: i32,
    pub weighting: Weighting,
}

/// How a macroblock is predicted, as the parser found it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum Shape {
    #[default]
    Intra,
    /// P_Skip.
    Skip,
    /// B_Skip and B_Direct_16x16.
    Direct,
    /// A 16x16 partition, and its prediction: bit 0 for list 0 and bit 1 for list 1.
    Whole(u8),
    /// Two 16x8 partitions.
    Wide(u8, u8),
    /// Two 8x16 partitions.
    Tall(u8, u8),
    /// Four 8x8 sub-macroblocks: see [`Syntax::sub`].
    Quarters,
}

/// The inter syntax of one macroblock.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Syntax {
    pub shape: Shape,
    /// Per 8x8 quadrant: the prediction of sub_mb_type, 0 for direct, and its shape: 0 for
    /// 8x8, 1 for 8x4, 2 for 4x8 and 3 for 4x4.
    pub sub: [(u8, u8); 4],
    /// ref_idx_l0 and ref_idx_l1 per 8x8 quadrant, 0 where they are inferred.
    pub refs: [[i8; 4]; 2],
    /// mvd_l0 and mvd_l1 per 4x4 block, set over each partition.
    pub mvd: [[[i16; 2]; 16]; 2],
}

/// The GPU's words for one 4x4 block: the two vectors, then the regions of the two
/// pictures (31 for none) and the index of the weights in the slice's table.
pub(super) const WORDS: usize = 3;
const NO_REGION: u32 = 31;

/// Why a macroblock's motion cannot be derived.
pub(super) type Missing = &'static str;

/// Neighbouring macroblocks, as indices into the slice's motion.
#[derive(Clone, Copy)]
struct Neighbours {
    left: Option<usize>,
    above: Option<usize>,
    above_left: Option<usize>,
    above_right: Option<usize>,
}

/// The motion of one slice as it is parsed.
pub(super) struct Motion {
    inter: Arc<SliceInter>,
    first: usize,
    width: usize,
    direct_8x8_inference: bool,
    bit_depth: [u32; 2],
    pub blocks: Vec<[Block; 16]>,
    /// Weight table entries of eight words, and the entry of each pair of reference
    /// indices, plus one, in a table of 33 by 33.
    pub weights: Vec<u32>,
    entries: Vec<u16>,
    /// DistScaleFactor of temporal direct by list 0 index, None where the vector is
    /// copied.
    scale: Vec<Option<i32>>,
}

impl Motion {
    pub fn new(
        inter: Arc<SliceInter>,
        first: usize,
        width: usize,
        direct_8x8_inference: bool,
        bit_depth: [u32; 2],
    ) -> Self {
        // 8.4.1.2.3: pic1 is RefPicList1[0], pic0 each picture of list 0.
        let after = inter.lists[1].first().cloned().flatten();
        let scale = inter.lists[0]
            .iter()
            .map(|pic0| {
                let (pic0, pic1) = (pic0.as_ref()?, after.as_ref()?);
                let td = pic1.poc.saturating_sub(pic0.poc).clamp(-128, 127);
                if pic0.long_term || td == 0 {
                    return None;
                }
                Some(distance_scale(inter.poc.saturating_sub(pic0.poc), td))
            })
            .collect();
        let mut motion = Self {
            inter,
            first,
            width,
            direct_8x8_inference,
            bit_depth,
            blocks: Vec::new(),
            weights: Vec::new(),
            entries: vec![u16::MAX; 33 * 33],
            scale,
        };
        if matches!(motion.inter.weighting, Weighting::Default) {
            motion.weights.extend(entry([[0, 1, 1, 0, 0]; 3]));
        }
        motion
    }

    pub fn into_field(self) -> SliceField {
        let ids = |list: &Vec<Option<Reference>>| {
            list.iter()
                .map(|r| r.as_ref().map_or(u32::MAX, |r| r.id))
                .collect()
        };
        SliceField {
            blocks: self.blocks,
            ids: [ids(&self.inter.lists[0]), ids(&self.inter.lists[1])],
        }
    }

    /// Derive the motion of the macroblock at `address` from its syntax, and append its
    /// GPU words to `words`.
    pub fn macroblock(
        &mut self,
        address: usize,
        syntax: &Syntax,
        words: &mut Vec<u32>,
    ) -> Result<(), Missing> {
        let i = address - self.first;
        let (x, width, first) = (address % self.width, self.width, self.first);
        let above = address >= first + width;
        let n = Neighbours {
            left: (x > 0 && i > 0).then(|| i - 1),
            above: above.then(|| i - width),
            above_left: (x > 0 && address > first + width).then(|| i - width - 1),
            above_right: (x + 1 < width && address + 1 >= first + width).then(|| i + 1 - width),
        };
        let mut mb = Macroblock {
            motion: self,
            n,
            address,
            blocks: [INTRA; 16],
            decoded: 0,
            spatial: None,
        };
        mb.derive(syntax)?;
        let blocks = mb.blocks;
        for block in &blocks {
            let [r0, r1] = block.refs;
            let regions = self.region(0, r0)? | self.region(1, r1)? << 5;
            let weights = match syntax.shape {
                Shape::Intra => 0,
                _ => u32::from(self.weight_entry(r0, r1)),
            };
            let pack = |mv: [i16; 2]| mv[0] as u16 as u32 | (mv[1] as u16 as u32) << 16;
            words.extend([
                pack(block.mv[0]),
                pack(block.mv[1]),
                regions | weights << 10,
            ]);
        }
        self.blocks.push(blocks);
        Ok(())
    }

    fn reference(&self, list: usize, index: i8) -> Result<&Reference, Missing> {
        let reference = self.inter.lists[list].get(index as usize);
        reference
            .and_then(Option::as_ref)
            .ok_or("a reference index names no picture")
    }

    fn region(&self, list: usize, index: i8) -> Result<u32, Missing> {
        match index {
            ..0 => Ok(NO_REGION),
            _ => Ok(u32::from(self.reference(list, index)?.region)),
        }
    }

    /// The index in the slice's table of the weights for the pair of reference indices,
    /// added on first use.
    fn weight_entry(&mut self, r0: i8, r1: i8) -> u16 {
        let key = (r0 + 1) as usize * 33 + (r1 + 1) as usize;
        if matches!(self.inter.weighting, Weighting::Default) {
            return 0;
        }
        if self.entries[key] != u16::MAX {
            return self.entries[key];
        }
        let index = (self.weights.len() / 8) as u16;
        // Per component: logWD, w0, w1, o0 and o1 of 8.4.2.3.
        let mut values = [[0, 1, 1, 0, 0]; 3];
        match &self.inter.weighting {
            Weighting::Default => unreachable!(),
            Weighting::Explicit(table) => {
                for (c, v) in values.iter_mut().enumerate() {
                    let depth = self.bit_depth[c.min(1)];
                    v[0] = table.denominators[c.min(1)] as i32;
                    for (l, r) in [r0, r1].into_iter().enumerate() {
                        if let Some([w, o]) = table.lists[l].get(r.max(0) as usize).map(|e| e[c])
                            && r >= 0
                        {
                            v[1 + l] = w;
                            v[3 + l] = o << (depth - 8);
                        }
                    }
                }
            }
            Weighting::Implicit if r0 >= 0 && r1 >= 0 => {
                let (w0, w1) = self.implicit(r0, r1);
                values = [[5, w0, w1, 0, 0]; 3];
            }
            Weighting::Implicit => {}
        }
        self.weights.extend(entry(values));
        self.entries[key] = index;
        index
    }

    /// w0 and w1 of implicit weighting (8.4.2.3.1).
    fn implicit(&self, r0: i8, r1: i8) -> (i32, i32) {
        let (Ok(pic0), Ok(pic1)) = (self.reference(0, r0), self.reference(1, r1)) else {
            return (32, 32);
        };
        let td = pic1.poc.saturating_sub(pic0.poc).clamp(-128, 127);
        if pic0.long_term || pic1.long_term || td == 0 {
            return (32, 32);
        }
        let scale = distance_scale(self.inter.poc.saturating_sub(pic0.poc), td) >> 2;
        match scale {
            -64..=128 => (64 - scale, scale),
            _ => (32, 32),
        }
    }
}

/// DistScaleFactor (8-195 to 8-197) from DiffPicOrderCnt( curr, pic0 ) and a nonzero td.
fn distance_scale(tb: i32, td: i32) -> i32 {
    let tb = tb.clamp(-128, 127);
    let tx = (16384 + (td / 2).abs()) / td;
    ((tb * tx + 32) >> 6).clamp(-1024, 1023)
}

/// Fifteen values in eight words, two to a word, the first in the low half.
fn entry(values: [[i32; 5]; 3]) -> [u32; 8] {
    let mut words = [0; 8];
    for (i, v) in values.iter().flatten().enumerate() {
        words[i / 2] |= (*v as u16 as u32) << (16 * (i % 2));
    }
    words
}

/// MinPositive( ) of 8-184.
fn min_positive(a: i8, b: i8) -> i8 {
    if a >= 0 && b >= 0 { a.min(b) } else { a.max(b) }
}

fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

/// The macroblock being derived, with its blocks so far.
struct Macroblock<'a> {
    motion: &'a Motion,
    n: Neighbours,
    address: usize,
    blocks: [Block; 16],
    /// Blocks already derived, bit x + 4 * y: those after are not available (6.4.11.7).
    decoded: u16,
    /// refIdxL0, refIdxL1, the two predicted vectors and directZeroPredictionFlag of spatial
    /// direct, once needed.
    spatial: Option<([i8; 2], [[i16; 2]; 2], bool)>,
}

/// Which neighbour 8.4.1.3 takes for a 16x8 or 8x16 partition when its reference matches.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Hint {
    None,
    A,
    B,
    C,
}

impl Macroblock<'_> {
    /// The block at (x, y) of the macroblock, x and y from -1 to 4. None if not available.
    fn at(&self, x: i32, y: i32) -> Option<Block> {
        let (mb, bx, by) = match (x, y) {
            (0..4, 0..4) => {
                let b = (x + 4 * y) as usize;
                return (self.decoded >> b & 1 != 0).then(|| self.blocks[b]);
            }
            (..0, 0..4) => (self.n.left?, 3, y),
            (0..4, ..0) => (self.n.above?, x, 3),
            (..0, ..0) => (self.n.above_left?, 3, 3),
            (4.., ..0) => (self.n.above_right?, 0, 3),
            _ => return None,
        };
        Some(self.motion.blocks[mb][(bx + 4 * by) as usize])
    }

    /// mvpLX of the partition at block (x, y), w by h blocks, for reference `r` of list `l`
    /// (8.4.1.3).
    fn predict(&self, [x, y, w]: [i32; 3], l: usize, r: i8, hint: Hint) -> [i16; 2] {
        let a = self.at(x - 1, y);
        let b = self.at(x, y - 1);
        let c = self.at(x + w, y - 1).or_else(|| self.at(x - 1, y - 1));
        let get = |n: Option<Block>| n.map_or((-1, [0; 2]), |n| (n.refs[l], n.mv[l]));
        let ((ra, ma), (rb, mb), (rc, mc)) = (get(a), get(b), get(c));
        match hint {
            Hint::A if ra == r => return ma,
            Hint::B if rb == r => return mb,
            Hint::C if rc == r => return mc,
            _ => {}
        }
        if b.is_none() && c.is_none() && a.is_some() {
            return ma;
        }
        match (ra == r, rb == r, rc == r) {
            (true, false, false) => ma,
            (false, true, false) => mb,
            (false, false, true) => mc,
            _ => [0, 1].map(|i| median(ma[i], mb[i], mc[i])),
        }
    }

    fn set(&mut self, [x, y, w, h]: [i32; 4], block: Block) {
        for by in y..y + h {
            for bx in x..x + w {
                let b = (bx + 4 * by) as usize;
                self.blocks[b] = block;
                self.decoded |= 1 << b;
            }
        }
    }

    /// An inter partition of `prediction` from its syntax.
    fn partition(&mut self, area: [i32; 4], prediction: u8, refs: [i8; 2], syntax: &Syntax) {
        let [x, y, w, _] = area;
        let hint = self.hint(area);
        let mut block = INTRA;
        for (l, &r) in refs.iter().enumerate() {
            if prediction >> l & 1 == 0 {
                continue;
            }
            let p = self.predict([x, y, w], l, r, hint);
            let d = syntax.mvd[l][(x + 4 * y) as usize];
            block.refs[l] = r;
            block.mv[l] = [p[0].wrapping_add(d[0]), p[1].wrapping_add(d[1])];
        }
        self.set(area, block);
    }

    fn hint(&self, [x, y, w, h]: [i32; 4]) -> Hint {
        match (w, h, x, y) {
            (4, 2, _, 0) => Hint::B,
            (4, 2, _, _) => Hint::A,
            (2, 4, 0, _) => Hint::A,
            (2, 4, _, _) => Hint::C,
            _ => Hint::None,
        }
    }

    fn derive(&mut self, syntax: &Syntax) -> Result<(), Missing> {
        let refs = |q: usize| [syntax.refs[0][q], syntax.refs[1][q]];
        match syntax.shape {
            Shape::Intra => {}
            Shape::Skip => self.skip(),
            Shape::Direct => {
                for q in 0..4 {
                    self.direct(q)?;
                }
            }
            Shape::Whole(p) => self.partition([0, 0, 4, 4], p, refs(0), syntax),
            Shape::Wide(p0, p1) => {
                self.partition([0, 0, 4, 2], p0, refs(0), syntax);
                self.partition([0, 2, 4, 2], p1, refs(2), syntax);
            }
            Shape::Tall(p0, p1) => {
                self.partition([0, 0, 2, 4], p0, refs(0), syntax);
                self.partition([2, 0, 2, 4], p1, refs(1), syntax);
            }
            Shape::Quarters => {
                for q in 0..4 {
                    let (prediction, shape) = syntax.sub[q];
                    if prediction == 0 {
                        self.direct(q)?;
                        continue;
                    }
                    let (x0, y0) = (2 * (q as i32 & 1), q as i32 & 2);
                    let (w, h) = [(2, 2), (2, 1), (1, 2), (1, 1)][shape as usize];
                    for y in (0..2).step_by(h as usize) {
                        for x in (0..2).step_by(w as usize) {
                            let area = [x0 + x, y0 + y, w, h];
                            self.partition(area, prediction, refs(q), syntax);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// P_Skip (8.4.1.1).
    fn skip(&mut self) {
        let zero = |n: Option<Block>| n.is_none_or(|n| n.refs[0] == 0 && n.mv[0] == [0, 0]);
        let (a, b) = (self.at(-1, 0), self.at(0, -1));
        let mv = match zero(a) || zero(b) {
            true => [0, 0],
            false => self.predict([0, 0, 4], 0, 0, Hint::None),
        };
        let block = Block {
            mv: [mv, [0, 0]],
            refs: [0, -1],
        };
        self.set([0, 0, 4, 4], block);
    }

    /// The 4x4 blocks of 8x8 quadrant q, predicted directly (8.4.1.2).
    fn direct(&mut self, q: usize) -> Result<(), Missing> {
        let (x0, y0) = (2 * (q & 1), q & 2);
        for b in [0, 1, 4, 5] {
            let at = x0 + y0 * 4 + b;
            // With direct_8x8_inference_flag the corner of the quadrant stands for it.
            let col = match self.motion.direct_8x8_inference {
                true => [0, 3, 12, 15][q],
                false => at,
            };
            let block = match self.motion.inter.direct_spatial {
                true => self.spatial(col)?,
                false => self.temporal(col)?,
            };
            self.blocks[at] = block;
            self.decoded |= 1 << at;
        }
        Ok(())
    }

    /// mvCol and refIdxCol of the colocated 4x4 block (8.4.1.2.1), and the picture it
    /// references. refIdxCol is -1 for an intra block.
    fn colocated(&self, b: usize) -> Result<([i16; 2], i8, u32), Missing> {
        let after = self.motion.reference(1, 0)?;
        let (field, index) = after
            .field
            .get(self.address)
            .ok_or("the picture that direct prediction needs was not decoded")?;
        let Some(blocks) = field.blocks.get(index) else {
            return Ok(([0, 0], -1, u32::MAX));
        };
        let block = blocks[b];
        let l = usize::from(block.refs[0] < 0);
        let r = block.refs[l];
        if r < 0 {
            return Ok(([0, 0], -1, u32::MAX));
        }
        Ok((block.mv[l], r, field.ids[l][r as usize]))
    }

    /// Spatial direct (8.4.1.2.2) for the block whose colocated one is `col`.
    fn spatial(&mut self, col: usize) -> Result<Block, Missing> {
        let (refs, mvs, zero) = match self.spatial {
            Some(s) => s,
            None => {
                let a = self.at(-1, 0);
                let b = self.at(0, -1);
                let c = self.at(4, -1).or_else(|| self.at(-1, -1));
                let r = |n: Option<Block>, l: usize| n.map_or(-1, |n| n.refs[l]);
                let mut refs =
                    [0, 1].map(|l| min_positive(r(a, l), min_positive(r(b, l), r(c, l))));
                let zero = refs[0] < 0 && refs[1] < 0;
                if zero {
                    refs = [0, 0];
                }
                let mvs = [0, 1].map(|l| match refs[l] < 0 || zero {
                    true => [0, 0],
                    false => self.predict([0, 0, 4], l, refs[l], Hint::None),
                });
                *self.spatial.insert((refs, mvs, zero))
            }
        };
        let mut block = Block { mv: mvs, refs };
        if zero {
            return Ok(block);
        }
        if refs.contains(&0) {
            let short = !self.motion.reference(1, 0)?.long_term;
            let (mv, r, _) = self.colocated(col)?;
            if short && r == 0 && mv.iter().all(|v| (-1..=1).contains(v)) {
                for (mv, r) in block.mv.iter_mut().zip(refs) {
                    if r == 0 {
                        *mv = [0, 0];
                    }
                }
            }
        }
        Ok(block)
    }

    /// Temporal direct (8.4.1.2.3) for the block whose colocated one is `col`.
    fn temporal(&self, col: usize) -> Result<Block, Missing> {
        let (mv, r, id) = self.colocated(col)?;
        let r0 = match r {
            ..0 => 0,
            _ => {
                let list = &self.motion.inter.lists[0];
                let found = list
                    .iter()
                    .position(|p| p.as_ref().is_some_and(|p| p.id == id));
                found.ok_or("temporal direct: the colocated reference is not in list 0")? as i8
            }
        };
        self.motion.reference(0, r0)?;
        let scaled = match self.motion.scale.get(r0 as usize).copied().flatten() {
            None => [mv, [0, 0]],
            Some(scale) => {
                let mv0 = mv.map(|v| ((scale * i32::from(v) + 128) >> 8) as i16);
                [mv0, [0, 1].map(|i| mv0[i].wrapping_sub(mv[i]))]
            }
        };
        Ok(Block {
            mv: scaled,
            refs: [r0, 0],
        })
    }
}

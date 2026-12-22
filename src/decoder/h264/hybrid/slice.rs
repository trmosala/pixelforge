//! Slice data parsing, CABAC and CAVLC: Rec. ITU-T H.264 (08/2021) clauses 7.3.4, 7.3.5,
//! 9.2 and 9.3, for frame macroblocks of I, P and B slices. One call parses one slice to
//! its last bit into [`SliceSymbols`].
//!
//! `CHECK` also hashes every syntax element as the shader of the entropy spike
//! (`strand-h264-entropy-spike`, `shader/h264_entropy.comp`) does, so that the two can be
//! compared. It costs time and is off when decoding.

use super::motion::{Motion, Publish, Shape, SliceField, SliceInter, Syntax};
use super::tables::{self, CATEGORIES, CODES, STATES};
use crate::{
    decoder::annexb,
    error::{PixelForgeError, Result},
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

/// What a macroblock is, as the reconstruction passes tell them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum MacroblockKind {
    /// Predicted from other pictures, by the motion of [`SliceSymbols::motion`].
    #[default]
    Inter,
    Intra4x4,
    Intra8x8,
    Intra16x16,
    /// Literal samples, in the coefficients' place.
    Pcm,
}

/// One macroblock, 32 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Macroblock {
    pub kind: MacroblockKind,
    /// Intra16x16PredMode.
    pub intra_16x16_mode: u8,
    /// intra_chroma_pred_mode.
    pub intra_chroma_mode: u8,
    /// transform_size_8x8_flag.
    pub transform_8x8: bool,
    /// QP'Y, QP'Cb and QP'Cr. Those of QP'Y 0 for an I_PCM macroblock, for the deblocking
    /// filter.
    pub qp: [u8; 3],
    /// CodedBlockPatternLuma, and CodedBlockPatternChroma from bit 4 up.
    pub coded_block_pattern: u8,
    /// Intra4x4PredMode or Intra8x8PredMode of the 4x4 block at (x, y): four bits at
    /// x + 4 * y, the lowest first.
    pub intra_modes: [u8; 8],
    /// Where its coefficients start in the slice's.
    pub first_coefficient: u32,
    pub coefficients: u16,
    /// Per component, bit x + 4 * y: the 4x4 block at (x, y) has a coefficient of its own
    /// list that is not zero. DC lists do not count, and an 8x8 block sets all four bits.
    pub coded: [u16; 3],
    /// Which slice of its picture it is in, written when the picture goes to the GPU.
    pub slice: u32,
}

/// A coefficient or an I_PCM sample: its place in the low ten bits, as component * 256 +
/// y * 16 + x in the macroblock, and its value in the 22 bits above. A coefficient's place
/// is its block's first sample plus its row and column of frequencies; a DC list's go to
/// the first samples of the blocks they belong to.
pub const LEVEL_SHIFT: u32 = 10;

/// What one slice holds.
#[derive(Debug, Default)]
pub struct SliceSymbols {
    pub first_macroblock: u32,
    /// In raster order from `first_macroblock`.
    pub macroblocks: Vec<Macroblock>,
    pub coefficients: Vec<u32>,
    /// In a picture with P or B slices: three words for each 4x4 block of each macroblock,
    /// as the GPU reads them (see `motion.rs`). Empty otherwise.
    pub motion: Vec<u32>,
    /// The slice's table of weights for the motion's prediction, eight words an entry.
    pub weights: Vec<u32>,
    /// Bins decoded (CABAC) or bits read (CAVLC), and the hash. Zero without `CHECK`.
    pub symbols: u64,
    pub checksum: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    P,
    B,
    I,
}

/// What the parser needs of the parameter sets and the slice header.
#[derive(Debug, Clone)]
pub(super) struct SliceInfo {
    pub cabac: bool,
    pub kind: Kind,
    pub transform_8x8: bool,
    pub direct_8x8_inference: bool,
    pub constrained_intra_pred: bool,
    /// ChromaArrayType, 0 to 3.
    pub chroma: usize,
    /// Luma and chroma.
    pub bit_depth: [u32; 2],
    /// In macroblocks. `size` is that of the picture, and `end` is where the next slice
    /// starts.
    pub first: usize,
    pub end: usize,
    pub width: usize,
    pub size: usize,
    pub reference_count: [u32; 2],
    /// SliceQPY.
    pub qp: i32,
    pub chroma_qp_offset: [i32; 2],
    /// 0 for an I slice, else cabac_init_idc + 1.
    pub context_variant: usize,
    /// The first bit of slice_data( ) in the RBSP, cabac_alignment_one_bits passed.
    pub start_bit: usize,
    pub filter: super::Filter,
    /// The references and weights of a picture with P or B slices, I slices included.
    pub inter: Option<Arc<SliceInter>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    Bits,
    Address,
    Short,
    Range,
    End,
    Reference,
}

// What a later macroblock asks of a neighbour. Bits 8 to 11 hold CodedBlockPatternLuma, 12
// and 13 CodedBlockPatternChroma, and 16 to 19 say whether ref_idx is above zero in the two
// partitions on the shared edge, for list 0 and list 1.
const SKIP: u32 = 1;
const PCM: u32 = 4;
const INTRA_NXN: u32 = 8;
const DIRECT: u32 = 16;
const CHROMA_PRED: u32 = 64;
const T8: u32 = 128;

/// In `Edge::modes`: this neighbour forces DC prediction of the mode (8.3.1.1).
const NO_MODE: u8 = 0xff;

/// What a macroblock leaves on one of its edges, for the one to the right or below.
#[derive(Clone, Copy, Default)]
struct Edge {
    flags: u32,
    /// coded_block_flag: per component five bits, four blocks and then DC.
    coded: u32,
    /// Absolute motion vector differences clamped to 33, by list * 2 + axis and block.
    mvd: [[u8; 4]; 4],
    /// TotalCoeff by component and block.
    counts: [[u8; 4]; 3],
    modes: [u8; 4],
}

/// The arithmetic decoder (9.3.1.2, 9.3.3.2). codIOffset is `value >> ahead`; the low
/// `ahead` bits are read ahead.
#[derive(Clone, Copy, Default)]
struct Arithmetic {
    range: u32,
    ahead: u32,
    value: u64,
    /// The next byte to read.
    next: usize,
    bins: u64,
}

impl Arithmetic {
    /// Nine bits of offset from a byte boundary.
    fn start(data: &[u8], byte: usize) -> Self {
        let first = data.get(byte..byte + 2).map_or(0, |b| {
            u64::from(u16::from_be_bytes(b.try_into().expect("two bytes")))
        });
        Self {
            range: 510,
            ahead: 7,
            value: first,
            next: byte + 2,
            bins: 0,
        }
    }

    /// Bits taken into codIOffset so far.
    fn position(&self) -> usize {
        8 * self.next - self.ahead as usize
    }

    /// At least the bits one bin can take. Zeros follow the end of the data.
    #[inline(always)]
    fn refill(&mut self, data: &[u8]) {
        if self.ahead < 8 {
            let word = data
                .get(self.next..self.next + 4)
                .map_or(0, |b| u32::from_be_bytes(b.try_into().expect("four bytes")));
            self.value = self.value << 32 | u64::from(word);
            self.ahead += 32;
            self.next += 4;
        }
    }

    #[inline(always)]
    fn bin<const CHECK: bool>(
        &mut self,
        data: &[u8],
        states: &mut [u8; 1024],
        context: usize,
    ) -> u32 {
        self.refill(data);
        if CHECK {
            self.bins += 1;
        }
        let state = &mut states[context & 1023];
        let mps = u32::from(*state & 1);
        let entry = STATES[usize::from(*state & 127)];
        let lps = (entry >> ((self.range >> 3) & 24)) as u32 & 0xff;
        let range = self.range - lps;
        let scaled = u64::from(range) << self.ahead;
        // Without a branch: the LPS takes the upper part of the interval.
        let least = self.value >= scaled;
        let mask = u64::from(least).wrapping_neg();
        self.value -= scaled & mask;
        let range = range ^ ((range ^ lps) & mask as u32);
        // Either range is 6 to 510, so zero to six doublings bring it to 256 or more.
        let shift = range.leading_zeros() - 23;
        self.range = range << shift;
        self.ahead -= shift;
        *state = (entry >> (32 + (mask as u32 & 8))) as u8;
        mps ^ u32::from(least)
    }

    #[inline(always)]
    fn bypass<const CHECK: bool>(&mut self, data: &[u8]) -> u32 {
        self.refill(data);
        if CHECK {
            self.bins += 1;
        }
        self.ahead -= 1;
        let scaled = u64::from(self.range) << self.ahead;
        let one = self.value >= scaled;
        self.value -= scaled & u64::from(one).wrapping_neg();
        u32::from(one)
    }

    fn terminate<const CHECK: bool>(&mut self, data: &[u8]) -> bool {
        self.refill(data);
        if CHECK {
            self.bins += 1;
        }
        self.range -= 2;
        if self.value >= u64::from(self.range) << self.ahead {
            return true;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.ahead -= 1;
        }
        false
    }
}

struct Parser<'a, const CHECK: bool> {
    info: &'a SliceInfo,
    /// The RBSP and eight zero bytes.
    data: &'a [u8],
    /// The bits of the RBSP before rbsp_stop_one_bit.
    end: usize,
    /// The next bit, under CAVLC and in I_PCM samples.
    at: usize,
    arithmetic: Arithmetic,
    states: [u8; 1024],
    failure: Option<Failure>,
    checksum: u32,

    address: usize,
    x: usize,
    /// The next macroblock's QPY,PRED, and whether the last mb_qp_delta was not zero.
    qp: i32,
    qp_changed: bool,
    /// By QPY + QpBdOffsetY: QP'Cb and QP'Cr.
    chroma_qp: Vec<[u8; 2]>,
    left: Option<Edge>,
    top: Option<Edge>,
    row: Vec<Edge>,

    // The current macroblock. Blocks are indexed x + 4 * y.
    record: Macroblock,
    flags: u32,
    dc: u32,
    references: u32,
    coded: [u32; 3],
    counts: [[u8; 16]; 3],
    mvd: [[u8; 16]; 4],
    has_mvd: bool,
    modes: [u8; 16],
    syntax: Syntax,
    motion: Option<Motion>,

    macroblocks: Vec<Macroblock>,
    coefficients: Vec<u32>,
    words: Vec<u32>,
}

/// Parse the slice whose NAL unit payload is `payload`, emulation prevention included.
/// `rbsp` and the lists of `out` are scratch and output that keep their memory between
/// calls. `Ok(false)` says `cancelled` was seen, once a macroblock row. The slice's motion
/// goes to `publish` when it is parsed whole.
pub(super) fn parse<const CHECK: bool>(
    info: &SliceInfo,
    payload: &[u8],
    rbsp: &mut Vec<u8>,
    out: &mut SliceSymbols,
    cancelled: &AtomicBool,
    publish: Option<Publish>,
) -> Result<bool> {
    annexb::unescape(payload, rbsp);
    // rbsp_stop_one_bit is the last one bit. Zero bytes after it are cabac_zero_words or
    // belong to the byte stream.
    let last = rbsp.iter().rposition(|&b| b != 0);
    let end = last.map_or(0, |i| 8 * i + 7 - rbsp[i].trailing_zeros() as usize);
    if end <= info.start_bit {
        return Err(invalid(info, info.first, Failure::End));
    }
    rbsp.extend([0; 8]);

    out.first_macroblock = info.first as u32;
    out.macroblocks.clear();
    out.coefficients.clear();
    out.motion.clear();
    let motion = info.inter.clone().map(|inter| {
        let depth = info.bit_depth;
        Motion::new(
            inter,
            info.first,
            info.width,
            info.direct_8x8_inference,
            depth,
        )
    });
    let [luma_range, chroma_range] = info.bit_depth.map(|depth| 6 * (depth as i32 - 8));
    let chroma_qp = |qp| {
        info.chroma_qp_offset
            .map(|o| tables::chroma_qp(qp, o, chroma_range))
    };
    let mut parser = Parser::<CHECK> {
        info,
        data: rbsp,
        end,
        at: info.start_bit,
        arithmetic: Arithmetic::default(),
        states: [0; 1024],
        failure: None,
        checksum: 0,
        address: info.first,
        x: info.first % info.width,
        qp: info.qp,
        qp_changed: false,
        chroma_qp: (-luma_range..=51).map(chroma_qp).collect(),
        left: None,
        top: None,
        row: vec![Edge::default(); info.width],
        record: Macroblock::default(),
        flags: 0,
        dc: 0,
        references: 0,
        coded: [0; 3],
        counts: [[0; 16]; 3],
        mvd: [[0; 16]; 4],
        has_mvd: false,
        modes: [2; 16],
        syntax: Syntax::default(),
        motion,
        macroblocks: std::mem::take(&mut out.macroblocks),
        coefficients: std::mem::take(&mut out.coefficients),
        words: std::mem::take(&mut out.motion),
    };
    let finished = match info.cabac {
        true => parser.slice_cabac(cancelled),
        false => parser.slice_cavlc(cancelled),
    };
    if finished && parser.address < info.end {
        parser.fail(Failure::Short);
    }
    let failure = parser.failure.map(|f| invalid(info, parser.address, f));
    out.symbols = match info.cabac {
        true => parser.arithmetic.bins,
        false if CHECK => (parser.at - info.start_bit) as u64,
        false => 0,
    };
    out.checksum = parser.checksum;
    out.macroblocks = parser.macroblocks;
    out.coefficients = parser.coefficients;
    out.motion = parser.words;
    out.weights.clear();
    if let Some(motion) = &parser.motion {
        out.weights.extend_from_slice(&motion.weights);
    }
    if finished
        && failure.is_none()
        && let Some(publish) = publish
    {
        publish.done(match parser.motion {
            Some(motion) => motion.into_field(),
            None => SliceField {
                blocks: Vec::new(),
                ids: Default::default(),
            },
        });
    }
    failure.map_or(Ok(finished), Err)
}

fn invalid(info: &SliceInfo, address: usize, failure: Failure) -> PixelForgeError {
    let reason = match failure {
        Failure::Bits => "an invalid code, or the data ran out",
        Failure::Address => "it runs past the next slice or the end of the picture",
        Failure::Short => "it ends before the next slice or the end of the picture",
        Failure::Range => "a value out of range",
        Failure::End => "it does not end at the last bit of the slice",
        Failure::Reference => "a reference picture it predicts from is missing",
    };
    PixelForgeError::InvalidInput(format!(
        "H.264 slice data: the slice at macroblock {}: {reason}, at macroblock {address}",
        info.first
    ))
}

impl<const CHECK: bool> Parser<'_, CHECK> {
    /// Remember the first failure. Parsing goes on to the end of the macroblock, on values
    /// that are in range for the parser and mean nothing.
    #[cold]
    fn fail(&mut self, failure: Failure) {
        self.failure.get_or_insert(failure);
    }

    #[inline(always)]
    fn mix(&mut self, value: u32) {
        if CHECK {
            self.checksum = self.checksum.rotate_left(5) ^ value;
        }
    }

    // ---- bits ----

    /// The next 32 bits, zeros past the end.
    #[inline(always)]
    fn peek(&self) -> u32 {
        let byte = self.at / 8;
        let word = self.data.get(byte..byte + 8).map_or(0, |b| {
            u64::from_be_bytes(b.try_into().expect("eight bytes"))
        });
        ((word << (self.at % 8)) >> 32) as u32
    }

    #[inline(always)]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let value = self.peek() >> (32 - n);
        self.at += n as usize;
        value
    }

    /// ue(v), 9.1. Codes longer than 49 bits are refused: no element here is so large.
    fn ue(&mut self) -> u32 {
        let zeros = self.peek().leading_zeros();
        if zeros > 24 {
            self.fail(Failure::Bits);
            return 0;
        }
        self.at += zeros as usize + 1;
        (1 << zeros) - 1 + self.bits(zeros)
    }

    #[inline(always)]
    fn code(&mut self, code: &tables::Code) -> u32 {
        let (length, value) = code.read(self.peek());
        if length == 0 {
            self.fail(Failure::Bits);
        }
        self.at += length as usize;
        value
    }

    // ---- bins ----

    /// Start the arithmetic decoder at the current position, which is a byte's.
    fn start_arithmetic(&mut self) {
        let bins = self.arithmetic.bins;
        self.arithmetic = Arithmetic::start(self.data, self.at / 8);
        self.arithmetic.bins = bins;
        // 9.3.1.2 forbids the offsets 510 and 511.
        if self.arithmetic.value >> self.arithmetic.ahead >= 510 {
            self.fail(Failure::Range);
        }
    }

    #[inline(always)]
    fn bin(&mut self, context: usize) -> u32 {
        self.arithmetic
            .bin::<CHECK>(self.data, &mut self.states, context)
    }

    /// A unary value after its first bin: one context for the second bin, one for the rest.
    fn unary(&mut self, second: usize, rest: usize, most: u32) -> u32 {
        let mut value = 1;
        if self.bin(second) != 0 {
            value = 2;
            while self.bin(rest) != 0 {
                value += 1;
                if value > most {
                    self.fail(Failure::Range);
                    break;
                }
            }
        }
        value
    }

    // ---- neighbours ----

    fn neighbours(&self, condition: impl Fn(&Edge) -> bool) -> usize {
        usize::from(self.left.as_ref().is_some_and(&condition))
            + usize::from(self.top.as_ref().is_some_and(&condition))
    }

    /// ctxIdxInc of coded_block_flag (9.3.3.1.1.9) for the 4x4 block at (x, y) of
    /// component c. An edge already holds 1 for I_PCM and 0 for a block that was not coded.
    /// A macroblock outside the slice counts as coded for an intra macroblock.
    #[inline(always)]
    fn coded_increment(&self, c: usize, x: usize, y: usize) -> usize {
        self.coded_increment_where(c, x, y, |_| true)
    }

    /// The same, where a neighbouring macroblock's blocks count only if it `offers` them.
    #[inline(always)]
    fn coded_increment_where(
        &self,
        c: usize,
        x: usize,
        y: usize,
        offers: impl Fn(&Edge) -> bool,
    ) -> usize {
        let absent = u32::from(self.record.kind != MacroblockKind::Inter);
        let edge = |edge: &Option<Edge>, i: usize| match edge {
            Some(edge) if offers(edge) => (edge.coded >> (5 * c + i)) & 1,
            Some(_) => 0,
            None => absent,
        };
        let a = match x {
            0 => edge(&self.left, y),
            _ => (self.coded[c] >> (x - 1 + 4 * y)) & 1,
        };
        let b = match y {
            0 => edge(&self.top, x),
            _ => (self.coded[c] >> (x + 4 * y - 4)) & 1,
        };
        (a + 2 * b) as usize
    }

    fn dc_increment(&self, c: usize) -> usize {
        let absent = u32::from(self.record.kind != MacroblockKind::Inter);
        let edge = |edge: &Option<Edge>| edge.map_or(absent, |e| (e.coded >> (5 * c + 4)) & 1);
        (edge(&self.left) + 2 * edge(&self.top)) as usize
    }

    /// The coeff_token table for a 4x4 block, from the counts of the blocks beside it
    /// (9.2.1).
    #[inline(always)]
    fn token_table(&self, c: usize, x: usize, y: usize) -> usize {
        let a = match x {
            0 => self.left.as_ref().map(|e| e.counts[c][y]),
            _ => Some(self.counts[c][x - 1 + 4 * y]),
        };
        let b = match y {
            0 => self.top.as_ref().map(|e| e.counts[c][x]),
            _ => Some(self.counts[c][x + 4 * y - 4]),
        };
        let n = match (a, b) {
            (Some(a), Some(b)) => (a + b).div_ceil(2),
            (Some(n), None) | (None, Some(n)) => n,
            (None, None) => 0,
        };
        match n {
            0..2 => 0,
            2..4 => 1,
            4..8 => 2,
            _ => 3,
        }
    }

    /// absMvdCompA + absMvdCompB (9.3.3.1.1.7), each clamped to 33.
    fn mvd_sum(&self, i: usize, x: usize, y: usize) -> u32 {
        let a = match x {
            0 => self.left.as_ref().map_or(0, |e| e.mvd[i][y]),
            _ => self.mvd[i][x - 1 + 4 * y],
        };
        let b = match y {
            0 => self.top.as_ref().map_or(0, |e| e.mvd[i][x]),
            _ => self.mvd[i][x + 4 * y - 4],
        };
        u32::from(a) + u32::from(b)
    }

    /// ctxIdxInc of ref_idx (9.3.3.1.1.6) for the 8x8 quadrant q of list l.
    fn reference_increment(&self, l: usize, q: usize) -> usize {
        let edge =
            |edge: &Option<Edge>, i: usize| edge.map_or(0, |e| (e.flags >> (16 + 2 * l + i)) & 1);
        let a = match q & 1 {
            0 => edge(&self.left, q >> 1),
            _ => (self.references >> (4 * l + q - 1)) & 1,
        };
        let b = match q & 2 {
            0 => edge(&self.top, q & 1),
            _ => (self.references >> (4 * l + q - 2)) & 1,
        };
        (a + 2 * b) as usize
    }

    fn begin_macroblock(&mut self) {
        if self.x == 0 || self.address == self.info.first {
            self.left = None;
        }
        let above = self.address >= self.info.first + self.info.width;
        self.top = above.then(|| self.row[self.x]);
        self.record = Macroblock {
            first_coefficient: self.coefficients.len() as u32,
            ..Macroblock::default()
        };
        self.flags = 0;
        self.dc = 0;
        self.references = 0;
        self.coded = [0; 3];
        self.has_mvd = false;
        self.syntax.shape = Shape::Intra;
        self.syntax.refs = [[0; 4]; 2];
    }

    /// Store the record, and keep the right column for the next macroblock and the bottom
    /// row for the one below.
    fn end_macroblock(&mut self) {
        let range = 6 * (self.info.bit_depth[0] as i32 - 8);
        let kind = self.record.kind;
        // Only the filter reads the QP of an I_PCM macroblock. 8.7.2 gives it QPY 0, which is
        // QP'Y 12 at 10 bits. FFmpeg's filter takes QP'Y 0, and its samples are the reference.
        let at = match kind {
            MacroblockKind::Pcm => 0,
            _ => (self.qp + range) as usize,
        };
        let [cb, cr] = self.chroma_qp[at];
        self.record.qp = [at as u8, cb, cr];
        self.record.coefficients =
            (self.coefficients.len() - self.record.first_coefficient as usize) as u16;
        self.record.coded = self.coded.map(|c| c as u16);

        let mut left = Edge::default();
        let mut below = Edge::default();
        match kind {
            MacroblockKind::Intra4x4 | MacroblockKind::Intra8x8 => {
                for (i, pair) in self.modes.chunks(2).enumerate() {
                    self.record.intra_modes[i] = pair[0] | pair[1] << 4;
                }
                left.modes = std::array::from_fn(|i| self.modes[3 + 4 * i]);
                below.modes = std::array::from_fn(|i| self.modes[12 + i]);
            }
            _ => {
                let inter = kind == MacroblockKind::Inter;
                let mode = match inter && self.info.constrained_intra_pred {
                    true => NO_MODE,
                    false => 2,
                };
                left.modes = [mode; 4];
                below.modes = [mode; 4];
            }
        }
        self.macroblocks.push(self.record);
        if let Some(motion) = &mut self.motion
            && self.failure.is_none()
            && motion
                .macroblock(self.address, &self.syntax, &mut self.words)
                .is_err()
        {
            self.fail(Failure::Reference);
        }

        let (mut left_references, mut below_references) = (0, 0);
        for l in 0..2 {
            let r = self.references >> (4 * l);
            left_references |= ((r >> 1) & 1 | (r >> 2) & 2) << (2 * l);
            below_references |= ((r >> 2) & 3) << (2 * l);
        }
        left.flags = self.flags | left_references << 16;
        below.flags = self.flags | below_references << 16;
        for c in 0..3 {
            // Chroma is two blocks wide unless 4:4:4, and two blocks high in 4:2:0.
            let right = if c == 0 || self.info.chroma == 3 {
                3
            } else {
                1
            };
            let bottom = if c == 0 || self.info.chroma != 1 {
                3
            } else {
                1
            };
            let dc = (self.dc >> c) & 1;
            left.coded |= dc << (5 * c + 4);
            below.coded |= dc << (5 * c + 4);
            for i in 0..4 {
                left.coded |= ((self.coded[c] >> (right + 4 * i)) & 1) << (5 * c + i);
                below.coded |= ((self.coded[c] >> (i + 4 * bottom)) & 1) << (5 * c + i);
                left.counts[c][i] = self.counts[c][right + 4 * i];
                below.counts[c][i] = self.counts[c][i + 4 * bottom];
            }
        }
        if self.has_mvd {
            for i in 0..4 {
                left.mvd[i] = std::array::from_fn(|j| self.mvd[i][3 + 4 * j]);
                below.mvd[i] = std::array::from_fn(|j| self.mvd[i][12 + j]);
            }
        }
        self.left = Some(left);
        self.row[self.x] = below;
        self.address += 1;
        self.x += 1;
        if self.x == self.info.width {
            self.x = 0;
        }
    }

    fn skip_macroblock(&mut self) {
        self.begin_macroblock();
        self.flags = SKIP;
        self.syntax.shape = Shape::Skip;
        if self.info.kind == Kind::B {
            self.flags |= DIRECT;
            self.syntax.shape = Shape::Direct;
        }
        self.mix(0x5c1b);
        self.counts = [[0; 16]; 3];
        self.qp_changed = false;
        self.end_macroblock();
    }

    // ---- residual data ----

    /// Store one block's coefficients: `places[i]` of `at` holds `levels[i]`.
    #[inline(always)]
    fn store(&mut self, words: &[u32]) {
        self.coefficients.extend_from_slice(words);
    }

    /// residual_block_cabac (7.3.5.3.3) of ctxBlockCat `cat`. `scan` has the place of each
    /// of its coefficients from `at`. `increment` is ctxIdxInc of coded_block_flag, which
    /// is not read when it is None. Returns the flag.
    #[inline(always)]
    fn block_cabac(&mut self, cat: usize, scan: &[u8], at: u32, increment: Option<usize>) -> bool {
        let [flag, significant, last, levels] = CATEGORIES[cat].map(usize::from);
        // Locals, so that the decoder's few words stay in registers.
        let data = self.data;
        let mut arithmetic = self.arithmetic;
        let states = &mut self.states;
        let mut sum = self.checksum;
        let limit = level_limit(self.info, at);
        macro_rules! bin {
            ($context:expr) => {
                arithmetic.bin::<CHECK>(data, states, $context)
            };
        }
        macro_rules! mix {
            ($value:expr) => {
                if CHECK {
                    sum = sum.rotate_left(5) ^ $value;
                }
            };
        }
        if let Some(increment) = increment
            && bin!(flag + increment) == 0
        {
            self.arithmetic = arithmetic;
            return false;
        }
        // The places of the coefficients that are not zero, in scan order. The last one of
        // the list needs no flag, unless an earlier one was last.
        let mut places = [0u8; 64];
        let mut count = 0;
        let mut i = 0;
        let end = scan.len() - 1;
        macro_rules! map {
            ($significant:expr, $last:expr) => {
                loop {
                    if i == end {
                        places[count & 63] = scan[end];
                        count += 1;
                        break;
                    }
                    if bin!(significant + $significant) != 0 {
                        mix!(i as u32);
                        places[count & 63] = scan[i];
                        count += 1;
                        if bin!(last + $last) != 0 {
                            break;
                        }
                    }
                    i += 1;
                }
            };
        }
        if scan.len() == 64 {
            use super::spec_tables::{LAST_8X8, SIGNIFICANT_8X8};
            static SIGNIFICANT: [u8; 63] = SIGNIFICANT_8X8;
            static LAST: [u8; 63] = LAST_8X8;
            map!(usize::from(SIGNIFICANT[i]), usize::from(LAST[i]));
        } else if cat == 3 {
            // Chroma DC: Min( levelListIdx / NumC8x8, 2 ).
            let step = scan.len() / 4;
            map!((i / step).min(2), (i / step).min(2));
        } else {
            map!(i, i);
        }
        // coeff_abs_level_minus1 and coeff_sign_flag, 9.3.3.1.3.
        let mut words = [0u32; 64];
        let most = if cat == 3 { 3 } else { 4 };
        // The contexts for the first bin, until a level is above one, and for the rest.
        let (mut ones, mut larger) = (1, 0);
        let mut failed = false;
        for (word, &place) in words.iter_mut().zip(places[..count].iter().rev()) {
            let mut level = 1;
            if bin!(levels + ones) != 0 {
                let context = levels + 5 + larger;
                level = 2;
                while level < 15 && bin!(context) != 0 {
                    level += 1;
                }
                if level == 15 {
                    // UEG0 suffix, 9.3.2.3
                    let mut k = 0;
                    while arithmetic.bypass::<CHECK>(data) != 0 {
                        level += 1 << k;
                        k += 1;
                        if k > 24 {
                            failed = true;
                            break;
                        }
                    }
                    while k > 0 {
                        k -= 1;
                        level += arithmetic.bypass::<CHECK>(data) << k;
                    }
                }
                larger = (larger + 1).min(most);
                ones = 0;
            } else if ones != 0 {
                ones = (ones + 1).min(4);
            }
            let sign = arithmetic.bypass::<CHECK>(data);
            mix!(level << 1 | sign);
            failed |= level >= limit + sign;
            let value = (level ^ sign.wrapping_neg()).wrapping_add(sign);
            *word = value << LEVEL_SHIFT | (at + u32::from(place));
        }
        self.arithmetic = arithmetic;
        self.checksum = sum;
        self.store(&words[..count]);
        if failed {
            self.fail(Failure::Range);
        }
        true
    }

    /// residual_block_cavlc (7.3.5.3.2, 9.2) with coeff_token table `table`. Returns
    /// TotalCoeff.
    #[inline(always)]
    fn block_cavlc(&mut self, table: usize, scan: &[u8], at: u32) -> u8 {
        let codes = &*CODES;
        let token = self.code(&codes.coeff_token[table]);
        let (total, ones) = ((token & 31) as usize, (token >> 5) as usize);
        if total == 0 {
            return 0;
        }
        if total > scan.len() {
            self.fail(Failure::Range);
            return 0;
        }
        // The levels, highest frequency first.
        let mut levels = [0u32; 16];
        let signs = self.bits(ones as u32);
        self.mix(signs);
        for (i, level) in levels[..ones].iter_mut().enumerate() {
            let sign = (signs >> (ones - 1 - i)) & 1;
            *level = 1u32.wrapping_sub(2 * sign);
        }
        let limit = level_limit(self.info, at);
        let mut suffix_length = u32::from(total > 10 && ones < 3);
        for i in ones..total {
            let prefix = self.peek().leading_zeros();
            // 25 is the longest that a level of 14 bits needs.
            if prefix > 25 {
                self.fail(Failure::Bits);
                return total as u8;
            }
            self.at += prefix as usize + 1;
            let size = match prefix {
                14 if suffix_length == 0 => 4,
                15.. => prefix - 3,
                _ => suffix_length,
            };
            let mut code = (prefix.min(15) << suffix_length) + self.bits(size);
            if prefix >= 15 && suffix_length == 0 {
                code += 15;
            }
            if prefix >= 16 {
                code += (1 << (prefix - 3)) - 4096;
            }
            if i == ones && ones < 3 {
                code += 2;
            }
            self.mix(code);
            // Abs( levelVal ) is ( levelCode + 2 ) >> 1 for either sign.
            let magnitude = (code + 2) >> 1;
            let sign = code & 1;
            if magnitude >= limit + sign {
                self.fail(Failure::Range);
            }
            levels[i & 15] = (magnitude ^ sign.wrapping_neg()).wrapping_add(sign);
            suffix_length = suffix_length.max(1);
            if magnitude > 3 << (suffix_length - 1) && suffix_length < 6 {
                suffix_length += 1;
            }
        }
        let mut zeros = 0;
        if total < scan.len() {
            let code = match scan.len() {
                4 => &codes.total_zeros_4[total - 1],
                8 => &codes.total_zeros_8[total - 1],
                _ => &codes.total_zeros[total - 1],
            };
            zeros = self.code(code) as usize;
            // The 4x4 tables also serve a block of 15 coefficients, which has one place less.
            if zeros > scan.len() - total {
                self.fail(Failure::Range);
                return total as u8;
            }
            self.mix(zeros as u32);
        }
        let mut words = [0u32; 16];
        let mut index = zeros + total - 1;
        for i in 0..total {
            words[i & 15] = levels[i & 15] << LEVEL_SHIFT | (at + u32::from(scan[index]));
            if i + 1 == total {
                break;
            }
            let mut run = 0;
            if zeros > 0 {
                run = self.code(&codes.run_before[zeros.min(7) - 1]) as usize;
                if run > zeros {
                    self.fail(Failure::Range);
                    return total as u8;
                }
                self.mix(run as u32);
                zeros -= run;
            }
            index -= run + 1;
        }
        self.store(&words[..total]);
        total as u8
    }

    /// residual_luma (7.3.5.3.1) for component c: luma, or Cb and Cr of 4:4:4.
    fn residual_luma(&mut self, c: usize) {
        // ctxBlockCat 0, 1, 2 and 5 for luma, 6 to 9 for Cb, 10 to 13 for Cr.
        let cat = if c == 0 { 0 } else { 2 + 4 * c };
        let component = 256 * c as u32;
        let i16 = self.record.kind == MacroblockKind::Intra16x16;
        if i16 {
            if self.info.cabac {
                let increment = self.dc_increment(c);
                let coded =
                    self.block_cabac(cat, &tables::SCAN_LUMA_DC, component, Some(increment));
                self.dc |= u32::from(coded) << c;
            } else {
                self.block_cavlc(self.token_table(c, 0, 0), &tables::SCAN_LUMA_DC, component);
            }
        }
        // An Intra_16x16 macroblock's DC levels have their own list.
        let scan = &tables::SCAN_4X4[usize::from(i16)..];
        for b8 in 0..4 {
            if self.record.coded_block_pattern >> b8 & 1 == 0 {
                continue;
            }
            let (x0, y0) = (2 * (b8 & 1), b8 & 2);
            let place = |x: usize, y: usize| component + (4 * x + 64 * y) as u32;
            if self.record.transform_8x8 && self.info.cabac {
                // Without a flag of its own an 8x8 block counts as coded (7.4.5.3.3). A
                // neighbour that used the 4x4 transform has no 8x8 block to offer.
                let increment = (self.info.chroma == 3)
                    .then(|| self.coded_increment_where(c, x0, y0, |e| e.flags & (T8 | PCM) != 0));
                let cat = if c == 0 { 5 } else { cat + 3 };
                let coded = self.block_cabac(cat, &tables::SCAN_8X8, place(x0, y0), increment);
                self.coded[c] |= (u32::from(coded) * 0x33) << (x0 + 4 * y0);
                continue;
            }
            for b4 in 0..4 {
                let (x, y) = (x0 + (b4 & 1), y0 + (b4 >> 1));
                if self.info.cabac {
                    let increment = self.coded_increment(c, x, y);
                    let cat = cat + if i16 { 1 } else { 2 };
                    let coded = self.block_cabac(cat, scan, place(x, y), Some(increment));
                    self.coded[c] |= u32::from(coded) << (x + 4 * y);
                    continue;
                }
                let table = self.token_table(c, x, y);
                let count = match self.record.transform_8x8 {
                    true => {
                        let scan = &tables::SCAN_8X8_INTERLEAVED[b4];
                        self.block_cavlc(table, scan, place(x0, y0))
                    }
                    false => self.block_cavlc(table, scan, place(x, y)),
                };
                self.counts[c][x + 4 * y] = count;
                if count != 0 {
                    self.coded[c] |= match self.record.transform_8x8 {
                        true => 0x33 << (x0 + 4 * y0),
                        false => 1 << (x + 4 * y),
                    };
                }
            }
        }
    }

    /// residual( 0, 15 ), 7.3.5.3.
    fn residual(&mut self) {
        self.residual_luma(0);
        if self.info.chroma == 3 {
            self.residual_luma(1);
            self.residual_luma(2);
            return;
        }
        let pattern = self.record.coded_block_pattern >> 4;
        if self.info.chroma == 0 || pattern == 0 {
            return;
        }
        let dc: &[u8] = match self.info.chroma {
            1 => &tables::SCAN_CHROMA_DC_420,
            _ => &tables::SCAN_CHROMA_DC_422,
        };
        for c in 1..3 {
            let component = 256 * c as u32;
            if self.info.cabac {
                let increment = self.dc_increment(c);
                let coded = self.block_cabac(3, dc, component, Some(increment));
                self.dc |= u32::from(coded) << c;
            } else {
                self.block_cavlc(3 + self.info.chroma, dc, component);
            }
        }
        if pattern != 2 {
            return;
        }
        for c in 1..3 {
            for i in 0..dc.len() {
                let (x, y) = (i & 1, i >> 1);
                let place = (256 * c + 4 * x + 64 * y) as u32;
                let scan = &tables::SCAN_4X4[1..];
                let coded = if self.info.cabac {
                    let increment = self.coded_increment(c, x, y);
                    self.block_cabac(4, scan, place, Some(increment))
                } else {
                    let count = self.block_cavlc(self.token_table(c, x, y), scan, place);
                    self.counts[c][x + 4 * y] = count;
                    count != 0
                };
                self.coded[c] |= u32::from(coded) << (x + 4 * y);
            }
        }
    }

    // ---- macroblock layer ----

    /// Table 9-36 with the contexts of Table 9-39: ctxIdxOffset 3 in an I slice, else the
    /// suffix at 17 (P) or 32 (B). Returns mb_type as numbered in an I slice.
    fn intra_type(&mut self) -> u32 {
        let (first, rest) = match self.info.kind {
            Kind::I => {
                let increment = self.neighbours(|e| e.flags & INTRA_NXN == 0);
                (3 + increment, [6, 7, 8, 9, 10])
            }
            Kind::P => (17, [18, 19, 19, 20, 20]),
            Kind::B => (32, [33, 34, 34, 35, 35]),
        };
        if self.bin(first) == 0 {
            return 0;
        }
        if self.arithmetic.terminate::<CHECK>(self.data) {
            return 25;
        }
        let luma = self.bin(rest[0]);
        let mut chroma = self.bin(rest[1]);
        if chroma != 0 {
            chroma += self.bin(rest[2]);
        }
        let mode = self.bin(rest[3]) << 1;
        1 + (mode | self.bin(rest[4])) + 4 * chroma + 12 * luma
    }

    /// Table 9-37, B slices. An intra type comes back as 100 plus its I slice number.
    fn b_type(&mut self) -> u32 {
        let increment = self.neighbours(|e| e.flags & DIRECT == 0);
        if self.bin(27 + increment) == 0 {
            return 0;
        }
        if self.bin(30) == 0 {
            return 1 + self.bin(32);
        }
        let mut value = self.bin(31);
        for _ in 0..3 {
            value = value << 1 | self.bin(32);
        }
        match value {
            0..8 => 3 + value,
            13 => 100 + self.intra_type(),
            14 => 11,
            15 => 22,
            _ => 12 + ((value & 7) << 1 | self.bin(32)),
        }
    }

    /// Table 9-38.
    fn sub_type(&mut self) -> u32 {
        if self.info.kind == Kind::P {
            if self.bin(21) != 0 {
                return 0;
            }
            if self.bin(22) == 0 {
                return 1;
            }
            return if self.bin(23) != 0 { 2 } else { 3 };
        }
        if self.bin(36) == 0 {
            return 0;
        }
        if self.bin(37) == 0 {
            return 1 + self.bin(39);
        }
        let mut base = 3;
        if self.bin(38) != 0 {
            if self.bin(39) != 0 {
                return 11 + self.bin(39);
            }
            base = 7;
        }
        let value = self.bin(39) << 1;
        base + (value | self.bin(39))
    }

    /// ref_idx_lX of the partition whose first 8x8 quadrant is q.
    fn reference(&mut self, l: usize, q: usize) -> u32 {
        let count = self.info.reference_count[l];
        let value = if self.info.cabac {
            let increment = self.reference_increment(l, q);
            match self.bin(54 + increment) {
                0 => 0,
                _ => self.unary(58, 59, 32),
            }
        } else if count == 2 {
            1 - self.bits(1)
        } else {
            self.ue()
        };
        if value >= count {
            self.fail(Failure::Range);
        }
        self.mix(value);
        value
    }

    /// mvd_lX for the partition at block (x, y), w by h blocks.
    fn difference(&mut self, l: usize, x: usize, y: usize, w: usize, h: usize) {
        for axis in 0..2 {
            if !self.info.cabac {
                let code = self.ue();
                self.mix(code);
                // -8192 to 8191.75 (7.4.5.1) in quarter samples. An odd code is positive.
                if code.div_ceil(2) + (code & 1) > 1 << 15 {
                    self.fail(Failure::Range);
                }
                let magnitude = code.div_ceil(2) as i32;
                let value = if code & 1 != 0 { magnitude } else { -magnitude };
                self.keep_difference(l, axis, [x, y, w, h], value);
                continue;
            }
            // Table 9-39, ctxIdxOffset 40 and 47; UEG3 with uCoff 9 and a sign.
            let base = 40 + 7 * axis;
            let i = 2 * l + axis;
            let increment = match self.mvd_sum(i, x, y) {
                0..3 => 0,
                3..=32 => 1,
                _ => 2,
            };
            let mut value = 0;
            if self.bin(base + increment) != 0 {
                value = 1;
                while value < 9 && self.bin(base + (2 + value as usize).min(6)) != 0 {
                    value += 1;
                }
                if value == 9 {
                    let mut k = 3;
                    while self.arithmetic.bypass::<CHECK>(self.data) != 0 {
                        value += 1 << k;
                        k += 1;
                        if k > 24 {
                            self.fail(Failure::Range);
                            return;
                        }
                    }
                    while k > 0 {
                        k -= 1;
                        value += self.arithmetic.bypass::<CHECK>(self.data) << k;
                    }
                }
                let sign = self.arithmetic.bypass::<CHECK>(self.data);
                self.mix(value << 1 | sign);
                if value >= (1 << 15) + sign {
                    self.fail(Failure::Range);
                }
                let signed = if sign != 0 {
                    -(value as i32)
                } else {
                    value as i32
                };
                self.keep_difference(l, axis, [x, y, w, h], signed);
            } else {
                self.keep_difference(l, axis, [x, y, w, h], 0);
            }
            for row in self.mvd[i].chunks_mut(4).skip(y).take(h) {
                row[x..x + w].fill(value.min(33) as u8);
            }
        }
    }

    /// One component of mvd_lX over the partition's blocks.
    fn keep_difference(&mut self, l: usize, axis: usize, [x, y, w, h]: [usize; 4], value: i32) {
        for by in y..y + h {
            for block in &mut self.syntax.mvd[l][x + 4 * by..x + w + 4 * by] {
                block[axis] = value as i16;
            }
        }
    }

    /// mb_pred for one or two inter partitions (7.3.5.1). A partition's prediction has bit 0
    /// for list 0 and bit 1 for list 1. `size` is a partition's, in blocks.
    fn predict(&mut self, predictions: &[u32], size: [usize; 2]) {
        let lists = 1 + usize::from(self.info.kind == Kind::B);
        // The first quadrant of each partition, and the quadrants it covers.
        let step = if size[1] == 2 { 2 } else { 1 };
        let covers = match size {
            [4, 4] => 15,
            [4, _] => 3,
            _ => 5,
        };
        for l in 0..lists {
            if self.info.reference_count[l] < 2 {
                continue;
            }
            for (p, prediction) in predictions.iter().enumerate() {
                if prediction >> l & 1 == 0 {
                    continue;
                }
                let r = self.reference(l, p * step);
                for q in 0..4 {
                    if (covers << (p * step)) >> q & 1 != 0 {
                        self.syntax.refs[l][q] = r as i8;
                    }
                }
                if r > 0 {
                    self.references |= covers << (p * step + 4 * l);
                }
            }
        }
        for l in 0..lists {
            for (p, prediction) in predictions.iter().enumerate() {
                if prediction >> l & 1 != 0 {
                    let q = p * step;
                    self.difference(l, 2 * (q & 1), q & 2, size[0], size[1]);
                }
            }
        }
    }

    /// sub_mb_pred (7.3.5.2). Returns noSubMbPartSizeLessThan8x8Flag.
    fn sub_predict(&mut self, reference_0: bool) -> bool {
        /// Table 7-18: prediction and shape of B sub-macroblock types 0 to 12, two bits
        /// each. Shapes are 0 for 8x8, 1 for 8x4, 2 for 4x8 and 3 for 4x4.
        const PREDICTION: u32 = 0x39fa5e4;
        const SHAPE: u32 = 0x3f99900;
        let b = self.info.kind == Kind::B;
        let mut parts = [(0, 0); 4];
        let mut whole = true;
        for part in &mut parts {
            let kind = if self.info.cabac {
                self.sub_type()
            } else {
                self.ue()
            };
            self.mix(kind);
            if kind > if b { 12 } else { 3 } {
                self.fail(Failure::Range);
                return false;
            }
            *part = match b {
                true => (PREDICTION >> (2 * kind) & 3, SHAPE >> (2 * kind) & 3),
                false => (1, kind),
            };
            // B_Direct_8x8 is whole only when direct_8x8_inference_flag is set.
            whole &= match part.0 {
                0 => self.info.direct_8x8_inference,
                _ => part.1 == 0,
            };
        }
        self.syntax.shape = Shape::Quarters;
        self.syntax.sub = parts.map(|(p, s)| (p as u8, s as u8));
        let lists = 1 + usize::from(b);
        for l in 0..lists {
            if self.info.reference_count[l] < 2 || (l == 0 && reference_0) {
                continue;
            }
            for (q, (prediction, _)) in parts.iter().enumerate() {
                if prediction >> l & 1 == 0 {
                    continue;
                }
                let r = self.reference(l, q);
                self.syntax.refs[l][q] = r as i8;
                if r > 0 {
                    self.references |= 1 << (4 * l + q);
                }
            }
        }
        for l in 0..lists {
            for (q, &(prediction, shape)) in parts.iter().enumerate() {
                if prediction >> l & 1 == 0 {
                    continue;
                }
                let (w, h) = [(2, 2), (2, 1), (1, 2), (1, 1)][shape as usize];
                for y in (0..2).step_by(h) {
                    for x in (0..2).step_by(w) {
                        self.difference(l, 2 * (q & 1) + x, (q & 2) + y, w, h);
                    }
                }
            }
        }
        whole
    }

    /// coded_block_pattern: luma in bits 0 to 3, chroma above (9.3.2.6, 9.3.3.1.1.4).
    fn coded_block_pattern(&mut self) -> u8 {
        let intra = self.record.kind != MacroblockKind::Inter;
        let separate = matches!(self.info.chroma, 1 | 2);
        if !self.info.cabac {
            // me(v), Table 9-4
            use super::spec_tables::{CBP_LUMA_ONLY, CBP_WITH_CHROMA};
            let code = self.ue() as usize;
            let table: &[[u8; 2]] = match separate {
                true => &CBP_WITH_CHROMA,
                false => &CBP_LUMA_ONLY,
            };
            let Some(pattern) = table.get(code) else {
                self.fail(Failure::Range);
                return 0;
            };
            return pattern[usize::from(!intra)];
        }
        // A macroblock outside the slice counts as coded here, and as having no chroma below.
        let flags = |edge: &Option<Edge>| edge.map_or(15 << 8, |e| e.flags);
        let (left, top) = (flags(&self.left), flags(&self.top));
        let mut pattern = 0;
        for k in 0..4 {
            let a = match k & 1 {
                0 => left >> (8 + k + 1),
                _ => pattern >> (k - 1),
            };
            let b = match k & 2 {
                0 => top >> (8 + k + 2),
                _ => pattern >> (k - 2),
            };
            pattern |= self.bin((73 + (!a & 1) + 2 * (!b & 1)) as usize) << k;
        }
        if separate {
            let (left, top) = (left >> 12 & 3, top >> 12 & 3);
            let increment =
                |test: fn(u32) -> bool| usize::from(test(left)) + 2 * usize::from(test(top));
            if self.bin(77 + increment(|c| c != 0)) != 0 {
                pattern |= (1 + self.bin(81 + increment(|c| c == 2))) << 4;
            }
        }
        pattern as u8
    }

    fn pcm(&mut self) {
        // pcm_alignment_zero_bits: the samples start at a byte.
        if self.info.cabac {
            self.at = self.arithmetic.position();
        }
        self.at = self.at.next_multiple_of(8);
        let chroma = [0, 64, 128, 256][self.info.chroma];
        let width = if self.info.chroma == 3 { 16 } else { 8 };
        for (c, samples) in [256, chroma, chroma].into_iter().enumerate() {
            let depth = self.info.bit_depth[c.min(1)];
            let width = if c == 0 { 16 } else { width };
            for i in 0..samples {
                let sample = self.bits(depth);
                self.mix(sample);
                let place = 256 * c + 16 * (i / width) + i % width;
                self.coefficients.push(sample << LEVEL_SHIFT | place as u32);
            }
        }
        if self.at > self.end {
            self.fail(Failure::Bits);
        }
        if self.info.cabac {
            self.start_arithmetic();
        }
        // A neighbour sees every block of it as coded, with 16 coefficients.
        self.record.kind = MacroblockKind::Pcm;
        self.record.coded_block_pattern = 0x2f;
        self.flags = PCM | 0x2f << 8;
        self.dc = 7;
        self.coded = [0xffff; 3];
        self.counts = [[16; 16]; 3];
        self.qp_changed = false;
    }

    /// The prediction modes of an I_NxN macroblock (7.3.5.1, 8.3.1.1 and 8.3.2.1), `step`
    /// blocks of 4x4 samples a side. An 8x8 block's mode is that of its four blocks, which
    /// is where both sizes' neighbours look for it.
    fn intra_modes(&mut self, step: usize) {
        let edge = |edge: &Option<Edge>| edge.map_or([NO_MODE; 4], |e| e.modes);
        let (left, top) = (edge(&self.left), edge(&self.top));
        for i in 0..16 / (step * step) {
            let i = i * step * step;
            let (x, y) = ((i & 1) + (i >> 1 & 2), (i >> 1 & 1) + (i >> 2 & 2));
            let a = if x == 0 {
                left[y]
            } else {
                self.modes[x - 1 + 4 * y]
            };
            let b = if y == 0 {
                top[x]
            } else {
                self.modes[x + 4 * y - 4]
            };
            let predicted = match a == NO_MODE || b == NO_MODE {
                true => 2,
                false => a.min(b),
            };
            let remaining = if self.info.cabac {
                (self.bin(68) == 0).then(|| {
                    let low = self.bin(69) | self.bin(69) << 1;
                    low | self.bin(69) << 2
                })
            } else {
                (self.bits(1) == 0).then(|| self.bits(3))
            };
            let mode = match remaining {
                None => predicted,
                Some(remaining) => {
                    self.mix(remaining);
                    remaining as u8 + u8::from(remaining as u8 >= predicted)
                }
            };
            for row in self.modes.chunks_mut(4).skip(y).take(step) {
                row[x..x + step].fill(mode);
            }
        }
    }

    fn transform_size(&mut self) -> bool {
        match self.info.cabac {
            true => {
                let increment = self.neighbours(|e| e.flags & T8 != 0);
                self.bin(399 + increment) != 0
            }
            false => self.bits(1) != 0,
        }
    }

    /// mb_type: an inter type as Tables 7-13 and 7-14 number it, or 100 plus its number in
    /// an I slice.
    fn macroblock_type(&mut self) -> u32 {
        if !self.info.cabac {
            let first = match self.info.kind {
                Kind::I => 0,
                Kind::P => 5,
                Kind::B => 23,
            };
            let value = self.ue();
            return if value >= first {
                value + 100 - first
            } else {
                value
            };
        }
        match self.info.kind {
            Kind::I => 100 + self.intra_type(),
            Kind::B => self.b_type(),
            Kind::P => {
                if self.bin(14) != 0 {
                    100 + self.intra_type()
                } else if self.bin(15) == 0 {
                    3 * self.bin(16)
                } else {
                    2 - self.bin(17)
                }
            }
        }
    }

    /// macroblock_layer, 7.3.5.
    fn macroblock(&mut self) {
        let kind = self.macroblock_type();
        self.mix(kind);
        if kind > 125 {
            return self.fail(Failure::Range);
        }
        if kind == 125 {
            return self.pcm();
        }
        self.counts = [[0; 16]; 3];
        // Whether an inter macroblock may use the 8x8 transform.
        let mut whole = true;
        if kind >= 100 {
            if kind > 100 {
                // Table 7-11: the type carries the prediction mode and both patterns.
                let index = (kind - 101) as u8;
                self.record.kind = MacroblockKind::Intra16x16;
                self.record.intra_16x16_mode = index & 3;
                let luma = if index >= 12 { 15 } else { 0 };
                self.record.coded_block_pattern = luma | ((index >> 2) % 3) << 4;
                // 7.4.5: without chroma blocks of their own there is no pattern for them.
                if matches!(self.info.chroma, 0 | 3) && self.record.coded_block_pattern > 15 {
                    return self.fail(Failure::Range);
                }
            } else {
                self.flags = INTRA_NXN;
                self.record.kind = MacroblockKind::Intra4x4;
                if self.info.transform_8x8 && self.transform_size() {
                    self.record.kind = MacroblockKind::Intra8x8;
                    self.record.transform_8x8 = true;
                }
                self.intra_modes(1 + usize::from(self.record.transform_8x8));
            }
            if matches!(self.info.chroma, 1 | 2) {
                let mode = if self.info.cabac {
                    let increment = self.neighbours(|e| e.flags & CHROMA_PRED != 0);
                    if self.bin(64 + increment) == 0 {
                        0
                    } else if self.bin(67) == 0 {
                        1
                    } else {
                        2 + self.bin(67)
                    }
                } else {
                    self.ue()
                };
                if mode > 3 {
                    self.fail(Failure::Range);
                }
                if mode != 0 {
                    self.flags |= CHROMA_PRED;
                }
                self.mix(mode);
                self.record.intra_chroma_mode = mode as u8;
            }
        } else {
            self.has_mvd = self.info.cabac;
            self.mvd = [[0; 16]; 4];
            match (self.info.kind, kind) {
                (Kind::P, 0) => {
                    self.syntax.shape = Shape::Whole(1);
                    self.predict(&[1], [4, 4]);
                }
                (Kind::P, 1) => {
                    self.syntax.shape = Shape::Wide(1, 1);
                    self.predict(&[1, 1], [4, 2]);
                }
                (Kind::P, 2) => {
                    self.syntax.shape = Shape::Tall(1, 1);
                    self.predict(&[1, 1], [2, 4]);
                }
                (Kind::P, 3 | 4) => whole = self.sub_predict(kind == 4),
                (Kind::B, 0) => {
                    self.flags = DIRECT;
                    self.syntax.shape = Shape::Direct;
                    whole = self.info.direct_8x8_inference;
                }
                (Kind::B, 1..=3) => {
                    self.syntax.shape = Shape::Whole(kind as u8);
                    self.predict(&[kind], [4, 4]);
                }
                (Kind::B, 4..=21) => {
                    // Table 7-14: the types pair the predictions L0, L1 and Bi of two
                    // partitions, 16x8 for an even type and 8x16 for an odd one.
                    const FIRST: [u32; 9] = [1, 2, 1, 2, 1, 2, 3, 3, 3];
                    const SECOND: [u32; 9] = [1, 2, 2, 1, 3, 3, 1, 2, 3];
                    let pair = (kind as usize - 4) / 2;
                    let (first, second) = (FIRST[pair] as u8, SECOND[pair] as u8);
                    let size = if kind & 1 == 0 {
                        self.syntax.shape = Shape::Wide(first, second);
                        [4, 2]
                    } else {
                        self.syntax.shape = Shape::Tall(first, second);
                        [2, 4]
                    };
                    self.predict(&[FIRST[pair], SECOND[pair]], size);
                }
                (Kind::B, 22) => whole = self.sub_predict(false),
                _ => return self.fail(Failure::Range),
            }
        }
        if self.failure.is_some() {
            return;
        }
        let i16 = self.record.kind == MacroblockKind::Intra16x16;
        if !i16 {
            let pattern = self.coded_block_pattern();
            self.record.coded_block_pattern = pattern;
            if kind < 100 && pattern & 15 != 0 && self.info.transform_8x8 && whole {
                self.record.transform_8x8 = self.transform_size();
            }
        }
        let pattern = u32::from(self.record.coded_block_pattern);
        let t8 = self.record.transform_8x8;
        self.mix(pattern | u32::from(t8) << 6);
        self.flags |= pattern << 8 | if t8 { T8 } else { 0 };
        if pattern == 0 && !i16 {
            self.qp_changed = false;
            return;
        }
        // mb_qp_delta: se(v), or the unary code of 9.3.2.7 with the contexts of
        // 9.3.3.1.1.5. Both map to the signed value by Table 9-3.
        let code = if !self.info.cabac {
            self.ue()
        } else if self.bin(60 + usize::from(self.qp_changed)) != 0 {
            self.unary(62, 63, 200)
        } else {
            0
        };
        self.qp_changed = code != 0;
        self.mix(code);
        let magnitude = code.div_ceil(2) as i32;
        let delta = if code % 2 == 0 { -magnitude } else { magnitude };
        let range = 6 * (self.info.bit_depth[0] as i32 - 8);
        if delta < -(26 + range / 2) || delta > 25 + range / 2 {
            return self.fail(Failure::Range);
        }
        self.qp = (self.qp + delta + 52 + 2 * range) % (52 + range) - range;
        self.residual();
    }

    // ---- slices ----

    /// At a row's first macroblock, whether to stop.
    fn stopped(&self, cancelled: &AtomicBool) -> bool {
        self.x == 0 && cancelled.load(Ordering::Relaxed)
    }

    fn slice_cabac(&mut self, cancelled: &AtomicBool) -> bool {
        self.states = tables::initial_states(self.info.context_variant, self.info.qp);
        self.start_arithmetic();
        // mb_skip_flag has a context set for P slices and one for B.
        let skip = match self.info.kind {
            Kind::I => None,
            Kind::P => Some(11),
            Kind::B => Some(24),
        };
        loop {
            if self.stopped(cancelled) {
                return false;
            }
            if self.address >= self.info.end {
                self.fail(Failure::Address);
                return true;
            }
            self.begin_macroblock();
            let skipped = skip.is_some_and(|context| {
                let increment = self.neighbours(|e| e.flags & SKIP == 0);
                self.bin(context + increment) != 0
            });
            if skipped {
                self.skip_macroblock();
            } else {
                self.macroblock();
                self.end_macroblock();
            }
            if self.failure.is_some() {
                return true;
            }
            if self.arithmetic.terminate::<CHECK>(self.data) {
                break;
            }
        }
        // The last bit taken into the offset is rbsp_stop_one_bit (9.3.3.2.2.3), and only
        // whole zero bytes follow. The alignment bits after it are not checked: x264 sets
        // the last of them in some pictures.
        let stop = self.arithmetic.position() - 1;
        let bit = self
            .data
            .get(stop / 8)
            .map_or(0, |b| b >> (7 - stop % 8) & 1);
        if bit == 0 || stop / 8 != self.end / 8 {
            self.fail(Failure::End);
        }
        true
    }

    fn slice_cavlc(&mut self, cancelled: &AtomicBool) -> bool {
        loop {
            if self.info.kind != Kind::I {
                let skipped = self.ue() as usize;
                if skipped > self.info.end - self.address {
                    self.fail(Failure::Address);
                }
                if self.failure.is_some() {
                    return true;
                }
                for _ in 0..skipped {
                    if self.stopped(cancelled) {
                        return false;
                    }
                    self.skip_macroblock();
                }
                if skipped > 0 && self.at >= self.end {
                    break;
                }
            }
            if self.stopped(cancelled) {
                return false;
            }
            if self.address >= self.info.end {
                self.fail(Failure::Address);
                return true;
            }
            self.begin_macroblock();
            self.macroblock();
            self.end_macroblock();
            if self.failure.is_some() {
                return true;
            }
            // more_rbsp_data( )
            if self.at >= self.end {
                break;
            }
        }
        if self.at != self.end {
            self.fail(Failure::End);
        }
        true
    }
}

/// 2^(7 + bitDepth) for the component of the block at `at`: a level is from minus that to
/// one below it (8.5.6 to 8.5.11), which at 14 bits is what its 22 bits hold.
fn level_limit(info: &SliceInfo, at: u32) -> u32 {
    1 << (7 + info.bit_depth[usize::from(at >= 256)])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slice of 16x16 macroblocks from the first bit of its data, written as bits.
    fn run(info: &SliceInfo, bits: &str, cancelled: bool) -> Result<bool> {
        // rbsp_stop_one_bit, then bytes that need no emulation prevention.
        let mut bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').collect();
        bits.push(b'1');
        bits.resize(bits.len().next_multiple_of(8), b'0');
        let rbsp = bits
            .chunks(8)
            .map(|c| c.iter().fold(0, |byte, b| byte << 1 | (b - b'0')));
        let (mut payload, mut zeros) = (Vec::new(), 0);
        for byte in rbsp {
            if zeros == 2 && byte < 4 {
                payload.push(3);
                zeros = 0;
            }
            zeros = if byte == 0 { zeros + 1 } else { 0 };
            payload.push(byte);
        }
        let mut out = SliceSymbols::default();
        let cancelled = AtomicBool::new(cancelled);
        parse::<true>(info, &payload, &mut Vec::new(), &mut out, &cancelled, None)
    }
    fn info(kind: Kind, chroma: usize, depth: u32, macroblocks: usize) -> SliceInfo {
        SliceInfo {
            cabac: false,
            kind,
            transform_8x8: false,
            direct_8x8_inference: true,
            constrained_intra_pred: false,
            chroma,
            bit_depth: [depth; 2],
            first: 0,
            end: macroblocks,
            width: 1,
            size: macroblocks,
            reference_count: [1; 2],
            qp: 26,
            chroma_qp_offset: [0; 2],
            context_variant: 0,
            start_bit: 0,
            filter: Default::default(),
            inter: None,
        }
    }
    fn ue(value: u32) -> String {
        let bits = format!("{:b}", value + 1);
        "0".repeat(bits.len() - 1) + &bits
    }

    #[test]
    fn a_level_has_the_range_of_its_depth() {
        // An Intra_16x16 macroblock whose only level is its DC: mb_type 1, mb_qp_delta 0,
        // coeff_token for one coefficient, the level, total_zeros 0.
        let parsed = |level: i32, depth| {
            let code = 2 * level.unsigned_abs() - 2 + u32::from(level < 0) - 2;
            let (prefix, first) = (16..=25)
                .map(|p| (p, 30 + (1 << (p - 3)) - 4096))
                .rfind(|(_, first)| *first <= code)
                .unwrap();
            let suffix = format!("{:0w$b}", code - first, w = prefix - 3);
            let level = format!("{}1{suffix}", "0".repeat(prefix));
            run(
                &info(Kind::I, 0, depth, 1),
                &format!("010 1 000101 {level} 1"),
                false,
            )
        };
        for depth in [8, 10, 14] {
            let limit = 1 << (7 + depth);
            assert!(parsed(limit - 1, depth).is_ok(), "{depth}");
            assert!(parsed(-limit, depth).is_ok(), "{depth}");
            assert!(parsed(limit, depth).is_err(), "{depth}");
            assert!(parsed(-limit - 1, depth).is_err(), "{depth}");
        }
    }

    #[test]
    fn a_motion_vector_difference_has_its_range() {
        // mb_skip_run 0, P_L0_16x16, the two differences, coded_block_pattern 0.
        let parsed = |code| {
            let bits = format!("1 1 {} 1 {}", ue(code), ue(0));
            run(&info(Kind::P, 0, 8, 1), &bits, false)
        };
        assert!(parsed(65533).is_ok() && parsed(65536).is_ok());
        assert!(parsed(65535).is_err() && parsed(65537).is_err());
    }

    #[test]
    fn a_pattern_for_chroma_needs_chroma_blocks() {
        // I_16x16_0_1_0, whose pattern says chroma DC follows.
        let error = run(&info(Kind::I, 3, 8, 1), &ue(5), false).unwrap_err();
        assert!(error.to_string().contains("out of range"), "{error}");
    }

    #[test]
    fn a_skip_run_stops_when_cancelled_and_at_the_next_slice() {
        let slice = info(Kind::P, 1, 8, 100);
        assert!(run(&slice, &ue(100), false).unwrap());
        assert!(!run(&slice, &ue(100), true).unwrap());
        assert!(run(&slice, &ue(99), false).is_err());
        assert!(run(&slice, &ue(101), false).is_err());
    }

    #[test]
    fn a_forbidden_arithmetic_offset_is_an_error() {
        let slice = SliceInfo {
            cabac: true,
            ..info(Kind::I, 1, 8, 1)
        };
        let error = run(&slice, &"1".repeat(400), false).unwrap_err();
        assert!(error.to_string().contains("out of range"), "{error}");
    }
}

//! Slice segment data parsing: Rec. ITU-T H.265 (V10, 07/2024) clauses 7.3.8 and 9.3, for I,
//! P and B slices of 4:0:0, 4:2:0 and 4:2:2 pictures without the tools of the Range
//! Extensions but the one the 4:2:2 profiles have, cu_chroma_qp_offset. One [`Substream`]
//! parses one substream to its last bit: a slice, the part of one in a tile, or in a row of
//! coding tree blocks where entropy_coding_sync_enabled_flag is 1. Dependent slice segments
//! that go on inside it belong to it.
//!
//! `CHECK` also counts the bins and hashes the syntax elements as the shader of the entropy
//! spike (`strand-hevc-entropy-spike`, `shader/h265_entropy.comp`) does, so that the two can
//! be compared. It costs time and is off when decoding.

use super::motion::{Field, Lines, Motion, OwnField, Progress, SliceInter};
use super::plan::{Around, Plan, Planner, Shape};
use super::spec_tables::{CHROMA_422_MODE, context as ctx};
use super::tables::{self, Contexts, PLACES, POSITION, SIGNIFICANT, STATES, SUB_BLOCKS};
use crate::{
    decoder::{
        annexb,
        parse_pool::{Job, Shared, Task},
    },
    error::{PixelForgeError, Result},
};
use std::{
    hint::select_unpredictable,
    ops::Range,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

/// A coefficient or an I_PCM sample: its place in the low ten bits, as y * 32 + x in its
/// transform block, and its value in the 22 bits above.
pub const LEVEL_SHIFT: u32 = 10;

/// In [`Transform::flags`]: of an intra coding unit, with cu_transquant_bypass_flag, with
/// pcm_flag.
pub const INTRA: u8 = 1;
pub const BYPASS: u8 = 2;
pub const PCM: u8 = 4;

/// One transform unit, 32 bytes. Those of a picture cover it: a coding unit without a
/// residual has one of its own size.
///
/// It has up to five blocks, in this order: luma, one or two of Cb and one or two of Cr, the
/// second below the first in 4:2:2. A bit for each, luma the lowest, says whether it has
/// coefficients. Four units of 4x4 luma samples share the chroma blocks of their parent,
/// which the fourth one has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Transform {
    /// In luma samples.
    pub x: u16,
    pub y: u16,
    pub log2_size: u8,
    pub coded: u8,
    /// transform_skip_flag of each block.
    pub skipped: u8,
    pub flags: u8,
    /// IntraPredModeY and IntraPredModeC, the latter mapped for 4:2:2.
    pub luma_mode: u8,
    pub chroma_mode: u8,
    /// Qp'Y, Qp'Cb and Qp'Cr. The last two only count where a chroma block is coded.
    pub qp: [u8; 3],
    /// Coefficients of each block.
    pub counts: [u16; 5],
    /// Where its coefficients start in the substream's.
    pub first_coefficient: u32,
    /// Which slice of its picture it is in.
    pub slice: u32,
}

/// One prediction unit, as its syntax elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Prediction {
    /// In luma samples.
    pub x: u16,
    pub y: u16,
    pub width: u8,
    pub height: u8,
    /// merge_idx, or 255 without merge_flag.
    pub merge: u8,
    /// Bit 0 and 1: predFlagL0 and predFlagL1. Bit 2 and 3: mvp_l0_flag and mvp_l1_flag.
    pub lists: u8,
    /// PartMode, and the unit's place among the coding unit's.
    pub part_mode: u8,
    pub part: u8,
    pub references: [u8; 2],
    /// MvdL0 and MvdL1.
    pub differences: [[i16; 2]; 2],
}

/// The sample adaptive offset of one coding tree block, by component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Sao {
    /// 1 to take everything from the block to the left, 2 from the one above, 0 for its own.
    pub merge: u8,
    /// SaoTypeIdx.
    pub kind: [u8; 3],
    /// sao_band_position or SaoEoClass.
    pub class: [u8; 3],
    /// With their signs, not scaled.
    pub offsets: [[i8; 4]; 3],
}

/// One coding tree block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(C)]
pub struct TreeBlock {
    /// In raster order of the picture.
    pub address: u32,
    /// Where its units start in the substream's.
    pub first_transform: u32,
    pub first_prediction: u32,
    pub sao: Sao,
}

/// What one substream holds.
#[derive(Debug, Default)]
pub struct SubstreamSymbols {
    pub tree_blocks: Vec<TreeBlock>,
    pub transforms: Vec<Transform>,
    /// Of the inter coding units.
    pub predictions: Vec<Prediction>,
    pub coefficients: Vec<u32>,
    /// What the GPU passes read. Empty with `CHECK`.
    pub plan: Plan,
    /// Bins decoded, the hash of the syntax elements but the coefficients, and a sum over
    /// the coefficients that does not depend on their order. Zero without `CHECK`.
    pub bins: u64,
    pub checksum: u32,
    pub coefficient_sum: u32,
    /// The RBSP being read and eight zero bytes. It is here to keep its memory.
    rbsp: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    P,
    B,
    I,
}

/// pcm_flag's block sizes and the sample depths of luma and chroma.
#[derive(Debug, Clone, Copy)]
pub(super) struct Pcm {
    pub log2_sizes: (u32, u32),
    pub bit_depth: [u32; 2],
}

/// cu_chroma_qp_offset_flag and what it chooses from.
#[derive(Debug, Clone, Copy)]
pub(super) struct ChromaOffsets {
    /// Log2MinCuChromaQpOffsetSize.
    pub group_log2: u32,
    /// chroma_qp_offset_list_len_minus1.
    pub last: u32,
    /// Of Cb and Cr.
    pub lists: [[i8; 6]; 2],
}

/// What the parser needs of the parameter sets and the slice header.
#[derive(Debug, Clone)]
pub(super) struct SliceInfo {
    /// Its place among the picture's slices.
    pub index: u32,
    pub kind: Kind,
    pub init_type: usize,
    /// ChromaArrayType, 0 to 2.
    pub chroma: u32,
    /// In luma samples, and the width in coding tree blocks.
    pub size: (u32, u32),
    pub width: u32,
    pub ctb_log2: u32,
    pub min_cb_log2: u32,
    pub min_tb_log2: u32,
    pub max_tb_log2: u32,
    /// max_transform_hierarchy_depth_inter and _intra.
    pub depth_inter: u32,
    pub depth_intra: u32,
    pub sign_hiding: bool,
    pub transform_skip: bool,
    pub bypass: bool,
    pub amp: bool,
    pub qp_delta: bool,
    pub mvd_l1_zero: bool,
    /// slice_sao_luma_flag and slice_sao_chroma_flag, and cMax of sao_offset_abs.
    pub sao: [bool; 2],
    pub sao_most: [u32; 2],
    /// MaxNumMergeCand.
    pub merge: u32,
    /// num_ref_idx_l0_active_minus1 and that of list 1.
    pub last_reference: [u32; 2],
    /// SliceQpY, QpBdOffsetY and QpBdOffsetC, and the picture's and slice's offsets to Cb and
    /// Cr.
    pub qp: i32,
    pub qp_range: [i32; 2],
    pub chroma_qp: [i32; 2],
    /// Log2MinCuQpDeltaSize.
    pub qp_group_log2: u32,
    pub chroma_offsets: Option<ChromaOffsets>,
    pub pcm: Option<Pcm>,
    /// pcm_loop_filter_disabled_flag.
    pub pcm_unfiltered: bool,
    /// constrained_intra_pred_flag.
    pub constrained: bool,
    pub filter: SliceFilter,
    /// Of a P or B slice, to derive its motion.
    pub inter: Option<Arc<SliceInter>>,
}

/// What the in-loop filters need of a slice header.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SliceFilter {
    /// slice_deblocking_filter_disabled_flag is 0.
    pub deblock: bool,
    /// slice_beta_offset_div2 and slice_tc_offset_div2.
    pub offsets: [i32; 2],
    /// slice_loop_filter_across_slices_enabled_flag.
    pub across: bool,
}

impl SliceInfo {
    fn shape(&self) -> Shape {
        let depth = self.qp_range.map(|range| 8 + range as u32 / 6);
        let pcm = self.pcm.map_or(depth, |pcm| pcm.bit_depth);
        Shape {
            chroma: self.chroma,
            ctb_log2: self.ctb_log2,
            pcm_shift: [0, 1].map(|c| depth[c].saturating_sub(pcm[c])),
            pcm_unfiltered: self.pcm_unfiltered,
            constrained: self.constrained && self.kind != Kind::I,
        }
    }
}

/// The bytes of one slice segment in a substream.
#[derive(Debug)]
pub(super) struct Piece {
    /// In the payload of the task.
    pub bytes: Range<usize>,
    /// Coding tree blocks.
    pub blocks: u32,
    /// Whether the slice segment ends here.
    pub last: bool,
}

/// Where a substream is, in coding tree blocks.
#[derive(Debug, Clone, Copy)]
pub(super) struct Place {
    pub x: u32,
    pub y: u32,
    /// The columns and the first row of its tile.
    pub columns: (u32, u32),
    pub top: u32,
    /// Where the slice starts in the tile.
    pub slice: (u32, u32),
}

/// What a wavefront row tells the row below it, and that row's task while it waits.
#[derive(Default)]
pub(super) struct Row {
    state: Mutex<RowState>,
}

struct RowState {
    /// The first column that is not parsed.
    done: u32,
    /// The row ended, whole or not.
    over: bool,
    /// Of its second block (9.3.1).
    contexts: Contexts,
    /// The task and the column it needs to be done.
    waiting: Option<(u32, Task<Substream>)>,
}

impl Default for RowState {
    fn default() -> Self {
        Self {
            done: 0,
            over: false,
            contexts: [0; 256],
            waiting: None,
        }
    }
}

impl Row {
    fn lock(&self) -> MutexGuard<'_, RowState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keep `task` until `need` columns are done. It comes back if they are, or never will be.
    fn wait(&self, need: u32, task: Task<Substream>) -> Option<Task<Substream>> {
        let mut state = self.lock();
        if state.done >= need || state.over {
            return Some(task);
        }
        state.waiting = Some((need, task));
        None
    }
}

/// The row a substream parses. However its task ends, no row waits for it in vain.
struct OwnRow(Arc<Row>);

impl Drop for OwnRow {
    fn drop(&mut self) {
        let waiting = {
            let mut state = self.0.lock();
            state.over = true;
            state.waiting.take()
        };
        // The row below fails too. Dropped after the lock is released, as it has a row of its
        // own.
        drop(waiting);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    Range,
    Blocks,
    End,
    Bits,
    Row,
    Reference,
}

/// What stopped a substream.
enum Step {
    /// It is over, or was cancelled.
    Done(bool),
    /// Something else has to come first.
    Wait(Wait),
}

enum Wait {
    /// This many columns of the row above.
    Row(Arc<Row>, u32),
    /// The motion of the collocated picture, for the coding tree block at an address.
    Field(Arc<Field>, usize),
}

/// The arithmetic decoder (9.3.2.6, 9.3.4.3). ivlOffset is the top nine bits of `value`. The
/// `ahead` bits below them are read ahead, and zeros follow. ivlCurrRange is the top nine bits of
/// `range`, so that the zeros above it are the doublings that it needs.
#[derive(Clone, Copy, Default)]
struct Arithmetic {
    value: u64,
    range: u64,
    ahead: u32,
    /// The next byte to read.
    next: usize,
    bins: u64,
}

/// ivlOffset and ivlCurrRange start here in their words.
const OFFSET: u32 = 55;

impl Arithmetic {
    /// Nine bits of offset from a byte boundary.
    fn start(&mut self, data: &[u8], byte: usize) {
        let word = data.get(byte..byte + 8).map_or(0, |b| {
            u64::from_be_bytes(b.try_into().expect("eight bytes"))
        });
        self.value = word & !0xffff;
        self.range = 510 << OFFSET;
        self.ahead = 48 - 9;
        self.next = byte + 6;
    }

    /// Bits taken into ivlOffset so far.
    fn position(&self) -> usize {
        8 * self.next - self.ahead as usize
    }

    /// At least the 16 bits that one call takes at most. Zeros follow the end of the data.
    #[inline(always)]
    fn refill(&mut self, data: &[u8]) {
        if self.ahead < 16 {
            let word = data
                .get(self.next..self.next + 4)
                .map_or(0, |b| u32::from_be_bytes(b.try_into().expect("four bytes")));
            self.value |= u64::from(word) << (OFFSET - 32 - self.ahead);
            self.ahead += 32;
            self.next += 4;
        }
    }

    #[inline(always)]
    fn bin<const CHECK: bool>(
        &mut self,
        data: &[u8],
        states: &mut Contexts,
        context: usize,
    ) -> u32 {
        self.refill(data);
        if CHECK {
            self.bins += 1;
        }
        let state = &mut states[context & 255];
        let entry = *state;
        // The contexts hold entries and not states, as the next bin often has the same context and
        // waits for this one.
        let [after_mps, after_lps] = [9, 25].map(|shift| STATES[(entry >> shift & 127) as usize]);
        let lps = entry >> (self.range >> 57 & 48) << OFFSET;
        let range = self.range - lps;
        // The LPS takes the upper part of the interval. Conditional moves and not branches: how
        // likely the LPS is is all that can be known of it.
        let least = self.value >= range;
        *state = select_unpredictable(least, after_lps, after_mps);
        let value = select_unpredictable(least, self.value.wrapping_sub(range), self.value);
        let range = select_unpredictable(least, lps, range);
        let doublings = (range | 1).leading_zeros();
        self.value = value << doublings;
        self.range = range << doublings;
        self.ahead -= doublings;
        (entry >> 41) as u32 & 1 ^ u32::from(least)
    }

    /// The next `n` bypass bins, 1 to 16, without taking them: each doubling and comparison is
    /// a step of a division.
    #[inline(always)]
    fn peek(&mut self, data: &[u8], n: u32) -> u32 {
        self.refill(data);
        (self.value >> (OFFSET - n)) as u32 / (self.range >> OFFSET) as u32
    }

    /// Take `n` bypass bins, whose value is `bins`.
    #[inline(always)]
    fn take<const CHECK: bool>(&mut self, n: u32, bins: u32) {
        if CHECK {
            self.bins += u64::from(n);
        }
        let taken = u64::from(bins).wrapping_mul(self.range);
        self.value = (self.value << n).wrapping_sub(taken);
        self.ahead -= n;
    }

    /// 0 to 16 bypass bins.
    #[inline(always)]
    fn bypass<const CHECK: bool>(&mut self, data: &[u8], n: u32) -> u32 {
        let bins = self.peek(data, n);
        self.take::<CHECK>(n, bins);
        bins
    }

    fn terminate<const CHECK: bool>(&mut self, data: &[u8]) -> bool {
        self.refill(data);
        if CHECK {
            self.bins += 1;
        }
        self.range -= 2 << OFFSET;
        if self.value >= self.range {
            return true;
        }
        if self.range >> 63 == 0 {
            self.range <<= 1;
            self.value <<= 1;
            self.ahead -= 1;
        }
        false
    }

    /// coeff_abs_level_remaining, 9.3.3.11. None for a value no level can have.
    #[inline(always)]
    fn remaining<const CHECK: bool>(&mut self, data: &[u8], rice: u32) -> Option<u32> {
        // Sixteen bins hold the prefix and, nearly always, the suffix.
        let bins = self.peek(data, 16);
        let prefix = (!(bins << 16)).leading_zeros();
        let (suffix, base) = match prefix {
            0..4 => (rice, prefix << rice),
            _ => (prefix - 3 + rice, ((1 << (prefix - 3)) + 2) << rice),
        };
        let all = prefix + 1 + suffix;
        if all <= 16 {
            let bins = bins >> (16 - all);
            self.take::<CHECK>(all, bins);
            return Some(base + (bins & ((1 << suffix) - 1)));
        }
        self.long_remaining::<CHECK>(data, rice)
    }

    #[cold]
    fn long_remaining<const CHECK: bool>(&mut self, data: &[u8], rice: u32) -> Option<u32> {
        let prefix = self.ones::<CHECK>(data, 20);
        let suffix = prefix - 3 + rice;
        if suffix > 16 {
            return None;
        }
        let base = ((1 << (prefix - 3)) + 2) << rice;
        Some(base + self.bypass::<CHECK>(data, suffix))
    }

    /// Bypass bins of 1 up to a 0, at most `most` of them.
    fn ones<const CHECK: bool>(&mut self, data: &[u8], most: u32) -> u32 {
        let mut n = 0;
        while n < most && self.bypass::<CHECK>(data, 1) != 0 {
            n += 1;
        }
        n
    }
}

/// The coding unit being parsed.
#[derive(Clone, Copy, Default)]
struct Unit {
    x: u32,
    y: u32,
    log2_size: u32,
    /// [`INTRA`], [`BYPASS`] and [`PCM`].
    flags: u8,
    modes: [u8; 4],
    chroma_mode: u8,
    /// IntraSplitFlag and interSplitFlag.
    intra_split: bool,
    inter_split: bool,
    max_depth: u32,
}

pub(super) struct Parser<const CHECK: bool> {
    info: Arc<SliceInfo>,
    place: Place,
    pieces: std::vec::IntoIter<Piece>,
    /// Blocks left in the current piece, and whether it is the last of its slice segment.
    left: u32,
    last: bool,
    started: bool,
    own: Option<OwnRow>,
    above: Option<Arc<Row>>,
    /// Columns of the row above known to be done.
    above_done: u32,
    /// Of every coding tree block of the picture: CtDepth and cu_skip_flag along its lower
    /// edge, as `Parser::upper` has them.
    edges: Arc<[AtomicU32]>,

    symbols: SubstreamSymbols,
    /// The last one bit of the RBSP.
    end: usize,
    arithmetic: Arithmetic,
    states: Contexts,
    failure: Option<Failure>,

    /// CtDepth, and 4 for cu_skip_flag, of the last coding units to the left and above: four
    /// bits for each 8 samples along the edges of the coding tree block. A neighbour that is
    /// not available counts as 0.
    side: u32,
    upper: u32,
    /// IntraPredModeY of the last blocks to the left and above, by 4 samples.
    side_modes: [u8; 16],
    upper_modes: [u8; 16],
    /// QpY of each 8x8 block of the coding tree block, and of the last coding unit.
    qps: [[i8; 8]; 8],
    last_qp: i32,
    /// qPY_PRED of the quantization group, QpY, and IsCuQpDeltaCoded.
    group_qp: i32,
    qp: i32,
    qp_coded: bool,
    /// CuQpOffsetCb and CuQpOffsetCr, IsCuChromaQpOffsetCoded, and Qp'Cb and Qp'Cr.
    unit_offset: [i32; 2],
    offset_coded: bool,
    chroma_qp: [u8; 2],
    unit: Unit,
    planner: Planner,
    shape: Shape,
    /// Of a P or B slice whose motion is derived.
    motion: Option<Box<Motion>>,
    /// What the picture keeps of its motion for later ones.
    field: Option<OwnField>,
}

/// `DC` prediction, which a neighbour without an intra mode counts as.
const DC: u8 = 1;

/// PartMode of a coding unit split in four.
const N_BY_N: u8 = 3;

impl<const CHECK: bool> Parser<CHECK> {
    fn new(setup: Setup) -> Self {
        let qp = setup.info.qp;
        let shape = setup.info.shape();
        let (ctb_log2, size) = (setup.info.ctb_log2, setup.info.size);
        let lines = setup.lines.filter(|_| setup.info.inter.is_some());
        Self {
            info: setup.info,
            place: setup.place,
            pieces: setup.pieces.into_iter(),
            left: 0,
            last: false,
            started: false,
            own: setup.own.map(OwnRow),
            above: setup.above,
            above_done: 0,
            edges: setup.edges,
            symbols: SubstreamSymbols::default(),
            end: 0,
            arithmetic: Arithmetic::default(),
            states: [0; 256],
            failure: None,
            side: 0,
            upper: 0,
            side_modes: [DC; 16],
            upper_modes: [DC; 16],
            qps: [[0; 8]; 8],
            last_qp: qp,
            group_qp: qp,
            qp,
            qp_coded: false,
            unit_offset: [0; 2],
            offset_coded: false,
            chroma_qp: [0; 2],
            unit: Unit::default(),
            planner: Planner::default(),
            shape,
            motion: lines.map(|lines| Box::new(Motion::new(lines, ctb_log2, size))),
            field: setup.field.map(|field| OwnField {
                field,
                whole: false,
            }),
        }
    }

    /// Remember the first failure. Parsing goes on to the end of the coding unit, on values
    /// that are in range for the parser and mean nothing.
    #[cold]
    fn fail(&mut self, failure: Failure) {
        self.failure.get_or_insert(failure);
    }

    #[inline(always)]
    fn mix(&mut self, value: u32) {
        if CHECK {
            self.symbols.checksum = self.symbols.checksum.rotate_left(5) ^ value;
        }
    }

    #[inline(always)]
    fn bin(&mut self, context: usize) -> u32 {
        self.arithmetic
            .bin::<CHECK>(&self.symbols.rbsp, &mut self.states, context)
    }

    #[inline(always)]
    fn bypass(&mut self, n: u32) -> u32 {
        self.arithmetic.bypass::<CHECK>(&self.symbols.rbsp, n)
    }

    fn ones(&mut self, most: u32) -> u32 {
        self.arithmetic.ones::<CHECK>(&self.symbols.rbsp, most)
    }

    fn terminate(&mut self) -> bool {
        self.arithmetic.terminate::<CHECK>(&self.symbols.rbsp)
    }

    /// Truncated unary bins, the first `coded` of them with a context each.
    fn unary(&mut self, context: usize, coded: u32, most: u32) -> u32 {
        for i in 0..coded.min(most) {
            if self.bin(context + i as usize) == 0 {
                return i;
            }
        }
        coded.min(most) + self.ones(most.saturating_sub(coded))
    }

    /// Exp-Golomb bins of order `k`, 9.3.3.5, with a prefix of at most `most`.
    fn exp_golomb(&mut self, k: u32, most: u32) -> u32 {
        let prefix = self.ones(most);
        (((1 << prefix) - 1) << k) + (self.bypass(prefix) << k) + self.bypass(k)
    }

    fn start_arithmetic(&mut self, byte: usize) {
        self.arithmetic.start(&self.symbols.rbsp, byte);
        // 9.3.2.6 forbids an offset of 510 or 511. The decoder relies on it being less than
        // the range.
        if self.arithmetic.value >> OFFSET >= 510 {
            self.arithmetic.value = 0;
            self.fail(Failure::Bits);
        }
    }

    // ---- residual_coding, 7.3.8.11 ----

    /// Block `c` of its unit, 0 for luma, 1 and 2 for Cb and 3 and 4 for Cr. `at` is its place
    /// in the picture as the hash has it. Returns the number of its coefficients.
    fn residual(&mut self, at: (u32, u32), log2_size: u32, c: usize, scan: usize) -> (u16, bool) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("lzcnt")
        {
            // SAFETY: the processor has these instructions.
            return unsafe { self.residual_bmi(at, log2_size, c, scan) };
        }
        self.residual_on_any(at, log2_size, c, scan)
    }

    /// The same code with the shifts and the count of zeros that take one instruction each: most
    /// of the time goes here, and it is a tenth faster.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi1,bmi2,lzcnt")]
    fn residual_bmi(
        &mut self,
        at: (u32, u32),
        log2_size: u32,
        c: usize,
        scan: usize,
    ) -> (u16, bool) {
        self.residual_on_any(at, log2_size, c, scan)
    }

    #[inline(always)]
    fn residual_on_any(
        &mut self,
        at: (u32, u32),
        log2_size: u32,
        c: usize,
        scan: usize,
    ) -> (u16, bool) {
        let chroma = usize::from(c > 0);
        let bypass = self.unit.flags & BYPASS != 0;
        let mut skipped = false;
        if self.info.transform_skip && !bypass && log2_size == 2 {
            skipped = self.bin(ctx::TSKIP + chroma) != 0;
            self.mix(u32::from(skipped));
        }
        let hiding = self.info.sign_hiding && !bypass;
        // Locals, so that the decoder's few words stay in registers.
        let data = &self.symbols.rbsp[..];
        let states = &mut self.states;
        let coefficients = &mut self.symbols.coefficients;
        let mut arithmetic = self.arithmetic;
        let mut failed = false;
        macro_rules! bin {
            ($context:expr) => {
                arithmetic.bin::<CHECK>(data, states, $context)
            };
        }
        // The last significant coefficient.
        let most = 2 * log2_size - 1;
        let (offset, shift) = match c {
            0 => (
                3 * (log2_size - 2) + ((log2_size - 1) >> 2),
                (log2_size + 1) >> 2,
            ),
            _ => (15, log2_size - 2),
        };
        let mut last = [0u32; 2];
        for (last, context) in last.iter_mut().zip([ctx::LAST_X, ctx::LAST_Y]) {
            while *last < most && bin!(context + (offset + (*last >> shift)) as usize) != 0 {
                *last += 1;
            }
        }
        for last in &mut last {
            if *last > 3 {
                let n = (*last >> 1) - 1;
                *last = ((2 + (*last & 1)) << n) + arithmetic.bypass::<CHECK>(data, n);
            }
        }
        if scan == 2 {
            last.swap(0, 1);
        }
        let [last_x, last_y] = last.map(|v| v as usize & 31);
        let sub_blocks = match (log2_size, scan) {
            (3, 1) => &SUB_BLOCKS[4],
            (3, 2) => &SUB_BLOCKS[5],
            _ => &SUB_BLOCKS[(log2_size as usize - 2) & 3],
        };
        let last_block = usize::from(sub_blocks.position[(last_x >> 2) + 8 * (last_y >> 2)]);
        let last_place = usize::from(POSITION[scan][(last_x & 3) + 4 * (last_y & 3)]);
        // coded_sub_block_flag, a bit each: eight to a row, with room for the neighbours of
        // the last column and row.
        let mut coded = [0u16; 9];
        let first_sig = ctx::SIG + 27 * chroma;
        // What sigCtx adds for the block's size and component, in its first sub-block and in
        // the others (9.3.4.2.5).
        let [sig_first, sig_other] = match (c, log2_size) {
            (_, 2) => [0, 0],
            (0, 3) => [[9, 12], [15, 18]][usize::from(scan > 0)],
            (0, _) => [21, 24],
            (_, 3) => [9, 9],
            _ => [12, 12],
        };
        let salt = if CHECK {
            (at.0 | at.1 << 16).wrapping_mul(0x85eb_ca6b).wrapping_add(
                (c as u32)
                    .div_ceil(2)
                    .wrapping_add(log2_size << 2)
                    .wrapping_mul(0xc2b2_ae35),
            )
        } else {
            0
        };
        let mut sum = 0u32;
        let first = coefficients.len();
        // greater1Ctx after the sub-block before, where 0 raises the next ctxSet.
        let mut greater1 = 1;
        for i in (0..=last_block & 63).rev() {
            let order = usize::from(sub_blocks.order[i]);
            let (xs, ys) = (order & 7, order >> 4 & 7);
            let right = usize::from(coded[ys] >> (xs + 1) & 1);
            let below = usize::from(coded[ys + 1] >> xs & 1);
            let inferred = i < last_block && i > 0;
            if inferred && bin!(ctx::CSBF + 2 * chroma + (right | below)) == 0 {
                continue;
            }
            coded[ys] |= 1 << xs;

            // sig_coeff_flag, a bit for each position in the scan.
            let near = if log2_size == 2 {
                4
            } else {
                right | below << 1
            };
            let row = &SIGNIFICANT[scan][near];
            let base = first_sig + if i > 0 { sig_other } else { sig_first };
            let (mut found, coded) = match i == last_block {
                true => (1, last_place),
                false => (0, 16),
            };
            for &context in row[..coded & 31].iter().skip(1).rev() {
                found = found << 1 | bin!(base + usize::from(context));
            }
            if coded > 0 {
                // The first position: inferred when nothing else is in a sub-block coded as
                // having some.
                let bin = if inferred && found == 0 {
                    1
                } else if i == 0 {
                    bin!(first_sig)
                } else {
                    bin!(base + usize::from(row[0]))
                };
                found = found << 1 | bin;
            }
            if found == 0 {
                continue;
            }
            // Levels are in the order that they are coded in, the last position first.
            let count = found.count_ones();

            // coeff_abs_level_greater1_flag and coeff_abs_level_greater2_flag. `more` has a bit
            // for each level that coeff_abs_level_remaining follows for: those of the first
            // eight that have all their flags set, and every other one.
            let set = if i == 0 || c > 0 { 0 } else { 2 } + usize::from(greater1 == 0);
            let context = ctx::GREATER1 + 16 * chroma + 4 * set;
            let mut levels = [1u32; 16];
            let mut more = 0u32;
            greater1 = 1;
            for (n, level) in levels[..count.min(8) as usize].iter_mut().enumerate() {
                let bin = bin!(context + greater1);
                *level += bin;
                more |= bin << n;
                // 0 after a level above one, else one more up to 3.
                greater1 = (0x3320 >> (4 * greater1)) & 3 & (bin as usize).wrapping_sub(1);
            }
            if more != 0 {
                let bin = bin!(ctx::GREATER2 + 4 * chroma + set);
                levels[more.trailing_zeros() as usize & 7] += bin;
                more &= more.wrapping_sub(1 ^ bin);
            }
            more |= ((1 << count) - 1) & !0xff;

            // coeff_sign_flag, the first in the top bit.
            let hidden = hiding && found.ilog2() - found.trailing_zeros() > 3;
            let coded = count - u32::from(hidden);
            let mut signs = arithmetic.bypass::<CHECK>(data, coded) << (32 - coded);

            let mut rice = 0;
            let mut most = 0;
            while more != 0 {
                let level = &mut levels[more.trailing_zeros() as usize & 15];
                more &= more - 1;
                match arithmetic.remaining::<CHECK>(data, rice) {
                    Some(value) => *level += value,
                    None => failed = true,
                }
                most |= *level;
                rice = (rice + u32::from(*level > 3 << rice)).min(4);
            }
            if hidden {
                // The sign of the last one is the parity of the sum.
                let parity = levels[..count as usize & 31].iter().fold(0, |p, l| p ^ l) & 1;
                signs |= parity << (32 - count);
            }
            if most > 32767 {
                // CoeffMinY to CoeffMaxY
                let mut signs = signs;
                for &level in &levels {
                    failed |= level > 32767 + (signs >> 31);
                    signs <<= 1;
                }
            }

            let origin = 4 * xs as u32 + 128 * ys as u32;
            let places = &PLACES[scan];
            let mut words = [0u32; 16];
            for (word, &level) in words[..count as usize & 31].iter_mut().zip(&levels) {
                let n = found.ilog2();
                found ^= 1 << n;
                let place = origin + u32::from(places[n as usize & 15]);
                let sign = (signs as i32 >> 31) as u32;
                signs <<= 1;
                let value = (level ^ sign).wrapping_sub(sign);
                *word = value << LEVEL_SHIFT | place;
                if CHECK {
                    let hash = salt
                        .wrapping_add(place | value << 16)
                        .wrapping_mul(0x9e37_79b1);
                    sum = sum.wrapping_add(hash ^ hash >> 15);
                }
            }
            // All sixteen words, as a copy of a fixed size is a few moves.
            let end = coefficients.len() + count as usize;
            coefficients.extend_from_slice(&words);
            coefficients.truncate(end);
        }
        let count = coefficients.len() - first;
        self.arithmetic = arithmetic;
        if CHECK {
            self.symbols.coefficient_sum = self.symbols.coefficient_sum.wrapping_add(sum);
        }
        if failed {
            self.fail(Failure::Range);
        }
        (count as u16, skipped)
    }

    // ---- transform_tree and transform_unit, 7.3.8.8 to 7.3.8.10 ----

    /// Set QpY and what follows from it.
    fn set_qp(&mut self, delta: i32) {
        let [luma, chroma] = self.info.qp_range;
        self.qp = (self.group_qp + delta + 52 + 2 * luma).rem_euclid(52 + luma) - luma;
        for c in 0..2 {
            let offset = self.info.chroma_qp[c] + self.unit_offset[c];
            self.chroma_qp[c] = tables::chroma_qp(self.qp, offset, chroma, self.info.chroma);
        }
    }

    fn qp_delta(&mut self) {
        if !self.info.qp_delta || self.qp_coded {
            return;
        }
        self.qp_coded = true;
        let mut value = 0;
        while value < 5 && self.bin(ctx::QP_DELTA + usize::from(value > 0)) != 0 {
            value += 1;
        }
        if value == 5 {
            value += self.exp_golomb(0, 16);
        }
        let negative = value != 0 && self.bypass(1) != 0;
        self.mix(if value != 0 {
            2 * value + u32::from(negative)
        } else {
            0
        });
        let half = self.info.qp_range[0] / 2;
        let delta = if negative {
            -(value as i32)
        } else {
            value as i32
        };
        if !(-26 - half..=25 + half).contains(&delta) {
            return self.fail(Failure::Range);
        }
        self.set_qp(delta);
    }

    fn chroma_offset(&mut self) {
        let Some(offsets) = self.info.chroma_offsets else {
            return;
        };
        if self.offset_coded {
            return;
        }
        self.offset_coded = true;
        let mut value = self.bin(ctx::CHROMA_QP_FLAG);
        if value != 0 {
            // cu_chroma_qp_offset_idx: every bin has the same context.
            while value <= offsets.last && self.bin(ctx::CHROMA_QP_IDX) != 0 {
                value += 1;
            }
        }
        self.mix(value);
        self.unit_offset = match value {
            0 => [0; 2],
            _ => offsets
                .lists
                .map(|list| i32::from(list[value as usize - 1])),
        };
        for c in 0..2 {
            let offset = self.info.chroma_qp[c] + self.unit_offset[c];
            let range = self.info.qp_range[1];
            self.chroma_qp[c] = tables::chroma_qp(self.qp, offset, range, self.info.chroma);
        }
    }

    /// A transform unit of the current coding unit without coefficients.
    fn transform(&self, x: u32, y: u32, log2_size: u32) -> Transform {
        Transform {
            x: x as u16,
            y: y as u16,
            log2_size: log2_size as u8,
            flags: self.unit.flags,
            luma_mode: self.unit.modes[0],
            chroma_mode: self.unit.chroma_mode,
            qp: [
                (self.qp + self.info.qp_range[0]) as u8,
                self.chroma_qp[0],
                self.chroma_qp[1],
            ],
            first_coefficient: self.symbols.coefficients.len() as u32,
            slice: self.info.index,
            ..Transform::default()
        }
    }

    /// `parent` has cbf_cb and cbf_cr of the parent, two bits each. `part` is the quarter of
    /// the coding unit it is in, and `index` its place in the parent.
    fn transform_tree(
        &mut self,
        [x, y, log2_size, depth]: [u32; 4],
        parent: [u32; 2],
        part: usize,
        index: usize,
    ) {
        let info = &self.info;
        let coded_split = log2_size <= info.max_tb_log2
            && log2_size > info.min_tb_log2
            && depth < self.unit.max_depth
            && !(self.unit.intra_split && depth == 0);
        let split = match coded_split {
            true => self.bin(ctx::SPLIT_TU + 5 - log2_size as usize) != 0,
            false => {
                log2_size > info.max_tb_log2
                    || depth == 0 && (self.unit.intra_split || self.unit.inter_split)
            }
        };
        let mut chroma = parent;
        if self.info.chroma != 0 && log2_size > 2 {
            let two = self.info.chroma == 2 && (!split || log2_size == 3);
            for flags in &mut chroma {
                if *flags != 0 {
                    *flags = self.bin(ctx::CBF_CHROMA + depth as usize);
                    if two {
                        *flags |= self.bin(ctx::CBF_CHROMA + depth as usize) << 1;
                    }
                }
            }
        }
        if !split {
            return self.transform_unit([x, y, log2_size, depth], chroma, part, index);
        }
        let half = log2_size - 1;
        for i in 0..4 {
            let part = if depth == 0 { i } else { part };
            let (x, y) = (x + ((i as u32 & 1) << half), y + ((i as u32 >> 1) << half));
            self.transform_tree([x, y, half, depth + 1], chroma, part, i);
            if self.failure.is_some() {
                return;
            }
        }
    }

    fn transform_unit(
        &mut self,
        [x, y, log2_size, depth]: [u32; 4],
        [cb, cr]: [u32; 2],
        part: usize,
        index: usize,
    ) {
        let intra = self.unit.flags & INTRA != 0;
        let mut luma = 1;
        if intra || depth != 0 || cb | cr != 0 {
            luma = self.bin(ctx::CBF_LUMA + usize::from(depth == 0));
        }
        let all = luma | cb << 1 | cr << 3;
        self.mix(all | log2_size << 5);
        if all != 0 {
            self.qp_delta();
            if cb | cr != 0 && self.unit.flags & BYPASS == 0 {
                self.chroma_offset();
            }
        }
        let mut unit = self.transform(x, y, log2_size);
        if self.unit.intra_split {
            unit.luma_mode = self.unit.modes[part & 3];
        }
        // Four 4x4 luma blocks share the chroma of their parent.
        let shared = log2_size == 2;
        unit.coded = if shared && index != 3 { luma } else { all } as u8;
        let mut todo = unit.coded;
        while todo != 0 {
            let block = todo.trailing_zeros() as usize;
            todo &= todo - 1;
            let (at, size, scanned, mode) = if block == 0 {
                ((x, y), log2_size, 3, unit.luma_mode)
            } else {
                let size = (log2_size - 1).max(2);
                let back = if shared { 4 } else { 0 };
                // The second block of 4:2:2 is below the first.
                let down = if block & 1 == 0 { 1 << size } else { 0 };
                ((x - back, y - back + down), size, 2, unit.chroma_mode)
            };
            // scanIdx, 7.4.9.11
            let scan = match mode {
                6..=14 if intra && size <= scanned => 2,
                22..=30 if intra && size <= scanned => 1,
                _ => 0,
            };
            let (count, skipped) = self.residual(at, size, block, scan);
            unit.counts[block] = count;
            unit.skipped |= u8::from(skipped) << block;
        }
        self.symbols.transforms.push(unit);
    }

    // ---- coding_unit and prediction_unit, 7.3.8.5 to 7.3.8.7 and 7.3.8.9 ----

    fn difference(&mut self) -> [i16; 2] {
        let mut sizes = [0; 2];
        for size in &mut sizes {
            *size = self.bin(ctx::MVD);
        }
        for size in &mut sizes {
            if *size != 0 {
                *size += self.bin(ctx::MVD + 1);
            }
        }
        sizes.map(|size| {
            if size == 0 {
                return 0;
            }
            let mut value = size;
            if size == 2 {
                // abs_mvd_minus2
                value += self.exp_golomb(1, 15);
            }
            let sign = self.bypass(1);
            self.mix(value << 1 | sign);
            if value > 32767 + sign {
                self.fail(Failure::Range);
            }
            (value ^ sign.wrapping_neg()).wrapping_add(sign) as i16
        })
    }

    /// Unit `part` of the coding unit, at an offset of `at` in it. Returns merge_flag.
    fn prediction(
        &mut self,
        skip: bool,
        part_mode: u8,
        part: u8,
        at: [u32; 2],
        size: [u32; 2],
    ) -> bool {
        let mut out = Prediction {
            x: (self.unit.x + at[0]) as u16,
            y: (self.unit.y + at[1]) as u16,
            width: size[0] as u8,
            height: size[1] as u8,
            merge: 255,
            part_mode,
            part,
            ..Prediction::default()
        };
        let merge = skip || self.bin(ctx::MERGE_FLAG) != 0;
        if merge {
            let index = match self.info.merge {
                0 | 1 => 0,
                count => self.unary(ctx::MERGE_IDX, 1, count - 1),
            };
            self.mix(index);
            out.merge = index as u8;
        } else {
            // inter_pred_idc: 0 list 0, 1 list 1, 2 both.
            let mut lists = 0;
            if self.info.kind == Kind::B {
                let depth = (self.info.ctb_log2 - self.unit.log2_size) as usize;
                lists = if size[0] + size[1] != 12 && self.bin(ctx::INTER_PRED + depth) != 0 {
                    2
                } else {
                    self.bin(ctx::INTER_PRED + 4)
                };
            }
            self.mix(lists);
            for l in 0..2 {
                if lists == 1 - l as u32 {
                    continue;
                }
                let last = self.info.last_reference[l];
                if last > 0 {
                    let reference = self.unary(ctx::REF_IDX, 2, last);
                    self.mix(reference);
                    out.references[l] = reference as u8;
                }
                if !(l == 1 && lists == 2 && self.info.mvd_l1_zero) {
                    out.differences[l] = self.difference();
                }
                let predictor = self.bin(ctx::MVP);
                self.mix(predictor);
                out.lists |= 1 << l | (predictor as u8) << (2 + l);
            }
        }
        self.symbols.predictions.push(out);
        if let (Some(motion), Some(inter)) = (&mut self.motion, &self.info.inter) {
            let unit = [self.unit.x, self.unit.y, 1 << self.unit.log2_size];
            let words = &mut self.symbols.plan.motion;
            motion.predict(inter, &out, unit, self.info.merge, words);
        }
        merge
    }

    /// Derive IntraPredModeY of a block, 8.4.2, and leave it on the edges. `coded` is mpm_idx
    /// below 3 and rem_intra_luma_pred_mode above.
    fn intra_mode(&mut self, x: usize, y: usize, size: usize, coded: u8) -> u8 {
        let (a, b) = (self.side_modes[y], self.upper_modes[x]);
        let mut likely = match (a, b) {
            _ if a != b => {
                let third = match (a, b) {
                    _ if a != 0 && b != 0 => 0,
                    _ if a != DC && b != DC => DC,
                    _ => 26,
                };
                [a, b, third]
            }
            (0..2, _) => [0, DC, 26],
            _ => [a, 2 + ((a + 29) & 31), 2 + ((a - 1) & 31)],
        };
        let mode = match coded {
            0..3 => likely[usize::from(coded)],
            _ => {
                likely.sort_unstable();
                likely
                    .iter()
                    .fold(coded - 3, |mode, &m| mode + u8::from(mode >= m))
            }
        };
        self.side_modes[y..y + size].fill(mode);
        self.upper_modes[x..x + size].fill(mode);
        mode
    }

    fn pcm(&mut self, pcm: Pcm) {
        // pcm_alignment_zero_bits: the samples start at a byte.
        let mut at = self.arithmetic.position().next_multiple_of(8);
        let Unit {
            x, y, log2_size, ..
        } = self.unit;
        let mut unit = self.transform(x, y, log2_size);
        let blocks = [0, 1, 2][self.info.chroma as usize];
        for block in 0..5 {
            let log2_size = match block {
                0 => log2_size,
                _ if (block as u32 - 1) % 2 < blocks => log2_size - 1,
                _ => continue,
            };
            let depth = pcm.bit_depth[usize::from(block > 0)];
            for i in 0..1u32 << (2 * log2_size) {
                let byte = at / 8;
                let word = self.symbols.rbsp.get(byte..byte + 4);
                let word =
                    word.map_or(0, |b| u32::from_be_bytes(b.try_into().expect("four bytes")));
                let sample = word << (at % 8) >> (32 - depth);
                at += depth as usize;
                self.mix(sample);
                let place = i & ((1 << log2_size) - 1) | i >> log2_size << 5;
                self.symbols
                    .coefficients
                    .push(sample << LEVEL_SHIFT | place);
            }
            unit.coded |= 1 << block;
            unit.counts[block] = 1 << (2 * log2_size);
        }
        self.symbols.transforms.push(unit);
        if at > self.end {
            self.fail(Failure::Bits);
        }
        self.start_arithmetic(at / 8);
    }

    /// The modes of an intra coding unit, prev_intra_luma_pred_flag to intra_chroma_pred_mode.
    fn intra_modes(&mut self, split: bool, x: usize, y: usize) {
        let blocks = if split { 4 } else { 1 };
        // In 4x4 blocks.
        let size = (1 << (self.unit.log2_size - 2)) >> usize::from(split);
        let mut likely = [false; 4];
        for likely in &mut likely[..blocks] {
            *likely = self.bin(ctx::PREV_INTRA) != 0;
        }
        for (i, likely) in likely[..blocks].iter().enumerate() {
            let coded = match likely {
                true => self.ones(2),
                false => 3 + self.bypass(5),
            };
            let (x, y) = (x + size * (i & 1), y + size * (i >> 1));
            let mode = self.intra_mode(x, y, size, coded as u8);
            self.unit.modes[i] = mode;
            self.mix(mode.into());
        }
        if self.info.chroma != 0 {
            // Tables 8-2 and 8-3.
            let mut mode = self.unit.modes[0];
            if self.bin(ctx::CHROMA_MODE) != 0 {
                let named = [0, 26, 10, DC][self.bypass(2) as usize & 3];
                mode = if mode == named { 34 } else { named };
            }
            if self.info.chroma == 2 {
                mode = CHROMA_422_MODE[usize::from(mode)];
            }
            self.unit.chroma_mode = mode;
            self.mix(mode.into());
        }
    }

    /// part_mode of an inter coding unit, 9.3.3.7.
    fn part_mode(&mut self) -> u8 {
        if self.bin(ctx::PART_MODE) != 0 {
            return 0;
        }
        let log2_size = self.unit.log2_size;
        let wide = self.bin(ctx::PART_MODE + 1) != 0;
        let half = if wide { 1 } else { 2 };
        if log2_size == self.info.min_cb_log2 {
            if log2_size > 3 && !wide && self.bin(ctx::PART_MODE + 2) == 0 {
                return N_BY_N;
            }
        } else if self.info.amp && self.bin(ctx::PART_MODE + 3) == 0 {
            return if wide { 4 } else { 6 } + self.bypass(1) as u8;
        }
        half
    }

    /// The prediction units of an inter coding unit. Returns rqt_root_cbf.
    fn inter(&mut self) -> bool {
        let part_mode = self.part_mode();
        self.mix(self.unit.log2_size | u32::from(part_mode) << 3 | 0x80);
        let size = 1 << self.unit.log2_size;
        let (half, quarter) = (size / 2, size / 4);
        let mut merge = false;
        match part_mode {
            0 => merge = self.prediction(false, 0, 0, [0, 0], [size, size]),
            N_BY_N => {
                for i in 0..4u8 {
                    let at = [u32::from(i & 1) * half, u32::from(i >> 1) * half];
                    self.prediction(false, part_mode, i, at, [half, half]);
                }
            }
            _ => {
                // The side of the first unit: 2NxN, Nx2N, 2NxnU, 2NxnD, nLx2N and nRx2N.
                let first = match part_mode {
                    1 | 2 => half,
                    4 | 6 => quarter,
                    _ => size - quarter,
                };
                let units = [(0, first), (first, size - first)];
                for (i, (at, side)) in (0..).zip(units) {
                    let (at, size) = match part_mode {
                        1 | 4 | 5 => ([0, at], [size, side]),
                        _ => ([at, 0], [side, size]),
                    };
                    self.prediction(false, part_mode, i, at, size);
                }
            }
        }
        let root = part_mode == 0 && merge || self.bin(ctx::ROOT_CBF) != 0;
        self.mix(root.into());
        self.unit.inter_split = self.info.depth_inter == 0 && part_mode != 0;
        root
    }

    fn coding_unit(&mut self, x: u32, y: u32, log2_size: u32) {
        let mask = (1 << self.info.ctb_log2) - 1;
        // By 8 samples, in the coding tree block.
        let (x8, y8, n8) = ((x & mask) >> 3, (y & mask) >> 3, 1 << (log2_size - 3));
        let (x4, y4, n4) = (2 * x8 as usize, 2 * y8 as usize, 2 * n8 as usize);
        self.unit = Unit {
            x,
            y,
            log2_size,
            max_depth: self.info.depth_inter,
            ..Unit::default()
        };
        if self.info.bypass && self.bin(ctx::BYPASS) != 0 {
            self.unit.flags = BYPASS;
        }
        let first = self.symbols.transforms.len();
        let mut skip = false;
        let mut intra = true;
        if self.info.kind != Kind::I {
            let neighbours = (self.side >> (4 * y8 + 2) & 1) + (self.upper >> (4 * x8 + 2) & 1);
            skip = self.bin(ctx::SKIP + neighbours as usize) != 0;
            intra = !skip && self.bin(ctx::PRED_MODE) != 0;
        }
        // Whether a transform tree or a unit without coefficients is still to come.
        let (mut tree, mut empty) = (false, false);
        if skip {
            self.mix(0x100 | log2_size);
            let size = 1 << log2_size;
            self.prediction(true, 0, 0, [0, 0], [size, size]);
            empty = true;
        } else if intra {
            self.unit.flags |= INTRA;
            let split = log2_size == self.info.min_cb_log2 && self.bin(ctx::PART_MODE) == 0;
            let sizes = |pcm: &Pcm| (pcm.log2_sizes.0..=pcm.log2_sizes.1).contains(&log2_size);
            let pcm = self.info.pcm.filter(|pcm| !split && sizes(pcm));
            let pcm = pcm.filter(|_| self.terminate());
            let part_mode = if split { u32::from(N_BY_N) } else { 0 };
            self.mix(log2_size | part_mode << 3 | u32::from(pcm.is_some()) << 6);
            if let Some(pcm) = pcm {
                self.unit.flags |= PCM;
                self.pcm(pcm);
            } else {
                self.intra_modes(split, x4, y4);
                self.unit.intra_split = split;
                self.unit.max_depth = self.info.depth_intra + u32::from(split);
                tree = true;
            }
        } else {
            tree = self.inter();
            empty = !tree;
        }
        if self.unit.flags & (INTRA | PCM) != INTRA {
            self.side_modes[y4..y4 + n4].fill(DC);
            self.upper_modes[x4..x4 + n4].fill(DC);
        }
        let edge = (self.info.ctb_log2 - log2_size) | u32::from(skip) << 2;
        let ones = ((1u64 << (4 * n8)) - 1) as u32;
        for (edges, at) in [(&mut self.side, y8), (&mut self.upper, x8)] {
            let mask = ones << (4 * at);
            *edges = *edges & !mask | (edge * 0x1111_1111) & mask;
        }
        if tree {
            // At the root both count as set.
            let root = if self.info.chroma != 0 {
                [1; 2]
            } else {
                [0; 2]
            };
            self.transform_tree([x, y, log2_size, 0], root, 0, 0);
        } else if empty {
            let unit = self.transform(x, y, log2_size);
            self.symbols.transforms.push(unit);
        }
        // The units before cu_qp_delta_abs have the coding unit's quantizer as well.
        let qp = (self.qp + self.info.qp_range[0]) as u8;
        for unit in self.symbols.transforms[first..].iter_mut() {
            if unit.qp[0] == qp {
                break;
            }
            unit.qp[0] = qp;
        }
        for row in &mut self.qps[y8 as usize..(y8 + n8) as usize] {
            row[x8 as usize..(x8 + n8) as usize].fill(self.qp as i8);
        }
        self.last_qp = self.qp;
    }

    // ---- coding_tree_unit, 7.3.8.2 to 7.3.8.4 ----

    fn sao(&mut self, left: bool, up: bool) -> Sao {
        let mut out = Sao::default();
        if left && self.bin(ctx::SAO_MERGE) != 0 {
            self.mix(1);
            out.merge = 1;
            return out;
        }
        if up && self.bin(ctx::SAO_MERGE) != 0 {
            self.mix(2);
            out.merge = 2;
            return out;
        }
        for c in 0..if self.info.chroma != 0 { 3 } else { 1 } {
            if !self.info.sao[c.min(1)] {
                continue;
            }
            if c < 2 {
                // 1 is a band offset, 2 an edge offset.
                out.kind[c] = self.bin(ctx::SAO_TYPE) as u8;
                if out.kind[c] != 0 {
                    out.kind[c] += self.bypass(1) as u8;
                }
            } else {
                out.kind[2] = out.kind[1];
            }
            self.mix(out.kind[c].into());
            if out.kind[c] == 0 {
                continue;
            }
            let mut offsets = [0; 4];
            for offset in &mut offsets {
                let value = self.ones(self.info.sao_most[c.min(1)]);
                self.mix(value);
                *offset = value as i8;
            }
            if out.kind[c] == 1 {
                let count = offsets.iter().filter(|&&o| o != 0).count() as u32;
                let signs = self.bypass(count);
                self.mix(signs);
                let coded = offsets.iter_mut().filter(|o| **o != 0);
                for (offset, i) in coded.zip((0..count).rev()) {
                    if signs >> i & 1 != 0 {
                        *offset = -*offset;
                    }
                }
                out.class[c] = self.bypass(5) as u8;
                self.mix(out.class[c].into());
            } else {
                offsets[2] = -offsets[2];
                offsets[3] = -offsets[3];
                if c < 2 {
                    out.class[c] = self.bypass(2) as u8;
                    self.mix(out.class[c].into());
                } else {
                    out.class[2] = out.class[1];
                }
            }
            out.offsets[c] = offsets;
        }
        out
    }

    /// Start a quantization group: qPY_PRED, 8.6.1. It is the quantizer until a delta.
    fn quantization_group(&mut self, x: u32, y: u32) {
        let mask = (1 << self.info.ctb_log2) - 1;
        let (x, y) = ((x & mask) as usize >> 3, (y & mask) as usize >> 3);
        let left = match x {
            0 => self.last_qp,
            _ => self.qps[y][x - 1].into(),
        };
        let above = match y {
            0 => self.last_qp,
            _ => self.qps[y - 1][x].into(),
        };
        self.group_qp = (left + above + 1) >> 1;
        self.qp_coded = false;
        self.set_qp(0);
    }

    fn quadtree(&mut self, x: u32, y: u32, log2_size: u32) {
        let (width, height) = self.info.size;
        let size = 1 << log2_size;
        let mut split = log2_size > self.info.min_cb_log2;
        if split && x + size <= width && y + size <= height {
            let mask = (1 << self.info.ctb_log2) - 1;
            let depth = self.info.ctb_log2 - log2_size;
            let left = self.side >> ((y & mask) >> 1) & 3;
            let above = self.upper >> ((x & mask) >> 1) & 3;
            let deeper = usize::from(left > depth) + usize::from(above > depth);
            split = self.bin(ctx::SPLIT_CU + deeper) != 0;
        }
        if log2_size >= self.info.qp_group_log2 {
            self.quantization_group(x, y);
        }
        if let Some(offsets) = self.info.chroma_offsets
            && log2_size >= offsets.group_log2
        {
            self.offset_coded = false;
        }
        if !split {
            return self.coding_unit(x, y, log2_size);
        }
        let half = size / 2;
        for (x, y) in [(x, y), (x + half, y), (x, y + half), (x + half, y + half)] {
            // A block outside the picture has no syntax.
            if x < width && y < height {
                self.quadtree(x, y, log2_size - 1);
                if self.failure.is_some() {
                    return;
                }
            }
        }
    }

    /// The coding tree unit at `place`.
    fn tree_block(&mut self) {
        let Place {
            x,
            y,
            columns,
            top,
            slice,
        } = self.place;
        let address = y * self.info.width + x;
        let left = x > columns.0 && (y > slice.1 || x > slice.0);
        let above = |x| y > top && (y - 1 > slice.1 || y - 1 == slice.1 && x >= slice.0);
        let up = above(x);
        let around = Around {
            left,
            above: up,
            above_left: x > columns.0 && above(x - 1),
            above_right: x + 1 < columns.1 && above(x + 1),
        };
        if let Some(motion) = &mut self.motion {
            motion.enter(x as usize, y as usize, around);
        }
        self.upper = match up {
            true => self.edges[(address - self.info.width) as usize].load(Ordering::Relaxed),
            false => 0,
        };
        self.upper_modes = [DC; 16];
        if !left {
            self.side = 0;
            self.side_modes = [DC; 16];
        }
        let mut block = TreeBlock {
            address,
            first_transform: self.symbols.transforms.len() as u32,
            first_prediction: self.symbols.predictions.len() as u32,
            sao: Sao::default(),
        };
        if self.info.sao != [false; 2] {
            block.sao = self.sao(left, up);
        }
        self.symbols.tree_blocks.push(block);
        let log2_size = self.info.ctb_log2;
        self.quadtree(x << log2_size, y << log2_size, log2_size);
        if !CHECK && self.failure.is_none() {
            let units = &self.symbols.transforms[block.first_transform as usize..];
            let predictions = &self.symbols.predictions[block.first_prediction as usize..];
            let plan = &mut self.symbols.plan;
            self.planner
                .tree_block(units, predictions, around, self.shape, plan);
            if let Some(motion) = &self.motion {
                let field = self.field.as_ref().map(|own| &*own.field);
                motion.leave(self.info.inter.as_deref(), field);
            }
        }
        self.edges[address as usize].store(self.upper, Ordering::Relaxed);
    }

    /// Start the next slice segment of the substream. False without one.
    fn next_piece(&mut self, payload: &[u8]) -> bool {
        let Some(piece) = self.pieces.next() else {
            return false;
        };
        let rbsp = &mut self.symbols.rbsp;
        annexb::unescape(&payload[piece.bytes], rbsp);
        let last = rbsp.iter().rposition(|&b| b != 0);
        self.end = last.map_or(0, |i| 8 * i + 7 - rbsp[i].trailing_zeros() as usize);
        rbsp.extend([0; 8]);
        self.left = piece.blocks;
        self.last = piece.last;
        self.start_arithmetic(0);
        true
    }

    /// The substream or slice segment is over: the last bit taken into the offset is its stop
    /// or alignment bit (9.3.4.3.5), and nothing but zeros follow it.
    fn check_end(&mut self) {
        if self.arithmetic.position() != self.end + 1 {
            self.fail(Failure::End);
        }
    }

    /// The columns of the row above that must be done before the next block: the one above it,
    /// and the one after that too for its motion, or for the first block, which starts from its
    /// contexts.
    fn needed(&self) -> u32 {
        let Place {
            x,
            y,
            columns,
            slice,
            ..
        } = self.place;
        let ahead = u32::from(self.motion.is_some());
        if self.synchronized() {
            x + 2
        } else if y - 1 > slice.1 || x + ahead >= slice.0 {
            (x + ahead + 1).min(columns.1)
        } else {
            0
        }
    }

    /// Whether the substream has not started and takes its contexts from the row above: the
    /// block above and to the right of its first is available (9.3.2.1, 6.4.1).
    fn synchronized(&self) -> bool {
        let Place {
            x,
            y,
            columns,
            slice,
            ..
        } = self.place;
        !self.started
            && self.above.is_some()
            && x + 1 < columns.1
            && (y - 1 > slice.1 || x + 1 >= slice.0)
    }

    /// Take the task's memory for the symbols.
    fn begin(&mut self, symbols: &mut SubstreamSymbols) {
        self.symbols = std::mem::take(symbols);
        self.symbols.tree_blocks.clear();
        self.symbols.transforms.clear();
        self.symbols.predictions.clear();
        self.symbols.coefficients.clear();
        self.symbols.plan.clear();
        self.symbols.checksum = 0;
        self.symbols.coefficient_sum = 0;
    }

    /// Parse until the substream ends or has to wait. From its first block on it keeps the
    /// task's `symbols`, until [`result`](Self::result).
    fn step(
        &mut self,
        payload: &[u8],
        symbols: &mut SubstreamSymbols,
        cancelled: &AtomicBool,
        shared: &Shared<Substream>,
    ) -> Step {
        loop {
            if cancelled.load(Ordering::Relaxed) {
                return Step::Done(false);
            }
            if let Some(above) = &self.above {
                let need = self.needed();
                if need > self.above_done {
                    let state = above.lock();
                    self.above_done = state.done;
                    if need > state.done {
                        if !state.over {
                            return Step::Wait(Wait::Row(above.clone(), need));
                        }
                        drop(state);
                        self.fail(Failure::Row);
                        return Step::Done(true);
                    }
                    if self.synchronized() {
                        self.states = state.contexts;
                    }
                }
            }
            let address = (self.place.y * self.info.width + self.place.x) as usize;
            let inter = self.info.inter.as_ref();
            if let Some((field, ..)) = inter.and_then(|inter| inter.collocated.as_ref()) {
                match field.progress(address) {
                    Progress::Done => {}
                    Progress::Pending => return Step::Wait(Wait::Field(field.clone(), address)),
                    Progress::Failed => {
                        self.fail(Failure::Reference);
                        return Step::Done(true);
                    }
                }
            }
            if !self.started {
                if !self.synchronized() {
                    self.states = tables::initial_states(self.info.init_type, self.info.qp);
                }
                self.started = true;
                self.begin(symbols);
                self.next_piece(payload);
            }
            self.tree_block();
            if self.failure.is_some() {
                return Step::Done(true);
            }
            if let Some(own) = &self.field {
                own.field.complete(address, shared);
            }
            if let Some(OwnRow(row)) = &self.own {
                let done = self.place.x + 1;
                let mut state = row.lock();
                state.done = done;
                if self.place.x == self.place.columns.0 + 1 {
                    state.contexts = self.states;
                }
                let released = state.waiting.take_if(|(need, _)| *need <= done);
                drop(state);
                if let Some((_, task)) = released {
                    shared.push(task);
                }
            }
            self.left -= 1;
            // end_of_slice_segment_flag, and end_of_subset_one_bit where a substream ends
            // before it.
            let over = self.terminate();
            if over != (self.left == 0 && self.last) {
                self.fail(Failure::Blocks);
                return Step::Done(true);
            }
            if self.left == 0 {
                if !over && !self.terminate() {
                    self.fail(Failure::Blocks);
                }
                self.check_end();
                if self.failure.is_some() || !self.next_piece(payload) {
                    return Step::Done(true);
                }
            }
            self.place.x += 1;
            if self.place.x == self.place.columns.1 {
                self.place.x = self.place.columns.0;
                self.place.y += 1;
            }
        }
    }

    fn result(&mut self, whole: bool, out: &mut SubstreamSymbols) -> Result<bool> {
        if self.started {
            *out = std::mem::take(&mut self.symbols);
            out.bins = self.arithmetic.bins;
        }
        let Some(failure) = self.failure else {
            if let Some(own) = &mut self.field {
                own.whole = whole;
            }
            return Ok(whole);
        };
        let reason = match failure {
            Failure::Range => "a value out of range",
            Failure::Blocks => "it ends before or after its last coding tree block",
            Failure::End => "it does not end at the last bit of the substream",
            Failure::Bits => "an invalid code, or the data ran out",
            Failure::Row => "the row above it failed",
            Failure::Reference => "the picture that it takes motion from failed",
        };
        let Place { x, y, .. } = self.place;
        Err(PixelForgeError::InvalidInput(format!(
            "H.265 slice data: slice {}, at coding tree block ({x}, {y}): {reason}",
            self.info.index
        )))
    }
}

/// What a substream starts from.
pub(super) struct Setup {
    pub info: Arc<SliceInfo>,
    pub place: Place,
    /// At least one.
    pub pieces: Vec<Piece>,
    /// Under wavefront parallel processing: what it tells the row below, and the row above
    /// where its slice reaches it.
    pub own: Option<Arc<Row>>,
    pub above: Option<Arc<Row>>,
    pub edges: Arc<[AtomicU32]>,
    /// To derive the motion of a picture with P or B slices.
    pub lines: Option<Arc<Lines>>,
    /// Of a picture that later ones can take motion from.
    pub field: Option<Arc<Field>>,
}

/// A substream as a task of the parse pool.
pub(super) enum Substream {
    Plain(Box<Parser<false>>),
    Checked(Box<Parser<true>>),
}

impl Substream {
    pub fn new(setup: Setup, checked: bool) -> Self {
        match checked {
            true => Self::Checked(Box::new(Parser::new(setup))),
            false => Self::Plain(Box::new(Parser::new(setup))),
        }
    }
}

/// Run `$body` with the parser of a task, whichever it is.
macro_rules! parser {
    ($job:expr, $parser:ident => $body:expr) => {
        match $job {
            Substream::Plain($parser) => $body,
            Substream::Checked($parser) => $body,
        }
    };
}

impl Job for Substream {
    type Symbols = SubstreamSymbols;
    type Scratch = ();

    fn run(mut task: Task<Self>, shared: &Shared<Self>, (): &mut ()) {
        loop {
            let Task {
                job,
                payload,
                symbols,
                cancelled,
                ..
            } = &mut task;
            let wait = parser!(job, parser => {
                match parser.step(payload, symbols, cancelled, shared) {
                    Step::Done(whole) => {
                        let result = parser.result(whole, symbols);
                        return task.finish(shared, result);
                    }
                    Step::Wait(wait) => wait,
                }
            });
            let again = match wait {
                Wait::Row(above, need) => above.wait(need, task),
                Wait::Field(field, address) => field.wait(address, task),
            };
            match again {
                Some(again) => task = again,
                None => return,
            }
        }
    }
}

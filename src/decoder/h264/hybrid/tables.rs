//! What the slice parser looks up, laid out from the specification's tables in
//! `spec_tables.rs`, and the coefficient scans.

use super::spec_tables::*;
use crate::decoder::h264::parser::{Pps, ScalingList, Sps};
use std::sync::LazyLock;

/// ctxIdxOffset of coded_block_flag, significant_coeff_flag, last_significant_coeff_flag
/// and coeff_abs_level_minus1 in frame macroblocks (Table 9-34), by ctxBlockCat 0 to 4, 5,
/// 6 to 8, 9, 10 to 12 and 13.
const OFFSETS: [[u16; 4]; 6] = [
    [85, 105, 166, 227],
    [1012, 402, 417, 426],
    [460, 484, 572, 952],
    [1012, 660, 690, 708],
    [472, 528, 616, 982],
    [1012, 718, 748, 766],
];
/// ctxIdxBlockCatOffset by ctxBlockCat (Table 9-40). The two flags of a coefficient share
/// one row.
const CAT_OFFSETS: [[u16; 14]; 3] = [
    [0, 4, 8, 12, 16, 0, 0, 4, 8, 4, 0, 4, 8, 8],
    [0, 15, 29, 44, 47, 0, 0, 15, 29, 0, 0, 15, 29, 0],
    [0, 10, 20, 30, 39, 0, 0, 10, 20, 0, 0, 10, 20, 0],
];

/// By ctxBlockCat: the first context of each of the four elements of [`OFFSETS`].
pub(super) static CATEGORIES: [[u16; 4]; 14] = {
    let mut out = [[0; 4]; 14];
    let mut cat = 0;
    while cat < 14 {
        let group = match cat {
            0..=4 => 0,
            5 => 1,
            6..=8 => 2,
            9 => 3,
            10..=12 => 4,
            _ => 5,
        };
        let mut i = 0;
        while i < 4 {
            let column = [0, 1, 1, 2][i];
            out[cat][i] = OFFSETS[group][i] + CAT_OFFSETS[column][cat];
            i += 1;
        }
        cat += 1;
    }
    out
};

/// By context state, which is pStateIdx * 2 + valMPS: rangeTabLPS for the four values of
/// qCodIRangeIdx in the low bytes, then the state after an MPS and after an LPS. An LPS at
/// pStateIdx 0 swaps valMPS (9.3.3.2.1.1).
pub(super) static STATES: [u64; 128] = {
    let mut out = [0; 128];
    let mut state = 0;
    while state < 128 {
        let (p, mps) = (state / 2, state % 2);
        let after_mps = 2 * TRANS_IDX_MPS[p] as u64 + mps as u64;
        let swapped = if p == 0 { 1 - mps } else { mps };
        let after_lps = 2 * TRANS_IDX_LPS[p] as u64 + swapped as u64;
        out[state] =
            u32::from_le_bytes(RANGE_TAB_LPS[p]) as u64 | after_mps << 32 | after_lps << 40;
        state += 1;
    }
    out
};

/// The states of all contexts at the start of a slice (9.3.1.1). `variant` is 0 for an I
/// slice, else cabac_init_idc + 1.
pub(super) fn initial_states(variant: usize, slice_qp: i32) -> [u8; 1024] {
    CONTEXT_MN[variant].map(|[m, n]| {
        let scaled = (i32::from(m) * slice_qp.clamp(0, 51)) >> 4;
        let pre = (scaled + i32::from(n)).clamp(1, 126) as u8;
        match pre <= 63 {
            true => (63 - pre) << 1,
            false => ((pre - 64) << 1) | 1,
        }
    })
}

/// A coefficient's place in the 16x16 grid of its component, as y * 16 + x.
///
/// The frame scans are the diagonal zig-zag of Figures 8-8 and 8-9: up along one
/// diagonal, down along the next.
const fn zigzag<const N: usize>(side: usize) -> [u8; N] {
    let mut out = [0; N];
    let (mut x, mut y, mut i) = (0, 0, 0);
    while i < N {
        out[i] = (y * 16 + x) as u8;
        if (x + y) % 2 == 0 {
            if x == side - 1 {
                y += 1;
            } else if y == 0 {
                x += 1;
            } else {
                x += 1;
                y -= 1;
            }
        } else if y == side - 1 {
            x += 1;
        } else if x == 0 {
            y += 1;
        } else {
            x -= 1;
            y += 1;
        }
        i += 1;
    }
    out
}
/// One place of `scan` in the blocks of 4x4 samples: a DC coefficient goes to the first
/// sample of the block it belongs to.
const fn of_blocks<const N: usize>(scan: [u8; N]) -> [u8; N] {
    let mut out = [0; N];
    let mut i = 0;
    while i < N {
        out[i] = scan[i] * 4;
        i += 1;
    }
    out
}
pub(super) static SCAN_4X4: [u8; 16] = zigzag(4);
pub(super) static SCAN_8X8: [u8; 64] = zigzag(8);
/// Of an 8x8 block under CAVLC, which codes it as four interleaved lists of 16
/// (7.3.5.3.2): the places of list 0, then of list 1, 2 and 3.
pub(super) static SCAN_8X8_INTERLEAVED: [[u8; 16]; 4] = {
    let scan: [u8; 64] = zigzag(8);
    let mut out = [[0; 16]; 4];
    let mut i = 0;
    while i < 64 {
        out[i % 4][i / 4] = scan[i];
        i += 1;
    }
    out
};
/// Intra16x16DCLevel.
pub(super) static SCAN_LUMA_DC: [u8; 16] = of_blocks(zigzag(4));
/// ChromaDCLevel of 4:2:0 (8-304) and of 4:2:2 (8-305).
pub(super) static SCAN_CHROMA_DC_420: [u8; 4] = of_blocks([0, 1, 16, 17]);
pub(super) static SCAN_CHROMA_DC_422: [u8; 8] = of_blocks([0, 16, 1, 32, 48, 17, 33, 49]);

/// Default_4x4_Intra and Default_4x4_Inter (Table 7-3), in zig-zag order.
const DEFAULT_4X4: [[u8; 16]; 2] = [
    [
        6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
    ],
    [
        10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
    ],
];
/// Default_8x8_Intra and Default_8x8_Inter (Table 7-4), in zig-zag order.
const DEFAULT_8X8: [[u8; 64]; 2] = [
    [
        6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25,
        25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31,
        31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
    ],
    [
        9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22,
        22, 22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27,
        27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
    ],
];

/// The twelve scaling lists of a picture, each in zig-zag order (Table 7-2).
pub(super) type Scaling = [[u8; 64]; 12];

/// The scaling lists a picture parameter set puts in force (7.4.2.1.1, 7.4.2.2).
pub(super) fn scaling(sps: &Sps, pps: &Pps) -> Scaling {
    // An absent list is `first` for the first of its kind, and else the one before it.
    let fill = |lists: &[ScalingList; 12], first: &dyn Fn(usize) -> [u8; 64]| {
        let mut out = [[16; 64]; 12];
        for i in 0..12 {
            // The 8x8 lists alternate intra and inter; the 4x4 ones come three and three.
            let before = if i < 6 { 1 } else { 2 };
            out[i] = match lists[i] {
                ScalingList::Coded(list) => list,
                ScalingList::Default => default_list(i),
                ScalingList::Absent if matches!(i, 0 | 3 | 6 | 7) => first(i),
                ScalingList::Absent => out[i - before],
            };
        }
        out
    };
    let sequence = match sps.seq_scaling_matrix_present_flag {
        true => fill(&sps.scaling_lists, &default_list),
        false => [[16; 64]; 12],
    };
    // Fall-back rule set B is the sequence's list, and applies only where it has lists.
    match (
        pps.pic_scaling_matrix_present_flag,
        sps.seq_scaling_matrix_present_flag,
    ) {
        (true, true) => fill(&pps.scaling_lists, &|i| sequence[i]),
        (true, false) => fill(&pps.scaling_lists, &default_list),
        (false, _) => sequence,
    }
}
fn default_list(i: usize) -> [u8; 64] {
    let mut out = [0; 64];
    match i {
        0..6 => out[..16].copy_from_slice(&DEFAULT_4X4[i / 3]),
        _ => out = DEFAULT_8X8[i % 2],
    }
    out
}

/// Words of one qP % 6 in [`level_scale`]: six 4x4 lists and six 8x8 lists.
const SCALES: usize = 6 * 16 + 6 * 64;
pub(super) const LEVEL_SCALE: usize = 6 * SCALES;

/// LevelScale4x4 and LevelScale8x8 (8.5.9): by qP % 6, then by list, then by row and column.
pub(super) fn level_scale(scaling: &Scaling) -> [u32; LEVEL_SCALE] {
    /// (8-315) and (8-318).
    const V4: [[u32; 3]; 6] = [
        [10, 16, 13],
        [11, 18, 14],
        [13, 20, 16],
        [14, 23, 18],
        [16, 25, 20],
        [18, 29, 23],
    ];
    const V8: [[u32; 6]; 6] = [
        [20, 18, 32, 19, 25, 24],
        [22, 19, 35, 21, 28, 26],
        [26, 23, 42, 24, 33, 31],
        [28, 25, 45, 26, 35, 33],
        [32, 28, 51, 30, 40, 38],
        [36, 32, 58, 34, 46, 43],
    ];
    let mut out = [0; LEVEL_SCALE];
    for (m, out) in out.chunks_mut(SCALES).enumerate() {
        for (list, weights) in scaling.iter().enumerate() {
            let (start, side, scan) = match list < 6 {
                true => (16 * list, 4, &SCAN_4X4[..]),
                false => (96 + 64 * (list - 6), 8, &SCAN_8X8[..]),
            };
            for (&place, &weight) in scan.iter().zip(weights) {
                let (i, j) = (usize::from(place) / 16, usize::from(place) % 16);
                let v = match (side, i % 2, j % 2) {
                    (4, 0, 0) => V4[m][0],
                    (4, 1, 1) => V4[m][1],
                    (4, ..) => V4[m][2],
                    (_, 1, 1) => V8[m][1],
                    (_, 0, 0) => V8[m][[0, 4, 4, 2][i % 4 + j % 4 / 2]],
                    _ if i % 4 == 0 || j % 4 == 0 => V8[m][3],
                    _ => V8[m][5],
                };
                out[start + side * i + j] = u32::from(weight) * v;
            }
        }
    }
    out
}

/// QPC as a function of qPI (Table 8-15) from 30 up; below that they are equal.
const CHROMA_QP: [u8; 22] = [
    29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
];
/// QP'C of a chroma component: `offset` is its chroma_qp_index_offset and `range` is
/// QpBdOffsetC (8.5.8).
pub(super) fn chroma_qp(luma_qp: i32, offset: i32, range: i32) -> u8 {
    let index = (luma_qp + offset).clamp(-range, 51);
    let qp = match index < 30 {
        true => index,
        false => i32::from(CHROMA_QP[index as usize - 30]),
    };
    (qp + range) as u8
}

/// A variable-length code: a row per count of leading zeros, and in it an entry for each
/// value of the `k` bits after the first one. An entry is the code's length, 0 for no
/// code, and its value above. The last row is "this many zeros or more".
pub(super) struct Code {
    rows: u32,
    k: u32,
    entries: Vec<u16>,
}

impl Code {
    fn new(codes: &[(u16, &str)]) -> Self {
        let after_one = |code: &str| code.find('1').map(|zeros| (zeros, code.len() - zeros - 1));
        let split = || codes.iter().filter_map(|c| after_one(c.1));
        let k = split()
            .map(|c| c.1)
            .max()
            .expect("a code with a one")
            .max(1);
        let all_zero = codes.iter().find(|c| !c.1.contains('1'));
        let most_zeros = split().map(|c| c.0).max().expect("a code with a one");
        let rows = (most_zeros + 1).max(all_zero.map_or(0, |c| c.1.len()));
        let mut entries = Vec::new();
        for row in 0..=rows {
            for rest in 0..1 << k {
                let bits = format!("{}1{rest:0k$b}", "0".repeat(row));
                let hit = match row == rows {
                    true => all_zero,
                    false => codes.iter().find(|c| bits.starts_with(c.1)),
                };
                entries.push(hit.map_or(0, |&(value, code)| code.len() as u16 | value << 8));
            }
        }
        Self {
            rows: rows as u32,
            k: k as u32,
            entries,
        }
    }

    /// The length and the value of the code `window` starts with; length 0 is no code.
    #[inline(always)]
    pub(super) fn read(&self, window: u32) -> (u32, u32) {
        let zeros = window.leading_zeros().min(self.rows);
        // The row, then the k bits after the first one. The last row ignores its bits.
        let rest = (window << zeros << 1) >> (32 - self.k);
        let entry = u32::from(self.entries[((zeros << self.k) + rest) as usize]);
        (entry & 0xff, entry >> 8)
    }
}

/// The CAVLC codes of clause 9.2.
pub(super) struct Codes {
    /// Table 9-5, by nC class: 0 to 1, 2 to 3, 4 to 7, 8 and above, -1 and -2. The value is
    /// TotalCoeff with TrailingOnes above bit 5.
    pub(super) coeff_token: [Code; 6],
    /// By TotalCoeff - 1, for blocks of 15 and 16, of 4 and of 8 coefficients.
    pub(super) total_zeros: [Code; 15],
    pub(super) total_zeros_4: [Code; 3],
    pub(super) total_zeros_8: [Code; 7],
    /// By Min( zerosLeft, 7 ) - 1.
    pub(super) run_before: [Code; 7],
}

pub(super) static CODES: LazyLock<Codes> = LazyLock::new(|| {
    fn numbered<const N: usize>(tables: &[&[&'static str]; N]) -> [Code; N] {
        tables.map(|codes| Code::new(&(0..).zip(codes.iter().copied()).collect::<Vec<_>>()))
    }
    Codes {
        coeff_token: COEFF_TOKEN.map(|codes| {
            let value = |&(ones, total, code): &(u8, u8, &'static str)| {
                (u16::from(total) | u16::from(ones) << 5, code)
            };
            Code::new(&codes.iter().map(value).collect::<Vec<_>>())
        }),
        total_zeros: numbered(&TOTAL_ZEROS),
        total_zeros_4: numbered(&TOTAL_ZEROS_2X2),
        total_zeros_8: numbered(&TOTAL_ZEROS_2X4),
        run_before: numbered(&RUN_BEFORE),
    }
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_code_decodes_to_its_value() {
        let check = |table: &Code, codes: &[(u32, &str)]| {
            for &(value, code) in codes {
                let length = code.len() as u32;
                let bits = u32::from_str_radix(code, 2).unwrap() << (32 - length);
                // Whatever follows a code, it decodes alone: the table is prefix free.
                for tail in [0, u32::MAX >> length, 0x5555_5555 >> length] {
                    assert_eq!(table.read(bits | tail), (length, value), "{code}");
                }
            }
        };
        let sizes = COEFF_TOKEN.map(<[_]>::len);
        assert_eq!(sizes, [62, 62, 62, 62, 14, 30]);
        for (table, codes) in CODES.coeff_token.iter().zip(COEFF_TOKEN) {
            let value = |c: &(u8, u8, _)| (u32::from(c.1) | u32::from(c.0) << 5, c.2);
            check(table, &codes.iter().map(value).collect::<Vec<_>>());
        }
        let numbered = |tables: &[Code], columns: &[&[&'static str]]| {
            for (table, codes) in tables.iter().zip(columns) {
                check(table, &(0..).zip(codes.iter().copied()).collect::<Vec<_>>());
            }
        };
        numbered(&CODES.total_zeros, &TOTAL_ZEROS);
        numbered(&CODES.total_zeros_4, &TOTAL_ZEROS_2X2);
        numbered(&CODES.total_zeros_8, &TOTAL_ZEROS_2X4);
        numbered(&CODES.run_before, &RUN_BEFORE);
        // No code of coeff_token for 0 <= nC < 2 has sixteen leading zeros.
        assert_eq!(CODES.coeff_token[0].read(0xffff).0, 0);
        assert_eq!(CODES.coeff_token[0].read(0).0, 0);
    }

    #[test]
    fn states_follow_the_specification() {
        // pStateIdx 0 with valMPS 1: an LPS swaps the MPS, an MPS moves to state 1.
        assert_eq!(STATES[1] >> 32, 3);
        // pStateIdx 62 stays at 62 after an MPS and falls to 38 after an LPS.
        assert_eq!(STATES[124] >> 32, 124 | (2 * 38) << 8);
        assert_eq!((STATES[0] as u32).to_le_bytes(), [128, 176, 208, 240]);
        // coded_block_flag of a chroma AC block: 85 + 16.
        assert_eq!(CATEGORIES[4][0], 101);
        // Table 9-14, ctxIdx 30 for cabac_init_idc 0: m = -46, n = 127. At QP 26 that is
        // 127 - 75 = 52, so pStateIdx 11 with valMPS 0.
        assert_eq!(initial_states(1, 26)[30], 22);
    }

    #[test]
    fn scans_are_those_of_the_figures() {
        let places = |scan: &[u8], side: u8| -> Vec<u8> {
            scan.iter().map(|p| (p >> 4) * side + (p & 15)).collect()
        };
        assert_eq!(
            places(&SCAN_4X4, 4),
            [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15]
        );
        // Table 8-12: idx 0 to 15 of the 8x8 zig-zag, and the last ones.
        assert_eq!(
            places(&SCAN_8X8, 8)[..16],
            [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5]
        );
        assert_eq!(places(&SCAN_8X8, 8)[60..], [47, 55, 62, 63]);
        let mut all: Vec<u8> = SCAN_8X8_INTERLEAVED.as_flattened().to_vec();
        all.sort();
        let mut expected = SCAN_8X8.to_vec();
        expected.sort();
        assert_eq!(all, expected);
        // The sixth DC coefficient of 4:2:2 is c11, the block at (4, 4).
        assert_eq!(SCAN_CHROMA_DC_422[5], 4 * 16 + 4);
    }

    #[test]
    fn chroma_qp_follows_table_8_15() {
        assert_eq!(chroma_qp(29, 0, 0), 29);
        assert_eq!(chroma_qp(30, 0, 0), 29);
        assert_eq!(chroma_qp(51, 0, 0), 39);
        assert_eq!(chroma_qp(43, 0, 12), 37 + 12);
        assert_eq!(chroma_qp(-12, -3, 12), 0);
        assert_eq!(chroma_qp(51, 12, 12), 39 + 12);
    }

    #[test]
    fn absent_scaling_lists_fall_back() {
        let coded = |v| ScalingList::Coded([v; 64]);
        let mut sps = Sps::default();
        let mut pps = Pps::default();
        assert_eq!(scaling(&sps, &pps), [[16; 64]; 12]);
        // Lists of the picture alone: rule set A, the default lists.
        pps.pic_scaling_matrix_present_flag = true;
        pps.scaling_lists[1] = coded(40);
        pps.scaling_lists[7] = coded(50);
        pps.scaling_lists[10] = ScalingList::Default;
        let lists = scaling(&sps, &pps);
        assert_eq!(lists[0], default_list(0));
        assert_eq!((lists[1], lists[2]), ([40; 64], [40; 64]));
        assert_eq!((lists[3], lists[5]), (default_list(3), default_list(3)));
        assert_eq!((lists[6], lists[8]), (default_list(6), default_list(6)));
        assert_eq!(
            (lists[7], lists[9], lists[11]),
            ([50; 64], [50; 64], [50; 64])
        );
        assert_eq!(lists[10], default_list(6));
        // With lists of the sequence, rule set B: its first of each kind.
        sps.seq_scaling_matrix_present_flag = true;
        sps.scaling_lists[0] = coded(20);
        sps.scaling_lists[2] = coded(22);
        sps.scaling_lists[6] = coded(26);
        let lists = scaling(&sps, &pps);
        assert_eq!(
            (lists[0], lists[1], lists[2]),
            ([20; 64], [40; 64], [40; 64])
        );
        assert_eq!((lists[3], lists[6]), (default_list(3), [26; 64]));
        assert_eq!((lists[8], lists[10]), ([26; 64], default_list(6)));
        // Without lists of the picture the sequence's hold.
        pps.pic_scaling_matrix_present_flag = false;
        let lists = scaling(&sps, &pps);
        assert_eq!(
            (lists[0], lists[1], lists[2]),
            ([20; 64], [20; 64], [22; 64])
        );
        assert_eq!((lists[7], lists[8]), (default_list(7), [26; 64]));
    }
}

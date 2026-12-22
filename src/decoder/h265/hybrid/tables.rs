//! The tables of the slice parser, laid out from those of the specification in
//! `spec_tables.rs`.

use super::spec_tables::*;
use crate::decoder::h265::{pps::Pps, sps::Sps};

/// Context variables of a substream, each as its entry of [`STATES`], padded so that a `u8`
/// always indexes them.
pub(super) type Contexts = [u64; 256];

/// By context state, which is pStateIdx * 2 + valMps: sixteen bits for each value of qRangeIdx
/// from the lowest, with rangeTabLps in their lower nine. The upper seven of the first are the
/// state after an MPS, and of the second the state after an LPS, which swaps valMps at
/// pStateIdx 0 (9.3.4.3.2.2). The lowest of the third is valMps.
pub(super) static STATES: [u64; 128] = {
    let mut out = [0; 128];
    let mut state = 0;
    while state < 128 {
        let (p, mps) = (state / 2, state % 2);
        let after_mps = 2 * TRANS_IDX_MPS[p] as u64 + mps as u64;
        let swapped = if p == 0 { 1 - mps } else { mps };
        let after_lps = 2 * TRANS_IDX_LPS[p] as u64 + swapped as u64;
        let mut entry = after_mps << 9 | after_lps << 25 | (mps as u64) << 41;
        let mut q = 0;
        while q < 4 {
            entry |= (RANGE_TAB_LPS[p][q] as u64) << (16 * q);
            q += 1;
        }
        out[state] = entry;
        state += 1;
    }
    out
};

/// The states of all contexts at the start of a slice (9.3.2.2).
pub(super) fn initial_states(init_type: usize, slice_qp: i32) -> Contexts {
    let mut out = [STATES[0]; 256];
    for (state, &value) in out.iter_mut().zip(&INIT_VALUES[init_type]) {
        let (slope, offset) = (i32::from(value >> 4), i32::from(value & 15));
        let (m, n) = (slope * 5 - 45, (offset << 3) - 16);
        let pre = (((m * slice_qp.clamp(0, 51)) >> 4) + n).clamp(1, 126) as usize;
        *state = STATES[match pre <= 63 {
            true => (63 - pre) << 1,
            false => (pre - 64) << 1 | 1,
        }];
    }
    out
}

/// ScanOrder of a square block, 6.5.3 to 6.5.5, as x | y << 4: diagonal, horizontal and
/// vertical.
const fn scan_order<const N: usize>(size: u8, scan: usize) -> [u8; N] {
    let mut out = [0; N];
    let mut n = 0;
    if scan == 0 {
        // Up and to the right along each diagonal.
        let mut sum = 0;
        while sum < 2 * size - 1 {
            let mut x = 0;
            while x <= sum {
                if x < size && sum - x < size {
                    out[n] = x | (sum - x) << 4;
                    n += 1;
                }
                x += 1;
            }
            sum += 1;
        }
    } else {
        while n < N {
            let (a, b) = ((n / size as usize) as u8, (n % size as usize) as u8);
            out[n] = if scan == 1 { b | a << 4 } else { a | b << 4 };
            n += 1;
        }
    }
    out
}

/// The positions of a 4x4 sub-block by scan.
pub(super) static SCAN: [[u8; 16]; 3] = [scan_order(4, 0), scan_order(4, 1), scan_order(4, 2)];

/// Where each place of [`SCAN`] is in it, by scan and x + 4 * y.
pub(super) static POSITION: [[u8; 16]; 3] = {
    let mut out = [[0; 16]; 3];
    let mut i = 0;
    while i < 48 {
        let place = SCAN[i / 16][i % 16];
        out[i / 16][((place & 15) + 4 * (place >> 4)) as usize] = (i % 16) as u8;
        i += 1;
    }
    out
};

/// The places of [`SCAN`] as x + 32 * y.
pub(super) static PLACES: [[u8; 16]; 3] = {
    let mut out = [[0; 16]; 3];
    let mut i = 0;
    while i < 48 {
        let place = SCAN[i / 16][i % 16];
        out[i / 16][i % 16] = (place & 15) + 32 * (place >> 4);
        i += 1;
    }
    out
};

/// The sub-blocks of a transform block, and where each is in that order by x + 8 * y.
pub(super) struct SubBlocks {
    pub order: [u8; 64],
    pub position: [u8; 64],
}

const fn sub_blocks<const N: usize>(size: u8, scan: usize) -> SubBlocks {
    let own: [u8; N] = scan_order(size, scan);
    let mut out = SubBlocks {
        order: [0; 64],
        position: [0; 64],
    };
    let mut i = 0;
    while i < N {
        out.order[i] = own[i];
        out.position[((own[i] & 15) + 8 * (own[i] >> 4)) as usize] = i as u8;
        i += 1;
    }
    out
}

/// Of 4x4, 8x8, 16x16 and 32x32 blocks, then of 8x8 ones in the horizontal and vertical
/// scans, which larger blocks do not have.
pub(super) static SUB_BLOCKS: [SubBlocks; 6] = [
    sub_blocks::<1>(1, 0),
    sub_blocks::<4>(2, 0),
    sub_blocks::<16>(4, 0),
    sub_blocks::<64>(8, 0),
    sub_blocks::<4>(2, 1),
    sub_blocks::<4>(2, 2),
];

/// sigCtx by scan, then by what is known of the sub-block, then by position in the scan
/// (9.3.4.2.5), before what depends on the block's size and component: 0 to 3 are the
/// coded neighbours, right + 2 * below, and 4 is a 4x4 block. The last position of a 4x4
/// block has no entry, as it is never coded.
pub(super) static SIGNIFICANT: [[[u8; 16]; 5]; 3] = {
    const fn near(d: u8) -> u8 {
        2u8.saturating_sub(d)
    }
    let mut out = [[[0; 16]; 5]; 3];
    let mut i = 0;
    while i < 48 {
        let (scan, n) = (i / 16, i % 16);
        let place = SCAN[scan][n];
        let (x, y) = (place & 15, place >> 4);
        out[scan][0][n] = match x + y {
            0 => 2,
            1 | 2 => 1,
            _ => 0,
        };
        out[scan][1][n] = near(y);
        out[scan][2][n] = near(x);
        out[scan][3][n] = 2;
        let at = (x + 4 * y) as usize;
        if at < 15 {
            out[scan][4][n] = CTX_IDX_MAP[at];
        }
        i += 1;
    }
    out
};

/// QpC by qPi from 30 to 43 when ChromaArrayType is 1 (Table 8-10).
const QP_C: [i32; 14] = [29, 30, 31, 32, 33, 33, 34, 34, 35, 35, 36, 36, 37, 37];

/// Qp'Cb or Qp'Cr, 8.6.1. `offset` is the sum of the picture's, the slice's and the coding
/// unit's, and `range` is QpBdOffsetC.
pub(super) fn chroma_qp(qp: i32, offset: i32, range: i32, chroma: u32) -> u8 {
    let index = (qp + offset).clamp(-range, 57);
    let qp = match index {
        30..=43 if chroma == 1 => QP_C[index as usize - 30],
        44.. if chroma == 1 => index - 6,
        _ => index.min(51),
    };
    (qp + range) as u8
}

/// ScalingFactor (7.4.5) in raster order: the six lists of 4x4, of 8x8 and of 16x16 blocks,
/// then those of 32x32 luma blocks, intra and inter.
pub(super) fn scaling_factors(sps: &Sps, pps: &Pps) -> Vec<u32> {
    const LISTS: [(usize, &[usize]); 4] = [
        (4, &[0, 1, 2, 3, 4, 5]),
        (8, &[0, 1, 2, 3, 4, 5]),
        (16, &[0, 1, 2, 3, 4, 5]),
        (32, &[0, 3]),
    ];
    let lists = pps.scaling_lists.as_ref().or(sps.scaling_lists.as_ref());
    let Some(lists) = lists.filter(|_| sps.scaling_list_enabled_flag) else {
        return vec![16; 6 * (16 + 64 + 256) + 2 * 1024];
    };
    let mut out = Vec::new();
    for (size_id, (side, matrices)) in LISTS.into_iter().enumerate() {
        // The lists of the larger blocks are those of 8x8 ones, stretched.
        let coded = side.min(8);
        let scan: [u8; 64] = scan_order(8, 0);
        let scan = if coded == 4 { &SCAN[0][..] } else { &scan[..] };
        for &matrix in matrices {
            let mut square = [[0; 8]; 8];
            for (&at, &factor) in scan.iter().zip(lists.list(size_id, matrix)) {
                square[usize::from(at >> 4)][usize::from(at & 15)] = u32::from(factor);
            }
            let start = out.len();
            let stretch = side / coded;
            out.extend((0..side * side).map(|i| square[i / side / stretch][i % side / stretch]));
            if side > 8 {
                out[start] = lists.dc(size_id, matrix).into();
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn states_follow_the_specification() {
        let next = |state: usize| [9, 25].map(|shift| STATES[state] >> shift & 127);
        // pStateIdx 0 with valMps 1: an LPS swaps the MPS, an MPS moves to state 1.
        assert_eq!(next(1), [3, 0]);
        // pStateIdx 62 stays at 62 after an MPS and falls to 38 after an LPS.
        assert_eq!(next(124), [124, 2 * 38]);
        let ranges = [0, 16, 32, 48].map(|shift| STATES[0] >> shift & 0x1ff);
        assert_eq!(ranges, [128, 176, 208, 240]);
        // Table 9-7, split_cu_flag for initType 1: 107 is m = -15, n = 72. At QP 26 that is
        // 72 - 25 = 47, so pStateIdx 16 with valMps 0.
        assert_eq!(INIT_VALUES[1][context::SPLIT_CU], 107);
        assert_eq!(initial_states(1, 26)[context::SPLIT_CU], STATES[32]);
    }

    #[test]
    fn scans_are_those_of_the_specification() {
        // The up-right diagonal scan starts down the first column.
        assert_eq!(SCAN[0][..6], [0, 0x10, 1, 0x20, 0x11, 2]);
        assert_eq!((SCAN[1][1], SCAN[2][1]), (1, 0x10));
        assert_eq!(SCAN[0][15], 0x33);
        for (scan, position) in SCAN.iter().zip(&POSITION) {
            for (n, place) in scan.iter().enumerate() {
                assert_eq!(
                    position[usize::from((place & 15) + 4 * (place >> 4))],
                    n as u8
                );
            }
        }
        // The last sub-block of a 32x32 block, and the 2x2 ones under the vertical scan.
        assert_eq!(
            (SUB_BLOCKS[3].order[63], SUB_BLOCKS[3].position[63]),
            (0x77, 63)
        );
        assert_eq!(SUB_BLOCKS[5].order[..4], [0, 0x10, 1, 0x11]);
        // Position (1, 0) with a coded sub-block below: xP is 1.
        assert_eq!(SIGNIFICANT[0][2][2], 1);
        assert_eq!(SIGNIFICANT[0][4][..4], [0, 2, 1, 6]);
    }

    #[test]
    fn chroma_quantizers() {
        assert_eq!(
            [29, 30, 43, 44, 57].map(|q| chroma_qp(q, 0, 0, 1)),
            [29, 29, 37, 38, 51]
        );
        assert_eq!(
            [29, 30, 43, 57].map(|q| chroma_qp(q, 0, 12, 2)),
            [41, 42, 55, 63]
        );
        assert_eq!(chroma_qp(-12, -12, 12, 2), 0);
    }
}

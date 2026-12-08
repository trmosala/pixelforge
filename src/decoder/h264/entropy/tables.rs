//! The table buffer of `shader/h264_entropy.comp`, laid out from the tables of the
//! specification in `spec_tables.rs`.

use super::spec_tables::*;

/// Word offsets the shader knows as `T_MN`, `T_CBP` and `T_VLC`.
const MN: usize = 384;
const CBP: usize = 4480;
const VLC: usize = 4544;
/// coeff_token for six nC classes, total_zeros for 15 + 3 + 7 counts, run_before for 7.
const VLC_TABLES: usize = 38;

/// ctxIdxOffset of coded_block_flag, significant_coeff_flag, last_significant_coeff_flag
/// and coeff_abs_level_minus1 in frame macroblocks (Table 9-34), by ctxBlockCat 0 to 4, 5,
/// 6 to 8, 9, 10 to 12 and 13.
const OFFSETS: [[u32; 4]; 6] = [
    [85, 105, 166, 227],
    [1012, 402, 417, 426],
    [460, 484, 572, 952],
    [1012, 660, 690, 708],
    [472, 528, 616, 982],
    [1012, 718, 748, 766],
];
/// ctxIdxBlockCatOffset by ctxBlockCat (Table 9-40). The two flags of a coefficient share
/// one row.
const CAT_OFFSETS: [[u32; 14]; 3] = [
    [0, 4, 8, 12, 16, 0, 0, 4, 8, 4, 0, 4, 8, 8],
    [0, 15, 29, 44, 47, 0, 0, 15, 29, 0, 0, 15, 29, 0],
    [0, 10, 20, 30, 39, 0, 0, 10, 20, 0, 0, 10, 20, 0],
];

/// One variable-length code table as the shader reads it: a row per count of leading
/// zeros up to `rows`, and `1 << k` entries per row for the `k` bits after the first one.
/// An entry is the code's length, or 0 for no code, and its value above.
struct Lookup {
    rows: u32,
    k: u32,
    entries: Vec<u32>,
}

fn lookup(codes: &[(u32, &str)]) -> Lookup {
    let after_one = |code: &str| code.find('1').map(|zeros| (zeros, code.len() - zeros - 1));
    let most_zeros = codes.iter().filter_map(|c| after_one(c.1)).map(|c| c.0);
    let k = codes.iter().filter_map(|c| after_one(c.1)).map(|c| c.1);
    let k = k.max().expect("a code with a one").max(1);
    let all_zero = codes.iter().find(|c| !c.1.contains('1'));
    // The shader clamps the zero count to `rows`, so that row is "this many or more".
    let rows =
        (most_zeros.max().expect("a code with a one") + 1).max(all_zero.map_or(0, |c| c.1.len()));
    let mut entries = Vec::new();
    for row in 0..=rows {
        for rest in 0..1 << k {
            let bits = format!("{}1{rest:0k$b}", "0".repeat(row));
            let hit = match row == rows {
                true => all_zero,
                false => codes.iter().find(|c| bits.starts_with(c.1)),
            };
            entries.push(hit.map_or(0, |&(value, code)| code.len() as u32 | value << 8));
        }
    }
    Lookup {
        rows: rows as u32,
        k: k as u32,
        entries,
    }
}

fn numbered(codes: &[&'static str]) -> Vec<(u32, &'static str)> {
    (0..).zip(codes.iter().copied()).collect()
}

/// Every code table in the shader's order.
fn code_tables() -> Vec<Vec<(u32, &'static str)>> {
    let tokens = COEFF_TOKEN.iter().map(|column| {
        let token = |&(ones, total, code): &(u8, u8, &'static str)| {
            (u32::from(total) | u32::from(ones) << 5, code)
        };
        column.iter().map(token).collect()
    });
    let rest = [
        &TOTAL_ZEROS[..],
        &TOTAL_ZEROS_2X2[..],
        &TOTAL_ZEROS_2X4[..],
        &RUN_BEFORE[..],
    ];
    tokens
        .chain(rest.into_iter().flatten().map(|codes| numbered(codes)))
        .collect()
}

pub(super) fn build() -> Vec<u32> {
    let mut t = vec![0u32; VLC + VLC_TABLES];
    // By pStateIdx * 2 + valMPS: the four LPS ranges, then the state after an MPS and after
    // an LPS, which swaps valMPS at pStateIdx 0 (9.3.3.2.1.1).
    for p in 0..64 {
        for mps in 0..2 {
            let after_mps = 2 * u32::from(TRANS_IDX_MPS[p]) + mps;
            let after_lps = 2 * u32::from(TRANS_IDX_LPS[p]) + if p == 0 { 1 - mps } else { mps };
            t[2 * p + mps as usize] = u32::from_le_bytes(RANGE_TAB_LPS[p]);
            t[128 + 2 * p + mps as usize] = after_mps | after_lps << 8;
        }
    }
    for i in 0..63 {
        t[256 + i] = u32::from(SIGNIFICANT_8X8[i]) | u32::from(LAST_8X8[i]) << 8;
    }
    for cat in 0..14 {
        let group = match cat {
            0..=4 => 0,
            5 => 1,
            6..=8 => 2,
            9 => 3,
            10..=12 => 4,
            _ => 5,
        };
        for (i, column) in [0, 1, 1, 2].into_iter().enumerate() {
            t[320 + 4 * cat + i] = OFFSETS[group][i] + CAT_OFFSETS[column][cat];
        }
    }
    for (variant, contexts) in CONTEXT_MN.iter().enumerate() {
        for (i, &[m, n]) in contexts.iter().enumerate() {
            t[MN + 1024 * variant + i] = u32::from(m as u8) | u32::from(n as u8) << 8;
        }
    }
    let patterns = CBP_WITH_CHROMA.iter().chain(&CBP_LUMA_ONLY);
    for (i, &[intra, inter]) in patterns.enumerate() {
        t[CBP + i] = u32::from(intra) | u32::from(inter) << 8;
    }
    let tables = code_tables();
    assert_eq!(tables.len(), VLC_TABLES);
    for (id, codes) in tables.iter().enumerate() {
        let table = lookup(codes);
        assert!(t.len() < 1 << 16 && table.rows < 256);
        t[VLC + id] = t.len() as u32 | table.rows << 16 | table.k << 24;
        t.extend(table.entries);
    }
    // A whole number of 256-byte steps, so the slice records can follow in one buffer at
    // any storage buffer offset alignment.
    t.resize(t.len().next_multiple_of(64), 0);
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's `vlc()` on a 32-bit window.
    fn decode(t: &[u32], id: usize, window: u32) -> (u32, u32) {
        let d = t[VLC + id];
        let (k, rows) = (d >> 24, (d >> 16) & 0xff);
        let zeros = window.leading_zeros().min(rows);
        let e = t[((d & 0xffff) + (zeros << k) + ((window << (zeros + 1)) >> (32 - k))) as usize];
        (e & 0xff, e >> 8)
    }

    #[test]
    fn every_code_decodes_to_its_value() {
        let t = build();
        let tables = code_tables();
        let sizes: Vec<_> = tables.iter().map(Vec::len).collect();
        assert_eq!(sizes[..6], [62, 62, 62, 62, 14, 30]);
        for (id, codes) in tables.iter().enumerate() {
            for &(value, code) in codes {
                let bits = u32::from_str_radix(code, 2).unwrap() << (32 - code.len());
                // Whatever follows a code, it decodes alone: the table is prefix free.
                for tail in [0, u32::MAX >> code.len(), 0x5555_5555 >> code.len()] {
                    assert_eq!(
                        decode(&t, id, bits | tail),
                        (code.len() as u32, value),
                        "{id} {code}"
                    );
                }
            }
        }
        // total_zeros of a 2x4 block with seven coefficients is one bit, and no code of
        // coeff_token for 0 <= nC < 2 has sixteen leading zeros.
        assert_eq!(decode(&t, 30, 0), (1, 0));
        assert_eq!(decode(&t, 0, 0x0000_ffff).0, 0);
    }

    #[test]
    fn states_follow_the_transition_table() {
        let t = build();
        // pStateIdx 0 with valMPS 1: an LPS swaps the MPS, an MPS moves to state 1.
        assert_eq!(t[128 + 1], 3);
        // pStateIdx 62 stays at 62 after an MPS and falls to 38 after an LPS.
        assert_eq!(t[128 + 124], 124 | (2 * 38) << 8);
        assert_eq!(t[0].to_le_bytes(), [128, 176, 208, 240]);
        // Table 9-14, ctxIdx 30 for cabac_init_idc 0: m = -46, n = 127.
        assert_eq!(t[MN + 1024 + 30], u32::from((-46i8) as u8) | 127 << 8);
        // coded_block_flag of a chroma AC block: 85 + 16.
        assert_eq!(t[320 + 4 * 4], 101);
        assert_eq!(t[CBP], 47);
    }
}

//! The table buffer of `shader/h265_entropy.comp`, laid out from the tables of the
//! specification in `spec_tables.rs`.

use super::spec_tables::*;

/// Word offsets the shader knows as `L_SIG`, `L_SCAN`, `L_POS`, `L_SUB`, `L_SUBPOS`, `L_422`
/// and `T_INIT`.
const SIG: usize = 256;
const SCAN: usize = 496;
const POS: usize = 544;
const SUB: usize = 592;
const SUBPOS: usize = 685;
const CHROMA_422: usize = 778;
const INIT: usize = 832;
const INIT_WORDS: usize = 64;

/// ScanOrder of a square block, 6.5.3 to 6.5.5: diagonal, horizontal and vertical.
fn scan_order(size: u32, scan: usize) -> Vec<(u32, u32)> {
    let all = |f: fn(u32, u32) -> (u32, u32)| {
        (0..size)
            .flat_map(|a| (0..size).map(move |b| f(a, b)))
            .collect()
    };
    match scan {
        // Up and to the right along each diagonal.
        0 => (0..2 * size - 1)
            .flat_map(|sum| (0..=sum).map(move |x| (x, sum - x)))
            .filter(|&(x, y)| x < size && y < size)
            .collect(),
        1 => all(|y, x| (x, y)),
        _ => all(|x, y| (x, y)),
    }
}

pub(super) fn build() -> Vec<u32> {
    let mut t = vec![0u32; INIT + 3 * INIT_WORDS];
    // By pStateIdx * 2 + valMps: the four LPS ranges, then the state after an MPS and after
    // an LPS, which swaps valMps at pStateIdx 0 (9.3.4.3.2.2).
    for p in 0..64 {
        for mps in 0..2 {
            let after_mps = 2 * u32::from(TRANS_IDX_MPS[p]) + mps;
            let after_lps = 2 * u32::from(TRANS_IDX_LPS[p]) + if p == 0 { 1 - mps } else { mps };
            t[2 * p + mps as usize] = u32::from_le_bytes(RANGE_TAB_LPS[p]);
            t[128 + 2 * p + mps as usize] = after_mps | after_lps << 8;
        }
    }
    for scan in 0..3 {
        for (n, (x, y)) in scan_order(4, scan).into_iter().enumerate() {
            let place = (4 * y + x) as usize;
            t[SCAN + 16 * scan + n] = place as u32;
            t[POS + 16 * scan + place] = n as u32;
            // sigCtx by the coded neighbours, right then below, before what depends on the
            // sub-block and the block (9-45 to 9-48), and the map of a 4x4 block. That map
            // has no entry for the last position, which is never coded.
            let near = |d: u32| 2 - d.min(2);
            let first = match x + y {
                0 => 2,
                1 | 2 => 1,
                _ => 0,
            };
            let map = CTX_IDX_MAP.get(place).map_or(0, |&c| c.into());
            for (row, context) in [first, near(y), near(x), 2, map].into_iter().enumerate() {
                t[SIG + 80 * scan + 16 * row + n] = context;
            }
        }
    }
    // The sub-blocks of 4x4, 8x8 by scan, 16x16 and 32x32 blocks. Larger ones than 8x8 only
    // have the diagonal scan.
    let mut at = 0;
    for (size, scans) in [(1, 1), (2, 3), (4, 1), (8, 1)] {
        for scan in 0..scans {
            for (i, (x, y)) in scan_order(size, scan).into_iter().enumerate() {
                t[SUB + at + i] = x | y << 3;
                t[SUBPOS + at + (y * size + x) as usize] = i as u32;
            }
            at += (size * size) as usize;
        }
    }
    for (i, &mode) in CHROMA_422_MODE.iter().enumerate() {
        t[CHROMA_422 + i] = mode.into();
    }
    for (init_type, values) in INIT_VALUES.iter().enumerate() {
        for (i, &value) in values.iter().enumerate() {
            t[INIT + INIT_WORDS * init_type + i / 4] |= u32::from(value) << (8 * (i % 4));
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_has_these_offsets() {
        let shader = include_str!("../../../../shader/h265_entropy.comp");
        let constant = |name: &str| -> usize {
            let at = shader.find(&format!(" {name} = ")).expect(name) + name.len() + 4;
            let digits = shader[at..].split('u').next().unwrap();
            digits.parse().expect(name)
        };
        for (name, offset) in ELEMENTS {
            // The fifth context of cbf_cb and cbf_cr and the chroma one of
            // transform_skip_flag follow the others.
            if !["CBF_CHROMA_4", "TSKIP_CHROMA"].contains(&name) {
                assert_eq!(constant(&format!("C_{name}")), offset, "{name}");
            }
        }
        assert_eq!(constant("CONTEXTS"), CONTEXTS);
        let layout = [
            ("L_SIG", SIG),
            ("L_SCAN", SCAN),
            ("L_POS", POS),
            ("L_SUB", SUB),
            ("L_SUBPOS", SUBPOS),
            ("L_422", CHROMA_422),
            ("T_INIT", INIT),
            ("INIT_WORDS", INIT_WORDS),
        ];
        for (name, offset) in layout {
            assert_eq!(constant(name), offset, "{name}");
        }
    }

    #[test]
    fn scans_and_contexts() {
        let t = build();
        // The up-right diagonal scan starts down the first column.
        assert_eq!(t[SCAN..SCAN + 6], [0, 4, 1, 8, 5, 2]);
        assert_eq!(scan_order(8, 0).len(), 64);
        // Horizontal, then vertical.
        assert_eq!(t[SCAN + 17], 1);
        assert_eq!(t[SCAN + 33], 4);
        // The 2x2 sub-blocks of an 8x8 block under the vertical scan.
        assert_eq!(t[SUB + 9..SUB + 13], [0, 1 << 3, 1, 1 | 1 << 3]);
        // The last sub-block of a 32x32 block.
        assert_eq!((t[SUBPOS + 29 + 63], t[SUB + 29 + 63]), (63, 7 | 7 << 3));
        // Position (1, 0) with a coded sub-block below: xP is 1.
        assert_eq!(t[SIG + 32 + 2], 1);
        // Table 9-7 for initType 1.
        assert_eq!(INIT_VALUES[1][2..5], [107, 139, 126]);
        assert_eq!(t[INIT] & 0xff, 153);
    }
}

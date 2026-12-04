//! Frame header and macroblock row index, SMPTE ST 2019-1. Everything the
//! shaders index with is bounded here, before any byte is uploaded.

use super::DnxError::{self, *};
use super::tables::*;

type Result<T> = std::result::Result<T, DnxError>;

/// Limit both upload allocation and per-frame work for untrusted input.
pub const MAX_FRAME_BYTES: usize = 64 << 20;
const MAX_DIMENSION: u32 = 8192;
const MAX_PIXELS: u32 = 4096 * 4320;
/// DNxHR HQX. Its 10-bit 4:2:2 form is the only cell this decoder admits.
const CID_HQX: u32 = 1271;

// Word offsets of the tables at the head of the metadata buffer. The shaders
// repeat them.
const AC_PRIMARY: usize = 0;
/// For codes over ten bits, indexed by the first sixteen bits less `LONG_PREFIX << 6`.
const AC_LONG: usize = 1024;
const RUN_TABLE: usize = 2048;
const DC_TABLE: usize = 3072;
const WEIGHTS: usize = 3200;
/// Two words per macroblock row follow: its first byte and the byte after its last.
pub(super) const ROWS: usize = 3328;
/// The lowest ten-bit prefix of a code over ten bits. All of them are at or
/// above it, and no shorter code is, which the table test checks.
const LONG_PREFIX: usize = 1008;

pub(super) struct Picture {
    pub width: u32,
    pub height: u32,
    pub mb_width: u32,
    pub mb_height: u32,
    /// The code tables, the weights, then the row byte ranges.
    pub metadata: Vec<u32>,
}

fn be16(data: &[u8], at: usize) -> u32 {
    u32::from(u16::from_be_bytes([data[at], data[at + 1]]))
}
fn be32(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// Set in an AC entry that describes its whole token.
const RESOLVED: u32 = 1 << 22;

/// Flat lookups for the three prefix codes, indexed by the next bits of the
/// stream. An AC entry packs length (5 bits), flags (2), end of block (1) and
/// `2 * level + 1` (8). Codes of up to ten bits are in the primary table and
/// longer ones in the long table. Run and DC entries pack length (4 bits) and
/// the run or the difference size.
///
/// Most tokens are a short code, a sign and perhaps a short run code. Where
/// the index bits settle all of that, the entry is [`RESOLVED`]: its length
/// covers the whole token, bits 16..22 hold the run and bits 23..28 the code
/// length, which is where the sign sits. The shader then needs one read.
fn tables() -> Vec<u32> {
    let mut t = vec![0u32; ROWS];
    for (symbol, (&code, &bits)) in AC_CODES.iter().zip(&AC_BITS).enumerate() {
        let (code, bits) = (usize::from(code), usize::from(bits));
        let entry = bits as u32
            | u32::from(AC_INFO[2 * symbol + 1]) << 5
            | u32::from(AC_INFO[2 * symbol] == 0) << 7
            | u32::from(AC_INFO[2 * symbol]) << 8;
        if bits <= 10 {
            let first = AC_PRIMARY + (code << (10 - bits));
            t[first..first + (1 << (10 - bits))].fill(entry);
        } else {
            let first = AC_LONG + (code << (16 - bits)) - (LONG_PREFIX << 6);
            t[first..first + (1 << (16 - bits))].fill(entry);
        }
    }
    for ((&code, &bits), &run) in RUN_CODES.iter().zip(&RUN_BITS).zip(&RUN) {
        let first = RUN_TABLE + (usize::from(code) << (10 - bits));
        t[first..first + (1 << (10 - bits))].fill(u32::from(bits) | u32::from(run) << 4);
    }
    for (size, (&code, &bits)) in DC_CODES.iter().zip(&DC_BITS).enumerate() {
        let first = DC_TABLE + (usize::from(code) << (7 - bits));
        t[first..first + (1 << (7 - bits))].fill(u32::from(bits) | (size as u32) << 4);
    }
    for index in 0..AC_LONG + 1024 {
        let entry = t[index];
        let code = entry & 31;
        // Skip the unused primary entries, end of block and index extensions.
        if code == 0 || entry & 0xa0 != 0 {
            continue;
        }
        let mut token = code + 1;
        let mut run = 0;
        if entry & 0x40 != 0 {
            // Only the primary index has bits left after a code and its sign.
            if index >= AC_LONG || token >= 10 {
                continue;
            }
            let rest = (index << token) & 0x3ff;
            let next = t[RUN_TABLE + rest];
            if token + (next & 15) > 10 {
                continue;
            }
            token += next & 15;
            run = next >> 4;
        }
        t[index] = token | (entry & 0xffe0) | run << 16 | RESOLVED | code << 23;
    }
    for (i, (&luma, &chroma)) in LUMA_WEIGHT.iter().zip(&CHROMA_WEIGHT).enumerate() {
        t[WEIGHTS + i] = u32::from(luma);
        t[WEIGHTS + 64 + i] = u32::from(chroma);
    }
    t
}

impl Picture {
    pub fn parse(frame: &[u8]) -> Result<Self> {
        // The fixed header runs to the row index at 0x170. The shortest index
        // ends at 0x280, where the first row may start.
        if frame.len() < 0x280 {
            return Err(Syntax("frame header size"));
        }
        if frame.len() > MAX_FRAME_BYTES {
            return Err(Size);
        }
        // DNxHR frames open with 00 00, the header size, then 03.
        let header_size = be16(frame, 2);
        if frame[..2] != [0, 0]
            || frame[4] != 3
            || !(0x280..=0x2170).contains(&header_size)
            || !header_size.is_multiple_of(4)
        {
            return Err(Identifier);
        }
        if frame[5] & 2 != 0 || frame[6] & 0x20 != 0 {
            return Err(Interlace);
        }
        if frame[7] & 1 != 0 {
            return Err(Alpha);
        }
        let cid = be32(frame, 0x28);
        if cid != CID_HQX {
            return Err(CompressionId(cid));
        }
        let depth = frame[0x21] >> 5;
        if depth != 2 {
            return Err(Depth(depth));
        }
        // Bit 6 selects 4:4:4 and bit 0 the adaptive colour transform.
        if frame[0x2c] & 0x41 != 0 {
            return Err(Chroma(frame[0x2c]));
        }
        let height = be16(frame, 0x18);
        let width = be16(frame, 0x1a);
        if !(1..=MAX_DIMENSION).contains(&width)
            || !(1..=MAX_DIMENSION).contains(&height)
            || width * height > MAX_PIXELS
        {
            return Err(Size);
        }
        let mb_width = width.div_ceil(16);
        let mb_height = height.div_ceil(16);
        if be16(frame, 0x16c) != mb_height {
            return Err(Syntax("macroblock row count"));
        }
        // Up to 68 rows share the fixed 0x280 header. Taller pictures extend
        // the index by four bytes per row.
        let data = if mb_height > 68 {
            0x170 + 4 * mb_height as usize
        } else {
            0x280
        };
        if frame.len() <= data {
            return Err(Syntax("row index size"));
        }
        // Each row is its own bit stream. Requiring ascending offsets bounds
        // a row by its successor, so a damaged row cannot read another's bits.
        let payload = (frame.len() - data) as u32;
        static TABLES: std::sync::LazyLock<Vec<u32>> = std::sync::LazyLock::new(tables);
        let mut metadata = TABLES.clone();
        metadata.reserve_exact(2 * mb_height as usize);
        let mut previous = None;
        for row in 0..mb_height as usize {
            let offset = be32(frame, 0x170 + 4 * row);
            if offset >= payload || previous.is_some_and(|p| offset <= p) {
                return Err(Syntax("row offset"));
            }
            if previous.is_some() {
                metadata.push(data as u32 + offset);
            }
            metadata.push(data as u32 + offset);
            previous = Some(offset);
        }
        metadata.push(frame.len() as u32);
        Ok(Self {
            width,
            height,
            mb_width,
            mb_height,
            metadata,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 32x17 header with two macroblock rows and four payload bytes.
    fn packet() -> Vec<u8> {
        let mut data = vec![0; 0x284];
        data[2..5].copy_from_slice(&[0x02, 0x80, 0x03]);
        data[0x19] = 17;
        data[0x1b] = 32;
        data[0x21] = 2 << 5;
        data[0x28..0x2c].copy_from_slice(&CID_HQX.to_be_bytes());
        data[0x16d] = 2;
        data[0x177] = 2;
        data
    }

    /// The token reader of `shader/dnx.comp` on a left-aligned stream: the
    /// bits used, `2 * level + 1`, the sign and the run. `None` ends the block.
    fn token(t: &[u32], stream: u64) -> (u32, Option<(u32, u32, u32)>) {
        let bits = (stream >> 32) as u32;
        let entry = if bits >= 0xfc00_0000 {
            t[AC_LONG + (bits >> 16) as usize - 0xfc00]
        } else {
            t[AC_PRIMARY + (bits >> 22) as usize]
        };
        if entry & 0x80 != 0 {
            return (entry & 31, None);
        }
        let mut level = (entry >> 8) & 0xff;
        if entry & RESOLVED != 0 {
            let sign = (bits << (entry >> 23)) >> 31;
            return (entry & 31, Some((level, sign, (entry >> 16) & 63)));
        }
        let mut length = entry & 31;
        let sign = (bits << length) >> 31;
        length += 1;
        if entry & 0x20 != 0 {
            level += ((bits << length) >> 26) << 7;
            length += 6;
        }
        let mut run = 0;
        if entry & 0x40 != 0 {
            // A fresh window when fewer than ten bits are left in this one.
            let window = if length <= 22 {
                bits << length
            } else {
                ((stream << length) >> 32) as u32
            };
            let next = t[RUN_TABLE + (window >> 22) as usize];
            length += next & 15;
            run = next >> 4;
        }
        (length, Some((level, sign, run)))
    }

    #[test]
    fn code_tables_are_complete_and_decode_every_token() {
        let t = tables();
        // Every index a stream can produce has an entry.
        assert!(t[..LONG_PREFIX].iter().all(|&e| e != 0));
        assert!(t[AC_LONG..WEIGHTS].iter().all(|&e| e != 0));
        assert_eq!(LONG_PREFIX << 6, 0xfc00);
        let mut resolved = 0;
        // Every AC code, with either sign, both ends of the index extension
        // and every run code where the symbol takes them.
        for (symbol, (&code, &bits)) in AC_CODES.iter().zip(&AC_BITS).enumerate() {
            let (level, flags) = (AC_INFO[2 * symbol], AC_INFO[2 * symbol + 1]);
            let runs: Vec<_> = if flags & 2 != 0 {
                RUN_CODES.iter().zip(&RUN_BITS).zip(&RUN).collect()
            } else {
                vec![((&0, &0), &0)]
            };
            for sign in 0..2u64 {
                for index in [0u64, 21, 63] {
                    for &((&run_code, &run_bits), &run) in &runs {
                        let mut stream = u64::from(code);
                        let mut length = u32::from(bits);
                        let mut push = |value: u64, count: u32| {
                            stream = stream << count | value;
                            length += count;
                        };
                        let mut expected = u32::from(level);
                        if symbol != 4 {
                            push(sign, 1);
                            if flags & 1 != 0 {
                                push(index, 6);
                                expected += (index as u32) << 7;
                            }
                            push(u64::from(run_code), u32::from(run_bits));
                        }
                        // Ones after the token must not change how it reads.
                        let stream = stream << (64 - length) | (u64::MAX >> length);
                        let (used, decoded) = token(&t, stream);
                        assert_eq!(used, length, "symbol {symbol} run {run}");
                        let want = (symbol != 4).then_some((expected, sign as u32, u32::from(run)));
                        assert_eq!(decoded, want, "symbol {symbol} run {run}");
                        resolved += u32::from(t[(stream >> 54) as usize] & RESOLVED != 0);
                    }
                }
            }
        }
        assert!(resolved > 0);
        for ((&code, &bits), &run) in RUN_CODES.iter().zip(&RUN_BITS).zip(&RUN) {
            let entry = t[RUN_TABLE + (usize::from(code) << (10 - bits))];
            assert_eq!(entry, u32::from(bits) | u32::from(run) << 4);
        }
        for (size, (&code, &bits)) in DC_CODES.iter().zip(&DC_BITS).enumerate() {
            let entry = t[DC_TABLE + (usize::from(code) << (7 - bits))];
            assert_eq!(entry, u32::from(bits) | (size as u32) << 4);
        }
        assert_eq!(t[WEIGHTS + 1], 32);
        assert_eq!(t[WEIGHTS + 64 + 63], 49);
    }

    #[test]
    fn structural_bounds_precede_upload() {
        let valid = packet();
        let p = Picture::parse(&valid).unwrap();
        assert_eq!((p.width, p.height, p.mb_width, p.mb_height), (32, 17, 2, 2));
        assert_eq!(p.metadata[ROWS..], [0x280, 0x282, 0x282, 0x284]);
        for n in 0..0x281 {
            assert!(Picture::parse(&valid[..n]).is_err(), "length {n}");
        }
        // A one-row picture may end right after its only row byte.
        let mut one = valid[..0x281].to_vec();
        one[0x19] = 16;
        one[0x16d] = 1;
        assert_eq!(
            Picture::parse(&one).unwrap().metadata[ROWS..],
            [0x280, 0x281]
        );
        for (offset, value) in [
            (0, 1),       // prefix
            (3, 0x7c),    // header size below 0x280
            (3, 0x81),    // header size not a multiple of four
            (4, 1),       // DNxHD prefix
            (5, 2),       // interlaced
            (6, 0x20),    // adaptive field coding
            (7, 1),       // alpha
            (0x18, 0x21), // height over the limit
            (0x19, 0),    // zero height
            (0x19, 33),   // three rows of macroblocks, two indexed
            (0x1b, 0),    // zero width
            (0x21, 1 << 5),
            (0x21, 3 << 5),
            (0x2b, 0xf6), // DNxHR 444
            (0x2c, 1),    // adaptive colour transform
            (0x2c, 0x40), // 4:4:4
            (0x16d, 1),
            (0x16d, 3),
            (0x173, 4), // first row past the payload
            (0x177, 0), // rows not ascending
            (0x177, 4), // last row empty
            (0x174, 1), // row offset far past the payload
        ] {
            let mut d = valid.clone();
            d[offset] = value;
            assert!(Picture::parse(&d).is_err(), "offset {offset:#x}");
        }
        assert!(matches!(
            Picture::parse(&vec![0; MAX_FRAME_BYTES + 1]),
            Err(Size)
        ));
    }

    #[test]
    fn tall_pictures_extend_the_row_index() {
        // 69 rows move the payload to 0x170 + 4 * 69 = 0x284.
        let mut d = packet();
        d[0x18..0x1a].copy_from_slice(&(69u16 * 16).to_be_bytes());
        d[0x16d] = 69;
        d.resize(0x284 + 69, 0);
        for row in 0..69u32 {
            d[0x170 + 4 * row as usize..][..4].copy_from_slice(&row.to_be_bytes());
        }
        let p = Picture::parse(&d).unwrap();
        assert_eq!(p.metadata.len(), ROWS + 2 * 69);
        assert_eq!(p.metadata[ROWS..ROWS + 2], [0x284, 0x285]);
        assert_eq!(p.metadata[ROWS + 136..], [0x284 + 68, 0x284 + 69]);
        // The index itself must fit in the packet.
        assert!(Picture::parse(&d[..0x284]).is_err());
    }
}

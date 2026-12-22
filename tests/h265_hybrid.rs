//! The entropy half of the hybrid H.265 decoder on real x265 and NVENC streams.
//! `tests/data/h265_hybrid` has the streams with wavefront rows and 4:2:2 coding tools, with
//! the script that makes them, and `symbols.txt` is what the parser of the entropy spike reads
//! from each picture. Dependent slice segments, which neither encoder writes, are tested
//! beside the decoder.

use pixelforge::{
    PixelForgeError,
    decoder::h265_hybrid::{
        BYPASS, EntropyDecoder, INTRA, LEVEL_SHIFT, Picture, Transform, access_units,
    },
};
use std::num::NonZeroUsize;

macro_rules! streams {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_bytes!(concat!("data/", $path, ".265")))),*]
    };
}

const STREAMS: &[(&str, &[u8])] = streams![
    "bpyramid",
    "closedgop",
    "cra_start",
    "main10",
    "nvenc",
    "opengop",
    "rext420_12",
    "rext422_10",
    "scaling",
    "slices",
    "temporal",
    "h265_hybrid/lossless_422_10",
    "h265_hybrid/mono",
    "h265_hybrid/nowpp_422_10",
    "h265_hybrid/tools_422_10",
    "h265_hybrid/wpp_420",
    "h265_hybrid/wpp_422_10",
    "h265_hybrid/wpp_422_10_ctu16_slices",
    "h265_hybrid/wpp_422_10_intra",
];

fn stream(name: &str) -> &'static [u8] {
    STREAMS.iter().find(|s| s.0 == name).expect("a stream").1
}

fn decoder(threads: usize, checked: bool) -> EntropyDecoder {
    EntropyDecoder::new(NonZeroUsize::new(threads).unwrap(), checked).expect("threads")
}

fn line(picture: &Picture) -> String {
    let (checksum, bins, coefficients) = picture.checksum();
    let substreams = picture.substreams.len();
    let blocks: usize = picture.substreams.iter().map(|s| s.tree_blocks.len()).sum();
    format!("{substreams} {blocks} {checksum:08x} {bins} {coefficients:08x}")
}

#[test]
fn every_picture_has_the_spikes_symbols() {
    let expected = include_str!("data/h265_hybrid/symbols.txt");
    for &(name, stream) in STREAMS {
        let short = name.rsplit('/').next().unwrap();
        let expected: Vec<&str> = expected
            .lines()
            .skip_while(|l| *l != format!("[{short}]"))
            .skip(1)
            .take_while(|l| !l.starts_with('['))
            .collect();
        // One thread parses the rows of a wavefront by turns.
        let (mut checked, mut plain) = (decoder(4, true), decoder(1, false));
        let units = access_units(stream);
        assert_eq!(units.len(), expected.len(), "{name}");
        // All of them queued at once, and one at a time.
        for unit in &units {
            checked.submit(unit).unwrap();
        }
        assert_eq!(checked.pending(), units.len());
        for (i, unit) in units.iter().enumerate() {
            let picture = checked.receive().unwrap().unwrap();
            assert_eq!(line(&picture), expected[i], "{name}, picture {i}");
            assert!(picture.key || i > 0, "{name}");
            plain.submit(unit).unwrap();
            let same = plain.receive().unwrap().unwrap();
            for (a, b) in picture.substreams.iter().zip(&same.substreams) {
                assert_eq!(a.tree_blocks, b.tree_blocks, "{name}, picture {i}");
                assert_eq!(a.transforms, b.transforms, "{name}, picture {i}");
                assert_eq!(a.predictions, b.predictions, "{name}, picture {i}");
                assert_eq!(a.coefficients, b.coefficients, "{name}, picture {i}");
            }
            plain.recycle(same);
        }
        assert!(checked.receive().is_none(), "{name}");
    }
}

/// Mark the 4x4 blocks of a rectangle in luma samples, each of which must be new.
fn cover(seen: &mut [bool], stride: usize, [x, y, width, height]: [usize; 4]) {
    for y in y / 4..(y + height) / 4 {
        for x in x / 4..(x + width) / 4 {
            assert!(!std::mem::replace(&mut seen[y * stride + x], true));
        }
    }
}

#[test]
fn the_units_cover_the_picture_and_own_their_coefficients() {
    let (mut shared, mut below) = (0, 0);
    for &(name, stream) in STREAMS {
        let mut decoder = decoder(4, false);
        for unit in access_units(stream) {
            decoder.submit(unit).unwrap();
            let picture = decoder.receive().unwrap().unwrap();
            let stride = picture.width as usize / 4;
            let mut transforms = vec![false; stride * picture.height as usize / 4];
            let mut predictions = transforms.clone();
            let mut blocks = Vec::new();
            for s in &picture.substreams {
                blocks.extend(s.tree_blocks.iter().map(|b| b.address));
                let mut next = 0;
                for t in &s.transforms {
                    let size = 1 << t.log2_size;
                    let place = [t.x.into(), t.y.into(), size, size];
                    cover(&mut transforms, stride, place);
                    if t.flags & INTRA != 0 {
                        cover(&mut predictions, stride, place);
                    }
                    assert_eq!(t.first_coefficient, next, "{name}");
                    next = check_blocks(t, &s.coefficients);
                    shared += usize::from(t.log2_size == 2 && t.coded > 1);
                    below += usize::from(t.coded & 0b10100 != 0);
                }
                assert_eq!(next as usize, s.coefficients.len(), "{name}");
                for p in &s.predictions {
                    let place = [p.x, p.y, p.width.into(), p.height.into()];
                    cover(&mut predictions, stride, place.map(usize::from));
                }
            }
            assert!(transforms.iter().all(|&t| t), "{name}");
            assert!(predictions.iter().all(|&t| t), "{name}");
            blocks.sort_unstable();
            assert!(blocks.into_iter().eq(0..picture.blocks), "{name}");
        }
    }
    // Chroma that four 4x4 luma blocks share, and the second chroma block of 4:2:2.
    assert!(shared > 0 && below > 0);
}

/// The blocks of a unit follow each other, and no place is written twice. Returns the end of
/// the last one.
fn check_blocks(t: &Transform, coefficients: &[u32]) -> u32 {
    let mut at = t.first_coefficient;
    for (block, &count) in t.counts.iter().enumerate() {
        assert_eq!(count > 0, t.coded >> block & 1 == 1);
        let size = match block {
            0 => 1 << t.log2_size,
            _ => 1 << (t.log2_size - 1).max(2),
        };
        let mut seen = [0u32; 32];
        for word in &coefficients[at as usize..][..count.into()] {
            let place = word & ((1 << LEVEL_SHIFT) - 1);
            let (x, y) = (place % 32, place / 32);
            assert!(x < size && y < size && seen[y as usize] >> x & 1 == 0);
            assert!(word >> LEVEL_SHIFT != 0);
            seen[y as usize] |= 1 << x;
        }
        at += u32::from(count);
    }
    at
}

#[test]
fn quantizers_and_flags_reach_the_units() {
    // The quantizer of an I slice of a stream without cu_qp_delta is the slice's.
    let mut seen = std::collections::BTreeSet::new();
    let mut decoder = decoder(4, false);
    for unit in access_units(stream("h265_hybrid/tools_422_10")) {
        decoder.submit(unit).unwrap();
        let picture = decoder.receive().unwrap().unwrap();
        for t in picture.substreams.iter().flat_map(|s| &s.transforms) {
            // QpBdOffset is 12 at 10 bits.
            assert!((12..=63).contains(&t.qp[0]) && t.flags & BYPASS == 0);
            seen.insert(t.qp[0]);
        }
    }
    assert!(seen.len() > 4, "{seen:?}");
    for unit in access_units(stream("h265_hybrid/lossless_422_10")) {
        decoder.submit(unit).unwrap();
        let picture = decoder.receive().unwrap().unwrap();
        let mut units = picture.substreams.iter().flat_map(|s| &s.transforms);
        assert!(units.all(|t| t.flags & BYPASS != 0));
    }
}

/// Parse `unit` as the second picture of a stream that starts with `first`.
fn second(first: &[u8], unit: &[u8]) -> Result<String, PixelForgeError> {
    let mut decoder = decoder(4, true);
    decoder.submit(first)?;
    decoder.submit(unit)?;
    decoder.receive().unwrap()?;
    decoder.receive().unwrap().map(|p| line(&p))
}

#[test]
fn damaged_slices_are_reported() {
    for (name, least) in [
        ("h265_hybrid/wpp_422_10", 44),
        ("h265_hybrid/nowpp_422_10", 44),
        ("h265_hybrid/wpp_422_10_ctu16_slices", 44),
        ("h265_hybrid/tools_422_10", 44),
    ] {
        let units = access_units(stream(name));
        let intact = second(units[0], units[1]).unwrap();
        // A bit flipped in the slice data of the second picture. The first hundred bytes hold
        // the header. A row that fails lets the rows below it end.
        let mut errors = 0;
        for step in 0..48 {
            let mut damaged = units[1].to_vec();
            let at = 100 + step * (damaged.len() - 104) / 48;
            damaged[at] ^= 1 << (step % 8);
            match second(units[0], &damaged) {
                Err(PixelForgeError::InvalidInput(_)) => errors += 1,
                Ok(parsed) => assert_ne!(parsed, intact, "{name}"),
                Err(other) => panic!("{name}: {other}"),
            }
        }
        assert!(errors >= least, "{name}: {errors} of 48 flips are errors");
        // A picture cut short, and one with bytes of another slice appended.
        let short = &units[1][..units[1].len() - 9];
        let long = [units[1], &units[2][units[2].len() - 9..]].concat();
        for wrong in [short, &long] {
            let result = second(units[0], wrong);
            assert!(
                matches!(result, Err(PixelForgeError::InvalidInput(_))),
                "{name}"
            );
        }
    }
}

#[test]
fn a_picture_that_fails_leaves_the_others() {
    let units = access_units(stream("h265_hybrid/wpp_422_10_ctu16_slices"));
    let mut decoder = decoder(4, true);
    decoder.submit(units[0]).unwrap();
    // The first of three slices cut short, in the middle of a row that others wait for.
    let starts: Vec<usize> = (0..units[1].len() - 3)
        .filter(|&i| units[1][i..].starts_with(&[0, 0, 1]))
        .collect();
    assert_eq!(starts.len(), 3);
    let end = starts[1];
    let damaged = [&units[1][..end - 400], &units[1][end - 380..]].concat();
    decoder.submit(&damaged).unwrap();
    // Without its last slice.
    assert!(decoder.submit(&[0, 0, 1, 70, 1, 80]).is_err());
    decoder.submit(units[2]).unwrap();
    assert!(decoder.receive().unwrap().is_ok());
    let error = decoder.receive().unwrap().unwrap_err();
    // The slice that is damaged, and not a row that waited for it.
    assert!(error.to_string().contains("slice 0"), "{error}");
    assert!(!error.to_string().contains("above"), "{error}");
    let after = line(&decoder.receive().unwrap().unwrap());
    assert_eq!(after, second(units[0], units[2]).unwrap());
    assert!(decoder.receive().is_none());
}

#[test]
fn slices_out_of_order_are_refused_at_submission() {
    let unit = access_units(stream("h265_hybrid/wpp_422_10_ctu16_slices"))[0];
    let starts: Vec<usize> = (0..unit.len() - 3)
        .filter(|&i| unit[i..].starts_with(&[0, 0, 1]) && unit[i + 3] >> 1 < 32)
        .collect();
    assert_eq!(starts.len(), 3);
    let (head, first) = (&unit[..starts[0]], &unit[starts[0]..starts[1]]);
    let (second, third) = (&unit[starts[1]..starts[2]], &unit[starts[2]..]);
    for slices in [
        &[first, third, second][..],
        &[first, first, second],
        &[second, third],
        &[first, second],
    ] {
        let picture = [&[head], slices].concat().concat();
        let result = decoder(4, false).submit(&picture);
        // Whether the entry points fit the slice's blocks shows a missing slice too.
        assert!(matches!(result, Err(PixelForgeError::InvalidInput(_))));
    }
}

#[test]
fn a_reset_drops_what_is_queued_and_keeps_the_parameter_sets() {
    let units = access_units(stream("h265_hybrid/wpp_422_10"));
    let mut decoder = decoder(2, true);
    decoder.submit(units[0]).unwrap();
    let first = line(&decoder.receive().unwrap().unwrap());
    for _ in 0..20 {
        for unit in &units {
            decoder.submit(unit).unwrap();
        }
        decoder.reset();
        assert_eq!(decoder.pending(), 0);
        assert!(decoder.receive().is_none());
        // The next pictures are the ones submitted after the reset, whole.
        decoder.submit(units[1]).unwrap();
        decoder.submit(units[0]).unwrap();
        let after = line(&decoder.receive().unwrap().unwrap());
        assert_eq!(after, second(units[0], units[1]).unwrap());
        assert_eq!(line(&decoder.receive().unwrap().unwrap()), first);
    }
}

#[test]
fn other_formats_and_a_missing_parameter_set_are_refused_at_submission() {
    for rext in [
        &include_bytes!("data/rext444.265")[..],
        include_bytes!("data/rext444_10.265"),
    ] {
        assert!(matches!(
            decoder(1, false).submit(access_units(rext)[0]),
            Err(PixelForgeError::Unsupported(_))
        ));
    }
    let units = access_units(stream("main10"));
    assert!(matches!(
        decoder(1, false).submit(units[1]),
        Err(PixelForgeError::InvalidInput(_))
    ));
}

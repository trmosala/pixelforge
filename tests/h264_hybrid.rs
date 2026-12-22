//! The entropy half of the hybrid H.264 decoder on real x264 streams.
//! `tests/data/h264_hybrid` has the streams that reach beyond 8-bit 4:2:0, with the script
//! that makes them, and `symbols.txt` is what the shader of the entropy spike reads from each
//! picture.

use pixelforge::{
    PixelForgeError,
    decoder::h264_hybrid::{EntropyDecoder, MacroblockKind, Picture, access_units},
};
use std::num::NonZeroUsize;

macro_rules! streams {
    ($($path:literal),* $(,)?) => {
        &[$(($path, include_bytes!(concat!("data/", $path, ".264")))),*]
    };
}

const STREAMS: &[(&str, &[u8])] = streams![
    "base",
    "bframes",
    "bpyramid",
    "bstrict",
    "multislice",
    "novui",
    "novui_poc2",
    "zerolatency",
    "h264_hybrid/high10_420_cabac_idc2",
    "h264_hybrid/high422_10_cabac",
    "h264_hybrid/high422_10_cavlc_slices",
    "h264_hybrid/high422_10_intra_cabac",
    "h264_hybrid/high422_10_intra_cavlc",
    "h264_hybrid/high444_10_cabac",
    "h264_hybrid/high444_cavlc",
    "h264_hybrid/high_mono_cabac",
    "h264_hybrid/high_mono_cavlc",
    "h264_hybrid/pcm_cabac",
    "h264_hybrid/pcm_422_10_cavlc",
    "h264_hybrid/pcm_444_10_cabac",
];

fn stream(name: &str) -> &'static [u8] {
    STREAMS.iter().find(|s| s.0 == name).expect("a stream").1
}

fn decoder(checked: bool) -> EntropyDecoder {
    EntropyDecoder::new(NonZeroUsize::new(4).unwrap(), checked).expect("threads")
}

fn line(picture: &Picture) -> String {
    let (checksum, symbols) = picture.checksum();
    let slices = picture.slices.len();
    let macroblocks: usize = picture.slices.iter().map(|s| s.macroblocks.len()).sum();
    format!("{slices} {macroblocks} {checksum:08x} {symbols}")
}

#[test]
fn every_picture_has_the_spikes_symbols() {
    let expected = include_str!("data/h264_hybrid/symbols.txt");
    for &(name, stream) in STREAMS {
        let short = name.rsplit('/').next().unwrap();
        let expected: Vec<&str> = expected
            .lines()
            .skip_while(|l| *l != format!("[{short}]"))
            .skip(1)
            .take_while(|l| !l.starts_with('['))
            .collect();
        let (mut checked, mut plain) = (decoder(true), decoder(false));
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
            for (a, b) in picture.slices.iter().zip(&same.slices) {
                assert_eq!(a.macroblocks, b.macroblocks, "{name}, picture {i}");
                assert_eq!(a.coefficients, b.coefficients, "{name}, picture {i}");
            }
            plain.recycle(same);
        }
        assert!(checked.receive().is_none(), "{name}");
    }
}

#[test]
fn every_coefficient_belongs_to_its_macroblock() {
    let mut pcm = 0;
    for &(name, stream) in STREAMS {
        let mut decoder = decoder(false);
        for unit in access_units(stream) {
            decoder.submit(unit).unwrap();
            let picture = decoder.receive().unwrap().unwrap();
            for slice in &picture.slices {
                let mut next = 0;
                for m in &slice.macroblocks {
                    assert_eq!(m.first_coefficient, next, "{name}");
                    next += u32::from(m.coefficients);
                    let own = &slice.coefficients[m.first_coefficient as usize..next as usize];
                    // No place is written twice.
                    let mut seen = [0u64; 16];
                    for word in own {
                        let place = (word & 1023) as usize;
                        assert!(place < 768 && seen[place / 64] >> (place % 64) & 1 == 0);
                        seen[place / 64] |= 1 << (place % 64);
                    }
                    pcm += usize::from(m.kind == MacroblockKind::Pcm);
                }
                assert_eq!(next as usize, slice.coefficients.len(), "{name}");
            }
        }
    }
    assert!(pcm > 0);
}

/// Parse `unit` as the second picture of a stream that starts with `first`.
fn second(first: &[u8], unit: &[u8]) -> Result<String, PixelForgeError> {
    let mut decoder = decoder(true);
    decoder.submit(first)?;
    decoder.submit(unit)?;
    decoder.receive().unwrap()?;
    decoder.receive().unwrap().map(|p| line(&p))
}

#[test]
fn damaged_slices_are_reported() {
    for (name, least) in [
        ("h264_hybrid/high422_10_cabac", 44),
        ("h264_hybrid/high444_cavlc", 12),
    ] {
        let units = access_units(stream(name));
        let intact = second(units[0], units[1]).unwrap();
        // A bit flipped in the slice data of the second picture, which is one slice. The
        // first hundred bytes hold the header.
        let mut errors = 0;
        for step in 0..48 {
            let mut damaged = units[1].to_vec();
            let at = 100 + step * (damaged.len() - 104) / 48;
            damaged[at] ^= 1 << (step % 8);
            match second(units[0], &damaged) {
                Err(PixelForgeError::InvalidInput(_)) => errors += 1,
                // A CAVLC slice can take a flip as another level or run, and then parses
                // as another picture.
                Ok(parsed) => assert_ne!(parsed, intact, "{name}"),
                Err(other) => panic!("{name}: {other}"),
            }
        }
        assert!(errors >= least, "{name}: {errors} of 48 flips are errors");
        // A slice cut short, and one with bytes of another slice appended.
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
    let units = access_units(stream("h264_hybrid/high422_10_cavlc_slices"));
    let mut decoder = decoder(true);
    decoder.submit(units[0]).unwrap();
    // Without its last slice.
    let last = units[1].windows(3).rposition(|w| w == [0, 0, 1]).unwrap();
    decoder.submit(&units[1][..last]).unwrap();
    assert!(decoder.submit(&[0, 0, 1, 9, 0xf0]).is_err());
    // A picture that takes motion from the failed one fails too; an IDR picture does not.
    decoder.submit(units[2]).unwrap();
    decoder.submit(units[0]).unwrap();
    assert!(decoder.receive().unwrap().is_ok());
    assert!(matches!(
        decoder.receive().unwrap(),
        Err(PixelForgeError::InvalidInput(_))
    ));
    assert!(decoder.receive().unwrap().is_err());
    assert!(decoder.receive().unwrap().is_ok());
    assert!(decoder.receive().is_none());
}

#[test]
fn slices_out_of_order_are_refused_at_submission() {
    let unit = access_units(stream("h264_hybrid/high422_10_intra_cabac"))[0];
    let starts: Vec<usize> = (0..unit.len() - 3)
        .filter(|&i| unit[i..].starts_with(&[0, 0, 1]) && matches!(unit[i + 3] & 31, 1 | 5))
        .collect();
    assert_eq!(starts.len(), 2);
    let (head, first, second) = (
        &unit[..starts[0]],
        &unit[starts[0]..starts[1]],
        &unit[starts[1]..],
    );
    for slices in [&[second, first][..], &[first, first], &[second]] {
        let picture = [&[head], slices].concat().concat();
        assert!(matches!(
            decoder(false).submit(&picture),
            Err(PixelForgeError::InvalidInput(_))
        ));
    }
}

#[test]
fn a_reset_drops_what_is_queued_and_keeps_the_parameter_sets() {
    let units = access_units(stream("base"));
    let mut decoder = decoder(true);
    decoder.submit(units[0]).unwrap();
    let first = line(&decoder.receive().unwrap().unwrap());
    for unit in &units {
        decoder.submit(unit).unwrap();
    }
    decoder.reset();
    assert_eq!(decoder.pending(), 0);
    assert!(decoder.receive().is_none());
    // The references went with the queue: a picture that is not IDR is refused.
    assert!(matches!(
        decoder.submit(units[1]),
        Err(PixelForgeError::Unsupported(_))
    ));
    // The next pictures are the ones submitted after the reset, whole.
    decoder.submit(units[0]).unwrap();
    decoder.submit(units[1]).unwrap();
    assert_eq!(line(&decoder.receive().unwrap().unwrap()), first);
    let after = line(&decoder.receive().unwrap().unwrap());
    assert_eq!(after, second(units[0], units[1]).unwrap());
    assert_ne!(after, first);
}

#[test]
fn fields_and_a_missing_parameter_set_are_refused_at_submission() {
    let interlaced = access_units(include_bytes!("data/h264_hybrid/interlaced.264"));
    assert!(matches!(
        decoder(false).submit(interlaced[0]),
        Err(PixelForgeError::Unsupported(_))
    ));
    let units = access_units(stream("base"));
    assert!(matches!(
        decoder(false).submit(units[1]),
        Err(PixelForgeError::InvalidInput(_))
    ));
}

#[test]
fn a_sequence_changes_only_at_an_idr_picture() {
    let a = access_units(stream("h264_hybrid/high422_10_cabac"));
    let b = access_units(stream("h264_hybrid/high444_10_cabac"));
    // The 4:4:4 stream's parameter sets with its second picture, after the 4:2:2 IDR picture.
    let idr = b[0]
        .windows(4)
        .position(|w| w[..3] == [0, 0, 1] && w[3] & 31 == 5)
        .expect("an IDR slice");
    let unit = [&b[0][..idr], b[1]].concat();
    let mut decoder = decoder(false);
    decoder.submit(a[0]).unwrap();
    let error = decoder.submit(&unit).unwrap_err();
    assert!(error.to_string().contains("without an IDR"), "{error}");
}

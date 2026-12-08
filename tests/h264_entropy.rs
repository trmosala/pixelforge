//! The H.264 entropy parser on real x264 streams: every slice must parse to its last bit
//! and every picture's slices must hold exactly its macroblocks. `tests/data/h264_entropy`
//! has the streams that reach beyond 8-bit 4:2:0, with the script that makes them.

use pixelforge::{
    PixelForgeError, VideoContextBuilder,
    decoder::h264_entropy::{EntropyParser, access_units},
};

macro_rules! streams {
    ($(($path:literal, $pictures:literal, $slices:literal, $macroblocks:literal)),* $(,)?) => {
        &[$(($path, include_bytes!(concat!("data/", $path, ".264")), $pictures, $slices, $macroblocks)),*]
    };
}

/// Name, stream, pictures, slices and macroblocks in each picture.
const STREAMS: &[(&str, &[u8], usize, u32, u32)] = streams![
    ("base", 30, 1, 300),
    ("bframes", 30, 1, 300),
    ("bpyramid", 30, 1, 300),
    ("bstrict", 30, 1, 300),
    ("multislice", 30, 4, 300),
    ("novui", 30, 1, 300),
    ("novui_poc2", 30, 1, 300),
    ("zerolatency", 30, 1, 300),
    ("h264_entropy/high10_420_cabac_idc2", 12, 1, 300),
    ("h264_entropy/high422_10_cabac", 8, 1, 300),
    ("h264_entropy/high422_10_cavlc_slices", 8, 3, 300),
    ("h264_entropy/high422_10_intra_cabac", 2, 2, 99),
    ("h264_entropy/high422_10_intra_cavlc", 2, 1, 99),
    ("h264_entropy/high444_10_cabac", 10, 1, 300),
    ("h264_entropy/high444_cavlc", 10, 1, 300),
    ("h264_entropy/high_mono_cabac", 8, 1, 300),
    ("h264_entropy/high_mono_cavlc", 8, 1, 300),
    ("h264_entropy/pcm_cabac", 3, 1, 24),
    ("h264_entropy/pcm_422_10_cavlc", 3, 1, 24),
    ("h264_entropy/pcm_444_10_cabac", 3, 1, 24),
];

fn parser() -> EntropyParser {
    let context = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()
        .expect("a Vulkan device");
    EntropyParser::new(context).expect("the entropy pipeline")
}

#[test]
#[ignore = "needs a Vulkan device"]
fn every_slice_parses_to_its_last_bit() {
    let mut parser = parser();
    for &(name, stream, pictures, slices, macroblocks) in STREAMS {
        let units = access_units(stream);
        assert_eq!(units.len(), pictures, "{name}");
        // One dispatch for the whole clip, then one per picture: the same pictures either way.
        parser.submit(&units).unwrap();
        let together = parser.receive().unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut alone = Vec::new();
        for unit in &units {
            parser.submit(&[unit]).unwrap();
            alone.extend(parser.receive().unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        assert_eq!(together, alone, "{name}");
        for picture in &together {
            assert_eq!(
                (picture.slices, picture.macroblocks),
                (slices, macroblocks),
                "{name}"
            );
            assert!(picture.symbols > 0, "{name}");
        }
        assert!(together[0].key, "{name}");
    }
}

#[test]
#[ignore = "needs a Vulkan device"]
fn damaged_slices_are_reported() {
    let mut parser = parser();
    for (name, least) in [
        ("h264_entropy/high422_10_cabac", 44),
        ("h264_entropy/high444_cavlc", 12),
    ] {
        let stream = STREAMS.iter().find(|s| s.0 == name).unwrap().1;
        let units = access_units(stream);
        let intact = {
            parser.submit(&units).unwrap();
            parser.receive().unwrap()
        };
        // A bit flipped in the slice data of the second picture, which is one slice: the
        // parser returns an error or another picture, and always returns. The first
        // hundred bytes hold the header, which the host reads.
        let (mut errors, mut same) = (0, 0);
        for step in 0..48 {
            let mut damaged = units[1].to_vec();
            let at = 100 + step * (damaged.len() - 104) / 48;
            damaged[at] ^= 1 << (step % 8);
            let mut pictures = units.clone();
            pictures[1] = &damaged;
            parser.submit(&pictures).unwrap();
            match parser.receive() {
                Err(PixelForgeError::InvalidInput(_)) => errors += 1,
                Ok(parsed) => same += usize::from(parsed == intact),
                Err(other) => panic!("{name}: {other}"),
            }
        }
        // An arithmetic coded slice has no slack: a flip derails it, and it cannot end on
        // its stop bit. A CAVLC slice can absorb one as another level or run, and then
        // parses as another picture, never as the same one.
        println!("{name}: {errors} of 48 flips are errors");
        assert!(
            errors >= least && same == 0,
            "{name}: {errors} errors, {same} unchanged"
        );
        // A slice cut short, and one with bytes of another slice appended.
        let short = &units[1][..units[1].len() - 9];
        parser.submit(&[units[0], short]).unwrap();
        assert!(
            matches!(parser.receive(), Err(PixelForgeError::InvalidInput(_))),
            "{name}"
        );
        let long = [units[1], &units[2][units[2].len() - 9..]].concat();
        parser.submit(&[units[0], &long]).unwrap();
        assert!(
            matches!(parser.receive(), Err(PixelForgeError::InvalidInput(_))),
            "{name}"
        );
    }
}

#[test]
#[ignore = "needs a Vulkan device"]
fn fields_are_refused_before_any_gpu_work() {
    let units = access_units(include_bytes!("data/h264_entropy/interlaced.264"));
    assert!(matches!(
        parser().submit(&units),
        Err(PixelForgeError::Unsupported(_))
    ));
}

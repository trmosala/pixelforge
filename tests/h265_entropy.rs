//! The H.265 entropy parser on real streams: every substream must parse to its last bit,
//! every picture's slices must hold exactly its coding tree blocks, and the coefficients must
//! add up to what FFmpeg parses. `tests/data/h265_entropy` has the streams with wavefront
//! rows and the script that makes them.

use pixelforge::{
    PixelForgeError, VideoContextBuilder,
    decoder::h265_entropy::{EntropyParser, access_units},
};

macro_rules! streams {
    ($(($path:literal, $pictures:literal, $slices:literal, $blocks:literal, $sum:literal)),* $(,)?) => {
        &[$(($path, include_bytes!(concat!("data/", $path, ".265")), $pictures, $slices, $blocks, $sum)),*]
    };
}

/// Name, stream, pictures, substreams and coding tree blocks in each picture, and the sum of
/// `ParsedPicture::coefficients` over the clip. The sums come from FFmpeg 946fcce07b, patched
/// to add up the same hash of each coefficient it parses, not from this parser.
type Stream = (&'static str, &'static [u8], usize, u32, u32, u32);
const STREAMS: &[Stream] = streams![
    ("h265_entropy/wpp_422_10", 8, 4, 28, 0xbb54_587e),
    ("h265_entropy/nowpp_422_10", 8, 1, 28, 0x303c_c4e6),
    (
        "h265_entropy/wpp_422_10_ctu16_slices",
        6,
        15,
        390,
        0x9547_5880
    ),
    ("h265_entropy/wpp_422_10_intra", 2, 4, 28, 0xab10_3397),
    ("h265_entropy/tools_422_10", 6, 8, 104, 0x4f46_727c),
    ("h265_entropy/lossless_422_10", 2, 2, 8, 0xfb56_6037),
    ("h265_entropy/wpp_420", 6, 4, 28, 0x4263_c159),
    ("h265_entropy/mono", 4, 4, 28, 0x625c_cb6c),
    ("slices", 20, 3, 9, 0xf95d_b530),
    ("main10", 20, 3, 9, 0xc0c7_4ed9),
    ("nvenc", 20, 1, 30, 0x08ab_8a53),
    ("scaling", 10, 3, 9, 0xb909_4cfa),
    ("rext422_10", 30, 3, 9, 0x16db_afc1),
    ("rext420_12", 30, 3, 9, 0x100e_4ea5),
    ("temporal", 20, 3, 9, 0x9f11_fe5d),
    ("opengop", 30, 3, 9, 0x2d71_a1bf),
    ("closedgop", 30, 1, 9, 0x3a52_cb39),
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
fn every_substream_parses_to_its_last_bit() {
    let mut parser = parser();
    for &(name, stream, pictures, slices, blocks, sum) in STREAMS {
        let units = access_units(stream);
        assert_eq!(units.len(), pictures, "{name}");
        // The whole clip in one submission, then a picture at a time: the same either way.
        parser.submit(&units).unwrap();
        let together = parser.receive().unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut alone = Vec::new();
        for unit in &units {
            parser.submit(&[unit]).unwrap();
            alone.extend(parser.receive().unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        assert_eq!(together, alone, "{name}");
        for picture in &together {
            assert_eq!((picture.slices, picture.blocks), (slices, blocks), "{name}");
            assert!(picture.symbols > 0, "{name}");
        }
        assert!(together[0].key, "{name}");
        let found = together
            .iter()
            .fold(0u32, |sum, p| sum.wrapping_add(p.coefficients));
        assert_eq!(found, sum, "{name}: FFmpeg's coefficients");
    }
}

#[test]
#[ignore = "needs a Vulkan device"]
fn damaged_slices_are_reported() {
    let mut parser = parser();
    for name in ["h265_entropy/wpp_422_10", "h265_entropy/nowpp_422_10"] {
        let stream = STREAMS.iter().find(|s| s.0 == name).unwrap().1;
        let units = access_units(stream);
        parser.submit(&units).unwrap();
        let intact = parser.receive().unwrap();
        // A bit flipped in the slice data of the second picture. The parser returns an error
        // or another picture, and always returns: a row that fails lets the rows below go on.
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
        println!("{name}: {errors} of 48 flips are errors, {same} parse as before");
        assert!(
            errors >= 44 && same == 0,
            "{name}: {errors} errors, {same} unchanged"
        );
        // A slice cut short, and one with bytes of another slice appended.
        let short = &units[1][..units[1].len() - 9];
        let long = [units[1], &units[2][units[2].len() - 9..]].concat();
        for damaged in [short, &long] {
            let result = parser
                .submit(&[units[0], damaged])
                .and_then(|()| parser.receive());
            assert!(
                matches!(result, Err(PixelForgeError::InvalidInput(_))),
                "{name}"
            );
        }
    }
}

#[test]
#[ignore = "needs a Vulkan device"]
fn full_chroma_is_refused_before_any_gpu_work() {
    let units = access_units(include_bytes!("data/rext444_10.265"));
    assert!(matches!(
        parser().submit(&units),
        Err(PixelForgeError::Unsupported(_))
    ));
}

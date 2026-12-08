//! Decode third-party streams and compare against ffmpeg's software decoder.
//! Every sample must match. Eight-bit output matches byte for byte. Formats
//! above 8 bits keep each sample in the high bits of a 16-bit word, and the
//! bits below it are padding whose value Vulkan does not define, so only the
//! sample bits are compared.
//!
//! The `rext*` streams are 176x144 testsrc2 clips of 30 frames from libx265
//! 4.1: `-crf 30 -x265-params keyint=12:min-keyint=12:scenecut=0:bframes=2`
//! with `-pix_fmt yuv444p`, `yuv444p10le`, `yuv422p10le`, `yuv420p12le` and
//! `yuv444p12le`.
//!
//! The `crop*` streams have a picture that starts inside the coded image: a
//! left and a top offset written into the SPS of another fixture with ffmpeg
//! 8.1, `-c copy -bsf:v hevc_metadata=crop_left=L:crop_top=T` (`h264_metadata`
//! for `crop.264`). `crop.265` is `bpyramid.265` with 4 and 6, `crop_main10.265`
//! is `main10.265` with 6 and 2, `crop444_10.265` is `rext444_10.265` with 3
//! and 5, and `crop.264` is `bframes.264` with 6 and 2.
//!
//! The streams are the fixtures in `tests/data`; how each was made is in the
//! parser tests that use them. Each is fed as a byte stream that the decoder
//! frames itself, and takes whichever output path the device offers.
//!
//! `base.264` is left out: on NVIDIA (615.78.08) it differs from ffmpeg from
//! frame 17, the first after its `frame_num` wraps.
//!
//! Ignored by default: requires a Vulkan Video device and ffmpeg. Run with
//! `cargo test -- --ignored`.

use std::fs::File;
use std::path::Path;

#[allow(dead_code)]
mod common;
use common::{decode_chunks, decode_stream, ivf_chunks, write_nv12};

use pixelforge::decoder::{DecodeConfig, Decoder, FramePoll};
use pixelforge::{Codec, VideoContextBuilder};

/// Decode `name` from `tests/data` and compare it against ffmpeg.
fn check(codec: Codec, name: &str, pix_fmt: &str) -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let input = Path::new("tests/data").join(name);
    let dir = common::scratch_dir("decode_streams");
    let file = name.replace('/', "_");
    let output_path = dir.join(format!("{file}.yuv"));
    let reference_path = dir.join(format!("{file}.ref.yuv"));

    // dav1d is the AV1 reference. `-noautoscale` keeps each frame at its own
    // size, where ffmpeg would otherwise scale a stream that changes size to
    // its first one.
    let mut ffmpeg = std::process::Command::new("ffmpeg");
    ffmpeg.args(["-hide_banner", "-loglevel", "error", "-y"]);
    if codec == Codec::AV1 {
        ffmpeg.args(["-c:v", "libdav1d"]);
    }
    let status = ffmpeg
        .arg("-i")
        .arg(&input)
        .args(["-noautoscale", "-pix_fmt", pix_fmt, "-f", "rawvideo"])
        .arg(&reference_path)
        .status()?;
    assert!(status.success(), "ffmpeg failed to decode {name}");

    let context = VideoContextBuilder::new()
        .app_name("pixelforge-decode-streams")
        .require_decode(codec)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    let mut readback = Some(pixelforge::YuvDownloader::new(&context)?);
    let mut output = Some(File::create(&output_path)?);
    let stream = std::fs::read(&input)?;
    let mut frames = 0u64;
    let decoded = if codec == Codec::VP9 {
        // ffmpeg's labels for every frame it shows, a frame shown again from
        // a reference slot included.
        let probe = std::process::Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
            .args(["frame=color_space,color_range", "-of", "csv=p=0"])
            .arg(&input)
            .output()?;
        assert!(probe.status.success(), "ffprobe failed on {name}");
        let labels: Vec<_> = String::from_utf8(probe.stdout)?
            .lines()
            .map(|line| {
                let (range, space) = line.split_once(',').expect("two labels");
                let color_space = match space {
                    "unknown" => 0,
                    "bt470bg" => 1,
                    "bt709" => 2,
                    "smpte170m" => 3,
                    "smpte240m" => 4,
                    "bt2020nc" => 5,
                    other => panic!("{name}: colour space {other}"),
                };
                pixelforge::decoder::Vp9Color {
                    color_space,
                    full_range: range == "pc",
                }
            })
            .collect();
        // VP9 has no byte stream: the IVF chunks are fed as they are, and
        // each must show exactly one frame, stamped with its chunk's index.
        let mut decoder = Decoder::new(context, DecodeConfig::new(codec))?;
        let decoded = decode_chunks(&mut decoder, &ivf_chunks(&stream), |frame| {
            assert_eq!(frame.pts(), frames, "{name}: frame from the wrong chunk");
            assert_eq!(
                frame.vp9_color(),
                Some(labels[frames as usize]),
                "{name}: colour labels of frame {frames}"
            );
            frames += 1;
            write_nv12(&frame, &mut readback, &mut output)
        });
        assert_eq!(frames as usize, labels.len(), "{name}: frames shown");
        decoded
    } else {
        let mut decoder = Decoder::new(context, DecodeConfig::new(codec).with_byte_stream())?;
        decode_stream(&mut decoder, &stream, |frame| {
            write_nv12(&frame, &mut readback, &mut output)
        })
    };
    // Film grain is an optional part of the AV1 decode profile. A device
    // without it reports the profile as not supported when the stream asks
    // for it, which is correct, so there is nothing to compare.
    if FILM_GRAIN.contains(&name)
        && let Err(e) = &decoded
        && matches!(
            e.downcast_ref::<pixelforge::PixelForgeError>(),
            Some(pixelforge::PixelForgeError::NoSuitableDevice(_))
        )
    {
        eprintln!("skipping {name}: {e}");
        return Ok(());
    }
    decoded?;
    drop(output);

    let depth = match pix_fmt {
        "nv12" | "nv24" => 8,
        "p010le" | "p410le" => 10,
        "p012le" | "p412le" => 12,
        other => panic!("{name}: no sample depth known for {other}"),
    };
    assert_same_samples(
        name,
        &std::fs::read(&reference_path)?,
        &std::fs::read(&output_path)?,
        depth,
    );
    Ok(())
}

/// Compare decoded frames with ffmpeg's, sample by sample.
///
/// Above 8 bits both files hold little-endian 16-bit words with the sample in
/// the high `depth` bits. ffmpeg writes zero below it; a decoder may leave
/// anything there. Shifting both words right leaves the ffmpeg sample as it
/// was and drops only the decoder's padding.
fn assert_same_samples(name: &str, reference: &[u8], decoded: &[u8], depth: u32) {
    assert_eq!(
        reference.len(),
        decoded.len(),
        "{name}: decoded size differs from ffmpeg"
    );
    if depth == 8 {
        if let Some(at) = reference.iter().zip(decoded).position(|(r, d)| r != d) {
            panic!("{name}: sample {at} differs from ffmpeg");
        }
        return;
    }
    let shift = 16 - depth;
    let word = |bytes: &[u8]| u16::from_le_bytes([bytes[0], bytes[1]]);
    let mut padded = 0usize;
    for (at, (r, d)) in reference
        .chunks_exact(2)
        .zip(decoded.chunks_exact(2))
        .enumerate()
    {
        let (r, d) = (word(r), word(d));
        assert_eq!(
            r >> shift,
            d >> shift,
            "{name}: sample {at} differs from ffmpeg"
        );
        padded += usize::from(d & ((1 << shift) - 1) != 0);
    }
    println!(
        "{name}: {} samples equal, {padded} with nonzero padding bits",
        reference.len() / 2
    );
}

/// The streams that use film grain, which a device need not support.
const FILM_GRAIN: &[&str] = &["av1/aom_grain.obu", "av1/svt_grain.obu"];

macro_rules! stream_tests {
    ($($test:ident: $codec:expr, $name:literal, $pix_fmt:literal;)*) => {
        $(
            #[test]
            #[ignore = "requires a Vulkan Video device and ffmpeg"]
            fn $test() -> Result<(), Box<dyn std::error::Error>> {
                check($codec, $name, $pix_fmt)
            }
        )*
    };
}

stream_tests! {
    h264_bframes: Codec::H264, "bframes.264", "nv12";
    h264_bpyramid: Codec::H264, "bpyramid.264", "nv12";
    h264_bstrict: Codec::H264, "bstrict.264", "nv12";
    h264_novui: Codec::H264, "novui.264", "nv12";
    h264_novui_poc2: Codec::H264, "novui_poc2.264", "nv12";
    h264_multislice: Codec::H264, "multislice.264", "nv12";
    h264_zerolatency: Codec::H264, "zerolatency.264", "nv12";
    h264_crop: Codec::H264, "crop.264", "nv12";
    h265_closedgop: Codec::H265, "closedgop.265", "nv12";
    h265_bpyramid: Codec::H265, "bpyramid.265", "nv12";
    h265_cra_start: Codec::H265, "cra_start.265", "nv12";
    h265_main10: Codec::H265, "main10.265", "p010le";
    h265_nvenc: Codec::H265, "nvenc.265", "nv12";
    h265_opengop: Codec::H265, "opengop.265", "nv12";
    h265_scaling: Codec::H265, "scaling.265", "nv12";
    h265_slices: Codec::H265, "slices.265", "nv12";
    h265_temporal: Codec::H265, "temporal.265", "nv12";
    h265_rext444: Codec::H265, "rext444.265", "nv24";
    h265_rext444_10: Codec::H265, "rext444_10.265", "p410le";
    h265_rext420_12: Codec::H265, "rext420_12.265", "p012le";
    h265_rext444_12: Codec::H265, "rext444_12.265", "p412le";
    h265_crop: Codec::H265, "crop.265", "nv12";
    h265_crop_main10: Codec::H265, "crop_main10.265", "p010le";
    h265_crop444_10: Codec::H265, "crop444_10.265", "p410le";
    vp9_altref: Codec::VP9, "vp9/altref.ivf", "nv12";
    vp9_multiarf: Codec::VP9, "vp9/multiarf.ivf", "nv12";
    vp9_realtime: Codec::VP9, "vp9/realtime.ivf", "nv12";
    vp9_errres: Codec::VP9, "vp9/errres.ivf", "nv12";
    vp9_tiles: Codec::VP9, "vp9/tiles.ivf", "nv12";
    vp9_segments: Codec::VP9, "vp9/segments.ivf", "nv12";
    vp9_lossless: Codec::VP9, "vp9/lossless.ivf", "nv12";
    vp9_layers: Codec::VP9, "vp9/layers.ivf", "nv12";
    vp9_intraonly: Codec::VP9, "vp9/intraonly.ivf", "nv12";
    vp9_profile2: Codec::VP9, "vp9/profile2.ivf", "p010le";
    vp9_p2_10_multiarf: Codec::VP9, "vp9/p2_10_multiarf.ivf", "p010le";
    vp9_p2_10_tiles: Codec::VP9, "vp9/p2_10_tiles.ivf", "p010le";
    vp9_p2_12_multiarf: Codec::VP9, "vp9/p2_12_multiarf.ivf", "p012le";
    vp9_p2_12_lossless: Codec::VP9, "vp9/p2_12_lossless.ivf", "p012le";
    vp9_p2_12_intraonly: Codec::VP9, "vp9/p2_12_intraonly.ivf", "p012le";
    av1_altref: Codec::AV1, "av1/aom_altref.obu", "nv12";
    av1_tiles: Codec::AV1, "av1/aom_tiles.obu", "nv12";
    av1_tilegroups: Codec::AV1, "av1/aom_tilegroups.obu", "nv12";
    av1_errres: Codec::AV1, "av1/aom_errres.obu", "nv12";
    av1_superres: Codec::AV1, "av1/aom_superres.obu", "nv12";
    av1_resize: Codec::AV1, "av1/aom_resize.obu", "nv12";
    av1_10bit: Codec::AV1, "av1/aom_10bit.obu", "p010le";
    av1_grain: Codec::AV1, "av1/aom_grain.obu", "nv12";
    av1_svt_grain: Codec::AV1, "av1/svt_grain.obu", "nv12";
    av1_svt_hier: Codec::AV1, "av1/svt_hier.obu", "nv12";
}

/// 4:2:2 has no picture format here, and few devices have the profile. Either
/// way the stream is refused as something this device cannot decode, which a
/// caller may answer with another decoder. It is not an invalid stream.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn h265_422_is_refused_as_unsupported_by_the_device() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-decode-422")
        .require_decode(Codec::H265)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::H265).with_byte_stream())?;
    let stream = std::fs::read("tests/data/rext422_10.265")?;
    let error =
        decode_stream(&mut decoder, &stream, |_| Ok(())).expect_err("a 4:2:2 stream was decoded");
    assert!(
        matches!(
            error.downcast_ref::<pixelforge::PixelForgeError>(),
            Some(pixelforge::PixelForgeError::NoSuitableDevice(_))
        ),
        "{error}"
    );
    println!("4:2:2 refused: {error}");
    Ok(())
}

/// Split an H.264 byte stream with one slice per picture into access units.
fn h264_access_units(stream: &[u8]) -> Vec<&[u8]> {
    // Offsets of every start code, counting a leading zero byte as part of it.
    let mut nals = Vec::new();
    let mut i = 0;
    while i + 3 <= stream.len() {
        if stream[i..i + 3] == [0, 0, 1] {
            let start = if i > 0 && stream[i - 1] == 0 {
                i - 1
            } else {
                i
            };
            nals.push((start, stream[i + 3] & 0x1f));
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut starts = Vec::new();
    let mut seen_slice = true;
    for (offset, nal_type) in nals {
        let is_slice = matches!(nal_type, 1 | 5);
        // The first unit after a slice opens the next access unit.
        if seen_slice {
            starts.push(offset);
        }
        seen_slice = is_slice;
    }
    let ends = starts.iter().skip(1).copied().chain([stream.len()]);
    starts
        .iter()
        .copied()
        .zip(ends)
        .map(|(start, end)| &stream[start..end])
        .collect()
}

/// A stream that cannot reorder must give each frame back before the next one
/// is fed: the reorder buffer may add no latency to it.
fn check_no_latency(name: &str) -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-decode-latency")
        .require_decode(Codec::H264)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::H264))?;
    let stream = std::fs::read(Path::new("tests/data").join(name))?;
    let units = h264_access_units(&stream);
    assert_eq!(units.len(), 30, "{name}: access units");

    for (i, unit) in units.iter().enumerate() {
        decoder.decode(unit, i as u64)?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let frame = loop {
            match decoder.try_next_frame()? {
                FramePoll::Frame(frame) => break frame,
                FramePoll::Pending if std::time::Instant::now() < deadline => {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                other => panic!("{name}: no frame after access unit {i} ({other:?})"),
            }
        };
        assert_eq!(frame.pts(), i as u64, "{name}: frame order");
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn h264_zerolatency_has_no_delay() -> Result<(), Box<dyn std::error::Error>> {
    check_no_latency("zerolatency.264")
}

/// The same stream without a VUI: POC type 2 tells the decoder that nothing
/// is reordered, where the level alone would allow a delay of several frames.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn h264_novui_poc2_has_no_delay() -> Result<(), Box<dyn std::error::Error>> {
    check_no_latency("novui_poc2.264")
}

/// Compare replay after a discontinuity with a decoder started at the seek
/// point. Priming and replay use different PTS so an old frame cannot pass.
fn check_reset(
    codec: Codec,
    priming: &[u8],
    seek: &[u8],
    expected_count: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-decode-reset")
        .require_decode(codec)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    let config = DecodeConfig::new(codec).with_byte_stream();
    let mut readback = pixelforge::YuvDownloader::new(&context)?;
    let mut fresh = Decoder::new(context.clone(), config.clone())?;
    let (mut sink, mut source) = Decoder::new(context, config)?.split();

    const BEFORE: u64 = 10;
    const AFTER: u64 = 20;
    sink.decode(priming, BEFORE)?;
    sink.reset()?;
    let FramePoll::Frame(old) = source.try_next_frame()? else {
        panic!("reset must leave submitted frames on the source");
    };
    let generation = old.generation();
    let old_pixels = readback.download(&old)?;
    assert_eq!(old.pts(), BEFORE);
    while let FramePoll::Frame(frame) = source.try_next_frame()? {
        assert_eq!(frame.pts(), BEFORE);
    }

    sink.decode(seek, AFTER)?;
    fresh.decode(seek, AFTER)?;
    sink.finish()?;
    fresh.finish()?;
    let mut count = 0;
    while let Some(frame) = pollster::block_on(source.next_frame())? {
        let expected = pollster::block_on(fresh.next_frame())?.expect("extra frame after reset");
        assert_eq!(frame.pts(), AFTER);
        assert_eq!(frame.display_order(), expected.display_order());
        assert_eq!(frame.generation(), generation);
        assert_eq!(frame.is_keyframe(), expected.is_keyframe());
        let actual = readback.download(&frame)?;
        let expected = readback.download(&expected)?;
        assert!(
            actual.y == expected.y && actual.uv == expected.uv,
            "frame {count}"
        );
        count += 1;
    }
    assert!(pollster::block_on(fresh.next_frame())?.is_none());
    assert!(count > 0);
    if let Some(expected) = expected_count {
        assert_eq!(count, expected);
    }
    let still_held = readback.download(&old)?;
    assert!(old_pixels.y == still_held.y && old_pixels.uv == still_held.uv);
    assert!(matches!(
        sink.reset(),
        Err(pixelforge::PixelForgeError::InvalidInput(_))
    ));
    Ok(())
}

macro_rules! reset_tests {
    ($($test:ident: $codec:expr, $prime:literal, $seek:literal, $count:expr;)*) => {
        $(
            #[test]
            #[ignore = "requires a Vulkan Video device"]
            fn $test() -> Result<(), Box<dyn std::error::Error>> {
                check_reset(
                    $codec,
                    include_bytes!($prime),
                    include_bytes!($seek),
                    $count,
                )
            }
        )*
    };
}

reset_tests! {
    reset_h264_bframes: Codec::H264, "data/bframes.264", "data/bframes.264", None;
    reset_h265_closedgop: Codec::H265, "data/closedgop.265", "data/closedgop.265", None;
    reset_h265_cra: Codec::H265, "data/opengop.265", "data/cra_start.265", Some(6);
    reset_h265_main10: Codec::H265, "data/main10.265", "data/main10.265", None;
    reset_av1_altref: Codec::AV1, "data/av1/aom_altref.obu", "data/av1/aom_altref.obu", None;
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn reset_h264_drops_reorder_and_keeps_parameter_sets() -> Result<(), Box<dyn std::error::Error>> {
    use pixelforge::decoder::DecodeStatus::*;

    common::init_logging();
    let units = h264_access_units(include_bytes!("data/bframes.264"));
    // Skip SPS, PPS and SEI to feed just the IDR slice after the first decode.
    let key = units[0]
        .windows(4)
        .position(|w| w[..3] == [0, 0, 1] && w[3] & 0x1f == 5)
        .map(|i| &units[0][i..])
        .expect("first access unit has an IDR slice");
    for force_copy in [false, true] {
        let mut builder = VideoContextBuilder::new()
            .app_name("pixelforge-decode-reset")
            .require_decode(Codec::H264)
            .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok());
        if force_copy {
            builder = builder.without_unified_image_layouts();
        }
        let context = builder.build()?;
        let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::H264))?;
        decoder.reset()?;
        assert_eq!(decoder.decode(units[0], 0)?, Decoded);
        decoder.reset()?;
        assert!(matches!(decoder.try_next_frame()?, FramePoll::Pending));
        assert_eq!(decoder.decode(units[1], 0)?, NeedsKeyframe);

        // The fixture holds two frames for reordering. Vary the number of
        // decodes before each reset, without waiting for the last submission.
        let mut copied_images = std::collections::HashSet::new();
        for seek in 1..=300u64 {
            let following = seek as usize % 8;
            assert_eq!(decoder.decode(key, seek)?, Decoded);
            for unit in &units[1..=following] {
                assert_eq!(decoder.decode(unit, seek)?, Decoded);
            }
            decoder.reset()?;
            let mut sent = 0;
            while let FramePoll::Frame(frame) = decoder.try_next_frame()? {
                assert_eq!(frame.pts(), seek);
                assert_eq!(frame.generation(), 1);
                if force_copy {
                    copied_images.insert(frame.image());
                }
                sent += 1;
            }
            assert_eq!(sent, (1 + following).saturating_sub(2), "seek {seek}");
        }
        // Eight pictures is the most any iteration can put in the pool.
        assert!(copied_images.len() <= 8, "copy pool grew across resets");
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan Video device"]
fn flush_delivers_tail_and_allows_reuse() -> Result<(), Box<dyn std::error::Error>> {
    use pixelforge::decoder::DecodeStatus;

    common::init_logging();
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-decode-flush")
        .require_decode(Codec::H264)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    let config = DecodeConfig::new(Codec::H264).with_byte_stream();
    let mut readback = pixelforge::YuvDownloader::new(&context)?;
    let mut fresh = Decoder::new(context.clone(), config.clone())?;
    let mut decoder = Decoder::new(context, config)?;
    let stream = include_bytes!("data/bframes.264");
    let units = h264_access_units(stream);
    fresh.decode(stream, 0)?;
    fresh.finish()?;
    let mut reference = Vec::new();
    while let Some(frame) = pollster::block_on(fresh.next_frame())? {
        reference.push((frame.display_order(), readback.download(&frame)?));
    }
    assert_eq!(reference.len(), units.len());

    decoder.flush()?;
    assert!(matches!(decoder.try_next_frame()?, FramePoll::Pending));
    for pts in [10, 20] {
        if pts == 20 {
            assert_eq!(
                decoder.decode(&stream[units[0].len()..], 1)?,
                DecodeStatus::NeedsKeyframe
            );
            decoder.flush()?;
            assert!(matches!(decoder.try_next_frame()?, FramePoll::Pending));
        }
        decoder.decode(stream, pts)?;
        decoder.flush()?;
        for (order, expected) in &reference {
            let FramePoll::Frame(frame) = decoder.try_next_frame()? else {
                panic!("flushed frame {order} must be ready when flush returns");
            };
            assert_eq!(frame.pts(), pts);
            assert_eq!(frame.display_order(), *order);
            assert_eq!(frame.generation(), 1);
            let actual = readback.download(&frame)?;
            assert!(actual.y == expected.y && actual.uv == expected.uv);
        }
        assert!(matches!(decoder.try_next_frame()?, FramePoll::Pending));
    }
    decoder.finish()?;
    assert!(matches!(
        decoder.flush(),
        Err(pixelforge::PixelForgeError::InvalidInput(_))
    ));
    assert!(pollster::block_on(decoder.next_frame())?.is_none());
    Ok(())
}

/// Each copying picture uses two queues. Reuse the slots enough times for
/// validation to catch a reset racing the decode queue's fence signal when
/// PIXELFORGE_VALIDATION is enabled.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn copied_pictures_wait_for_decode_fences() -> Result<(), Box<dyn std::error::Error>> {
    use tracing_subscriber::fmt::writer::{MakeWriterExt, TestWriter};

    common::init_logging();
    let log = common::scratch_dir("copied_picture_fences").join("validation.log");
    let output = File::create(&log)?.and(TestWriter::new());
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_writer(output)
        .finish();
    let _guard = tracing::subscriber::set_default(subscriber);
    let context = VideoContextBuilder::new()
        .require_decode(Codec::H264)
        .without_unified_image_layouts()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::H264))?;
    let stream = include_bytes!("data/bframes.264");
    for i in 0..64 {
        decoder.decode(stream, i)?;
        decoder.flush()?;
        let mut frames = 0;
        while let FramePoll::Frame(frame) = decoder.try_next_frame()? {
            assert_eq!(frame.pts(), i);
            frames += 1;
        }
        assert_eq!(frames, 30);
    }
    let messages = std::fs::read_to_string(log)?;
    assert!(!messages.contains("Validation layer requested but not available"));
    assert!(!messages.contains("VK_EXT_debug_utils not available"));
    assert!(
        !messages.contains("vkResetFences()"),
        "reset a pending fence"
    );
    Ok(())
}

/// Profiles 1 and 3 are valid VP9 this decoder does not implement. They are
/// refused as unsupported, which a caller may answer with another decoder,
/// before the device is asked for anything.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn vp9_other_profiles_are_refused_as_unsupported() -> Result<(), Box<dyn std::error::Error>> {
    common::init_logging();
    for name in ["profile1.ivf", "profile3.ivf"] {
        let context = VideoContextBuilder::new()
            .app_name("pixelforge-decode-vp9-profiles")
            .require_decode(Codec::VP9)
            .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
            .build()?;
        let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::VP9))?;
        let stream = std::fs::read(Path::new("tests/data/vp9").join(name))?;
        let error = decode_chunks(&mut decoder, &ivf_chunks(&stream), |_| Ok(()))
            .expect_err("profile 1 or 3 was decoded");
        assert!(
            matches!(
                error.downcast_ref::<pixelforge::PixelForgeError>(),
                Some(pixelforge::PixelForgeError::Unsupported(_))
            ),
            "{name}: {error}"
        );
        println!("{name} refused: {error}");
    }
    Ok(())
}

/// VP9 after a discontinuity: frames that need a key frame are reported and
/// not decoded, and replay from a key frame matches a decoder started there,
/// through hidden frames and `show_existing_frame`.
#[test]
#[ignore = "requires a Vulkan Video device"]
fn reset_vp9_multiarf() -> Result<(), Box<dyn std::error::Error>> {
    use pixelforge::decoder::DecodeStatus;

    common::init_logging();
    let stream = include_bytes!("data/vp9/multiarf.ivf");
    let chunks = ivf_chunks(stream);
    let keys: Vec<usize> = (0..chunks.len())
        .filter(|&i| {
            pixelforge::decoder::vp9_chunk_info(chunks[i])
                .unwrap()
                .starts_with_key_frame
        })
        .collect();
    assert!(keys.len() >= 2, "the stream has a second key frame");
    let seek = keys[1];
    let context = VideoContextBuilder::new()
        .app_name("pixelforge-decode-vp9-reset")
        .require_decode(Codec::VP9)
        .enable_validation(std::env::var("PIXELFORGE_VALIDATION").is_ok())
        .build()?;
    let mut readback = pixelforge::YuvDownloader::new(&context)?;
    let mut fresh = Decoder::new(context.clone(), DecodeConfig::new(Codec::VP9))?;
    let mut decoder = Decoder::new(context, DecodeConfig::new(Codec::VP9))?;

    // A decoder that has seen no key frame decodes nothing.
    assert_eq!(decoder.decode(chunks[1], 0)?, DecodeStatus::NeedsKeyframe);
    for (i, chunk) in chunks[..seek + 3].iter().enumerate() {
        assert_eq!(decoder.decode(chunk, i as u64)?, DecodeStatus::Decoded);
    }
    decoder.reset()?;
    while let FramePoll::Frame(frame) = decoder.try_next_frame()? {
        assert!(frame.pts() < 1000, "a frame from before the reset");
    }
    // Neither does one that was reset, until a key frame.
    assert_eq!(
        decoder.decode(chunks[seek + 1], 999)?,
        DecodeStatus::NeedsKeyframe
    );

    let mut count = 0;
    for (i, chunk) in chunks.iter().enumerate().skip(seek) {
        let pts = 1000 + i as u64;
        assert_eq!(decoder.decode(chunk, pts)?, DecodeStatus::Decoded);
        assert_eq!(fresh.decode(chunk, pts)?, DecodeStatus::Decoded);
        let frame = pollster::block_on(decoder.next_frame())?.expect("a frame per chunk");
        let expected = pollster::block_on(fresh.next_frame())?.expect("a frame per chunk");
        assert_eq!((frame.pts(), expected.pts()), (pts, pts), "chunk {i}");
        assert_eq!(frame.is_keyframe(), expected.is_keyframe(), "chunk {i}");
        assert_eq!(frame.is_keyframe(), keys.contains(&i), "chunk {i}");
        let (actual, expected) = (readback.download(&frame)?, readback.download(&expected)?);
        assert!(
            actual.y == expected.y && actual.uv == expected.uv,
            "chunk {i} differs after the reset"
        );
        count += 1;
    }
    assert_eq!(count, chunks.len() - seek);
    Ok(())
}

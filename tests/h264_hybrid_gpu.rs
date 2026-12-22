//! The hybrid H.264 decoder's reconstruction against FFmpeg's software decoder, sample for
//! sample: all-intra streams, then long-GOP ones.
#[allow(dead_code)]
mod common;

use pixelforge::{
    PixelForgeError, VideoContext, VideoContextBuilder,
    decoder::h264_hybrid::{EntropyDecoder, HybridDecoder, MacroblockKind, access_units},
};
use std::{num::NonZeroUsize, process::Command};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

const FOUR: NonZeroUsize = NonZeroUsize::new(4).unwrap();

fn context() -> TestResult<VideoContext> {
    common::init_logging();
    Ok(VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?)
}

fn ffmpeg(args: &[&str]) -> TestResult<Vec<u8>> {
    let out = Command::new("/usr/bin/ffmpeg")
        .args(["-nostdin", "-v", "error"])
        .args(args)
        .output()?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned().into());
    }
    Ok(out.stdout)
}

/// Name, source, pixel format, quantizer and x264 parameters. Between them: every cell's
/// layout and depth under both entropy coders, both transforms, flat, JVT and lopsided
/// scaling matrices, unequal chroma quantizers up to both ends, several slices, sizes that
/// are cropped, `pcm` pictures whose noisy left half x264 codes as I_PCM, `coarse` ones
/// where the right half has nearly the largest quantizer, and the deblocking filter off, on,
/// with offsets and within slices only.
const STREAMS: [(&str, &str, &str, &str, &str); 20] = [
    (
        "420-10-cabac",
        "322x202:12",
        "yuv420p10le",
        "20",
        "no-deblock=1",
    ),
    ("420-10-cavlc", "322x202:12", "yuv420p10le", "26", "cabac=0"),
    (
        "420-10-16x16",
        "320x240:0",
        "yuv420p10le",
        "40",
        "partitions=none:no-8x8dct=1:slices=4",
    ),
    ("422-8-cabac", "320x240:10", "yuv422p", "18", "slices=3"),
    (
        "422-8-cavlc",
        "320x240:10",
        "yuv422p",
        "34",
        "cabac=0:no-8x8dct=1",
    ),
    (
        "422-10-jvt",
        "354x290:10",
        "yuv422p10le",
        "22",
        "cqm=jvt:chroma-qp-offset=5",
    ),
    (
        "422-10-high-qp",
        "320x240:0",
        "yuv422p10le",
        "46",
        "chroma-qp-offset=-9",
    ),
    (
        "422-10-pcm",
        "96x64:100",
        "yuv422p10le",
        "6",
        "psy=0:cabac=0",
    ),
    ("444-10-cabac", "322x202:10", "yuv444p10le", "22", ""),
    (
        "444-10-cavlc",
        "322x202:10",
        "yuv444p10le",
        "28",
        "cabac=0:cqm4=8,11,14,17,20,23,26,29,32,35,38,41,44,10,13,16:cqm8=9,14,19,24,29,34,39,44,49,54,59,11,16,21,26,31,36,41,46,51,56,61,13,18,23,28,33,38,43,48,53,58,10,15,20,25,30,35,40,45,50,55,60,12,17,22,27,32,37,42,47,52,57,9,14,19,24,29,34,39,44,49,54,59",
    ),
    (
        "444-8-cabac",
        "320x240:10",
        "yuv444p",
        "30",
        "slices=5:cqm=jvt",
    ),
    (
        "444-8-pcm",
        "96x64:100",
        "yuv444p",
        "6",
        "psy=0:no-deblock=1",
    ),
    ("444-8-cavlc", "176x144:6", "yuv444p", "26", "cabac=0"),
    ("420-8-cabac", "176x144:6", "yuv420p", "24", ""),
    ("420-8-cavlc", "176x144:6", "yuv420p", "24", "cabac=0"),
    (
        "422-10-offsets",
        "322x202:10",
        "yuv422p10le",
        "44",
        "deblock=-2,4",
    ),
    (
        "444-8-offsets",
        "322x202:10",
        "yuv444p",
        "38",
        "deblock=3,-1:cabac=0",
    ),
    (
        "420-10-slices",
        "322x202:10",
        "yuv420p10le",
        "38",
        "slices=4:sliced-threads=1:threads=4",
    ),
    (
        "422-10-pcm-coarse",
        "96x64:100",
        "yuv422p10le",
        "50",
        "psy=0:aq-mode=1:aq-strength=0.01",
    ),
    (
        "444-10-pcm-coarse",
        "96x64:100",
        "yuv444p10le",
        "50",
        "psy=0:aq-mode=1:aq-strength=0.01:cabac=0",
    ),
];

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with libx264"]
fn matches_ffmpeg() -> TestResult {
    let mut decoder = HybridDecoder::new(context()?, FOUR, FOUR)?;
    // The kinds and modes the streams use: 4x4, 8x8, 16x16, chroma, then I_PCM.
    let mut seen = [0u32; 5];
    for (name, source, format, qp, params) in STREAMS {
        let (size, noise) = source.split_once(':').unwrap();
        let path =
            common::scratch_dir("h264-hybrid").join(format!("{name}-{}.264", std::process::id()));
        let path = path.to_str().ok_or("scratch path")?;
        // The coarse pictures have constant quality, whose region of interest is as fine as
        // it gets, and no noise in the four columns at their edge, for the filter to act on.
        let coarse = name.ends_with("coarse");
        let (rate, noisy, region) = match coarse {
            true => ("-crf", "iw/2-4", ",addroi=0:0:iw/2:ih:-1"),
            false => ("-qp", "iw/2", ""),
        };
        let source = match name.contains("pcm") {
            true => format!(
                "testsrc2=s={size}:r=30,split[a][b];[a]noise=alls={noise}:allf=t,crop={noisy}:ih:0:0[n];[b][n]overlay=0:0{region},format={format}"
            ),
            false => format!("testsrc2=s={size}:r=30,noise=alls={noise}:allf=t,format={format}"),
        };
        let params = format!("keyint=1:{params}");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &source,
            "-frames:v",
            "5",
            "-c:v",
            "libx264",
            "-preset",
            "slower",
            rate,
            qp,
            "-x264-params",
            params.trim_end_matches(':'),
            "-f",
            "h264",
            "-y",
            path,
        ])?;
        let reference = ffmpeg(&["-i", path, "-f", "rawvideo", "pipe:1"])?;
        let stream = std::fs::read(path)?;
        std::fs::remove_file(path)?;
        let units = access_units(&stream);
        assert_eq!(units.len(), 5, "{name}");

        let mut entropy = EntropyDecoder::new(FOUR, false)?;
        for unit in &units {
            entropy.submit(unit)?;
            let picture = entropy.receive().unwrap()?;
            for m in picture.slices.iter().flat_map(|s| &s.macroblocks) {
                let modes = m.intra_modes.iter().flat_map(|two| [two & 15, two >> 4]);
                match m.kind {
                    MacroblockKind::Intra4x4 => modes.for_each(|mode| seen[0] |= 1 << mode),
                    MacroblockKind::Intra8x8 => modes.for_each(|mode| seen[1] |= 1 << mode),
                    MacroblockKind::Intra16x16 => seen[2] |= 1 << m.intra_16x16_mode,
                    MacroblockKind::Pcm => seen[4] = 1,
                    MacroblockKind::Inter => panic!("{name}: an inter macroblock"),
                }
                seen[3] |= 1 << m.intra_chroma_mode;
            }
        }

        let mut codes = Vec::new();
        let mut tokens = Vec::new();
        for (unit, token) in units.iter().zip(100..) {
            decoder.decode(unit, token)?;
        }
        decoder.flush()?;
        while let Some((mut frame, token)) = decoder.try_next_frame()? {
            tokens.push(token);
            for plane in decoder.download(&mut frame)? {
                codes.extend(plane);
            }
        }
        assert_eq!(tokens, [100, 101, 102, 103, 104], "{name}");
        let reference: Vec<u16> = match format.ends_with("10le") {
            true => reference
                .chunks(2)
                .map(|two| u16::from_le_bytes([two[0], two[1]]))
                .collect(),
            false => reference.iter().map(|&code| code.into()).collect(),
        };
        assert_eq!(codes.len(), reference.len(), "{name}");
        let wrong = codes.iter().zip(&reference).filter(|(a, b)| a != b);
        assert_eq!(wrong.count(), 0, "{name}: samples that differ");
    }
    assert_eq!(seen, [0x1ff, 0x1ff, 15, 15, 1], "modes the streams use");
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn a_reset_keeps_frames_apart() -> TestResult {
    let intra = include_bytes!("data/h264_hybrid/high422_10_intra_cabac.264");
    let units = access_units(intra);
    let mut decoder = HybridDecoder::new(context()?, FOUR, NonZeroUsize::MIN)?;
    let decoded = |decoder: &mut HybridDecoder, unit| -> TestResult<_> {
        decoder.decode(unit, 7)?;
        decoder.flush()?;
        let (mut frame, token) = decoder.try_next_frame()?.ok_or("no frame")?;
        assert_eq!(token, 7);
        let planes = decoder.download(&mut frame)?;
        Ok((frame, planes))
    };
    let (mut held, first) = decoded(&mut decoder, units[0])?;
    // One in flight: the second decode waits for the first picture itself.
    for token in 0..6 {
        decoder.decode(units[1], token)?;
    }
    decoder.reset()?;
    assert!(decoder.try_next_frame()?.is_none());
    let (_, again) = decoded(&mut decoder, units[0])?;
    assert_eq!(first, again);
    // The frame held all along was not written again.
    assert_eq!(first, decoder.download(&mut held)?);

    // After a reset the references are gone, though the parameter sets are not: a P
    // picture needs an IDR picture first.
    let inter = access_units(include_bytes!("data/h264_hybrid/high422_10_cabac.264"));
    decoder.decode(inter[0], 0)?;
    decoder.reset()?;
    assert!(matches!(
        decoder.decode(inter[1], 1),
        Err(PixelForgeError::Unsupported(_))
    ));
    decoder.decode(inter[0], 0)?;
    decoder.decode(inter[1], 1)?;
    Ok(())
}

/// Name, source, pixel format and x264 parameters of the long-GOP streams made here.
/// Between them: P only, B pyramids, spatial and temporal direct, implicit and explicit
/// weighted P and B, duplicated references, every layout at 8 and 10 bits under both entropy
/// coders, sizes cropped at the right and bottom and one cropped at the left and top,
/// constrained intra prediction, several slices filtered within themselves, and the 4x4
/// transform alone.
const LONG_GOP: [(&str, &str, &str, &str); 12] = [
    ("420-8-p", "322x202:8", "yuv420p", "bframes=0:ref=3"),
    (
        "420-8-pyramid",
        "322x202:8",
        "yuv420p",
        "bframes=3:ref=3:direct=spatial",
    ),
    (
        "420-8-temporal",
        "322x202:8",
        "yuv420p",
        "bframes=3:ref=3:direct=temporal:cabac=0",
    ),
    (
        "420-8-weighted",
        "320x240:8",
        "yuv420p",
        "bframes=3:ref=4:weightp=2:weightb=1",
    ),
    (
        "420-10-weighted-p",
        "320x240:8",
        "yuv420p10le",
        "bframes=0:ref=3:weightp=2",
    ),
    (
        "422-10-pyramid",
        "322x202:8",
        "yuv422p10le",
        "bframes=3:ref=3",
    ),
    (
        "422-8-cavlc",
        "320x240:8",
        "yuv422p",
        "bframes=3:direct=temporal:weightb=1:cabac=0",
    ),
    (
        "444-8-temporal",
        "322x202:8",
        "yuv444p",
        "bframes=2:direct=temporal",
    ),
    (
        "444-10-cavlc",
        "320x240:8",
        "yuv444p10le",
        "bframes=2:cabac=0:no-8x8dct=1",
    ),
    (
        "422-10-crop",
        "180x150:8",
        "yuv422p10le",
        "bframes=3:weightb=1:crop-rect=6,4,2,10",
    ),
    (
        "420-10-constrained",
        "322x202:8",
        "yuv420p10le",
        "bframes=2:constrained-intra=1",
    ),
    (
        "422-8-slices",
        "320x240:8",
        "yuv422p",
        "bframes=3:slices=4:sliced-threads=1:threads=4",
    ),
];

/// The committed streams with P or B slices, and whether their samples have 10 bits: those
/// of the other tests and the ones `craft.py` rewrites for what x264 never writes.
const FIXTURES: [(&str, bool); 20] = [
    ("data/base.264", false),
    ("data/bframes.264", false),
    ("data/bpyramid.264", false),
    ("data/bstrict.264", false),
    ("data/crop.264", false),
    ("data/multislice.264", false),
    ("data/novui.264", false),
    ("data/novui_poc2.264", false),
    ("data/zerolatency.264", false),
    ("data/h264_hybrid/high422_10_cabac.264", true),
    ("data/h264_hybrid/high10_420_cabac_idc2.264", true),
    ("data/h264_hybrid/high422_10_cavlc_slices.264", true),
    ("data/h264_hybrid/high444_10_cabac.264", true),
    ("data/h264_hybrid/high444_cavlc.264", false),
    ("data/h264_hybrid/pcm_cabac.264", false),
    ("data/h264_hybrid/pcm_422_10_cavlc.264", true),
    ("data/h264_hybrid/pcm_444_10_cabac.264", true),
    ("data/h264_hybrid/inter_poc1_422_10_cabac.264", true),
    (
        "data/h264_hybrid/inter_poc_wrap_explicit_420_10_cavlc.264",
        true,
    ),
    ("data/h264_hybrid/inter_long_term_420_cabac.264", false),
];

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with libx264"]
fn long_gop_matches_ffmpeg() -> TestResult {
    let mut decoder = HybridDecoder::new(context()?, FOUR, FOUR)?;
    for (name, source, format, params) in LONG_GOP {
        let (size, noise) = source.split_once(':').unwrap();
        let path =
            common::scratch_dir("h264-hybrid").join(format!("{name}-{}.264", std::process::id()));
        let path = path.to_str().ok_or("scratch path")?;
        let source = format!("testsrc2=s={size}:r=30,noise=alls={noise}:allf=t,format={format}");
        ffmpeg(&[
            "-f",
            "lavfi",
            "-i",
            &source,
            "-frames:v",
            "20",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-qp",
            "26",
            "-x264-params",
            params,
            "-f",
            "h264",
            "-y",
            path,
        ])?;
        let result = matches(&mut decoder, name, path, format.ends_with("10le"));
        std::fs::remove_file(path)?;
        result?;
    }
    for (path, ten) in FIXTURES {
        let path = format!("{}/tests/{path}", env!("CARGO_MANIFEST_DIR"));
        matches(&mut decoder, &path, &path, ten)?;
    }
    Ok(())
}

/// Decodes the stream at `path` and compares every sample with FFmpeg's, in output order.
fn matches(decoder: &mut HybridDecoder, name: &str, path: &str, ten: bool) -> TestResult {
    let reference = ffmpeg(&["-i", path, "-f", "rawvideo", "pipe:1"])?;
    let stream = std::fs::read(path)?;
    let units = access_units(&stream);
    for (unit, token) in units.iter().zip(0..) {
        decoder.decode(unit, token)?;
    }
    decoder.flush()?;
    let (mut codes, mut tokens) = (Vec::new(), Vec::new());
    while let Some((mut frame, token)) = decoder.try_next_frame()? {
        tokens.push(token);
        for plane in decoder.download(&mut frame)? {
            codes.extend(plane);
        }
    }
    tokens.sort_unstable();
    assert!(tokens.iter().copied().eq(0..units.len() as u64), "{name}");
    let reference: Vec<u16> = match ten {
        true => reference
            .chunks(2)
            .map(|two| u16::from_le_bytes([two[0], two[1]]))
            .collect(),
        false => reference.iter().map(|&code| code.into()).collect(),
    };
    assert_eq!(codes.len(), reference.len(), "{name}");
    let wrong = codes.iter().zip(&reference).filter(|(a, b)| a != b);
    assert_eq!(wrong.count(), 0, "{name}: samples that differ");
    Ok(())
}

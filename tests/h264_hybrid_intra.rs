//! The hybrid H.264 decoder's intra reconstruction against FFmpeg's software decoder,
//! sample for sample. The deblocking filter is not there yet, so FFmpeg skips its own.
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
/// are cropped, and `pcm` pictures whose noisy left half x264 codes as I_PCM.
const STREAMS: [(&str, &str, &str, &str, &str); 15] = [
    ("420-10-cabac", "322x202:12", "yuv420p10le", "20", ""),
    ("420-10-cavlc", "322x202:12", "yuv420p10le", "26", "cabac=0"),
    (
        "420-10-16x16-filtered",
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
        "422-10-high-qp-filtered",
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
    ("444-8-pcm", "96x64:100", "yuv444p", "6", "psy=0"),
    ("444-8-cavlc", "176x144:6", "yuv444p", "26", "cabac=0"),
    ("420-8-cabac", "176x144:6", "yuv420p", "24", ""),
    ("420-8-cavlc", "176x144:6", "yuv420p", "24", "cabac=0"),
];

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with libx264"]
fn matches_ffmpeg_without_its_deblocking_filter() -> TestResult {
    let mut decoder = HybridDecoder::new(context()?, FOUR, FOUR)?;
    // The kinds and modes the streams use: 4x4, 8x8, 16x16, chroma, then I_PCM.
    let mut seen = [0u32; 5];
    for (name, source, format, qp, params) in STREAMS {
        let (size, noise) = source.split_once(':').unwrap();
        let path =
            common::scratch_dir("h264-hybrid").join(format!("{name}-{}.264", std::process::id()));
        let path = path.to_str().ok_or("scratch path")?;
        let source = match name.ends_with("pcm") {
            true => format!(
                "testsrc2=s={size}:r=30,split[a][b];[a]noise=alls={noise}:allf=t,crop=iw/2:ih:0:0[n];[b][n]overlay=0:0,format={format}"
            ),
            false => format!("testsrc2=s={size}:r=30,noise=alls={noise}:allf=t,format={format}"),
        };
        // Of a stream with the filter on, FFmpeg skips it.
        let off = u8::from(!name.ends_with("filtered"));
        let params = format!("keyint=1:no-deblock={off}:{params}");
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
            "-qp",
            qp,
            "-x264-params",
            params.trim_end_matches(':'),
            "-f",
            "h264",
            "-y",
            path,
        ])?;
        let reference = ffmpeg(&[
            "-skip_loop_filter",
            "all",
            "-i",
            path,
            "-f",
            "rawvideo",
            "pipe:1",
        ])?;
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
fn a_reset_keeps_frames_apart_and_p_slices_are_refused() -> TestResult {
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

    let inter = access_units(include_bytes!("data/h264_hybrid/high422_10_cabac.264"));
    decoder.decode(inter[0], 0)?;
    assert!(matches!(
        decoder.decode(inter[1], 1),
        Err(PixelForgeError::Unsupported(_))
    ));
    Ok(())
}

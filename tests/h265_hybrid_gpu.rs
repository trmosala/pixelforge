//! The hybrid H.265 decoder's reconstruction against FFmpeg's software decoder, sample for
//! sample: all-intra streams, with and without in-loop filters, then long-GOP ones.
#[allow(dead_code)]
mod common;

use pixelforge::{
    VideoContext, VideoContextBuilder,
    decoder::h265_hybrid::{EntropyDecoder, HybridDecoder, INTRA, access_units},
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

/// Name, size and noise, pixel format, quantizer and x265 parameters. Between them: both
/// layouts at every depth, coding tree blocks of 64, 32 and 16, sizes that are cropped,
/// slanted waves in every direction, smooth pictures with the largest transforms and the strong smoothing, scaling lists,
/// transform skip, lossless coding units, several slices, wavefronts, and quantizers up to
/// both ends. Those that start with @ have the in-loop filters on.
const STREAMS: [(&str, &str, &str, &str, &str); 27] = [
    ("422-10", "322x202:12", "yuv422p10le", "24", ""),
    (
        "422-10-smooth",
        "416x240:0",
        "yuv422p10le",
        "34",
        "strong-intra-smoothing=1",
    ),
    (
        "422-10-angles",
        "832x480:0",
        "yuv422p10le",
        "30",
        "ctu=32:rdpenalty=0:tu-intra-depth=1",
    ),
    (
        "422-10-coarse",
        "416x240:4",
        "yuv422p10le",
        "46",
        "strong-intra-smoothing=1",
    ),
    ("422-10-fine", "322x202:30", "yuv422p10le", "2", "tskip=1"),
    (
        "422-10-lists",
        "322x202:10",
        "yuv422p10le",
        "20",
        "scaling-list=default",
    ),
    (
        "422-10-ctu16",
        "322x202:10",
        "yuv422p10le",
        "28",
        "ctu=16:max-tu-size=16",
    ),
    (
        "422-10-slices",
        "416x240:10",
        "yuv422p10le",
        "28",
        "slices=3:ctu=32",
    ),
    ("422-8", "322x202:10", "yuv422p", "24", "tskip=1"),
    (
        "422-8-lossless",
        "322x202:4",
        "yuv422p",
        "20",
        "cu-lossless=1:rd=6",
    ),
    (
        "422-12",
        "322x202:10",
        "yuv422p12le",
        "22",
        "scaling-list=default",
    ),
    (
        "422-12-smooth",
        "416x240:0",
        "yuv422p12le",
        "36",
        "no-strong-intra-smoothing=1",
    ),
    ("420-8", "322x202:8", "yuv420p", "26", "tskip=1:ctu=32"),
    (
        "420-10",
        "322x202:8",
        "yuv420p10le",
        "20",
        "scaling-list=default",
    ),
    ("420-12", "416x240:2", "yuv420p12le", "38", "no-wpp=1"),
    ("422-10-filters", "416x240:6", "yuv422p10le", "32", "@"),
    (
        "422-10-offsets",
        "322x202:6",
        "yuv422p10le",
        "30",
        "@:deblock=3,-2:cbqpoffs=4:crqpoffs=-3",
    ),
    (
        "422-10-filters-ctu16",
        "322x202:8",
        "yuv422p10le",
        "36",
        "@:ctu=16:max-tu-size=16:slices=3",
    ),
    (
        "422-10-filters-coarse",
        "832x480:2",
        "yuv422p10le",
        "46",
        "@:deblock=-1,6",
    ),
    (
        "422-10-exempt",
        "322x202:4",
        "yuv422p10le",
        "38",
        "@:cu-lossless=1:rd=6",
    ),
    ("422-12-filters", "416x240:4", "yuv422p12le", "34", "@"),
    ("422-8-filters", "322x202:8", "yuv422p", "34", "@:ctu=32"),
    (
        "420-8-filters",
        "322x202:8",
        "yuv420p",
        "38",
        "@:cbqpoffs=6",
    ),
    (
        "420-10-filters",
        "832x480:2",
        "yuv420p10le",
        "42",
        "@:ctu=32",
    ),
    ("420-12-filters", "322x202:6", "yuv420p12le", "30", "@"),
    (
        "422-10-sao",
        "322x202:20",
        "yuv422p10le",
        "40",
        "@:no-deblock=1",
    ),
    (
        "422-10-deblock",
        "322x202:6",
        "yuv422p10le",
        "40",
        "@:no-sao=1",
    ),
];

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with libx265"]
fn matches_ffmpeg() -> TestResult {
    let mut decoder = HybridDecoder::new(context()?, FOUR, FOUR)?;
    // The modes by transform size, luma then chroma, and the 4x4 luma units with chroma.
    let mut seen = [[0u64; 6]; 2];
    let mut shared = 0;
    // Band and edge offsets with their class, for luma and chroma.
    let mut offsets = [[0u64; 3]; 2];
    for (name, source, format, qp, params) in STREAMS {
        let (size, noise) = source.split_once(':').unwrap();
        let path =
            common::scratch_dir("h265-hybrid").join(format!("{name}-{}.265", std::process::id()));
        let path = path.to_str().ok_or("scratch path")?;
        let source = match name.ends_with("angles") {
            // Another direction for each square of 64.
            true => format!(
                "color=s={size}:r=30,format={format},geq=lum='512+300*sin((X*cos((floor(X/64)+13*floor(Y/64)+N*5)*PI/53)+Y*sin((floor(X/64)+13*floor(Y/64)+N*5)*PI/53))/14)':cb=512:cr=512"
            ),
            false => {
                format!("testsrc2=s={size}:r=30,noise=alls={noise}:allf=t,format={format}")
            }
        };
        let params = match params.strip_prefix('@') {
            Some(params) => format!("sao=1:{}", params.trim_start_matches(':')),
            None => format!("no-deblock=1:no-sao=1:{params}"),
        };
        let params = format!("log-level=error:keyint=1:qp={qp}:rdoq-level=0:{params}");
        #[rustfmt::skip]
        ffmpeg(&[
            "-f", "lavfi", "-i", &source, "-frames:v", "5", "-c:v", "libx265", "-preset", "slower",
            "-x265-params", params.trim_end_matches(':'), "-f", "hevc", "-y", path,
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
            for sao in picture.substreams.iter().flat_map(|s| &s.tree_blocks) {
                for c in 0..3 {
                    let (kind, class) = (sao.sao.kind[c], sao.sao.class[c]);
                    offsets[c.min(1)][usize::from(kind)] |= 1 << class;
                }
            }
            for t in picture.substreams.iter().flat_map(|s| &s.transforms) {
                assert_eq!(t.flags & INTRA, INTRA, "{name}");
                let size = usize::from(t.log2_size);
                seen[0][size] |= 1 << t.luma_mode;
                match (size, t.x & t.y & 4) {
                    (2, 0) => {}
                    (2, _) => {
                        seen[1][2] |= 1 << t.chroma_mode;
                        shared += 1;
                    }
                    _ => seen[1][size - 1] |= 1 << t.chroma_mode,
                }
            }
        }

        let mut codes = Vec::new();
        for (unit, token) in units.iter().zip(100..) {
            decoder.decode(unit, token)?;
        }
        decoder.flush()?;
        let mut tokens = Vec::new();
        while let Some((mut frame, token)) = decoder.try_next_frame()? {
            tokens.push(token);
            for plane in decoder.download(&mut frame)? {
                codes.extend(plane);
            }
        }
        assert_eq!(tokens, [100, 101, 102, 103, 104], "{name}");
        let reference: Vec<u16> = match format.ends_with("le") {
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
    println!(
        "modes {seen:x?}, 4x4 units with their parent's chroma {shared}, offsets {offsets:x?}"
    );
    const EVERY: u64 = (1 << 35) - 1;
    assert_eq!(seen[0][2..], [EVERY; 4], "luma modes of 4x4 to 32x32");
    assert!(shared > 0);
    for [_, band, edge] in offsets {
        assert!(
            band.count_ones() > 1 && edge == 15,
            "sample adaptive offsets"
        );
    }
    Ok(())
}

/// Name, source, pixel format and x265 parameters of the long-GOP streams. Between them: P
/// only, B pyramids, explicit weights for P and B, every prediction unit shape down to 8x4 and
/// 4x8, transforms split with their prediction units, both layouts at every depth, cropped
/// sizes, constrained intra prediction, open GOPs, several slices, wavefronts, small tree
/// blocks, motion past the picture's edges, lossless units, and the in-loop filters off.
const LONG_GOP: [(&str, &str, &str, &str); 16] = [
    ("420-8-p", "322x202:8", "yuv420p", "bframes=0:ref=3"),
    (
        "420-8-b",
        "322x202:8",
        "yuv420p",
        "bframes=4:b-pyramid=1:ref=4",
    ),
    (
        "420-8-shapes",
        "416x240:6",
        "yuv420p",
        "rect=1:amp=1:ctu=32:min-cu-size=8:rd=6",
    ),
    (
        "420-8-weighted",
        "320x240:4:fade",
        "yuv420p",
        "bframes=3:weightp=1:weightb=1",
    ),
    (
        "422-8-weighted",
        "320x240:4:fade",
        "yuv422p",
        "bframes=3:weightp=1:weightb=1",
    ),
    (
        "420-10-weighted",
        "320x240:4:fade",
        "yuv420p10le",
        "bframes=0:weightp=1",
    ),
    (
        "422-10-weighted",
        "322x202:4:fade",
        "yuv422p10le",
        "bframes=3:weightp=1:weightb=1",
    ),
    (
        "422-10-shapes",
        "322x202:6",
        "yuv422p10le",
        "rect=1:amp=1:ctu=64:tu-inter-depth=3:rd=6",
    ),
    (
        "422-10-wavefronts",
        "416x240:8",
        "yuv422p10le",
        "wpp=1:ctu=16:bframes=3:ref=4",
    ),
    (
        "422-10-slices",
        "416x240:8",
        "yuv422p10le",
        "slices=4:ctu=16:bframes=3",
    ),
    (
        "422-10-constrained",
        "322x202:20",
        "yuv422p10le",
        "constrained-intra=1:bframes=2",
    ),
    (
        "422-10-open",
        "322x202:8",
        "yuv422p10le",
        "open-gop=1:keyint=8:min-keyint=8:bframes=3",
    ),
    (
        "422-10-unfiltered",
        "322x202:8",
        "yuv422p10le",
        "no-deblock=1:no-sao=1:bframes=3",
    ),
    (
        "422-10-lossless",
        "322x202:4",
        "yuv422p10le",
        "cu-lossless=1:bframes=2",
    ),
    ("422-12-b", "322x202:8", "yuv422p12le", "bframes=3:rect=1"),
    (
        "420-12-b",
        "322x202:8",
        "yuv420p12le",
        "bframes=3:amp=1:rect=1",
    ),
];

/// Encodes twenty pictures of a moving test pattern and returns the stream's path.
fn long_gop(name: &str, source: &str, format: &str, params: &str) -> TestResult<String> {
    let mut parts = source.split(':');
    let (size, noise) = (parts.next().unwrap(), parts.next().unwrap());
    let path =
        common::scratch_dir("h265-hybrid").join(format!("{name}-{}.265", std::process::id()));
    let path = path.to_str().ok_or("scratch path")?.to_owned();
    let fade = parts.next().map_or("", |_| ",fade=in:0:16");
    // The pattern also moves as a whole, out of the picture and back.
    let source = format!(
        "testsrc2=s=640x480:r=30,crop={}:'80+70*sin(n/2)':'60+50*cos(n/3)'{fade},noise=alls={noise}:allf=t,format={format}",
        size.replace('x', ":")
    );
    let params = format!("log-level=error:qp=28:{params}");
    #[rustfmt::skip]
    ffmpeg(&[
        "-f", "lavfi", "-i", &source, "-frames:v", "20", "-c:v", "libx265", "-preset", "slower",
        "-x265-params", &params, "-f", "hevc", "-y", &path,
    ])?;
    Ok(path)
}

/// The decoded planes one after another, in output order, with their tokens.
fn drain(decoder: &mut HybridDecoder) -> TestResult<(Vec<u16>, Vec<u64>)> {
    let (mut codes, mut tokens) = (Vec::new(), Vec::new());
    while let Some((mut frame, token)) = decoder.try_next_frame()? {
        tokens.push(token);
        for plane in decoder.download(&mut frame)? {
            codes.extend(plane);
        }
    }
    Ok((codes, tokens))
}

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with libx265"]
fn long_gop_matches_ffmpeg() -> TestResult {
    let mut decoder = HybridDecoder::new(context()?, FOUR, FOUR)?;
    for (name, source, format, params) in LONG_GOP {
        let path = long_gop(name, source, format, params)?;
        let result = matches(&mut decoder, name, &path, format.ends_with("le"));
        std::fs::remove_file(&path)?;
        assert_eq!(result?, 20, "{name}");
    }
    // A conformance window with a left and a top offset, which x265 does not write.
    let path = long_gop("422-10-window", "322x202:8", "yuv422p10le", "bframes=3")?;
    let window = path.replace(".265", "-cropped.265");
    let filter = "hevc_metadata=crop_left=6:crop_top=5:crop_right=10:crop_bottom=3";
    #[rustfmt::skip]
    ffmpeg(&["-i", &path, "-c", "copy", "-bsf:v", filter, "-f", "hevc", "-y", &window])?;
    let result = matches(&mut decoder, "422-10-window", &window, true);
    std::fs::remove_file(&path)?;
    std::fs::remove_file(&window)?;
    assert_eq!(result?, 20);
    // Hand-made ones of I_PCM: make_pcm_fixtures.py.
    let path = "tests/data/h265_hybrid/pcm_inner_edge.265";
    let path = format!("{}/{path}", env!("CARGO_MANIFEST_DIR"));
    matches(&mut decoder, "pcm_inner_edge", &path, false)?;
    // FFmpeg has 102 and 154 at this edge. By 8.7.2.5.5 it has 109 and 147, as NVIDIA's decoder
    // gives for a larger picture with it.
    let edge = access_units(include_bytes!("data/h265_hybrid/pcm_chroma_edge.265"));
    decoder.decode(edge[0], 0)?;
    decoder.flush()?;
    let (codes, _) = drain(&mut decoder)?;
    let row = [
        96, 96, 96, 96, 96, 96, 96, 109, 147, 160, 160, 160, 160, 160, 160, 160,
    ];
    assert_eq!(codes[32 * 16..][..16], row);
    Ok(())
}

/// Decodes the stream at `path`, all of whose pictures are shown, and compares every sample with
/// FFmpeg's, in output order. Returns the number of pictures.
fn matches(decoder: &mut HybridDecoder, name: &str, path: &str, deep: bool) -> TestResult<usize> {
    let reference = ffmpeg(&["-i", path, "-f", "rawvideo", "pipe:1"])?;
    let stream = std::fs::read(path)?;
    let units = access_units(&stream);
    for (unit, token) in units.iter().zip(0..) {
        decoder.decode(unit, token)?;
    }
    decoder.flush()?;
    let (codes, mut tokens) = drain(decoder)?;
    tokens.sort_unstable();
    assert!(tokens.iter().copied().eq(0..units.len() as u64), "{name}");
    let reference: Vec<u16> = match deep {
        true => reference
            .chunks(2)
            .map(|two| u16::from_le_bytes([two[0], two[1]]))
            .collect(),
        false => reference.iter().map(|&code| code.into()).collect(),
    };
    assert_eq!(codes.len(), reference.len(), "{name}");
    let wrong = codes.iter().zip(&reference).filter(|(a, b)| a != b);
    assert_eq!(wrong.count(), 0, "{name}: samples that differ");
    Ok(units.len())
}

/// A picture that waits to be shown goes out once a new sequence starts, also when that starts
/// with a picture that is not shown.
#[test]
#[ignore = "requires Vulkan compute"]
fn a_hidden_picture_ends_the_sequence_before() -> TestResult {
    let units = access_units(include_bytes!("data/h265_hybrid/hidden_idr.265"));
    let mut decoder = HybridDecoder::new(context()?, FOUR, NonZeroUsize::MIN)?;
    // One in flight: the second hidden picture waits for the first. No flush.
    decoder.decode(units[0], 0)?;
    decoder.decode(units[1], 1)?;
    decoder.decode(units[1], 2)?;
    let (mut frame, token) = decoder.try_next_frame()?.ok_or("still held back")?;
    assert_eq!(token, 0);
    assert!(
        decoder.download(&mut frame)?[0]
            .iter()
            .all(|&code| code == 50)
    );
    decoder.flush()?;
    assert!(decoder.try_next_frame()?.is_none());
    Ok(())
}

/// After a reset nothing of the old position is shown or predicted from: decoding starts at a
/// picture with random access, and leaves out those that need pictures before it.
#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with libx265"]
fn a_reset_starts_at_random_access() -> TestResult {
    let path = long_gop(
        "seek",
        "322x202:8",
        "yuv422p10le",
        "open-gop=1:keyint=8:min-keyint=8:scenecut=0:bframes=3:b-adapt=0",
    )?;
    let stream = std::fs::read(&path)?;
    std::fs::remove_file(&path)?;
    let units = access_units(&stream);
    // The access units that hold a clean random access picture (type 21).
    let clean: Vec<usize> = (0..units.len())
        .filter(|&i| {
            units[i]
                .windows(4)
                .any(|four| four[..3] == [0, 0, 1] && four[3] >> 1 == 21)
        })
        .collect();
    let start = *clean.first().ok_or("no open GOP")?;

    let mut decoder = HybridDecoder::new(context()?, FOUR, FOUR)?;
    for (unit, token) in units.iter().zip(0..) {
        decoder.decode(unit, token)?;
    }
    decoder.flush()?;
    let (whole, order) = drain(&mut decoder)?;
    let size = whole.len() / units.len();

    // Some pictures are still being decoded.
    for (unit, token) in units[..5].iter().zip(0..) {
        decoder.decode(unit, token)?;
    }
    decoder.reset()?;
    assert!(decoder.try_next_frame()?.is_none());
    // One that needs earlier pictures is left out.
    decoder.decode(units[1], 1)?;
    for (unit, token) in units.iter().zip(0..).skip(start) {
        decoder.decode(unit, token)?;
    }
    decoder.flush()?;
    let (codes, tokens) = drain(&mut decoder)?;
    // In output order the first is the random access picture; what is shown before it in the
    // whole stream but coded after it was left out.
    let from = order.iter().position(|&t| t == start as u64).unwrap();
    assert!(order[..from].iter().any(|&t| t > start as u64));
    assert_eq!(tokens, order[from..]);
    assert!(codes == whole[from * size..], "samples after the reset");
    Ok(())
}

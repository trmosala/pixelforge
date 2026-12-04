//! DNxHD and DNxHR compute decode against FFmpeg's software decoder, packet
//! mutations and frame lifetime.
#[allow(dead_code)]
mod common;

use pixelforge::{
    PixelForgeError, VideoContext, VideoContextBuilder,
    decoder::dnx::{DnxDecoder, DnxError, frame_size},
};
use std::{path::Path, process::Command};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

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

const HQX: [&str; 4] = ["-profile:v", "dnxhr_hqx", "-pix_fmt", "yuv422p10le"];

/// Encode `frames` pictures of a lavfi source with the encoder options
/// `profile`, then return the packets and FFmpeg's own decode of them as
/// codes.
fn fixture(
    name: &str,
    source: &str,
    profile: &[&str],
    frames: usize,
) -> TestResult<(Vec<Vec<u8>>, Vec<u16>)> {
    let path = common::scratch_dir("dnx").join(format!("{name}-{}.mov", std::process::id()));
    let path = path.to_str().ok_or("scratch path")?;
    let count = frames.to_string();
    let mut encode = vec![
        "-f",
        "lavfi",
        "-i",
        source,
        "-frames:v",
        &count,
        "-c:v",
        "dnxhd",
    ];
    encode.extend(profile);
    encode.extend(["-y", path]);
    ffmpeg(&encode)?;
    let packets = ffmpeg(&[
        "-i", path, "-map", "0:v:0", "-c:v", "copy", "-f", "data", "pipe:1",
    ])?;
    // The reference is FFmpeg's C transform, which the decoder reproduces bit
    // for bit. Its x86 SIMD row pass saturates where C narrows to 16 bits, so
    // the two differ in the few samples of a block that overflows.
    let reference = ffmpeg(&[
        "-cpuflags",
        "0",
        "-c:v",
        "dnxhd",
        "-i",
        path,
        "-map",
        "0:v:0",
        "-c:v",
        "rawvideo",
        "-f",
        "rawvideo",
        "pipe:1",
    ])?;
    std::fs::remove_file(Path::new(path))?;
    // Frames of one profile and picture size all have the same length.
    let size = frame_size(&packets).ok_or("frame size")?;
    assert_eq!(packets.len(), size * frames);
    let eight = profile.contains(&"yuv422p");
    let packets = packets.chunks(size).map(<[u8]>::to_vec).collect();
    let codes = if eight {
        reference.iter().map(|&code| u16::from(code)).collect()
    } else {
        reference
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect()
    };
    Ok((packets, codes))
}

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with the dnxhd encoder"]
fn matches_ffmpeg_exactly() -> TestResult {
    let ctx = context()?;
    let mut decoder = DnxDecoder::new(ctx)?;
    let noisy = "testsrc2=size=322x200:rate=25,noise=alls=40:allf=t";
    let hd = "testsrc2=size=1920x1080:rate=25,noise=alls=12:allf=t";
    let hd720 = "testsrc2=size=1280x720:rate=50,noise=alls=12:allf=t";
    // Cropped rows, an odd width, the 69-row extended index, and both flat
    // and noisy content so that long codes and index extensions occur. Then
    // every other profile: each DNxHR one at an odd size, and each DNxHD
    // compression ID at its own size and bit rate. One decoder takes them
    // all, so its planes change size, depth and chroma between clips.
    let dnxhd = |pix_fmt: &'static str, rate: &'static str| {
        ["-profile:v", "dnxhd", "-pix_fmt", pix_fmt, "-b:v", rate]
    };
    let dnxhr =
        |profile: &'static str, pix_fmt: &'static str| ["-profile:v", profile, "-pix_fmt", pix_fmt];
    let cells: [(&str, &str, Vec<&str>, u32, u32); 19] = [
        (
            "flat",
            "testsrc2=size=320x200:rate=25",
            HQX.to_vec(),
            1271,
            10,
        ),
        ("noise", noisy, HQX.to_vec(), 1271, 10),
        ("hd", hd, HQX.to_vec(), 1271, 10),
        (
            "tall",
            "mandelbrot=size=256x1104:rate=25,noise=alls=80:allf=t",
            HQX.to_vec(),
            1271,
            10,
        ),
        (
            "444",
            noisy,
            dnxhr("dnxhr_444", "yuv444p10le").to_vec(),
            1270,
            10,
        ),
        (
            "444-hd",
            hd,
            dnxhr("dnxhr_444", "yuv444p10le").to_vec(),
            1270,
            10,
        ),
        ("hq", noisy, dnxhr("dnxhr_hq", "yuv422p").to_vec(), 1272, 8),
        ("sq", noisy, dnxhr("dnxhr_sq", "yuv422p").to_vec(), 1273, 8),
        ("lb", noisy, dnxhr("dnxhr_lb", "yuv422p").to_vec(), 1274, 8),
        ("lb-hd", hd, dnxhr("dnxhr_lb", "yuv422p").to_vec(), 1274, 8),
        ("1235", hd, dnxhd("yuv422p10le", "185M").to_vec(), 1235, 10),
        ("1237", hd, dnxhd("yuv422p", "120M").to_vec(), 1237, 8),
        ("1238", hd, dnxhd("yuv422p", "185M").to_vec(), 1238, 8),
        ("1253", hd, dnxhd("yuv422p", "36M").to_vec(), 1253, 8),
        (
            "1250",
            hd720,
            dnxhd("yuv422p10le", "180M").to_vec(),
            1250,
            10,
        ),
        ("1251", hd720, dnxhd("yuv422p", "180M").to_vec(), 1251, 8),
        ("1252", hd720, dnxhd("yuv422p", "120M").to_vec(), 1252, 8),
        (
            "1258",
            "testsrc2=size=960x720:rate=50,noise=alls=12:allf=t",
            dnxhd("yuv422p", "115M").to_vec(),
            1258,
            8,
        ),
        (
            "1259",
            "testsrc2=size=1440x1080:rate=25,noise=alls=12:allf=t",
            dnxhd("yuv422p", "110M").to_vec(),
            1259,
            8,
        ),
    ];
    for (name, source, profile, cid, depth) in cells {
        let (packets, reference) = fixture(name, source, &profile, 3)?;
        let mut synchronous = Vec::new();
        for packet in &packets {
            assert_eq!(u32::from_be_bytes(packet[0x28..0x2c].try_into()?), cid);
            let mut frame = decoder.decode(packet)?;
            assert_eq!(frame.bit_depth(), depth, "{name}");
            synchronous.extend(decoder.download(&mut frame)?.into_iter().flatten());
        }
        let different = synchronous
            .iter()
            .zip(&reference)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(synchronous.len(), reference.len(), "{name}");
        assert_eq!(different, 0, "{name}: samples differing from FFmpeg");

        // Two frames in flight come back in submission order.
        let mut queued = Vec::new();
        let mut next = 0;
        while queued.len() < synchronous.len() {
            while next < packets.len() && decoder.try_submit(&packets[next])? {
                next += 1;
            }
            let mut frame = decoder.receive()?.ok_or("missing queued frame")?;
            queued.extend(decoder.download(&mut frame)?.into_iter().flatten());
        }
        assert!(decoder.receive()?.is_none());
        assert!(queued == synchronous, "{name}: queued decode differs");
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with the dnxhd encoder"]
fn mutations_and_lifetime() -> TestResult {
    let ctx = context()?;
    let (packets, reference) = fixture(
        "mutate",
        "testsrc2=size=256x120:rate=25,noise=alls=30:allf=t",
        &HQX,
        1,
    )?;
    let valid = &packets[0];
    let mut decoder = DnxDecoder::new(ctx.clone())?;

    // A held frame outlives its decoder, and a decoder may go with work pending.
    let mut held = decoder.decode(valid)?;
    assert!(decoder.try_submit(valid)?);
    assert!(decoder.try_submit(valid)?);
    assert!(!decoder.try_submit(valid)?);
    drop(decoder);
    let mut decoder = DnxDecoder::new(ctx)?;
    let first: Vec<u16> = decoder.download(&mut held)?.into_iter().flatten().collect();
    assert!(first == reference);

    // 120 rows of pixels are 8 macroblock rows. Their bits start at 0x280.
    let mut zeros = valid.clone();
    zeros[0x280..0x2c0].fill(0);
    assert!(matches!(
        decoder.decode(&zeros),
        Err(PixelForgeError::Dnx(DnxError::Entropy { row: 0 }))
    ));
    // The last row runs out of bits when the packet ends early.
    let last = u32::from_be_bytes(valid[0x170 + 28..][..4].try_into()?) as usize;
    assert!(matches!(
        decoder.decode(&valid[..0x280 + last + 16]),
        Err(PixelForgeError::Dnx(DnxError::Entropy { row: 7 }))
    ));
    let mut state = 29u32;
    for i in 0..256 {
        let mut d = valid.clone();
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        // Half of the mutations target the header and row index.
        let byte = if i % 2 == 0 {
            state as usize % d.len()
        } else {
            state as usize % 0x280
        };
        d[byte] ^= 1 << (state >> 29);
        match decoder.decode(&d) {
            Ok(mut f) => {
                let a = decoder.download(&mut f)?;
                let mut again = decoder.decode(&d)?;
                assert!(a == decoder.download(&mut again)?);
            }
            Err(PixelForgeError::Dnx(_)) => (),
            Err(e) => return Err(e.into()),
        }
    }
    let mut frame = decoder.decode(valid)?;
    let after: Vec<u16> = decoder
        .download(&mut frame)?
        .into_iter()
        .flatten()
        .collect();
    assert!(after == reference);
    Ok(())
}

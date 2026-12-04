//! DNxHR HQX compute decode against FFmpeg's software decoder, packet
//! mutations and frame lifetime.
#[allow(dead_code)]
mod common;

use pixelforge::{
    PixelForgeError, VideoContext, VideoContextBuilder,
    decoder::dnx::{DnxDecoder, DnxError},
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

/// Encode `frames` pictures of a lavfi source, then return the packets and
/// FFmpeg's own decode of them as 16-bit codes.
fn fixture(name: &str, source: &str, frames: usize) -> TestResult<(Vec<Vec<u8>>, Vec<u16>)> {
    let path = common::scratch_dir("dnx").join(format!("{name}-{}.mov", std::process::id()));
    let path = path.to_str().ok_or("scratch path")?;
    let count = frames.to_string();
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        source,
        "-frames:v",
        &count,
        "-c:v",
        "dnxhd",
        "-profile:v",
        "dnxhr_hqx",
        "-pix_fmt",
        "yuv422p10le",
        "-y",
        path,
    ])?;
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
    // HQX frames of one picture size all have the same length.
    assert_eq!(packets.len() % frames, 0);
    let packets = packets
        .chunks(packets.len() / frames)
        .map(<[u8]>::to_vec)
        .collect();
    let codes = reference
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect();
    Ok((packets, codes))
}

#[test]
#[ignore = "requires Vulkan compute and an ffmpeg with the dnxhd encoder"]
fn matches_ffmpeg_exactly() -> TestResult {
    let ctx = context()?;
    let mut decoder = DnxDecoder::new(ctx)?;
    // Cropped rows, an odd width, the 69-row extended index, and both flat
    // and noisy content so that long codes and index extensions occur.
    for (name, source) in [
        ("flat", "testsrc2=size=320x200:rate=25"),
        (
            "noise",
            "testsrc2=size=322x200:rate=25,noise=alls=40:allf=t",
        ),
        ("hd", "testsrc2=size=1920x1080:rate=25,noise=alls=12:allf=t"),
        (
            "tall",
            "mandelbrot=size=256x1104:rate=25,noise=alls=80:allf=t",
        ),
    ] {
        let (packets, reference) = fixture(name, source, 3)?;
        let mut synchronous = Vec::new();
        for packet in &packets {
            let mut frame = decoder.decode(packet)?;
            assert_eq!(frame.bit_depth(), 10);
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

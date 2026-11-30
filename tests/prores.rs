//! ProRes compute readback, packet mutations and software-decoder comparison.
#[allow(dead_code)]
mod common;

use pixelforge::{
    PixelForgeError, VideoContextBuilder,
    decoder::prores::{ProResDecoder, ProResError},
};
use std::{path::Path, process::Command};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[path = "common/prores.rs"]
mod fixture;
use fixture::flat;

#[test]
#[ignore = "requires Vulkan compute"]
fn native_alpha_ownership_and_mutations() -> TestResult {
    common::init_logging();
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = ProResDecoder::new(ctx.clone())?;
    let mut frames = Vec::new();
    for (bits, value) in [(8, 127), (16, 0x8237)] {
        frames.push((bits, value, decoder.decode(&flat(bits, value))?));
    }
    drop(decoder);
    let mut decoder = ProResDecoder::new(ctx)?;
    for (bits, value, mut f) in frames {
        assert_eq!(f.bit_depth(), 12);
        assert_eq!(f.planes()[3].bit_depth(), u32::from(bits));
        let samples = decoder.download(&mut f)?;
        assert_eq!(
            samples[..3],
            [vec![2048; 13], vec![2048; 13], vec![2048; 13]]
        );
        assert_eq!(samples[3], vec![value; 13]);
    }

    let valid = flat(16, 0xa12b);
    let mut ten = decoder.decode_at_depth(&valid, 10)?;
    assert_eq!(ten.bit_depth(), 10);
    assert_eq!(
        decoder.download(&mut ten)?[..3],
        [vec![512; 13], vec![512; 13], vec![512; 13]]
    );
    let mut bad = valid.clone();
    bad[46..48].fill(0);
    assert!(matches!(
        decoder.decode(&bad),
        Err(PixelForgeError::ProRes(ProResError::Entropy {
            slice: 0,
            plane: 0
        }))
    ));
    let mut state = 29u32;
    for i in 0..256 {
        let mut d = valid.clone();
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        // Half of the mutations target entropy rather than envelope rejection.
        let byte = if i % 2 == 0 {
            46 + state as usize % (d.len() - 46)
        } else {
            state as usize % d.len()
        };
        d[byte] ^= 1 << (state >> 29);
        match decoder.decode(&d) {
            Ok(mut f) => {
                let a = decoder.download(&mut f)?;
                let mut again = decoder.decode(&d)?;
                assert_eq!(a, decoder.download(&mut again)?);
            }
            Err(PixelForgeError::ProRes(_)) => (),
            Err(e) => return Err(e.into()),
        }
    }
    assert!(decoder.decode(&valid).is_ok());
    Ok(())
}

fn ffmpeg(
    path: &Path,
    args: &[&str],
    decoder: bool,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut cmd = Command::new("/usr/bin/ffmpeg");
    cmd.args(["-nostdin", "-v", "error"]);
    if decoder {
        cmd.args(["-c:v", "prores"]);
    }
    let out = cmd
        .arg("-i")
        .arg(path)
        .args(["-map", "0:v:0"])
        .args(args)
        .arg("pipe:1")
        .output()?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned().into());
    }
    Ok(out.stdout)
}

#[test]
#[ignore = "requires Vulkan compute, python3 and ffmpeg ProRes encoders"]
fn compare_generated_frames() -> TestResult {
    common::init_logging();
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = ProResDecoder::new(ctx)?;
    let scratch = common::scratch_dir("prores").join(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
            .to_string(),
    );
    assert!(
        Command::new("python3")
            .arg("tests/data/prores/generate.py")
            .arg(&scratch)
            .status()?
            .success()
    );
    for entry in std::fs::read_dir(scratch)? {
        let path = entry?.path();
        let packets = ffmpeg(&path, &["-c:v", "copy", "-f", "data"], false)?;
        let reference = ffmpeg(&path, &["-c:v", "rawvideo", "-f", "rawvideo"], true)?;
        let mut codes = reference
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes);
        let mut data = packets.as_slice();
        let mut count = 0;
        while !data.is_empty() {
            let size = u32::from_be_bytes(data[..4].try_into()?) as usize;
            let packet = data.split_off(..size).ok_or("packet size")?;
            let mut frame = match decoder.decode(packet) {
                Ok(frame) => frame,
                Err(error) => {
                    let rejected = path.with_extension(format!("frame-{count}.prores"));
                    std::fs::write(&rejected, packet)?;
                    return Err(
                        format!("{path:?} frame {count}: {error}; packet at {rejected:?}").into(),
                    );
                }
            };
            let max = (1u32 << frame.bit_depth()) - 1;
            let samples = decoder.download(&mut frame)?;
            for (p, (plane, info)) in samples.iter().zip(frame.planes()).enumerate() {
                let src = (1u32 << info.bit_depth()) - 1;
                let mut worst = 0;
                for &v in plane {
                    let code = ((u32::from(v) * max + src / 2) / src) as u16;
                    worst = worst.max(code.abs_diff(codes.next().ok_or("short reference")?));
                }
                assert!(worst <= 1, "{path:?} frame {count}, plane {p}, max {worst}");
            }
            count += 1;
        }
        assert!(codes.next().is_none());
        assert_eq!(count, 3);
    }
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn queued_results_own_images_and_errors_in_submission_order() -> TestResult {
    common::init_logging();
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = ProResDecoder::new(ctx.clone())?;
    let mut bad = flat(8, 19);
    bad[46..48].fill(0);
    assert!(decoder.try_submit(&bad)?);
    let mut unaligned = vec![0];
    unaligned.extend(flat(8, 37));
    assert!(decoder.try_submit(&unaligned[1..])?);
    assert!(!decoder.try_submit(&flat(8, 66))?);
    assert!(matches!(
        decoder.receive(),
        Err(PixelForgeError::ProRes(ProResError::Entropy {
            slice: 0,
            plane: 0
        }))
    ));
    assert!(decoder.try_submit(&flat(8, 66))?);
    let mut held = decoder.receive()?.unwrap();
    let mut next = decoder.receive()?.unwrap();
    assert!(decoder.receive()?.is_none());
    assert_ne!(held.planes()[0].image(), next.planes()[0].image());
    assert_eq!(decoder.download(&mut next)?[3], [66; 13]);
    drop(next);
    assert!(decoder.try_submit(&flat(16, 514))?);
    assert!(decoder.try_submit(&flat(8, 99))?);
    drop(decoder);
    assert_eq!(ProResDecoder::new(ctx)?.download(&mut held)?[3], [37; 13]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan compute"]
fn a_held_playback_queue_reuses_pooled_images() -> TestResult {
    common::init_logging();
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = ProResDecoder::new(ctx)?;
    // Five finished frames stay held while one is received and one is in flight.
    let mut held = std::collections::VecDeque::new();
    let mut images = std::collections::HashSet::new();
    assert!(decoder.try_submit(&flat(8, 1))?);
    for value in 2..40 {
        assert!(decoder.try_submit(&flat(8, value))?);
        let frame = decoder.receive()?.unwrap();
        // A set outside the pool is freed with its frame, so every image seen while
        // an earlier one is still alive is distinct only if the pool handed it out.
        images.insert(frame.planes()[0].image());
        held.push_back(frame);
        if held.len() > 5 {
            held.pop_front();
        }
    }
    assert!(
        images.len() <= 8,
        "{} plane sets for 38 frames",
        images.len()
    );
    Ok(())
}

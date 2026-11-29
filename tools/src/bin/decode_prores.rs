//! Decode concatenated raw ProRes packets. To extract from MOV:
//! `ffmpeg -i clip.mov -map 0:v:0 -c:v copy -f data frames.prores`.
//! Usage: `decode_prores frames.prores [out.yuv]`. Output consists of
//! little-endian u16 Y, Cb, Cr and optional A planes, without padding. For planar YUVA the lossless
//! alpha codes are rescaled to the color depth according to RDD 36 section 7.5.2.

use pixelforge::{
    VideoContextBuilder,
    decoder::prores::{MAX_FRAME_BYTES, ProResDecoder},
};
use std::{
    fs::File,
    io::{BufReader, BufWriter, Read, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let mut args = std::env::args().skip(1);
    let mut input = BufReader::new(File::open(
        args.next()
            .ok_or("usage: decode_prores frames.prores [out.yuv]")?,
    )?);
    let mut out = args
        .next()
        .map(File::create)
        .transpose()?
        .map(BufWriter::new);
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = ProResDecoder::new(ctx)?;
    let mut times = Vec::new();
    loop {
        let mut prefix = [0; 4];
        if input.read(&mut prefix[..1])? == 0 {
            break;
        }
        input.read_exact(&mut prefix[1..])?;
        let size = u32::from_be_bytes(prefix) as usize;
        if !(8..=MAX_FRAME_BYTES).contains(&size) {
            return Err("invalid packet size".into());
        }
        let mut data = vec![0; size];
        data[..4].copy_from_slice(&prefix);
        input.read_exact(&mut data[4..])?;
        let start = Instant::now();
        let mut frame = decoder
            .decode(&data)
            .map_err(|e| format!("frame {}: {e}", times.len()))?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        if let Some(out) = &mut out {
            for (mut plane, info) in decoder
                .download(&mut frame)?
                .into_iter()
                .zip(frame.planes())
            {
                if info.bit_depth() != frame.bit_depth() {
                    let from = (1u32 << info.bit_depth()) - 1;
                    let to = (1u32 << frame.bit_depth()) - 1;
                    for code in &mut plane {
                        *code = ((u32::from(*code) * to + from / 2) / from) as u16;
                    }
                }
                let bytes: Vec<_> = plane.into_iter().map(u16::to_le_bytes).collect();
                out.write_all(bytes.as_flattened())?;
            }
        }
    }
    if let Some(out) = &mut out {
        out.flush()?;
    }
    if times.is_empty() {
        return Err("no frames".into());
    }
    times.sort_by(f64::total_cmp);
    let n = times.len();
    println!(
        "{n} frames, synchronous decode including parse, upload and GPU fence wait: median {:.3} ms, worst {:.3} ms",
        (times[(n - 1) / 2] + times[n / 2]) / 2.0,
        times[n - 1]
    );
    Ok(())
}

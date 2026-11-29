//! Decode concatenated raw ProRes packets. To extract from MOV:
//! `ffmpeg -i clip.mov -map 0:v:0 -c:v copy -f data frames.prores`.
//! Usage: `decode_prores frames.prores [out.yuv]`. Benchmark preloaded packets with
//! `decode_prores --bench REPEATS frames.prores`. File output consists of little-endian u16 Y, Cb, Cr and optional A planes, without padding. For planar YUVA the lossless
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

fn packet(input: &mut impl Read) -> Result<Option<Vec<u8>>, Box<dyn std::error::Error>> {
    let mut prefix = [0; 4];
    if input.read(&mut prefix[..1])? == 0 {
        return Ok(None);
    }
    input.read_exact(&mut prefix[1..])?;
    let size = u32::from_be_bytes(prefix) as usize;
    if !(8..=MAX_FRAME_BYTES).contains(&size) {
        return Err("invalid packet size".into());
    }
    let mut data = vec![0; size];
    data[..4].copy_from_slice(&prefix);
    input.read_exact(&mut data[4..])?;
    Ok(Some(data))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let mut args = std::env::args().skip(1).peekable();
    let repeats = if args.next_if(|a| a == "--bench").is_some() {
        Some(
            args.next()
                .ok_or("expected repeat count")?
                .parse::<std::num::NonZeroUsize>()?,
        )
    } else {
        None
    };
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
    let mut resident = Vec::new();
    if repeats.is_some() {
        if out.is_some() {
            return Err("benchmark produces no pixel output".into());
        }
        while let Some(data) = packet(&mut input)? {
            resident.push(data);
        }
    }
    let count = repeats
        .map(|r| resident.len().checked_mul(r.get()).ok_or("too many frames"))
        .transpose()?;
    let wall = Instant::now();
    loop {
        let owned;
        let data = if let Some(count) = count {
            if times.len() == count {
                break;
            }
            &resident[times.len() % resident.len()]
        } else {
            let Some(data) = packet(&mut input)? else {
                break;
            };
            owned = data;
            &owned
        };
        let start = Instant::now();
        let mut frame = decoder
            .decode(data)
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
    if repeats.is_some() {
        let ms = wall.elapsed().as_secs_f64() * 1000.;
        println!(
            "resident packets, wall {ms:.3} ms, {:.3} ms/frame",
            ms / times.len() as f64
        );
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

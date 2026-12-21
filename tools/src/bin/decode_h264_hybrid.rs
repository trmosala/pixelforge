//! Decode an H.264 Annex B stream with the hybrid decoder, or time it.
//!
//! `decode_h264_hybrid clip.264` writes every picture's planes to standard output, one
//! after another: bytes at 8 bits, else 16-bit little-endian codes, as FFmpeg's rawvideo.
//! The decoder has no deblocking filter yet, so its reference is
//! `ffmpeg -skip_loop_filter all -i clip.264 -f rawvideo -`.
//!
//! `decode_h264_hybrid --bench IN_FLIGHT clip.264` times the decode with 16 parse threads,
//! without a copy to a consumer, and prints one JSON line. The clip is in memory and one
//! picture has been decoded before the clock starts.

use pixelforge::{
    VideoContextBuilder,
    decoder::h264_hybrid::{HybridDecoder, access_units},
};
use std::{io::Write, num::NonZeroUsize, time::Instant};

const THREADS: NonZeroUsize = NonZeroUsize::new(16).expect("not zero");
const USAGE: &str = "usage: decode_h264_hybrid [--bench IN_FLIGHT] clip.264";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (bench, in_flight, path) = match args[..] {
        ["--bench", count, path] => (true, count.parse()?, path),
        [path] => (false, NonZeroUsize::new(4).expect("not zero"), path),
        _ => return Err(USAGE.into()),
    };
    let data = std::fs::read(path)?;
    let units = access_units(&data);
    let context = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let mut decoder = HybridDecoder::new(context, THREADS, in_flight)?;
    if bench {
        decoder.decode(units.first().ok_or("no pictures")?, 0)?;
        decoder.flush()?;
        decoder.try_next_frame()?;
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut pictures = 0;
    let start = Instant::now();
    for index in 0..=units.len() {
        match units.get(index) {
            Some(unit) => decoder.decode(unit, index as u64)?,
            None => decoder.flush()?,
        }
        while let Some((mut frame, token)) = decoder.try_next_frame()? {
            assert_eq!(token, pictures);
            pictures += 1;
            if bench {
                continue;
            }
            let deep = frame.bit_depth() > 8;
            for plane in decoder.download(&mut frame)? {
                let bytes: Vec<u8> = match deep {
                    true => plane.iter().flat_map(|code| code.to_le_bytes()).collect(),
                    false => plane.iter().map(|&code| code as u8).collect(),
                };
                out.write_all(&bytes)?;
            }
        }
    }
    if bench {
        let wall = start.elapsed().as_secs_f64() * 1e3;
        let each = wall / pictures as f64;
        writeln!(
            out,
            "{{\"side\":\"hybrid\",\"in_flight\":{in_flight},\"frames\":{pictures},\"wall_ms\":{wall:.3},\"per_picture_ms\":{each:.4}}}"
        )?;
    }
    out.flush()?;
    eprintln!("{pictures} pictures");
    Ok(())
}

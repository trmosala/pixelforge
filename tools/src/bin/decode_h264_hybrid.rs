//! Decode an H.264 Annex B stream with the hybrid decoder, or time it.
//!
//! `decode_h264_hybrid clip.264` writes every picture's planes to standard output, one
//! after another: bytes at 8 bits, else 16-bit little-endian codes, as FFmpeg's rawvideo.
//!
//! `decode_h264_hybrid --bench hybrid IN_FLIGHT clip.264` times the decode with 16 parse
//! threads and prints one JSON line. It takes 4:2:2 clips. The clip is in memory and one
//! picture has been decoded before the clock starts. A picture ends when its three planes
//! are in consumer textures, copied on the GPU, and a frame time is the interval between
//! two such ends. A decode time is from a picture's `decode` until `try_next_frame` returns
//! it, which with several in flight can be some time after its last pass. With one picture
//! in flight, a latency is from `decode` to the end of the copy.

#[path = "../consumer.rs"]
#[allow(dead_code)]
mod consumer;

use ash::vk;
use consumer::{Consumer, Result, summary};
use pixelforge::{
    VideoContext, VideoContextBuilder,
    decoder::h264_hybrid::{HybridDecoder, access_units},
};
use std::{io::Write, num::NonZeroUsize, time::Instant};

const THREADS: NonZeroUsize = NonZeroUsize::new(16).expect("not zero");
const USAGE: &str = "usage: decode_h264_hybrid [--bench hybrid IN_FLIGHT] clip.264";

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .with_writer(std::io::stderr)
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (bench, path) = match args[..] {
        ["--bench", "hybrid", count, path] => (Some(count.parse()?), path),
        [path] => (None, path),
        _ => return Err(USAGE.into()),
    };
    let data = std::fs::read(path)?;
    let units = access_units(&data);
    if units.is_empty() {
        return Err("no pictures".into());
    }
    let context = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    match bench {
        Some(in_flight) => time(context, &units, in_flight),
        None => write(context, &units),
    }
}

fn write(context: VideoContext, units: &[&[u8]]) -> Result<()> {
    let mut decoder = HybridDecoder::new(context, THREADS, NonZeroUsize::new(4).unwrap())?;
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut pictures = 0;
    for index in 0..=units.len() {
        match units.get(index) {
            Some(unit) => decoder.decode(unit, index as u64)?,
            None => decoder.flush()?,
        }
        while let Some((mut frame, token)) = decoder.try_next_frame()? {
            assert_eq!(token, pictures);
            pictures += 1;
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
    out.flush()?;
    eprintln!("{pictures} pictures");
    Ok(())
}

fn time(context: VideoContext, units: &[&[u8]], in_flight: NonZeroUsize) -> Result<()> {
    let mut decoder = HybridDecoder::new(context.clone(), THREADS, in_flight)?;
    decoder.decode(units[0], 0)?;
    decoder.flush()?;
    let (first, _) = decoder.try_next_frame()?.ok_or("no picture")?;
    let [y, cb, _] = first.planes() else {
        return Err("not three planes".into());
    };
    let sizes = [y.extent(), cb.extent(), cb.extent()];
    let [extent, chroma, _] = sizes;
    if (chroma.width, chroma.height) != (extent.width.div_ceil(2), extent.height) {
        return Err("--bench takes 4:2:2 clips".into());
    }
    let format = vk::Format::R32_UINT;
    let consumer = Consumer::new(&context, extent.width, extent.height, format, false)?;
    consumer.copy(&first)?;
    drop(first);

    let (mut frame_ms, mut decode_ms, mut key_ms) = (Vec::new(), Vec::new(), Vec::new());
    let start = Instant::now();
    let mut previous = start;
    let mut submitted = Vec::new();
    for index in 0..=units.len() {
        submitted.push(Instant::now());
        match units.get(index) {
            Some(unit) => decoder.decode(unit, index as u64)?,
            None => decoder.flush()?,
        }
        if in_flight.get() == 1 {
            decoder.flush()?;
        }
        while let Some((frame, token)) = decoder.try_next_frame()? {
            assert_eq!(token, frame_ms.len() as u64);
            let received = Instant::now();
            if !frame.planes().iter().map(|p| p.extent()).eq(sizes) {
                return Err("the picture size changes".into());
            }
            consumer.copy(&frame)?;
            let end = Instant::now();
            let ms = |from: Instant, to: Instant| (to - from).as_secs_f64() * 1e3;
            frame_ms.push(ms(previous, end));
            let submitted = submitted[token as usize];
            decode_ms.push(ms(submitted, received));
            // Every picture so far is an intra one.
            if in_flight.get() == 1 {
                key_ms.push(ms(submitted, end));
            }
            previous = end;
        }
    }
    let wall = (previous - start).as_secs_f64() * 1e3;
    let key = match key_ms[..] {
        [] => "\"key_latency_ms\":null".into(),
        _ => summary("key_latency_ms", &key_ms),
    };
    println!(
        "{{\"side\":\"hybrid\",\"threads\":{THREADS},\"in_flight\":{in_flight},\"frames\":{},\"wall_ms\":{wall:.3},\"per_picture_ms\":{:.4},{},{},{key}}}",
        frame_ms.len(),
        wall / frame_ms.len() as f64,
        summary("frame_ms", &frame_ms),
        summary("decode_ms", &decode_ms),
    );
    Ok(())
}

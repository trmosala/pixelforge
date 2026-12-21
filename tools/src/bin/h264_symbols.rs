//! Decode the entropy of an H.264 Annex B stream on the CPU, as the hybrid decoder does,
//! or time it.
//!
//! `h264_symbols clip.264` parses every picture and fails unless each slice ends on its
//! last bit and each picture's slices hold exactly its macroblocks. `--pictures` prints a
//! line per picture: slices, macroblocks, the checksum of the entropy spike
//! (`strand-h264-entropy-spike`) and its symbol count. `--qp` prints a line per picture
//! with QP'Y of every macroblock.
//!
//! `h264_symbols --bench entropy IN_FLIGHT clip.264` times the parse alone on 16 threads, with that
//! many pictures between `submit` and `receive`. The clip is in memory and one picture has
//! been parsed before the clock starts. It prints one JSON line, and takes its arguments
//! as `tools/bench-h264-entropy.sh` of the spike's branch gives them.

use pixelforge::decoder::h264_hybrid::{EntropyDecoder, Picture, access_units};
use std::{
    collections::VecDeque,
    io::Write,
    num::NonZeroUsize,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const THREADS: NonZeroUsize = NonZeroUsize::new(16).expect("not zero");
const USAGE: &str = "usage: h264_symbols [--pictures | --qp | --bench entropy IN_FLIGHT] clip.264";

/// Parse every picture with up to `in_flight` of them queued. `each` gets a picture, its
/// index and the time since it was submitted. Returns the whole time.
fn run(
    decoder: &mut EntropyDecoder,
    units: &[&[u8]],
    in_flight: usize,
    mut each: impl FnMut(usize, &Picture, Duration) -> Result<()>,
) -> Result<Duration> {
    let start = Instant::now();
    let mut submitted = VecDeque::new();
    let mut waiting = units.iter();
    for index in 0..units.len() {
        while decoder.pending() < in_flight
            && let Some(unit) = waiting.next()
        {
            submitted.push_back(Instant::now());
            decoder.submit(unit)?;
        }
        let picture = decoder.receive().ok_or("no picture is queued")?;
        let picture = picture.map_err(|e| format!("picture {index}: {e}"))?;
        let since = submitted.pop_front().ok_or("no picture is queued")?;
        each(index, &picture, since.elapsed())?;
        decoder.recycle(picture);
    }
    Ok(start.elapsed())
}

fn bench(units: &[&[u8]], in_flight: usize) -> Result<()> {
    let mut decoder = EntropyDecoder::new(THREADS, false)?;
    run(&mut decoder, &units[..1], 1, |_, _, _| Ok(()))?;
    let (mut key, mut words) = (Vec::new(), 0);
    let wall = run(&mut decoder, units, in_flight, |_, picture, since| {
        if in_flight == 1 && picture.key {
            key.push(since.as_secs_f64() * 1e3);
        }
        let slices = picture.slices.iter();
        words += slices.map(|s| s.coefficients.len()).sum::<usize>();
        Ok(())
    })?
    .as_secs_f64()
        * 1e3;
    key.sort_by(f64::total_cmp);
    let median = match key.len() {
        0 => "null".into(),
        n => format!("{:.4}", (key[(n - 1) / 2] + key[n / 2]) / 2.0),
    };
    println!(
        "{{\"side\":\"entropy\",\"threads\":{THREADS},\"in_flight\":{in_flight},\"frames\":{},\"coefficients\":{words},\"wall_ms\":{wall:.3},\"per_picture_ms\":{:.4},\"key_latency_ms\":{median}}}",
        units.len(),
        wall / units.len() as f64,
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (mode, path, in_flight) = match args[..] {
        ["--bench", "entropy", count, path] => {
            ("--bench", path, count.parse::<NonZeroUsize>()?.get())
        }
        [mode @ ("--pictures" | "--qp"), path] => (mode, path, 8),
        [path] => ("", path, 8),
        _ => return Err(USAGE.into()),
    };
    let data = std::fs::read(path)?;
    let units = access_units(&data);
    if units.is_empty() {
        return Err("no pictures".into());
    }
    if mode == "--bench" {
        return bench(&units, in_flight);
    }
    let mut out = std::io::BufWriter::new(std::io::stdout().lock());
    let mut decoder = EntropyDecoder::new(THREADS, true)?;
    run(&mut decoder, &units, in_flight, |_, picture, _| {
        match mode {
            "--pictures" => {
                let (checksum, symbols) = picture.checksum();
                let macroblocks = picture.width * picture.height;
                let slices = picture.slices.len();
                writeln!(out, "{slices} {macroblocks} {checksum:08x} {symbols}")?;
            }
            "--qp" => {
                for macroblock in picture.slices.iter().flat_map(|s| &s.macroblocks) {
                    write!(out, "{} ", macroblock.qp[0])?;
                }
                writeln!(out)?;
            }
            _ => {}
        }
        Ok(())
    })?;
    out.flush()?;
    eprintln!("{} pictures: every slice ends on its last bit", units.len());
    Ok(())
}

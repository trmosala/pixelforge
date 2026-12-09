//! Parse the slice data of an H.264 Annex B stream on the GPU, or time it.
//!
//! `h264_entropy clip.264` parses every picture and fails unless each slice ends on its
//! last bit and each picture's slices hold exactly its macroblocks. `--pictures` prints a
//! line per picture, and `--dump out.bin` writes the buffers of the whole clip for
//! `tools/h264_entropy_host.cpp`, which prints the same lines from the CPU.
//!
//! `h264_entropy --bench gpu IN_FLIGHT clip.264` times the entropy pass alone, with
//! `IN_FLIGHT` pictures in one dispatch. `h264_entropy --bench cpu THREADS clip.264` times
//! FFmpeg's whole decode with that many frame threads, then the upload of its planes to
//! R16_UINT textures; it needs the `ffmpeg` feature and `RUSTFLAGS=-L<ffmpeg>/lib`. Both
//! keep the clip in memory, print one JSON line, and end a picture when it is done on the
//! GPU: parsed, or in the consumer's textures. `tools/bench-h264-entropy.sh` interleaves
//! the sides and `tools/bench-h264-entropy-summary.py` applies the gates.
//! `--bench window N` is an experiment: N pictures queued as N separate dispatches.

use pixelforge::{
    VideoContext, VideoContextBuilder,
    decoder::h264_entropy::{EntropyParser, Headers, ParsedPicture, access_units},
};
use std::time::Instant;

#[cfg(feature = "ffmpeg")]
#[path = "../consumer.rs"]
mod consumer;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn ms(from: Instant, to: Instant) -> f64 {
    (to - from).as_secs_f64() * 1e3
}

fn summary(name: &str, values: &[f64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return format!("\"{name}\":null");
    }
    let list: Vec<_> = values.iter().map(|v| format!("{v:.4}")).collect();
    format!(
        "\"{name}\":{{\"median\":{:.4},\"p95\":{:.4},\"min\":{:.4},\"max\":{:.4},\"all\":[{}]}}",
        (sorted[(n - 1) / 2] + sorted[n / 2]) / 2.0,
        sorted[((n * 95).div_ceil(100)).saturating_sub(1)],
        sorted[0],
        sorted[n - 1],
        list.join(",")
    )
}

/// The entropy pass alone. A batch of `in_flight` pictures is one dispatch; the next is
/// submitted when it is done. The first batch runs once before the clock starts, so the
/// pipeline and the buffers exist, as side A's decoder is open before its clock starts.
fn bench_gpu(ctx: VideoContext, units: &[&[u8]], in_flight: usize) -> Result<String> {
    let mut parser = EntropyParser::new(ctx)?;
    parser.submit(&units[..in_flight.min(units.len())])?;
    parser.receive()?;
    let (mut frame, mut batch, mut key) = (Vec::new(), Vec::new(), Vec::new());
    let (mut symbols, mut slices) = (0, 0);
    let start = Instant::now();
    let mut previous = start;
    for (index, chunk) in units.chunks(in_flight).enumerate() {
        let submitted = Instant::now();
        parser.submit(chunk)?;
        let pictures = parser
            .receive()
            .map_err(|e| format!("batch {index}: {e}"))?;
        let done = Instant::now();
        // The pictures of a batch are all ready at once: one interval, then zeros.
        frame.push(ms(previous, done));
        frame.extend(std::iter::repeat_n(0.0, chunk.len() - 1));
        batch.push(ms(submitted, done));
        if in_flight == 1 && pictures[0].key {
            key.push(ms(submitted, done));
        }
        symbols += pictures.iter().map(|p| p.symbols).sum::<u64>();
        slices += pictures.iter().map(|p| p.slices).sum::<u32>();
        previous = done;
    }
    let wall = ms(start, previous);
    Ok(format!(
        "{{\"side\":\"gpu\",\"in_flight\":{in_flight},\"frames\":{},\"slices\":{slices},\"symbols\":{symbols},\"wall_ms\":{wall:.3},\"per_picture_ms\":{:.4},{},{},{}}}",
        units.len(),
        wall / units.len() as f64,
        summary("frame_ms", &frame),
        summary("batch_ms", &batch),
        summary("key_latency_ms", &key),
    ))
}

/// An experiment beside `bench_gpu`: `in_flight` parsers, each with one picture in its own
/// dispatch, taken in turn, so up to that many dispatches are queued at once. It shows
/// whether the device runs separate dispatches side by side.
fn bench_window(ctx: VideoContext, units: &[&[u8]], in_flight: usize) -> Result<String> {
    let mut parsers = Vec::new();
    for _ in 0..in_flight {
        let mut parser = EntropyParser::new(ctx.clone())?;
        parser.submit(&units[..1])?;
        parser.receive()?;
        parsers.push((parser, None));
    }
    let mut latency = Vec::new();
    let start = Instant::now();
    for (index, unit) in units.iter().enumerate() {
        let (parser, submitted) = &mut parsers[index % in_flight];
        if let Some(at) = submitted.take() {
            parser.receive()?;
            latency.push(ms(at, Instant::now()));
        }
        parser.submit(&[unit])?;
        *submitted = Some(Instant::now());
    }
    for index in units.len()..units.len() + in_flight {
        let (parser, submitted) = &mut parsers[index % in_flight];
        if let Some(at) = submitted.take() {
            parser.receive()?;
            latency.push(ms(at, Instant::now()));
        }
    }
    let wall = ms(start, Instant::now());
    Ok(format!(
        "{{\"side\":\"window\",\"in_flight\":{in_flight},\"frames\":{},\"wall_ms\":{wall:.3},\"per_picture_ms\":{:.4},{}}}",
        units.len(),
        wall / units.len() as f64,
        summary("latency_ms", &latency),
    ))
}

/// The head of FFmpeg's `AVPacket`, `AVFrame` and `AVPixFmtDescriptor`, which is all this
/// reads.
#[cfg(feature = "ffmpeg")]
mod ffmpeg {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct Packet {
        pub buf: *mut c_void,
        pub pts: i64,
        pub dts: i64,
        pub data: *mut u8,
        pub size: c_int,
    }
    #[repr(C)]
    pub struct Frame {
        pub data: [*mut u8; 8],
        pub linesize: [c_int; 8],
        pub extended_data: *mut *mut u8,
        pub width: c_int,
        pub height: c_int,
        pub nb_samples: c_int,
        pub format: c_int,
    }
    #[repr(C)]
    pub struct PixelFormat {
        pub name: *const c_char,
        pub nb_components: u8,
        pub log2_chroma_w: u8,
        pub log2_chroma_h: u8,
    }
    #[link(name = "avcodec")]
    #[link(name = "avutil")]
    unsafe extern "C" {
        pub fn avcodec_find_decoder_by_name(name: *const c_char) -> *const c_void;
        pub fn avcodec_alloc_context3(codec: *const c_void) -> *mut c_void;
        pub fn avcodec_open2(ctx: *mut c_void, codec: *const c_void, options: *mut c_void)
        -> c_int;
        pub fn avcodec_send_packet(ctx: *mut c_void, packet: *const Packet) -> c_int;
        pub fn avcodec_receive_frame(ctx: *mut c_void, frame: *mut Frame) -> c_int;
        pub fn av_opt_set(
            obj: *mut c_void,
            name: *const c_char,
            value: *const c_char,
            flags: c_int,
        ) -> c_int;
        pub fn av_packet_alloc() -> *mut Packet;
        pub fn av_new_packet(packet: *mut Packet, size: c_int) -> c_int;
        pub fn av_frame_alloc() -> *mut Frame;
        pub fn av_frame_unref(frame: *mut Frame);
        pub fn av_pix_fmt_desc_get(format: c_int) -> *const PixelFormat;
    }
}

/// FFmpeg's whole decode with frame threads, and each picture's planes uploaded as it
/// comes out. The decoder holds back as many pictures as it has threads, so the first
/// intervals are long and the last are short; the run's elapsed time counts them all.
#[cfg(feature = "ffmpeg")]
fn bench_cpu(ctx: VideoContext, units: &[&[u8]], threads: usize) -> Result<String> {
    use ffmpeg::*;
    let (mut frame_ms, mut decode_ms, mut transfer_ms) = (Vec::new(), Vec::new(), Vec::new());
    // The process exits after the run, so the codec objects are not freed.
    unsafe {
        let codec = avcodec_find_decoder_by_name(c"h264".as_ptr());
        if codec.is_null() {
            return Err("this FFmpeg has no h264 decoder".into());
        }
        let av = avcodec_alloc_context3(codec);
        let count = std::ffi::CString::new(threads.to_string())?;
        if av.is_null()
            || av_opt_set(av, c"threads".as_ptr(), count.as_ptr(), 0) < 0
            || av_opt_set(av, c"thread_type".as_ptr(), c"frame".as_ptr(), 0) < 0
            || avcodec_open2(av, codec, std::ptr::null_mut()) < 0
        {
            return Err("cannot open the h264 decoder".into());
        }
        // Reference-counted packets, as a demuxer hands them over.
        let mut resident = Vec::new();
        for data in units {
            let packet = av_packet_alloc();
            if packet.is_null() || av_new_packet(packet, data.len() as i32) < 0 {
                return Err("cannot allocate a packet".into());
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), (*packet).data, data.len());
            resident.push(packet.cast_const());
        }
        // A null packet drains the pictures the threads still hold.
        resident.push(std::ptr::null());
        let frame = av_frame_alloc();
        let mut consumer = None;
        let start = Instant::now();
        let mut previous = start;
        for packet in resident {
            if avcodec_send_packet(av, packet) < 0 {
                return Err(
                    format!("picture {}: FFmpeg refused the packet", frame_ms.len()).into(),
                );
            }
            while avcodec_receive_frame(av, frame) >= 0 {
                let received = Instant::now();
                let f = &*frame;
                let size = (f.width as u32, f.height as u32);
                let layout = av_pix_fmt_desc_get(f.format);
                if layout.is_null() || (*layout).nb_components != 3 {
                    return Err("expected three planes from FFmpeg".into());
                }
                let chroma = (
                    size.0.div_ceil(1 << (*layout).log2_chroma_w),
                    size.1.div_ceil(1 << (*layout).log2_chroma_h),
                );
                // The upload copies whole rows of 16-bit samples from each plane.
                let rows = [size.0, chroma.0, chroma.0].map(|width| 2 * i64::from(width));
                if (0..3).any(|i| f.data[i].is_null() || i64::from(f.linesize[i]) < rows[i]) {
                    return Err("expected rows of 16-bit samples from FFmpeg".into());
                }
                // The textures are made on the first picture, inside its interval, and
                // every later picture must have its size and layout.
                let (textures, made_for) = match &consumer {
                    Some(made) => made,
                    None => {
                        let textures = consumer::Consumer::new(
                            &ctx,
                            size,
                            chroma,
                            ash::vk::Format::R16_UINT,
                            true,
                        )?;
                        consumer.insert((textures, (size, chroma)))
                    }
                };
                if *made_for != (size, chroma) {
                    return Err("the pictures change size or chroma layout".into());
                }
                textures
                    .upload([0, 1, 2].map(|i| (f.data[i].cast_const(), f.linesize[i] as usize)))?;
                av_frame_unref(frame);
                let end = Instant::now();
                frame_ms.push(ms(previous, end));
                transfer_ms.push(ms(received, end));
                decode_ms.push(ms(previous, received));
                previous = end;
            }
        }
        if frame_ms.len() != units.len() {
            return Err(format!(
                "FFmpeg returned {} of {} pictures",
                frame_ms.len(),
                units.len()
            )
            .into());
        }
        let wall = ms(start, previous);
        Ok(format!(
            "{{\"side\":\"cpu\",\"threads\":{threads},\"frames\":{},\"wall_ms\":{wall:.3},\"per_picture_ms\":{:.4},{},{},{}}}",
            units.len(),
            wall / units.len() as f64,
            summary("frame_ms", &frame_ms),
            summary("decode_ms", &decode_ms),
            summary("transfer_ms", &transfer_ms),
        ))
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let mut args = std::env::args().skip(1).peekable();
    let usage = "usage: h264_entropy [--pictures] [--batch N] [--dump OUT] clip.264 | --bench gpu|cpu N clip.264";
    let bench = if args.next_if(|a| a == "--bench").is_some() {
        let side = args.next().ok_or(usage)?;
        let count: std::num::NonZeroUsize = args.next().ok_or(usage)?.parse()?;
        Some((side, count.get()))
    } else {
        None
    };
    let lines = args.next_if(|a| a == "--pictures").is_some();
    let batch = if args.next_if(|a| a == "--batch").is_some() {
        args.next()
            .ok_or(usage)?
            .parse::<std::num::NonZeroUsize>()?
            .get()
    } else {
        8
    };
    let dump = if args.next_if(|a| a == "--dump").is_some() {
        Some(args.next().ok_or(usage)?)
    } else {
        None
    };
    let data = std::fs::read(args.next().ok_or(usage)?)?;
    let units = access_units(&data);
    if units.is_empty() {
        return Err("no pictures".into());
    }
    if let Some(path) = dump {
        let image = Headers::default().prepare(&units)?.host_image();
        let bytes: Vec<_> = image.into_iter().map(u32::to_le_bytes).collect();
        return Ok(std::fs::write(path, bytes.as_flattened())?);
    }
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let Some((side, count)) = bench else {
        let mut parser = EntropyParser::new(ctx)?;
        let mut pictures: Vec<ParsedPicture> = Vec::new();
        for chunk in units.chunks(batch) {
            parser.submit(chunk)?;
            let at = pictures.len();
            pictures.extend(
                parser
                    .receive()
                    .map_err(|e| format!("from picture {at}: {e}"))?,
            );
        }
        if lines {
            for p in &pictures {
                println!(
                    "{} {} {:08x} {}",
                    p.slices, p.macroblocks, p.checksum, p.symbols
                );
            }
        }
        let total = |f: fn(&ParsedPicture) -> u64| pictures.iter().map(f).sum::<u64>();
        eprintln!(
            "{} pictures ({} key), {} slices, {} macroblocks, {} {}: every slice ends on its last bit",
            pictures.len(),
            pictures.iter().filter(|p| p.key).count(),
            total(|p| p.slices.into()),
            total(|p| p.macroblocks.into()),
            total(|p| p.symbols),
            if pictures[0].cabac {
                "CABAC bins"
            } else {
                "CAVLC bits"
            },
        );
        return Ok(());
    };
    let line = match side.as_str() {
        "gpu" => bench_gpu(ctx, &units, count)?,
        "window" => bench_window(ctx, &units, count)?,
        #[cfg(feature = "ffmpeg")]
        "cpu" => bench_cpu(ctx, &units, count)?,
        _ => return Err("unknown side, or built without the ffmpeg feature".into()),
    };
    println!("{line}");
    Ok(())
}

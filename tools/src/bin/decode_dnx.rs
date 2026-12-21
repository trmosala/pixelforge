//! Decode concatenated raw DNxHD or DNxHR packets, or time them. To extract from MOV:
//! `ffmpeg -i clip.mov -map 0:v:0 -c:v copy -f data frames.dnx`.
//!
//! Usage: `decode_dnx frames.dnx out.yuv` writes Y, Cb and Cr without padding,
//! as bytes at 8 bits and little-endian u16 at 10, which
//! `ffmpeg -c:v dnxhd -i clip.mov -f rawvideo` matches byte for byte.
//!
//! `decode_dnx --bench gpu|cpu REPEATS [--threads N] [--streams N] frames.dnx`
//! keeps the packets in memory and prints one JSON line. It takes 10-bit
//! 4:2:2 clips. `--streams` decodes the clip that many times at once on one
//! device, each stream on its own thread with its own decoder and textures,
//! and reports every stream's frame times together. Each frame ends when its three
//! planes are in consumer textures: `gpu` decodes with two frames in flight and
//! copies the R32_UINT planes on the GPU, `cpu` decodes with FFmpeg slice
//! threads and uploads R16_UINT planes from one mapped staging buffer. A frame
//! time is the interval between two such ends. Its decode share is that
//! interval less the copy or upload. `cpu` needs the `ffmpeg` feature and
//! `RUSTFLAGS=-L<ffmpeg>/lib`. `tools/bench-dnx.sh` interleaves the two sides
//! and `tools/bench-dnx-summary.py` tabulates its output.

#[path = "../consumer.rs"]
mod consumer;

use ash::vk;
use consumer::{Consumer, Result, summary};
use pixelforge::{
    VideoContext, VideoContextBuilder,
    decoder::dnx::{DnxDecoder, MAX_FRAME_BYTES, frame_size},
};
use std::{io::Write, time::Instant};

/// Frames of one profile and picture size all have the same length.
fn split(mut data: &[u8]) -> Result<Vec<&[u8]>> {
    let mut packets = Vec::new();
    while !data.is_empty() {
        let size = frame_size(data).ok_or("truncated frame header or unknown profile")?;
        if !(0x280..=MAX_FRAME_BYTES).contains(&size) {
            return Err("invalid frame size".into());
        }
        packets.push(data.split_off(..size).ok_or("truncated frame")?);
    }
    if packets.is_empty() {
        return Err("no frames".into());
    }
    Ok(packets)
}

/// The head of FFmpeg's `AVPacket` and `AVFrame`, which is all this reads.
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
    }
}

struct Times {
    frame: Vec<f64>,
    decode: Vec<f64>,
    transfer: Vec<f64>,
}

impl Times {
    /// `received` is when the decoded frame was in hand, `previous` the last
    /// frame's end.
    fn push(&mut self, previous: &mut Instant, received: Instant) {
        let end = Instant::now();
        let frame = (end - *previous).as_secs_f64() * 1e3;
        let transfer = (end - received).as_secs_f64() * 1e3;
        self.frame.push(frame);
        self.transfer.push(transfer);
        self.decode.push(frame - transfer);
        *previous = end;
    }
}

fn bench_gpu(
    ctx: VideoContext,
    packets: &[&[u8]],
    total: usize,
    size: (u32, u32),
    start: &std::sync::Barrier,
) -> Result<Times> {
    let consumer = Consumer::new(&ctx, size.0, size.1, vk::Format::R32_UINT, false);
    let decoder = DnxDecoder::new(ctx);
    // A stream that failed to set up must still release the others.
    start.wait();
    let (consumer, mut decoder) = (consumer?, decoder?);
    let mut times = Times {
        frame: Vec::new(),
        decode: Vec::new(),
        transfer: Vec::new(),
    };
    let mut submitted = 0;
    let mut refill = |decoder: &mut DnxDecoder| -> Result<()> {
        while submitted < total && decoder.try_submit(packets[submitted % packets.len()])? {
            submitted += 1;
        }
        Ok(())
    };
    let mut previous = Instant::now();
    for index in 0..total {
        refill(&mut decoder)?;
        let frame = decoder
            .receive()
            .map_err(|e| format!("frame {index}: {e}"))?
            .ok_or("missing queued frame")?;
        // Keep two frames on the GPU while this one is copied.
        refill(&mut decoder)?;
        let received = Instant::now();
        consumer.copy(&frame)?;
        times.push(&mut previous, received);
    }
    Ok(times)
}

#[cfg(feature = "ffmpeg")]
fn bench_cpu(
    ctx: VideoContext,
    packets: &[&[u8]],
    total: usize,
    size: (u32, u32),
    threads: usize,
    start: &std::sync::Barrier,
) -> Result<Times> {
    use ffmpeg::*;
    let consumer = Consumer::new(&ctx, size.0, size.1, vk::Format::R16_UINT, true);
    start.wait();
    let consumer = consumer?;
    let mut times = Times {
        frame: Vec::new(),
        decode: Vec::new(),
        transfer: Vec::new(),
    };
    // The process exits after the run, so the codec objects are not freed.
    unsafe {
        let codec = avcodec_find_decoder_by_name(c"dnxhd".as_ptr());
        if codec.is_null() {
            return Err("this FFmpeg has no dnxhd decoder".into());
        }
        let av = avcodec_alloc_context3(codec);
        let threads = std::ffi::CString::new(threads.to_string())?;
        if av.is_null()
            || av_opt_set(av, c"threads".as_ptr(), threads.as_ptr(), 0) < 0
            || av_opt_set(av, c"thread_type".as_ptr(), c"slice".as_ptr(), 0) < 0
            || avcodec_open2(av, codec, std::ptr::null_mut()) < 0
        {
            return Err("cannot open the dnxhd decoder".into());
        }
        // Reference-counted packets, as a demuxer hands them over: sending
        // one takes a reference instead of copying the frame.
        let mut resident = Vec::new();
        for data in packets {
            let packet = av_packet_alloc();
            if packet.is_null() || av_new_packet(packet, data.len() as i32) < 0 {
                return Err("cannot allocate a packet".into());
            }
            std::ptr::copy_nonoverlapping(data.as_ptr(), (*packet).data, data.len());
            resident.push(packet);
        }
        let frame = av_frame_alloc();
        let mut previous = Instant::now();
        for index in 0..total {
            if avcodec_send_packet(av, resident[index % resident.len()]) < 0
                || avcodec_receive_frame(av, frame) < 0
            {
                return Err(format!("frame {index}: FFmpeg decode failed").into());
            }
            let received = Instant::now();
            let f = &*frame;
            if (f.width as u32, f.height as u32) != size || f.linesize[0] < f.width * 2 {
                return Err("unexpected FFmpeg frame layout".into());
            }
            consumer.upload([0, 1, 2].map(|i| (f.data[i].cast_const(), f.linesize[i] as usize)))?;
            av_frame_unref(frame);
            times.push(&mut previous, received);
        }
    }
    Ok(times)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let mut args = std::env::args().skip(1).peekable();
    let bench = if args.next_if(|a| a == "--bench").is_some() {
        let side = args.next().ok_or("expected gpu or cpu")?;
        let repeats: std::num::NonZeroUsize =
            args.next().ok_or("expected repeat count")?.parse()?;
        Some((side, repeats.get()))
    } else {
        None
    };
    let threads = if args.next_if(|a| a == "--threads").is_some() {
        args.next().ok_or("expected thread count")?.parse()?
    } else {
        std::thread::available_parallelism()?.get()
    };
    let streams = if args.next_if(|a| a == "--streams").is_some() {
        let streams: std::num::NonZeroUsize =
            args.next().ok_or("expected stream count")?.parse()?;
        streams.get()
    } else {
        1
    };
    let data = std::fs::read(args.next().ok_or("usage: decode_dnx frames.dnx out.yuv")?)?;
    let packets = split(&data)?;
    let size = (
        u32::from(u16::from_be_bytes([data[0x1a], data[0x1b]])),
        u32::from(u16::from_be_bytes([data[0x18], data[0x19]])),
    );
    let ctx = VideoContextBuilder::new()
        .enable_validation(std::env::var_os("PIXELFORGE_VALIDATION").is_some())
        .build()?;
    let Some((side, repeats)) = bench else {
        let mut out = std::io::BufWriter::new(std::fs::File::create(
            args.next().ok_or("expected an output path")?,
        )?);
        let mut decoder = DnxDecoder::new(ctx)?;
        for (index, packet) in packets.iter().enumerate() {
            let mut frame = decoder
                .decode(packet)
                .map_err(|e| format!("frame {index}: {e}"))?;
            let eight = frame.bit_depth() == 8;
            for plane in decoder.download(&mut frame)? {
                if eight {
                    let bytes: Vec<_> = plane.into_iter().map(|code| code as u8).collect();
                    out.write_all(&bytes)?;
                } else {
                    let bytes: Vec<_> = plane.into_iter().map(u16::to_le_bytes).collect();
                    out.write_all(bytes.as_flattened())?;
                }
            }
        }
        out.flush()?;
        return Ok(());
    };
    let total = packets
        .len()
        .checked_mul(repeats)
        .ok_or("too many frames")?;
    // The textures and the CPU upload are laid out for 10-bit 4:2:2.
    if data[0x21] >> 5 != 2 || data[0x2c] & 0x40 != 0 {
        return Err("--bench takes 10-bit 4:2:2 clips".into());
    }
    if !matches!(side.as_str(), "gpu" | "cpu") || (side == "cpu" && !cfg!(feature = "ffmpeg")) {
        return Err("unknown side, or built without the ffmpeg feature".into());
    }
    // Every stream is ready before any of them starts its clock.
    let start = std::sync::Barrier::new(streams);
    let wall = Instant::now();
    let runs: Vec<std::result::Result<Times, String>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..streams)
            .map(|_| {
                let (ctx, packets, start, side) = (ctx.clone(), &packets, &start, side.as_str());
                scope.spawn(move || {
                    let run = match side {
                        "gpu" => bench_gpu(ctx, packets, total, size, start),
                        #[cfg(feature = "ffmpeg")]
                        _ => bench_cpu(ctx, packets, total, size, threads, start),
                        #[cfg(not(feature = "ffmpeg"))]
                        _ => unreachable!("checked above"),
                    };
                    run.map_err(|error| error.to_string())
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("stream thread"))
            .collect()
    });
    let mut times = Times {
        frame: Vec::new(),
        decode: Vec::new(),
        transfer: Vec::new(),
    };
    for run in runs {
        let run = run?;
        times.frame.extend(run.frame);
        times.decode.extend(run.decode);
        times.transfer.extend(run.transfer);
    }
    println!(
        "{{\"side\":\"{side}\",\"width\":{},\"height\":{},\"frames\":{total},\"streams\":{streams},\"threads\":{threads},\"wall_ms\":{:.3},{},{},{}}}",
        size.0,
        size.1,
        wall.elapsed().as_secs_f64() * 1e3,
        summary("frame_ms", &times.frame),
        summary("decode_ms", &times.decode),
        summary("transfer_ms", &times.transfer),
    );
    Ok(())
}

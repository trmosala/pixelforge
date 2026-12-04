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

use ash::vk;
use pixelforge::{
    VideoContext, VideoContextBuilder,
    decoder::dnx::{DnxDecoder, DnxFrame, MAX_FRAME_BYTES, frame_size},
};
use std::{io::Write, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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

/// Three single-plane textures standing in for a renderer's, with the staging
/// buffer and command buffer that fill them.
struct Consumer {
    ctx: VideoContext,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    images: Vec<(vk::Image, vk::DeviceMemory, vk::Extent3D)>,
    staging: Option<(vk::Buffer, vk::DeviceMemory, *mut u8)>,
}

const COLOR: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    mip_level: 0,
    base_array_layer: 0,
    layer_count: 1,
};
const RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

impl Consumer {
    /// `staging` asks for a mapped upload buffer holding all three planes,
    /// with chroma at half width.
    fn new(
        ctx: &VideoContext,
        width: u32,
        height: u32,
        format: vk::Format,
        staging: bool,
    ) -> Result<Self> {
        let d = ctx.device();
        let allocate = |requirements: vk::MemoryRequirements, flags| -> Result<vk::DeviceMemory> {
            let index = ctx
                .find_memory_type(requirements.memory_type_bits, flags)
                .ok_or("no memory type")?;
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(index);
            Ok(unsafe { d.allocate_memory(&info, None) }?)
        };
        unsafe {
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(ctx.transfer_queue_family())
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let cmd = d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )?[0];
            let mut images = Vec::new();
            let mut bytes = 0;
            for plane_width in [width, width.div_ceil(2), width.div_ceil(2)] {
                let extent = vk::Extent3D {
                    width: plane_width,
                    height,
                    depth: 1,
                };
                let image = d.create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(extent)
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED),
                    None,
                )?;
                let memory = allocate(
                    d.get_image_memory_requirements(image),
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?;
                d.bind_image_memory(image, memory, 0)?;
                images.push((image, memory, extent));
                bytes += u64::from(plane_width) * u64::from(height) * 2;
            }
            let staging = if staging {
                let buffer = d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::TRANSFER_SRC),
                    None,
                )?;
                let memory = allocate(
                    d.get_buffer_memory_requirements(buffer),
                    vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                )?;
                d.bind_buffer_memory(buffer, memory, 0)?;
                let mapped = d.map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())?;
                Some((buffer, memory, mapped.cast()))
            } else {
                None
            };
            Ok(Self {
                ctx: ctx.clone(),
                queue: ctx.transfer_queue(),
                pool,
                cmd,
                fence: d.create_fence(&vk::FenceCreateInfo::default(), None)?,
                images,
                staging,
            })
        }
    }

    /// Record `fill` between the layout changes a sampled texture needs, then
    /// submit after `wait` and block until the textures hold the frame.
    fn fill(
        &self,
        wait: Option<pixelforge::TimelinePoint>,
        fill: impl FnOnce(vk::CommandBuffer),
    ) -> Result<()> {
        let d = self.ctx.device();
        let barrier = |old, new, src, dst| {
            let barriers: Vec<_> = self
                .images
                .iter()
                .map(|&(image, ..)| {
                    vk::ImageMemoryBarrier::default()
                        .image(image)
                        .subresource_range(RANGE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .old_layout(old)
                        .new_layout(new)
                        .src_access_mask(src)
                        .dst_access_mask(dst)
                })
                .collect();
            unsafe {
                d.cmd_pipeline_barrier(
                    self.cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                )
            };
        };
        unsafe {
            d.begin_command_buffer(
                self.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            // The previous contents are replaced whole.
            barrier(
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
            );
            fill(self.cmd);
            barrier(
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_READ,
            );
            d.end_command_buffer(self.cmd)?;
            let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd)];
            let waits: Vec<_> = wait
                .iter()
                .map(|point| {
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(point.semaphore)
                        .value(point.value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                })
                .collect();
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(&cmds)
                .wait_semaphore_infos(&waits);
            d.reset_fences(&[self.fence])?;
            self.ctx.submit2(self.queue, &[submit], self.fence)?;
            d.wait_for_fences(&[self.fence], true, u64::MAX)?;
        }
        Ok(())
    }

    /// The GPU side: copy the decoder's three planes, as a renderer on another
    /// queue would, and restore their layout for the decoder's pool.
    fn copy(&self, frame: &DnxFrame) -> Result<()> {
        let d = self.ctx.device();
        let sources = |old, new, src, dst| {
            let barriers: Vec<_> = frame
                .planes()
                .iter()
                .map(|plane| {
                    vk::ImageMemoryBarrier::default()
                        .image(plane.image())
                        .subresource_range(RANGE)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .old_layout(old)
                        .new_layout(new)
                        .src_access_mask(src)
                        .dst_access_mask(dst)
                })
                .collect();
            move |cmd| unsafe {
                d.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &barriers,
                )
            }
        };
        let general = vk::ImageLayout::GENERAL;
        let source = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let read = vk::AccessFlags::TRANSFER_READ;
        let before = sources(general, source, vk::AccessFlags::MEMORY_WRITE, read);
        let after = sources(source, general, read, vk::AccessFlags::MEMORY_READ);
        self.fill(Some(frame.ready()), |cmd| {
            before(cmd);
            for (plane, &(image, _, extent)) in frame.planes().iter().zip(&self.images) {
                let region = vk::ImageCopy::default()
                    .src_subresource(COLOR)
                    .dst_subresource(COLOR)
                    .extent(extent);
                unsafe {
                    d.cmd_copy_image(
                        cmd,
                        plane.image(),
                        source,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    )
                };
            }
            after(cmd);
        })
    }

    /// The CPU side: pack the decoder's rows into the mapped staging buffer
    /// and copy each plane to its texture.
    #[cfg(feature = "ffmpeg")]
    fn upload(&self, planes: [(*const u8, usize); 3]) -> Result<()> {
        let (buffer, _, mapped) = self.staging.ok_or("no staging buffer")?;
        let mut offset = 0;
        let mut regions = Vec::new();
        for ((data, stride), &(image, _, extent)) in planes.into_iter().zip(&self.images) {
            let row = extent.width as usize * 2;
            for y in 0..extent.height as usize {
                // Rows are `stride` apart and at least `row` bytes long. The
                // staging buffer was sized for every plane's packed rows.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.add(y * stride),
                        mapped.add(offset + y * row),
                        row,
                    )
                };
            }
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset as u64)
                .image_subresource(COLOR)
                .image_extent(extent);
            regions.push((image, region));
            offset += row * extent.height as usize;
        }
        self.fill(None, |cmd| {
            for (image, region) in regions {
                unsafe {
                    self.ctx.device().cmd_copy_buffer_to_image(
                        cmd,
                        buffer,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    )
                };
            }
        })
    }
}

impl Drop for Consumer {
    fn drop(&mut self) {
        let d = self.ctx.device();
        unsafe {
            // `fill` waits for its fence, so nothing here is still in use.
            for &(image, memory, _) in &self.images {
                d.destroy_image(image, None);
                d.free_memory(memory, None);
            }
            if let Some((buffer, memory, _)) = self.staging {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.pool, None);
        }
    }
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

fn summary(name: &str, values: &[f64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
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

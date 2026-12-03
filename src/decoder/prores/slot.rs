//! All mutable GPU resources for one pending picture.
use super::{resources::Upload, *};
use std::time::Instant;

pub(super) struct Submission {
    frame: ProResFrame,
    stages: Option<[Instant; 4]>,
    upload_record_us: f64,
}
pub(super) struct Slot {
    gpu: Pipeline,
    packet: Option<Buffer>,
    upload: Option<Upload>,
    metadata: Option<Buffer>,
    scratch: Option<Buffer>,
    status: Buffer,
    host_status: Buffer,
    images: pool::Images,
    profile: Option<profile::Profile>,
}

impl Slot {
    pub fn new(context: VideoContext) -> Result<Self> {
        Ok(Self {
            profile: profile::Profile::new(&context)?,
            packet: None,
            upload: None,
            metadata: None,
            scratch: None,
            status: Buffer::storage(
                &context,
                1,
                vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            )?,
            host_status: Buffer::readback(&context, 1)?,
            images: pool::Images::default(),
            gpu: Pipeline::new(context)?,
        })
    }

    pub fn submit(&mut self, packet: &[u8], depth: Option<u32>) -> Result<Submission> {
        let stamp = || self.profile.as_ref().map(|_| Instant::now());
        let start = stamp();
        let pic = Picture::parse(packet)?;
        let parsed = stamp();
        let ctx = &self.gpu.commands.ctx;
        let limit = ctx.device_properties().limits;
        if pic.width.max(pic.height) > limit.max_image_dimension2_d
            || 4 * packet.len().div_ceil(4).max(pic.metadata.len())
                > limit.max_storage_buffer_range as usize
        {
            return Err(PixelForgeError::NoSuitableDevice(
                "ProRes frame exceeds device limits".into(),
            ));
        }
        let rows = pic.height.div_ceil(16);
        let total: u32 = pic.scratch.iter().sum();
        let batch = if u64::from(total) * 4 <= u64::from(limit.max_storage_buffer_range) {
            3
        } else {
            1
        };
        let scratch_words = if batch == 3 {
            total
        } else {
            *pic.scratch.iter().max().unwrap()
        };
        if u64::from(scratch_words) * 4 > u64::from(limit.max_storage_buffer_range) {
            return Err(PixelForgeError::NoSuitableDevice(
                "ProRes workspace exceeds device limits".into(),
            ));
        }
        let bases = if batch == 3 {
            [0, pic.scratch[0], pic.scratch[0] + pic.scratch[1]]
        } else {
            [0; 3]
        };
        let packet_words = packet.len().div_ceil(4);
        let upload = Upload::reserve(&mut self.upload, ctx, packet_words + pic.metadata.len())?;
        let data = Buffer::reserve(&mut self.packet, ctx, packet_words)?;
        let metadata = Buffer::reserve(&mut self.metadata, ctx, pic.metadata.len())?;
        let scratch = Buffer::reserve(&mut self.scratch, ctx, scratch_words as usize)?;
        let status = &self.status;
        let host_status = &self.host_status;
        let depth = match depth {
            None if pic.chroma == 2 => 10,
            None => 12,
            Some(d) if d == 10 || (d == 12 && pic.chroma == 3) => d,
            Some(_) => {
                return Err(PixelForgeError::InvalidInput(
                    "unsupported ProRes output precision".into(),
                ));
            }
        };
        let planes = self.images.acquire(ctx, &pic, depth, &self.gpu.families)?;
        let allocated = stamp();
        self.gpu.commands.begin()?;
        let d = ctx.device();
        let cmd = self.gpu.commands.cmd;
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let access = vk::AccessFlags::SHADER_WRITE;
        let general = vk::ImageLayout::GENERAL;
        let initial: Vec<_> = planes
            .iter()
            .map(|p| {
                p.transition(
                    vk::ImageLayout::UNDEFINED,
                    general,
                    vk::AccessFlags::empty(),
                    access,
                )
            })
            .collect();
        if let Some(p) = &self.profile {
            p.stamp(cmd, 0);
        }
        let upload_start = stamp();
        upload.stage(cmd, packet, &pic.metadata, data, metadata);
        let upload_record_us = upload_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e6);
        unsafe {
            d.cmd_fill_buffer(cmd, status.handle, 0, 4, u32::MAX);
            let staged = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | access);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                stage,
                vk::DependencyFlags::empty(),
                &[staged],
                &[],
                &initial,
            );
        }
        if let Some(p) = &self.profile {
            p.stamp(cmd, 1);
        }
        let buffers = [
            (data, packet_words),
            (metadata, pic.metadata.len()),
            (status, 1),
            (scratch, scratch_words as usize),
        ]
        .map(|(buffer, words)| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer.handle)
                .range((4 * words) as u64)
        });
        for (i, plane) in planes.iter().enumerate() {
            let run_entropy = i == 0 || i == 3 || batch == 1;
            let params = [
                i as u32,
                u32::from(pic.chroma),
                depth,
                u32::from(pic.alpha),
                rows * pic.columns,
                bases[0],
                bases[1],
                bases[2],
            ];
            self.gpu.bind_plane(plane, &buffers, params);
            unsafe {
                if run_entropy {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.pipeline);
                    d.cmd_dispatch(
                        cmd,
                        (pic.columns * rows * if i == 3 { 1 } else { batch as u32 }).div_ceil(8),
                        1,
                        1,
                    );
                }
                // All component dispatches can atomically report into the same status word.
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(access)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | access);
                d.cmd_pipeline_barrier(
                    cmd,
                    stage,
                    stage,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
                if let Some(p) = &self.profile {
                    p.stamp(cmd, 2 + 2 * i as u32);
                }
                if i != 3 {
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.idct);
                    d.cmd_dispatch(cmd, pic.columns, rows, 1);
                    d.cmd_pipeline_barrier(
                        cmd,
                        stage,
                        stage,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                if let Some(p) = &self.profile {
                    p.stamp(cmd, 3 + 2 * i as u32);
                }
            }
        }
        unsafe {
            let visible = vk::MemoryBarrier::default()
                .src_access_mask(access)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ);
            d.cmd_pipeline_barrier(
                cmd,
                stage,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[visible],
                &[],
                &[],
            );
            status.copy_to(cmd, host_status);
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host],
                &[],
                &[],
            );
        }
        let recorded = stamp();
        let ready = self.gpu.commands.submit(None)?;
        let stages = match [start, parsed, allocated, recorded] {
            [Some(a), Some(b), Some(c), Some(d)] => Some([a, b, c, d]),
            _ => None,
        };
        Ok(Submission {
            frame: ProResFrame { planes, ready },
            stages,
            upload_record_us,
        })
    }

    pub fn wait(&self) -> Result<()> {
        self.gpu.commands.wait()
    }

    /// The caller has completed the slot fence before reading status or timestamps.
    pub fn result(&self, submission: Submission) -> Result<ProResFrame> {
        if let (Some(profile), Some([a, b, c, d])) = (&self.profile, submission.stages) {
            profile.log(
                [a, b, c, d, Instant::now()],
                submission.frame.planes.len(),
                submission.upload_record_us,
            )?;
        }
        let err = self.host_status.mapped(|ptr| unsafe { ptr.read() })?;
        if err != u32::MAX {
            return Err(ProResError::Entropy {
                slice: err / 4,
                plane: err % 4,
            }
            .into());
        }
        Ok(submission.frame)
    }
}

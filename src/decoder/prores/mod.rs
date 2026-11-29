//! Progressive Apple ProRes (SMPTE RDD 36:2022), decoded with Vulkan compute.

mod parser;

use thiserror::Error;

/// Frame syntax errors detected before submission or during bounded GPU entropy decoding.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProResError {
    #[error("expected an icpf ProRes frame (RAW is unsupported)")]
    Identifier,
    #[error("unsupported ProRes bitstream version {0}")]
    Version(u8),
    #[error("unsupported ProRes interlace mode {0}")]
    Interlace(u8),
    #[error("unsupported ProRes chroma format {0}")]
    Chroma(u8),
    #[error("unsupported ProRes alpha channel type or version combination {0}")]
    Alpha(u8),
    #[error("invalid ProRes dimensions or frame size")]
    Size,
    #[error("invalid ProRes {0}")]
    Syntax(&'static str),
    #[error("invalid ProRes entropy data in slice {slice}, component {plane}")]
    Entropy { slice: u32, plane: u32 },
}

mod commands;
mod pipeline;
mod profile;
mod readback;
mod resources;
use crate::{
    TimelinePoint, VideoContext,
    error::{PixelForgeError, Result},
};
use ash::vk;
use commands::Commands;
pub use parser::MAX_FRAME_BYTES;
use parser::Picture;
use pipeline::Pipeline;
use resources::Buffer;
pub use resources::ProResPlane;

/// One fully decoded, progressive frame. Planes are ordered Y, Cb, Cr, then
/// optional alpha. All have the luma height. For 4:2:2 the chroma
/// width is ceil(width / 2). For 4:4:4 all widths are equal.
///
/// Each frame owns its images and keeps the device alive independently of the
/// decoder. Images are returned in GENERAL on the compute queue after fence
/// completion. Graphics, compute and transfer families share them. A consumer
/// on another queue waits on [`ProResFrame::ready`] before reading. Users of raw
/// Vulkan handles must synchronize their queue use, restore GENERAL before
/// readback, and hold the frame until all GPU reads complete.
pub struct ProResFrame {
    planes: Vec<ProResPlane>,
    ready: TimelinePoint,
}

impl ProResFrame {
    /// Wait on this point at the first consuming stage when using another queue.
    /// Readback updates the point after restoring the plane layouts.
    pub fn ready(&self) -> TimelinePoint {
        self.ready
    }

    pub fn planes(&self) -> &[ProResPlane] {
        &self.planes
    }
    /// Color output depth. The optional alpha plane preserves its coded 8 or 16
    /// bits and reports its own depth via [`ProResPlane::bit_depth`]. The ProRes
    /// bitstream has no color source-depth field. We render 4:2:2 to 10 bits and
    /// 4:4:4 to 12, using low-aligned integer codes for all components.
    pub fn bit_depth(&self) -> u32 {
        self.planes[0].bit_depth()
    }
}

/// Frame-aligned, synchronous compute decoder for the six progressive
/// 422/4444 profiles. The frame header selects decoding and plane geometry.
/// Each call validates the complete packet structure before submitting.
/// Entropy errors reported by the shader discard the entire picture.
pub struct ProResDecoder {
    gpu: Pipeline,
    profile: Option<profile::Profile>,
    transfer: Commands,
}

impl ProResDecoder {
    pub fn new(context: VideoContext) -> Result<Self> {
        Ok(Self {
            transfer: Commands::new(
                &context,
                context.transfer_queue_family(),
                context.transfer_queue(),
            )?,
            profile: profile::Profile::new(&context)?,
            gpu: Pipeline::new(context)?,
        })
    }

    pub fn decode(&mut self, packet: &[u8]) -> Result<ProResFrame> {
        let stamp = || self.profile.as_ref().map(|_| std::time::Instant::now());
        let start = stamp();
        let pic = Picture::parse(packet)?;
        let parsed = stamp();
        let ctx = &self.gpu.commands.ctx;
        let limit = ctx.device_properties().limits;
        if pic.width.max(pic.height) > limit.max_image_dimension2_d
            || 4 * pic.words.len().max(pic.metadata.len()) > limit.max_storage_buffer_range as usize
        {
            return Err(PixelForgeError::NoSuitableDevice(
                "ProRes frame exceeds device limits".into(),
            ));
        }
        let to_device = vk::BufferUsageFlags::TRANSFER_DST;
        let from_device = vk::BufferUsageFlags::TRANSFER_SRC;
        let data = Buffer::storage(ctx, pic.words.len(), to_device)?;
        let metadata = Buffer::storage(ctx, pic.metadata.len(), to_device)?;
        let status = Buffer::storage(ctx, 1, to_device | from_device)?;
        let host_status = Buffer::readback(ctx, 1)?;
        let depth = if pic.chroma == 2 { 10 } else { 12 };
        let mut planes = Vec::new();
        for i in 0..(3 + usize::from(pic.alpha != 0)) {
            let width = if pic.chroma == 2 && i != 0 {
                pic.width.div_ceil(2)
            } else {
                pic.width
            };
            let plane_depth = if i == 3 {
                8 * u32::from(pic.alpha)
            } else {
                depth
            };
            planes.push(ProResPlane::new(
                ctx,
                width,
                pic.height,
                plane_depth,
                &self.gpu.families,
            )?);
        }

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
        data.record_upload(cmd, &pic.words);
        metadata.record_upload(cmd, &pic.metadata);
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
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.pipeline);
        }
        if let Some(p) = &self.profile {
            p.stamp(cmd, 1);
        }
        for (i, plane) in planes.iter().enumerate() {
            let set = self.gpu.sets[i];
            let buffers = [&data, &metadata, &status].map(|b| {
                vk::DescriptorBufferInfo::default()
                    .buffer(b.handle)
                    .range(vk::WHOLE_SIZE)
            });
            let image = [vk::DescriptorImageInfo::default()
                .image_view(plane.view())
                .image_layout(general)];
            let mut writes: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(binding, b)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(b))
                })
                .collect();
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&image),
            );
            let params = [i as u32, u32::from(pic.chroma), depth, u32::from(pic.alpha)]
                .map(u32::to_ne_bytes);
            unsafe {
                d.update_descriptor_sets(&writes, &[]);
                d.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gpu.layout,
                    0,
                    &[set],
                    &[],
                );
                d.cmd_push_constants(
                    cmd,
                    self.gpu.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    params.as_flattened(),
                );
                d.cmd_dispatch(cmd, pic.columns, pic.height.div_ceil(16), 1);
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
            }
        }
        if let Some(p) = &self.profile {
            p.stamp(cmd, 2);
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
            status.copy_to(cmd, &host_status);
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
        let ready = self.gpu.commands.finish(None)?;
        if let (Some(p), Some(a), Some(b), Some(c), Some(d)) =
            (&self.profile, start, parsed, allocated, recorded)
        {
            p.log([a, b, c, d, std::time::Instant::now()])?;
        }
        let err = host_status.mapped(|ptr| unsafe { ptr.read() })?;
        if err != u32::MAX {
            return Err(ProResError::Entropy {
                slice: err / 4,
                plane: err % 4,
            }
            .into());
        }
        Ok(ProResFrame { planes, ready })
    }
}

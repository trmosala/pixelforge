//! All mutable GPU resources for one pending picture.
use super::super::prores::{
    ProResPlane,
    resources::{Buffer, Upload},
};
use super::{DnxError, DnxFrame, parser::Picture, pipeline::Pipeline};
use crate::{
    VideoContext,
    error::{PixelForgeError, Result},
};
use ash::vk;
use std::sync::Arc;

pub(super) struct Slot {
    gpu: Pipeline,
    packet: Option<Buffer>,
    upload: Option<Upload>,
    metadata: Option<Buffer>,
    scratch: Option<Buffer>,
    status: Buffer,
    host_status: Buffer,
    // Plane sets of the current size. One is reused once its last lease is gone.
    images: Vec<Arc<[ProResPlane]>>,
}

impl Slot {
    pub fn new(context: VideoContext) -> Result<Self> {
        Ok(Self {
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
            images: Vec::new(),
            gpu: Pipeline::new(context)?,
        })
    }

    fn planes(&mut self, pic: &Picture) -> Result<Arc<[ProResPlane]>> {
        let extent = vk::Extent2D {
            width: pic.width,
            height: pic.height,
        };
        let chroma = if pic.cid.is_444 {
            pic.width
        } else {
            pic.width.div_ceil(2)
        };
        self.images.retain(|p| {
            p[0].extent() == extent
                && p[1].extent().width == chroma
                && p[0].bit_depth() == pic.cid.depth
        });
        if let Some(planes) = self.images.iter().find(|p| Arc::strong_count(p) == 1) {
            return Ok(planes.clone());
        }
        let ctx = &self.gpu.commands.ctx;
        let planes: Arc<[_]> = [pic.width, chroma, chroma]
            .into_iter()
            .map(|width| {
                ProResPlane::new(ctx, width, pic.height, pic.cid.depth, &self.gpu.families)
            })
            .collect::<Result<Vec<_>>>()?
            .into();
        tracing::debug!(cached = self.images.len(), "allocating a DNx plane set");
        // As for ProRes: four cached sets per slot cover a player holding a
        // three-frame queue, the shown pair and both in-flight frames.
        if self.images.len() < 4 {
            self.images.push(planes.clone());
        }
        Ok(planes)
    }

    pub fn submit(&mut self, packet: &[u8]) -> Result<DnxFrame> {
        let pic = Picture::parse(packet)?;
        let limit = self.gpu.commands.ctx.device_properties().limits;
        let packet_words = packet.len().div_ceil(4);
        // Each macroblock owns its 64-word blocks and one quantizer scale.
        let blocks = if pic.cid.is_444 { 12 } else { 8 };
        let scratch_words = (64 * blocks as usize + 1) * (pic.mb_width * pic.mb_height) as usize;
        if pic.width.max(pic.height) > limit.max_image_dimension2_d
            || pic.mb_width.max(pic.mb_height) > limit.max_compute_work_group_count[0]
            || pic.mb_height > limit.max_compute_work_group_count[1]
            || 4 * packet_words.max(pic.metadata.len()).max(scratch_words)
                > limit.max_storage_buffer_range as usize
        {
            return Err(PixelForgeError::NoSuitableDevice(
                "DNx frame exceeds device limits".into(),
            ));
        }
        let planes = self.planes(&pic)?;
        let ctx = &self.gpu.commands.ctx;
        let upload = Upload::reserve(&mut self.upload, ctx, packet_words + pic.metadata.len())?;
        let data = Buffer::reserve(&mut self.packet, ctx, packet_words)?;
        let metadata = Buffer::reserve(&mut self.metadata, ctx, pic.metadata.len())?;
        let scratch = Buffer::reserve(&mut self.scratch, ctx, scratch_words)?;
        let status = &self.status;
        self.gpu.commands.begin()?;
        let d = ctx.device();
        let cmd = self.gpu.commands.cmd;
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let access = vk::AccessFlags::SHADER_WRITE;
        let initial: Vec<_> = planes
            .iter()
            .map(|p| {
                p.transition(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags::empty(),
                    access,
                )
            })
            .collect();
        upload.stage(cmd, packet, &pic.metadata, data, metadata);
        let buffers = [
            (data, packet_words),
            (metadata, pic.metadata.len()),
            (status, 1),
            (scratch, scratch_words),
        ]
        .map(|(buffer, words)| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer.handle)
                .range((4 * words) as u64)
        });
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
            self.gpu.bind(
                &buffers,
                &planes,
                [
                    pic.mb_width,
                    pic.mb_height,
                    blocks,
                    pic.cid.depth,
                    pic.cid.level_shift,
                ],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.gpu.entropy);
            d.cmd_dispatch(cmd, pic.mb_height, 1, 1);
            // The reconstruction pass reads the tokens the row pass wrote.
            let tokens = vk::MemoryBarrier::default()
                .src_access_mask(access)
                .dst_access_mask(vk::AccessFlags::SHADER_READ);
            d.cmd_pipeline_barrier(
                cmd,
                stage,
                stage,
                vk::DependencyFlags::empty(),
                &[tokens],
                &[],
                &[],
            );
            d.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.gpu.idct[usize::from(pic.cid.is_444)],
            );
            d.cmd_dispatch(cmd, pic.mb_width, pic.mb_height, 1);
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
            status.copy_to(cmd, &self.host_status);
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
        let ready = self.gpu.commands.submit(None)?;
        Ok(DnxFrame { planes, ready })
    }

    pub fn wait(&self) -> Result<()> {
        self.gpu.commands.wait()
    }

    /// The caller has completed the slot fence before reading the status.
    pub fn result(&self, frame: DnxFrame) -> Result<DnxFrame> {
        let row = self.host_status.mapped(|ptr| unsafe { ptr.read() })?;
        if row != u32::MAX {
            return Err(DnxError::Entropy { row }.into());
        }
        Ok(frame)
    }
}

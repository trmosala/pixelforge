use super::{Buffer, ProResDecoder, ProResFrame};
use crate::error::{PixelForgeError, Result};
use ash::vk;

impl ProResDecoder {
    /// Download tightly packed, row-major native codes per plane. This reads
    /// the returned Vulkan images on the context's transfer queue. The frame
    /// must come from a decoder using this context or a clone of it.
    pub fn download(&mut self, frame: &mut ProResFrame) -> Result<Vec<Vec<u16>>> {
        let g = &mut self.transfer;
        let ctx = &g.ctx;
        if !frame.planes[0].on_device(ctx) {
            return Err(PixelForgeError::InvalidInput(
                "foreign ProRes frame context".into(),
            ));
        }
        let counts: Vec<_> = frame
            .planes
            .iter()
            .map(|p| (p.extent().width * p.extent().height) as usize)
            .collect();
        let buffer = Buffer::new(ctx, counts.iter().sum(), vk::BufferUsageFlags::TRANSFER_DST)?;
        g.begin()?;
        let d = ctx.device();
        let general = vk::ImageLayout::GENERAL;
        let copy = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let read = vk::AccessFlags::TRANSFER_READ;
        let mut offset = 0;
        for (p, &count) in frame.planes.iter().zip(&counts) {
            let region = vk::BufferImageCopy::default()
                .buffer_offset(offset as u64 * 4)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D {
                    width: p.extent().width,
                    height: p.extent().height,
                    depth: 1,
                });
            unsafe {
                d.cmd_pipeline_barrier(
                    g.cmd,
                    all,
                    transfer,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[p.transition(general, copy, vk::AccessFlags::MEMORY_WRITE, read)],
                );
                d.cmd_copy_image_to_buffer(g.cmd, p.image(), copy, buffer.handle, &[region]);
                d.cmd_pipeline_barrier(
                    g.cmd,
                    transfer,
                    all,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[p.transition(copy, general, read, vk::AccessFlags::MEMORY_READ)],
                );
            }
            offset += count;
        }
        unsafe {
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                g.cmd,
                transfer,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[host],
                &[],
                &[],
            );
        }
        frame.ready = g.finish(Some(frame.ready))?;
        buffer.mapped(|ptr| {
            let mut offset = 0;
            counts
                .into_iter()
                .map(|n| {
                    let data = unsafe { std::slice::from_raw_parts(ptr.add(offset), n) };
                    offset += n;
                    data.iter().map(|&v| v as u16).collect()
                })
                .collect()
        })
    }
}

//! Owned compute resources. Partially constructed images use the same cleanup path.

use crate::{
    VideoContext,
    error::{PixelForgeError, Result},
    video,
};
use ash::vk;

/// Every queue family that can read a decoder's images: an adopted device's renderer may
/// use another one than either pixelforge queue.
pub(in crate::decoder) fn consumer_families(ctx: &VideoContext) -> Vec<u32> {
    let properties = unsafe {
        ctx.instance()
            .get_physical_device_queue_family_properties(ctx.physical_device())
    };
    properties
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            p.queue_flags.intersects(
                vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER,
            )
        })
        .map(|(i, _)| i as u32)
        .collect()
}

/// A compute pipeline from the bytes of a SPIR-V file. The caller destroys it.
pub(in crate::decoder) fn create_compute_pipeline(
    ctx: &VideoContext,
    layout: vk::PipelineLayout,
    bytes: &[u8],
    specialization: &vk::SpecializationInfo,
) -> Result<vk::Pipeline> {
    let d = ctx.device();
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(PixelForgeError::vk("vkCreateShaderModule"))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .specialization_info(specialization)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(module, None);
        Ok(result.map_err(|(partial, e)| {
            for handle in partial {
                d.destroy_pipeline(handle, None);
            }
            PixelForgeError::vulkan("vkCreateComputePipelines", e)
        })?[0])
    }
}

pub(in crate::decoder) struct Buffer {
    context: VideoContext,
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    count: usize,
}

impl Buffer {
    const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
        vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
            | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw(),
    );

    pub fn readback(context: &VideoContext, count: usize) -> Result<Self> {
        let usage = vk::BufferUsageFlags::TRANSFER_DST;
        // Prefer cached host memory for the CPU's sequential plane reads.
        match Self::allocate(
            context,
            count,
            usage,
            Self::COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            Err(PixelForgeError::NoSuitableDevice(_)) => {
                Self::allocate(context, count, usage, Self::COHERENT)
            }
            other => other,
        }
    }

    /// Grow a per-slot allocation in 64 KiB increments as packet sizes vary.
    /// Descriptors still expose only the live length of the current packet.
    pub fn reserve<'a>(
        slot: &'a mut Option<Self>,
        ctx: &VideoContext,
        count: usize,
    ) -> Result<&'a Self> {
        if slot.as_ref().is_none_or(|buffer| buffer.count < count) {
            let limit = ctx.device_properties().limits.max_storage_buffer_range as usize / 4;
            let size = count.next_multiple_of(16384).min(limit);
            *slot = Some(Self::storage(
                ctx,
                size,
                vk::BufferUsageFlags::TRANSFER_DST,
            )?);
        }
        Ok(slot.as_ref().expect("initialized above"))
    }

    pub fn storage(
        context: &VideoContext,
        count: usize,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self> {
        Self::allocate(
            context,
            count,
            usage | vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
    }

    fn allocate(
        context: &VideoContext,
        count: usize,
        usage: vk::BufferUsageFlags,
        properties: vk::MemoryPropertyFlags,
    ) -> Result<Self> {
        let (handle, memory) = video::create_buffer(
            context.device(),
            context.memory_properties(),
            (count * 4) as u64,
            usage,
            properties,
        )?;
        Ok(Self {
            context: context.clone(),
            handle,
            memory,
            count,
        })
    }

    pub fn copy_to(&self, cmd: vk::CommandBuffer, dst: &Self) {
        debug_assert_eq!(self.count, dst.count);
        let copy = vk::BufferCopy::default().size(self.count as u64 * 4);
        unsafe {
            self.context
                .device()
                .cmd_copy_buffer(cmd, self.handle, dst.handle, &[copy])
        };
    }

    /// Private synchronous mappings. A GPU writer must have completed before reading.
    pub fn mapped<T>(&self, f: impl FnOnce(*mut u32) -> T) -> Result<T> {
        let d = self.context.device();
        let ptr = unsafe {
            d.map_memory(
                self.memory,
                0,
                (self.count * 4) as u64,
                vk::MemoryMapFlags::empty(),
            )
        }
        .map_err(PixelForgeError::vk("vkMapMemory"))?;
        let result = f(ptr.cast());
        unsafe { d.unmap_memory(self.memory) };
        Ok(result)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            self.context.device().destroy_buffer(self.handle, None);
            self.context.device().free_memory(self.memory, None);
        }
    }
}

/// One coherently mapped transfer source, used only while the slot is idle.
pub(in crate::decoder) struct Upload {
    buffer: Buffer,
    mapped: std::ptr::NonNull<u8>,
}

// The pointer addresses a Vulkan mapping owned by the buffer, independent of
// the host thread. Writing requires exclusive access to an idle slot.
unsafe impl Send for Upload {}

impl Upload {
    pub fn reserve<'a>(
        slot: &'a mut Option<Self>,
        context: &VideoContext,
        count: usize,
    ) -> Result<&'a mut Self> {
        if slot
            .as_ref()
            .is_none_or(|upload| upload.buffer.count < count)
        {
            let capacity = count.next_multiple_of(16384);
            let buffer = Buffer::allocate(
                context,
                capacity,
                vk::BufferUsageFlags::TRANSFER_SRC,
                Buffer::COHERENT,
            )?;
            let mapped = unsafe {
                context.device().map_memory(
                    buffer.memory,
                    0,
                    (capacity * 4) as u64,
                    vk::MemoryMapFlags::empty(),
                )
            }
            .map_err(PixelForgeError::vk("vkMapMemory"))?;
            *slot = Some(Self {
                buffer,
                mapped: std::ptr::NonNull::new(mapped.cast()).expect("successful Vulkan mapping"),
            });
        }
        Ok(slot.as_mut().expect("initialized above"))
    }

    /// Copy `parts` one after another into the mapping, from its first word, and from there
    /// to the start of `target`. `at` is where in the mapping they go, in words. Returns the
    /// word after the last.
    pub fn stage_parts<'a>(
        &mut self,
        cmd: vk::CommandBuffer,
        at: usize,
        parts: impl IntoIterator<Item = &'a [u32]>,
        target: &Buffer,
    ) -> usize {
        let mut end = at;
        for part in parts {
            assert!(end + part.len() <= self.buffer.count && end + part.len() - at <= target.count);
            // As in `stage`: the slot is idle and the memory coherent.
            unsafe {
                let to = self.mapped.as_ptr().cast::<u32>().add(end);
                std::ptr::copy_nonoverlapping(part.as_ptr(), to, part.len());
            }
            end += part.len();
        }
        if end > at {
            let copy = vk::BufferCopy::default()
                .src_offset(4 * at as u64)
                .size(4 * (end - at) as u64);
            let d = self.buffer.context.device();
            unsafe { d.cmd_copy_buffer(cmd, self.buffer.handle, target.handle, &[copy]) };
        }
        end
    }

    pub fn stage(
        &mut self,
        cmd: vk::CommandBuffer,
        packet: &[u8],
        metadata: &[u32],
        data: &Buffer,
        descriptors: &Buffer,
    ) {
        let packet_size = packet.len().next_multiple_of(4);
        let metadata_size = std::mem::size_of_val(metadata);
        assert!(packet_size + metadata_size <= self.buffer.count * 4);
        let dst = self.mapped.as_ptr();
        // The slot fence has completed before reuse. Coherent host writes
        // become available to the transfer commands at queue submission.
        unsafe {
            std::ptr::copy_nonoverlapping(packet.as_ptr(), dst, packet.len());
            dst.add(packet.len())
                .write_bytes(0, packet_size - packet.len());
            std::ptr::copy_nonoverlapping(
                metadata.as_ptr().cast::<u8>(),
                dst.add(packet_size),
                metadata_size,
            );
            let d = self.buffer.context.device();
            let packet_copy = vk::BufferCopy::default().size(packet_size as u64);
            d.cmd_copy_buffer(cmd, self.buffer.handle, data.handle, &[packet_copy]);
            let metadata_copy = vk::BufferCopy::default()
                .src_offset(packet_size as u64)
                .size(metadata_size as u64);
            d.cmd_copy_buffer(
                cmd,
                self.buffer.handle,
                descriptors.handle,
                &[metadata_copy],
            );
        }
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        unsafe {
            self.buffer
                .context
                .device()
                .unmap_memory(self.buffer.memory);
        }
    }
}

/// A frame-owned, single-layer R32_UINT image. Integer codes occupy the low bits.
/// The image and view are borrowed handles, valid while the frame is alive.
pub struct ProResPlane {
    context: VideoContext,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    extent: vk::Extent2D,
    depth: u32,
}

impl ProResPlane {
    pub(in crate::decoder) fn on_device(&self, ctx: &VideoContext) -> bool {
        std::ptr::eq(self.context.device(), ctx.device())
    }
    pub fn image(&self) -> vk::Image {
        self.image
    }
    pub fn view(&self) -> vk::ImageView {
        self.view
    }
    /// Number of significant low bits in this plane.
    pub fn bit_depth(&self) -> u32 {
        self.depth
    }
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }
    pub(in crate::decoder) fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    pub(in crate::decoder) fn new(
        ctx: &VideoContext,
        width: u32,
        height: u32,
        depth: u32,
        families: &[u32],
    ) -> Result<Self> {
        let d = ctx.device();
        let (families, sharing) = video::resolve_sharing_mode(families);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R32_UINT)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .sharing_mode(sharing)
            .queue_family_indices(&families)
            .usage(
                vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC,
            );
        let image =
            unsafe { d.create_image(&info, None) }.map_err(PixelForgeError::vk("vkCreateImage"))?;
        let mut plane = Self {
            context: ctx.clone(),
            depth,
            image,
            memory: vk::DeviceMemory::null(),
            view: vk::ImageView::null(),
            extent: vk::Extent2D { width, height },
        };
        plane.memory = video::allocate_and_bind_image_memory(ctx, image)?;
        let view = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(info.format)
            .subresource_range(Self::range());
        plane.view = unsafe { d.create_image_view(&view, None) }
            .map_err(PixelForgeError::vk("vkCreateImageView"))?;
        Ok(plane)
    }

    pub(in crate::decoder) fn transition(
        &self,
        old: vk::ImageLayout,
        new: vk::ImageLayout,
        src: vk::AccessFlags,
        dst: vk::AccessFlags,
    ) -> vk::ImageMemoryBarrier<'static> {
        vk::ImageMemoryBarrier::default()
            .image(self.image)
            .subresource_range(Self::range())
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .old_layout(old)
            .new_layout(new)
            .src_access_mask(src)
            .dst_access_mask(dst)
    }
}

impl Drop for ProResPlane {
    fn drop(&mut self) {
        unsafe {
            let d = self.context.device();
            d.destroy_image_view(self.view, None);
            d.destroy_image(self.image, None);
            d.free_memory(self.memory, None);
        }
    }
}

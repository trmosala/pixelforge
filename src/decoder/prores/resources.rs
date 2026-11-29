//! Owned compute resources. Partially constructed images use the same cleanup path.

use crate::{
    VideoContext,
    error::{PixelForgeError, Result},
    video,
};
use ash::vk;

pub(super) struct Buffer {
    context: VideoContext,
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    count: usize,
}

impl Buffer {
    pub fn new(context: &VideoContext, count: usize, usage: vk::BufferUsageFlags) -> Result<Self> {
        let (handle, memory) = video::create_buffer(
            context.device(),
            context.memory_properties(),
            (count * 4) as u64,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        Ok(Self {
            context: context.clone(),
            handle,
            memory,
            count,
        })
    }

    pub fn upload(context: &VideoContext, words: &[u32]) -> Result<Self> {
        let buffer = Self::new(context, words.len(), vk::BufferUsageFlags::STORAGE_BUFFER)?;
        buffer.mapped(|ptr| unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), ptr, words.len())
        })?;
        Ok(buffer)
    }

    /// Private synchronous mappings; a GPU writer must have completed before reading.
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
    pub(super) fn on_device(&self, ctx: &VideoContext) -> bool {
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
    pub(super) fn range() -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1)
    }

    pub(super) fn new(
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

    pub(super) fn transition(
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

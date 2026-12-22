//! What the benchmarks share: textures that stand in for a renderer's, and how times are
//! printed.

use ash::vk;
use pixelforge::{VideoContext, decoder::prores::ProResFrame};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Three single-plane textures standing in for a renderer's, with the staging
/// buffer and command buffer that fill them.
pub struct Consumer {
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
    pub fn new(
        ctx: &VideoContext,
        width: u32,
        height: u32,
        format: vk::Format,
        staging: bool,
    ) -> Result<Self> {
        let chroma = vk::Extent2D {
            width: width.div_ceil(2),
            height,
        };
        Self::with_chroma(ctx, width, height, chroma, format, staging)
    }

    /// As [`new`](Self::new), with chroma planes of the given size.
    pub fn with_chroma(
        ctx: &VideoContext,
        width: u32,
        height: u32,
        chroma: vk::Extent2D,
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
            let luma = vk::Extent2D { width, height };
            for plane in [luma, chroma, chroma] {
                let extent = vk::Extent3D {
                    width: plane.width,
                    height: plane.height,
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
                bytes += u64::from(plane.width) * u64::from(plane.height) * 2;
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
    pub fn copy(&self, frame: &ProResFrame) -> Result<()> {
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
    pub fn upload(&self, planes: [(*const u8, usize); 3]) -> Result<()> {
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

pub fn summary(name: &str, values: &[f64]) -> String {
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

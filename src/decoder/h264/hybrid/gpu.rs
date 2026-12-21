//! The reconstruction passes of `shader/h264_hybrid.comp` and what one picture needs to run
//! them.

use super::{Format, Macroblock, Picture, decoder::HybridFrame, tables};
use crate::{
    VideoContext,
    decoder::prores::{
        ProResPlane,
        commands::Commands,
        readback,
        resources::{Buffer, Upload, consumer_families, create_compute_pipeline},
    },
    error::{PixelForgeError, Result},
};
use ash::vk;
use std::sync::Arc;

type Planes = Arc<[ProResPlane]>;

pub(super) struct Gpu {
    passes: Arc<Passes>,
    transfer: Commands,
    pub idle: Vec<Slot>,
    /// Plane sets of the current format. One is used again once its last lease is gone, so
    /// there are as many as were ever held at once.
    planes: Vec<Planes>,
    families: Vec<u32>,
}

impl Gpu {
    pub fn new(ctx: VideoContext) -> Result<Self> {
        Ok(Self {
            transfer: Commands::new(&ctx, ctx.transfer_queue_family(), ctx.transfer_queue())?,
            families: consumer_families(&ctx),
            passes: Arc::new(Passes::new(ctx)?),
            idle: Vec::new(),
            planes: Vec::new(),
        })
    }

    pub fn slot(&mut self) -> Result<Slot> {
        match self.idle.pop() {
            Some(slot) => Ok(slot),
            None => Slot::new(self.passes.clone()),
        }
    }

    pub fn planes(&mut self, format: &Format) -> Result<Planes> {
        let (width, height) = format.visible;
        let chroma = (
            if format.chroma == 3 { width } else { width / 2 },
            if format.chroma == 1 {
                height / 2
            } else {
                height
            },
        );
        let sizes = [(width, height), chroma, chroma];
        self.planes.retain(|planes| {
            planes.iter().zip(sizes).zip(0..).all(|((p, size), c)| {
                (p.extent().width, p.extent().height) == size
                    && p.bit_depth() == format.bit_depth[usize::from(c > 0)]
            })
        });
        if let Some(planes) = self.planes.iter().find(|p| Arc::strong_count(p) == 1) {
            return Ok(planes.clone());
        }
        let limits = self.passes.ctx.device_properties().limits;
        if width.max(height) > limits.max_image_dimension2_d {
            return Err(too_large());
        }
        let planes: Planes = sizes
            .into_iter()
            .zip([0, 1, 1])
            .map(|((width, height), c)| {
                let depth = format.bit_depth[c];
                ProResPlane::new(&self.passes.ctx, width, height, depth, &self.families)
            })
            .collect::<Result<Vec<_>>>()?
            .into();
        self.planes.push(planes.clone());
        Ok(planes)
    }

    pub fn download(&mut self, frame: &mut HybridFrame) -> Result<Vec<Vec<u16>>> {
        readback::download(&mut self.transfer, frame)
    }
}

fn too_large() -> PixelForgeError {
    PixelForgeError::NoSuitableDevice("H.264 picture exceeds device limits".into())
}

/// Residual, intra, output and filter passes, shared by every slot.
struct Passes {
    ctx: VideoContext,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; 4],
}

const BUFFERS: usize = 4;

impl Passes {
    fn new(ctx: VideoContext) -> Result<Self> {
        // A failure below drops `passes`, which destroys what was created so far.
        let mut passes = Self {
            ctx: ctx.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipelines: [vk::Pipeline::null(); 4],
        };
        let d = ctx.device();
        let mut bindings = [vk::DescriptorSetLayoutBinding::default(); BUFFERS + 1];
        for (i, binding) in bindings.iter_mut().enumerate() {
            let (ty, count) = match i < BUFFERS {
                true => (vk::DescriptorType::STORAGE_BUFFER, 1),
                false => (vk::DescriptorType::STORAGE_IMAGE, 3),
            };
            *binding = binding
                .binding(i as u32)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(vk::ShaderStageFlags::COMPUTE);
        }
        unsafe {
            passes.set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;
            let layouts = [passes.set_layout];
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(32)];
            passes.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&range),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;
        }
        let shaders: [&[u8]; 4] = [
            include_bytes!("../../../../shader/h264_residual.spv"),
            include_bytes!("../../../../shader/h264_intra.spv"),
            include_bytes!("../../../../shader/h264_output.spv"),
            include_bytes!("../../../../shader/h264_filter.spv"),
        ];
        for (pipeline, bytes) in passes.pipelines.iter_mut().zip(shaders) {
            let none = vk::SpecializationInfo::default();
            *pipeline = create_compute_pipeline(&ctx, passes.layout, bytes, &none)?;
        }
        Ok(passes)
    }
}

impl Drop for Passes {
    fn drop(&mut self) {
        unsafe {
            let d = self.ctx.device();
            for pipeline in self.pipelines {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// All mutable GPU resources of one picture.
pub(super) struct Slot {
    commands: Commands,
    descriptors: vk::DescriptorPool,
    set: vk::DescriptorSet,
    upload: Option<Upload>,
    /// The bindings of the shader: metadata, coefficients, residuals and samples.
    buffers: [Option<Buffer>; BUFFERS],
    passes: Arc<Passes>,
}

impl Slot {
    fn new(passes: Arc<Passes>) -> Result<Self> {
        let ctx = &passes.ctx;
        let mut slot = Self {
            commands: Commands::new(ctx, ctx.compute_queue_family(), ctx.compute_queue())?,
            descriptors: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            upload: None,
            buffers: Default::default(),
            passes: passes.clone(),
        };
        let size = |ty, count| vk::DescriptorPoolSize {
            ty,
            descriptor_count: count,
        };
        let sizes = [
            size(vk::DescriptorType::STORAGE_BUFFER, BUFFERS as u32),
            size(vk::DescriptorType::STORAGE_IMAGE, 3),
        ];
        let layouts = [passes.set_layout];
        unsafe {
            let d = ctx.device();
            slot.descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorPool"))?;
            slot.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(slot.descriptors)
                        .set_layouts(&layouts),
                )
                .map_err(PixelForgeError::vk("vkAllocateDescriptorSets"))?[0];
        }
        Ok(slot)
    }

    pub fn wait(&self) -> Result<()> {
        self.commands.wait()
    }
    pub fn completed(&self) -> Result<bool> {
        self.commands.completed()
    }

    /// Reconstruct an intra picture into `planes`. The slot must be idle.
    pub fn submit(&mut self, picture: &mut Picture, planes: Planes) -> Result<HybridFrame> {
        // The macroblocks point into one list of coefficients for the whole picture.
        let mut coefficients = 0;
        let slices = picture.slices.iter_mut().zip(&picture.filters);
        for (index, (slice, filter)) in slices.enumerate() {
            // There are fewer than 2^18 macroblocks, and so slices. An offset is -6 to 6.
            let [alpha, beta] = filter.offsets.map(|o| (o + 6) as u32);
            let word = index as u32 | filter.disable << 18 | alpha << 20 | beta << 24;
            for macroblock in &mut slice.macroblocks {
                macroblock.first_coefficient += coefficients;
                macroblock.slice = word;
            }
            coefficients += slice.coefficients.len() as u32;
        }
        let (width, height) = (picture.width, picture.height);
        let format = &picture.format;
        let scales = tables::level_scale(&format.scaling);
        // Two samples of 16 bits a word, in macroblocks of 384, 512 or 768.
        let samples = [192, 256, 384][format.chroma as usize - 1] * width * height;
        let metadata = tables::LEVEL_SCALE as u32 + MACROBLOCK * width * height;
        // A picture without a coefficient still needs a buffer to bind.
        let words = [metadata, coefficients.max(1), samples, samples].map(|n| n as usize);

        let ctx = &self.passes.ctx;
        let limits = ctx.device_properties().limits;
        let groups = limits.max_compute_work_group_count;
        if words
            .iter()
            .any(|n| 4 * n > limits.max_storage_buffer_range as usize)
            || width.max(height) > groups[0]
            || height > groups[1]
        {
            return Err(too_large());
        }
        let upload = Upload::reserve(&mut self.upload, ctx, words[0] + words[1])?;
        for (buffer, words) in self.buffers.iter_mut().zip(words) {
            Buffer::reserve(buffer, ctx, words)?;
        }
        let buffers = self
            .buffers
            .each_ref()
            .map(|b| b.as_ref().expect("reserved"));
        self.commands.begin()?;
        let cmd = self.commands.cmd;
        let slices = &picture.slices;
        let macroblocks = slices.iter().map(|s| words_of(&s.macroblocks));
        let end = upload.stage_parts(
            cmd,
            0,
            std::iter::once(&scales[..]).chain(macroblocks),
            buffers[0],
        );
        let coefficients = slices.iter().map(|s| &s.coefficients[..]);
        upload.stage_parts(cmd, end, coefficients, buffers[1]);

        self.bind(&buffers, words, &planes);
        let d = ctx.device();
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let (read, write) = (vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_WRITE);
        let barrier = |from, to, source, target, images: &[vk::ImageMemoryBarrier]| {
            let memory = vk::MemoryBarrier::default()
                .src_access_mask(source)
                .dst_access_mask(target);
            let none = vk::DependencyFlags::empty();
            unsafe { d.cmd_pipeline_barrier(cmd, from, to, none, &[memory], &[], images) };
        };
        let run = |pipeline: usize, groups: [u32; 2]| unsafe {
            let point = vk::PipelineBindPoint::COMPUTE;
            d.cmd_bind_pipeline(cmd, point, self.passes.pipelines[pipeline]);
            d.cmd_dispatch(cmd, groups[0], groups[1], 1);
        };
        let push = |offset, words: &[u32]| unsafe {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
            let stages = vk::ShaderStageFlags::COMPUTE;
            d.cmd_push_constants(cmd, self.passes.layout, stages, offset, &bytes);
        };
        push(
            0,
            &[
                width,
                height,
                format.chroma,
                format.bit_depth[0],
                format.bit_depth[1],
                0,
                format.offset.0,
                format.offset.1,
            ],
        );
        let (undefined, general) = (vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        let nothing = vk::AccessFlags::empty();
        let initial: Vec<_> = planes
            .iter()
            .map(|p| p.transition(undefined, general, nothing, write))
            .collect();
        let copied = vk::AccessFlags::TRANSFER_WRITE;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        barrier(transfer, stage, copied, read, &initial);
        run(0, [width, height]);
        let waves = width + 2 * (height - 1);
        let run_wave = |pipeline, wave: u32| {
            push(WAVE, &[wave]);
            // The rows y of the wave's macroblocks (wave - 2 * y, y).
            let first = (wave + 1).saturating_sub(width).div_ceil(2);
            let last = (wave / 2).min(height - 1);
            run(pipeline, [last + 1 - first, 1]);
        };
        // The filter goes four waves behind. Prediction reads its neighbours before they
        // are filtered, and they are at most three waves back; the filter of a macroblock
        // changes itself and its left and upper neighbours, which are further back.
        const BEHIND: u32 = 4;
        let filtered = picture.filters.iter().any(|f| f.disable != 1);
        for wave in 0..waves + if filtered { BEHIND } else { 0 } {
            barrier(stage, stage, write, read | write, &[]);
            if wave < waves {
                run_wave(1, wave);
            }
            if filtered && wave >= BEHIND {
                run_wave(3, wave - BEHIND);
            }
        }
        barrier(stage, stage, write, read, &[]);
        let extent = planes[0].extent();
        run(2, [extent.width.div_ceil(8), extent.height.div_ceil(8)]);
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        barrier(stage, all, write, vk::AccessFlags::MEMORY_READ, &[]);
        let ready = self.commands.submit(None)?;
        Ok(HybridFrame { planes, ready })
    }

    fn bind(&self, buffers: &[&Buffer; BUFFERS], words: [usize; BUFFERS], planes: &Planes) {
        let buffers: [_; BUFFERS] = std::array::from_fn(|i| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffers[i].handle)
                .range(4 * words[i] as u64)]
        });
        let images: [_; 3] = std::array::from_fn(|i| {
            vk::DescriptorImageInfo::default()
                .image_view(planes[i].view())
                .image_layout(vk::ImageLayout::GENERAL)
        });
        let write = |binding: usize| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(binding as u32)
        };
        let mut writes: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(i, info)| {
                write(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        writes.push(
            write(BUFFERS)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&images),
        );
        unsafe {
            let d = self.passes.ctx.device();
            d.update_descriptor_sets(&writes, &[]);
            d.cmd_bind_descriptor_sets(
                self.commands.cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.passes.layout,
                0,
                &[self.set],
                &[],
            );
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let d = self.passes.ctx.device();
        unsafe { d.destroy_descriptor_pool(self.descriptors, None) };
    }
}

/// The byte offset of `wave` in the push constants.
const WAVE: u32 = 20;
/// Words of a [`Macroblock`], as the shader declares it.
const MACROBLOCK: u32 = 8;

fn words_of(macroblocks: &[Macroblock]) -> &[u32] {
    const { assert!(size_of::<Macroblock>() == 4 * MACROBLOCK as usize) };
    // Eight words of integers, an enum and a bool of one byte each, without padding.
    unsafe {
        std::slice::from_raw_parts(
            macroblocks.as_ptr().cast(),
            MACROBLOCK as usize * macroblocks.len(),
        )
    }
}

//! What the hybrid decoders have in common on the GPU: the planes and picture buffers, the
//! layout of the passes, and the resources of one picture.

use super::{HybridFrame, Layout};
use crate::{
    VideoContext,
    decoder::prores::{
        ProResPlane,
        commands::Commands,
        readback,
        resources::{Buffer, Upload, consumer_families, create_compute_pipeline},
    },
    error::{PixelForgeError, Result},
    sync::TimelinePoint,
};
use ash::vk;
use std::sync::Arc;

pub type Planes = Arc<[ProResPlane]>;

const COMPUTE: vk::PipelineStageFlags = vk::PipelineStageFlags::COMPUTE_SHADER;
const READ: vk::AccessFlags = vk::AccessFlags::SHADER_READ;
const WRITE: vk::AccessFlags = vk::AccessFlags::SHADER_WRITE;

/// The samples of every picture the decoder keeps, one region each, and the words of one.
pub struct Pictures {
    buffer: Buffer,
    region: usize,
    regions: usize,
}

impl Pictures {
    /// The words of one region.
    pub fn words(&self) -> u32 {
        self.region as u32
    }
}

pub struct Gpu {
    passes: Arc<Passes>,
    transfer: Commands,
    pub idle: Vec<Slot>,
    /// Plane sets of the current format. One is used again once its last lease is gone, so
    /// there are as many as were ever held at once.
    planes: Vec<Planes>,
    families: Vec<u32>,
    /// Of the current format. Slots hold it until their next picture.
    pictures: Option<Arc<Pictures>>,
}

impl Gpu {
    pub fn new(
        ctx: VideoContext,
        codec: &'static str,
        passes: &[(&[u8], Option<u32>)],
        shared_memory: u32,
    ) -> Result<Self> {
        let limits = ctx.device_properties().limits;
        if limits.max_per_stage_descriptor_storage_buffers < BINDINGS as u32 - 1 {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "{codec} hybrid decoder: {} storage buffers in a shader needed",
                BINDINGS - 1
            )));
        }
        if limits.max_compute_shared_memory_size < shared_memory {
            return Err(PixelForgeError::NoSuitableDevice(format!(
                "{codec} hybrid decoder: {shared_memory} bytes of compute shared memory needed"
            )));
        }
        Ok(Self {
            transfer: Commands::new(&ctx, ctx.transfer_queue_family(), ctx.transfer_queue())?,
            families: consumer_families(&ctx),
            passes: Arc::new(Passes::new(ctx, codec, passes)?),
            idle: Vec::new(),
            planes: Vec::new(),
            pictures: None,
        })
    }

    /// The picture buffer for `layout`. A new one starts with a picture that references none,
    /// so none of its pictures needs an old one.
    pub fn pictures(&mut self, layout: &Layout) -> Result<Arc<Pictures>> {
        let (region, regions) = (layout.region, layout.regions);
        if let Some(pictures) = &self.pictures
            && (pictures.region, pictures.regions) == (region, regions)
        {
            return Ok(pictures.clone());
        }
        let limits = self.passes.ctx.device_properties().limits;
        if 4 * region * regions > limits.max_storage_buffer_range as usize {
            return Err(self.passes.too_large());
        }
        self.pictures = None;
        let buffer = Buffer::storage(&self.passes.ctx, region * regions, Default::default())?;
        let pictures = Arc::new(Pictures {
            buffer,
            region,
            regions,
        });
        Ok(self.pictures.insert(pictures).clone())
    }

    pub fn slot(&mut self) -> Result<Slot> {
        match self.idle.pop() {
            Some(slot) => Ok(slot),
            None => Slot::new(self.passes.clone()),
        }
    }

    pub fn planes(&mut self, layout: &Layout) -> Result<Planes> {
        let sizes = layout.planes;
        let depth = |c: usize| layout.bit_depth[c.min(1)];
        self.planes.retain(|planes| {
            planes.iter().zip(sizes).zip(0..).all(|((p, size), c)| {
                (p.extent().width, p.extent().height) == size && p.bit_depth() == depth(c)
            })
        });
        if let Some(planes) = self.planes.iter().find(|p| Arc::strong_count(p) == 1) {
            return Ok(planes.clone());
        }
        let limits = self.passes.ctx.device_properties().limits;
        if sizes[0].0.max(sizes[0].1) > limits.max_image_dimension2_d {
            return Err(self.passes.too_large());
        }
        let planes: Planes = sizes
            .into_iter()
            .zip(0..)
            .map(|((width, height), c)| {
                ProResPlane::new(&self.passes.ctx, width, height, depth(c), &self.families)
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

/// The passes of a codec, shared by every slot.
struct Passes {
    codec: &'static str,
    ctx: VideoContext,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
}

/// The bindings of every pass: three buffers of the slot's own, the picture buffer, the planes
/// and the slot's last buffer.
const BINDINGS: usize = 6;
const PLANES: usize = 4;
/// Of push constants.
const CONSTANTS: u32 = 64;

impl Passes {
    fn new(
        ctx: VideoContext,
        codec: &'static str,
        shaders: &[(&[u8], Option<u32>)],
    ) -> Result<Self> {
        // A failure below drops `passes`, which destroys what was created so far.
        let mut passes = Self {
            codec,
            ctx: ctx.clone(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipelines: Vec::new(),
        };
        let d = ctx.device();
        let mut bindings = [vk::DescriptorSetLayoutBinding::default(); BINDINGS];
        for (i, binding) in bindings.iter_mut().enumerate() {
            let (ty, count) = match i != PLANES {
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
                .size(CONSTANTS)];
            passes.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&range),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;
        }
        for (bytes, constant) in shaders {
            let entry = [vk::SpecializationMapEntry::default().size(4)];
            let value = constant.unwrap_or_default().to_ne_bytes();
            let mut info = vk::SpecializationInfo::default();
            if constant.is_some() {
                info = info.map_entries(&entry).data(&value);
            }
            let pipeline = create_compute_pipeline(&ctx, passes.layout, bytes, &info)?;
            passes.pipelines.push(pipeline);
        }
        Ok(passes)
    }

    fn too_large(&self) -> PixelForgeError {
        PixelForgeError::NoSuitableDevice(format!("{} picture exceeds device limits", self.codec))
    }
}

impl Drop for Passes {
    fn drop(&mut self) {
        unsafe {
            let d = self.ctx.device();
            for &pipeline in &self.pipelines {
                d.destroy_pipeline(pipeline, None);
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// The commands of one submission and what its pictures need.
pub struct Slot {
    /// The uploads have a queue of their own, so that they run beside the submission before.
    uploads: Commands,
    commands: Commands,
    /// After an error of `finish`, work may still run that could not be waited for: the slot
    /// can neither be used again nor dropped.
    pub stuck: bool,
    own: Vec<Own>,
    passes: Arc<Passes>,
}

/// All mutable GPU resources of one picture.
struct Own {
    ctx: VideoContext,
    descriptors: vk::DescriptorPool,
    set: vk::DescriptorSet,
    upload: Option<Upload>,
    /// The bindings of the shader that are the picture's own: 0, 1, 2 and 5.
    buffers: [Option<Buffer>; 4],
    words: [usize; 4],
    /// The picture buffer of the last picture, kept until the next one.
    pictures: Option<Arc<Pictures>>,
}

impl Own {
    fn new(passes: &Passes) -> Result<Self> {
        let ctx = &passes.ctx;
        let mut own = Self {
            ctx: ctx.clone(),
            descriptors: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            upload: None,
            buffers: Default::default(),
            words: [0; 4],
            pictures: None,
        };
        let size = |ty, count| vk::DescriptorPoolSize {
            ty,
            descriptor_count: count,
        };
        let sizes = [
            size(vk::DescriptorType::STORAGE_BUFFER, BINDINGS as u32 - 1),
            size(vk::DescriptorType::STORAGE_IMAGE, 3),
        ];
        let layouts = [passes.set_layout];
        unsafe {
            let d = ctx.device();
            own.descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorPool"))?;
            own.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(own.descriptors)
                        .set_layouts(&layouts),
                )
                .map_err(PixelForgeError::vk("vkAllocateDescriptorSets"))?[0];
        }
        Ok(own)
    }

    fn describe(&self, pictures: &Pictures, planes: &Planes) {
        let info = |buffer: &Buffer, words: usize| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffer.handle)
                .range(4 * words as u64)]
        };
        let own = |i: usize| info(self.buffers[i].as_ref().expect("reserved"), self.words[i]);
        // By binding: the slot's three, the pictures, and the slot's last.
        let buffers = [
            own(0),
            own(1),
            own(2),
            info(&pictures.buffer, pictures.region * pictures.regions),
            own(3),
        ];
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
            .zip([0, 1, 2, 3, 5])
            .map(|(info, binding)| {
                write(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        writes.push(
            write(PLANES)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&images),
        );
        unsafe { self.ctx.device().update_descriptor_sets(&writes, &[]) };
    }
}

impl Drop for Own {
    fn drop(&mut self) {
        let d = self.ctx.device();
        unsafe { d.destroy_descriptor_pool(self.descriptors, None) };
    }
}

impl Slot {
    fn new(passes: Arc<Passes>) -> Result<Self> {
        let ctx = &passes.ctx;
        Ok(Self {
            uploads: Commands::new(ctx, ctx.transfer_queue_family(), ctx.transfer_queue())?,
            commands: Commands::new(ctx, ctx.compute_queue_family(), ctx.compute_queue())?,
            stuck: false,
            own: Vec::new(),
            passes,
        })
    }

    pub fn wait(&self) -> Result<()> {
        self.commands.wait()?;
        self.uploads.wait()
    }
    /// Wait, and whether nothing of the slot is in use. A wait that finds the device lost says
    /// so as well as one that succeeds.
    pub fn released(&self) -> bool {
        let done = |c: &Commands| matches!(c.wait(), Ok(()) | Err(PixelForgeError::DeviceLost));
        done(&self.commands) && done(&self.uploads)
    }
    pub fn completed(&self) -> Result<bool> {
        Ok(self.commands.completed()? && self.uploads.completed()?)
    }

    /// Begin the commands of a submission.
    pub fn begin(&self) -> Result<()> {
        self.uploads.begin()?;
        self.commands.begin()?;
        // The pictures before these, on the same queue, have written the samples they predict
        // from and are done with the regions they write.
        self.barrier();
        Ok(())
    }

    /// Reserve `words` of the buffers that picture `index` of the submission has of its own.
    /// The parts of `uploads` go into the buffers they name, one after another, and `groups`
    /// is the largest dispatch.
    pub fn add<'a>(
        &mut self,
        index: usize,
        words: [usize; 4],
        groups: [u32; 2],
        uploads: impl IntoIterator<Item = (usize, Vec<&'a [u32]>)>,
        pictures: Arc<Pictures>,
        planes: &Planes,
    ) -> Result<()> {
        let ctx = &self.passes.ctx;
        let limits = ctx.device_properties().limits;
        let most = limits.max_compute_work_group_count;
        if words
            .iter()
            .any(|n| 4 * n > limits.max_storage_buffer_range as usize)
            || groups[0] > most[0]
            || groups[1] > most[1]
        {
            return Err(self.passes.too_large());
        }
        if index == self.own.len() {
            self.own.push(Own::new(&self.passes)?);
        }
        let own = &mut self.own[index];
        let uploads: Vec<_> = uploads.into_iter().collect();
        let staged = uploads.iter().flat_map(|(_, parts)| parts);
        // Sizes vary from picture to picture, and to allocate takes longer than to upload. No
        // device's limit is below the 256 MiB up to which there is room to grow.
        let room = |words: usize| match words {
            0..=0x400_0000 => words.next_power_of_two(),
            _ => words,
        };
        let staged = room(staged.map(|p| p.len()).sum());
        let upload = Upload::reserve(&mut own.upload, ctx, staged)?;
        for (buffer, words) in own.buffers.iter_mut().zip(words) {
            Buffer::reserve(buffer, ctx, room(words))?;
        }
        own.words = words;
        let mut end = 0;
        let mut copied = Vec::new();
        for (buffer, parts) in uploads {
            let buffer = own.buffers[buffer].as_ref().expect("reserved");
            end = upload.stage_parts(self.uploads.cmd, end, parts, buffer);
            copied.push(
                vk::BufferMemoryBarrier::default()
                    .src_queue_family_index(ctx.transfer_queue_family())
                    .dst_queue_family_index(ctx.compute_queue_family())
                    .buffer(buffer.handle)
                    .size(vk::WHOLE_SIZE),
            );
        }
        own.describe(&pictures, planes);
        own.pictures = Some(pictures);
        let (undefined, general) = (vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        let initial: Vec<_> = planes
            .iter()
            .map(|p| p.transition(undefined, general, vk::AccessFlags::empty(), WRITE))
            .collect();
        // The transfer queue releases the buffers and the compute queue acquires them. Between
        // the two is the semaphore of `finish`, on every stage.
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let write = vk::AccessFlags::TRANSFER_WRITE;
        let release: Vec<_> = copied.iter().map(|b| b.src_access_mask(write)).collect();
        let acquire: Vec<_> = copied.iter().map(|b| b.dst_access_mask(READ)).collect();
        let none = vk::DependencyFlags::empty();
        let (d, copies, cmd) = (ctx.device(), self.uploads.cmd, self.commands.cmd);
        unsafe {
            d.cmd_pipeline_barrier(copies, all, all, none, &[], &release, &[]);
            d.cmd_pipeline_barrier(cmd, all, COMPUTE, none, &[], &acquire, &initial);
        }
        self.select(index);
        Ok(())
    }

    /// Let the dispatches from here on work on picture `index` of the submission.
    pub fn select(&self, index: usize) {
        let point = vk::PipelineBindPoint::COMPUTE;
        let (d, cmd) = (self.passes.ctx.device(), self.commands.cmd);
        let sets = [self.own[index].set];
        unsafe { d.cmd_bind_descriptor_sets(cmd, point, self.passes.layout, 0, &sets, &[]) };
    }

    /// Let the dispatches from here on see and overwrite what those before wrote.
    pub fn barrier(&self) {
        self.memory_barrier((COMPUTE, WRITE), (COMPUTE, READ | WRITE));
    }

    fn memory_barrier(
        &self,
        from: (vk::PipelineStageFlags, vk::AccessFlags),
        to: (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(from.1)
            .dst_access_mask(to.1);
        let none = vk::DependencyFlags::empty();
        let d = self.passes.ctx.device();
        let cmd = self.commands.cmd;
        unsafe { d.cmd_pipeline_barrier(cmd, from.0, to.0, none, &[memory], &[], &[]) };
    }

    /// Set push constants from the byte `offset` on.
    pub fn push(&self, offset: u32, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_ne_bytes()).collect();
        let stages = vk::ShaderStageFlags::COMPUTE;
        let (d, cmd) = (self.passes.ctx.device(), self.commands.cmd);
        unsafe { d.cmd_push_constants(cmd, self.passes.layout, stages, offset, &bytes) };
    }

    /// Dispatch a pass by its place in [`Codec::PASSES`](super::Codec::PASSES).
    pub fn run(&self, pass: usize, groups: [u32; 2]) {
        let (d, cmd) = (self.passes.ctx.device(), self.commands.cmd);
        let point = vk::PipelineBindPoint::COMPUTE;
        unsafe {
            d.cmd_bind_pipeline(cmd, point, self.passes.pipelines[pass]);
            d.cmd_dispatch(cmd, groups[0], groups[1], 1);
        }
    }

    /// Submit the commands. The planes of its pictures are ready at the point returned.
    pub fn finish(&mut self) -> Result<TimelinePoint> {
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        let read = vk::AccessFlags::MEMORY_READ;
        self.memory_barrier((COMPUTE, WRITE), (all, read));
        let submitted = match self.uploads.submit(None) {
            Ok(copied) => self
                .commands
                .submit(Some(copied))
                .inspect_err(|_| self.stuck = self.uploads.wait().is_err()),
            error => error,
        };
        // A submission that finds the device lost counts as pending.
        self.stuck |= matches!(submitted, Err(PixelForgeError::DeviceLost));
        submitted
    }
}

//! The Vulkan side of the entropy parsers, H.264's and H.265's: a compute pipeline over the
//! slice bytes, the tables, the slice records, the results and a scratch buffer, and one
//! submission at a time.

use crate::{
    VideoContext,
    decoder::prores::{
        commands::Commands,
        resources::{Buffer, Upload},
    },
    error::{PixelForgeError, Result},
};
use ash::vk;

/// One submission.
pub(crate) struct Job<'a> {
    /// A whole number of words.
    pub bytes: &'a [u8],
    pub records: &'a [u32],
    pub slices: usize,
    pub scratch_words: usize,
    /// For slices that wait for each other: clear the scratch buffer, then run them all in
    /// this many dispatches, each after the one before.
    pub wavefront: Option<u32>,
}

/// The buffers as `tools/entropy_host.cpp` reads them: the lengths of the tables, the
/// records, the slice bytes and the scratch in words, then the first three.
pub(crate) fn host_image(
    tables: &[u32],
    records: &[u32],
    bytes: &[u8],
    scratch_words: usize,
) -> Vec<u32> {
    let words = bytes.chunks(4).map(|c| {
        let mut word = [0; 4];
        word[..c.len()].copy_from_slice(c);
        u32::from_le_bytes(word)
    });
    let lengths = [
        tables.len(),
        records.len(),
        bytes.len().div_ceil(4),
        scratch_words,
    ];
    let mut image: Vec<u32> = lengths.iter().map(|&l| l as u32).collect();
    image.extend(tables);
    image.extend(records);
    image.extend(words);
    image
}

pub(crate) struct Gpu {
    commands: Commands,
    descriptors: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    tables: Vec<u32>,
    result_words: usize,
    upload: Option<Upload>,
    bytes: Option<Buffer>,
    /// The tables, then the slice records.
    metadata: Option<Buffer>,
    scratch: Option<Buffer>,
    /// The shader's results and their host copy, of one size.
    results: Option<(Buffer, Buffer, usize)>,
}

impl Gpu {
    /// `spirv` is a shader of the five storage buffers below, one invocation to a slice, and
    /// `result_words` what it reports of each.
    pub fn new(
        ctx: VideoContext,
        spirv: &[u8],
        tables: Vec<u32>,
        result_words: usize,
    ) -> Result<Self> {
        let mut gpu = Self {
            commands: Commands::new(&ctx, ctx.compute_queue_family(), ctx.compute_queue())?,
            descriptors: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            tables,
            result_words,
            upload: None,
            bytes: None,
            metadata: None,
            scratch: None,
            results: None,
        };
        let d = ctx.device();
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        // Slice bytes, tables, slice records, results and scratch.
        let bindings: Vec<_> = (0..5)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(buffer)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let words: Vec<_> = spirv
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        // A failure below drops `gpu`, which destroys what was created so far.
        unsafe {
            gpu.set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;
            let sizes = [vk::DescriptorPoolSize {
                ty: buffer,
                descriptor_count: 5,
            }];
            gpu.descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorPool"))?;
            let layouts = [gpu.set_layout];
            gpu.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(gpu.descriptors)
                        .set_layouts(&layouts),
                )
                .map_err(PixelForgeError::vk("vkAllocateDescriptorSets"))?[0];
            gpu.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(PixelForgeError::vk("vkCreateShaderModule"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(gpu.layout);
            let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            d.destroy_shader_module(module, None);
            gpu.pipeline = result.map_err(|(partial, e)| {
                for handle in partial {
                    d.destroy_pipeline(handle, None);
                }
                PixelForgeError::vulkan("vkCreateComputePipelines", e)
            })?[0];
        }
        Ok(gpu)
    }

    pub fn submit(&mut self, job: &Job) -> Result<()> {
        let ctx = &self.commands.ctx;
        let limits = ctx.device_properties().limits;
        let slices = job.slices;
        let byte_words = job.bytes.len() / 4;
        let metadata: Vec<u32> = self.tables.iter().chain(job.records).copied().collect();
        // Never an empty buffer: a picture of skipped macroblocks still has its row.
        let scratch_words = job.scratch_words.max(1);
        let result_words = self.result_words * slices;
        if slices as u32 > limits.max_compute_work_group_count[0]
            || 4 * byte_words.max(metadata.len()).max(scratch_words)
                > limits.max_storage_buffer_range as usize
            || !(4 * self.tables.len() as u64)
                .is_multiple_of(limits.min_storage_buffer_offset_alignment)
        {
            return Err(PixelForgeError::NoSuitableDevice(
                "entropy batch exceeds device limits".into(),
            ));
        }
        let upload = Upload::reserve(&mut self.upload, ctx, byte_words + metadata.len())?;
        let bytes = Buffer::reserve(&mut self.bytes, ctx, byte_words)?;
        let records = Buffer::reserve(&mut self.metadata, ctx, metadata.len())?;
        let scratch = Buffer::reserve(&mut self.scratch, ctx, scratch_words)?;
        if self.results.as_ref().is_none_or(|r| r.2 < result_words) {
            let words = result_words.next_multiple_of(1024);
            let device = Buffer::storage(ctx, words, vk::BufferUsageFlags::TRANSFER_SRC)?;
            self.results = Some((device, Buffer::readback(ctx, words)?, words));
        }
        let (results, host, _) = self.results.as_ref().expect("allocated above");
        self.commands.begin()?;
        let d = ctx.device();
        let cmd = self.commands.cmd;
        upload.stage(cmd, job.bytes, &metadata, bytes, records);
        let table_bytes = 4 * self.tables.len() as u64;
        let ranges = [
            (bytes.handle, 0, 4 * byte_words as u64),
            (records.handle, 0, table_bytes),
            (records.handle, table_bytes, 4 * job.records.len() as u64),
            (results.handle, 0, 4 * result_words as u64),
            (scratch.handle, 0, 4 * scratch_words as u64),
        ]
        .map(|(buffer, offset, range)| {
            [vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .offset(offset)
                .range(range)]
        });
        let writes: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        let stage = vk::PipelineStageFlags::COMPUTE_SHADER;
        let barrier = |from, to, src, dst| {
            let memory = [vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)];
            unsafe {
                d.cmd_pipeline_barrier(
                    cmd,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    &memory,
                    &[],
                    &[],
                )
            }
        };
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let shader = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            if job.wavefront.is_some() {
                d.cmd_fill_buffer(cmd, scratch.handle, 0, 4 * scratch_words as u64, 0);
            }
            barrier(transfer, stage, vk::AccessFlags::TRANSFER_WRITE, shader);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_dispatch(cmd, slices as u32, 1, 1);
            for _ in 1..job.wavefront.unwrap_or(1) {
                barrier(stage, stage, vk::AccessFlags::SHADER_WRITE, shader);
                d.cmd_dispatch(cmd, slices as u32, 1, 1);
            }
            barrier(
                stage,
                transfer,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            );
            results.copy_to(cmd, host);
            barrier(
                transfer,
                vk::PipelineStageFlags::HOST,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::HOST_READ,
            );
        }
        self.commands.submit(None)?;
        Ok(())
    }

    /// Wait for the submission. After a failure of the host's a later call can retry.
    pub fn wait(&mut self) -> Result<()> {
        self.commands.wait()
    }

    /// The caller has waited before reading the results.
    pub fn results(&self, slices: usize) -> Result<Vec<u32>> {
        let (_, host, _) = self.results.as_ref().expect("a batch was submitted");
        host.mapped(|ptr| {
            unsafe { std::slice::from_raw_parts(ptr, self.result_words * slices) }.to_vec()
        })
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = self.commands.ctx.device();
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

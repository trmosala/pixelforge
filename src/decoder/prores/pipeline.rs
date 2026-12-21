//! One synchronous command buffer. Four ordinary descriptor sets also work on an
//! adopted decode-only context without push descriptors.

use super::{
    ProResPlane,
    commands::Commands,
    resources::{consumer_families, create_compute_pipeline},
};
use crate::{
    VideoContext,
    error::{PixelForgeError, Result},
};
use ash::vk;

pub(super) struct Pipeline {
    pub commands: Commands,
    pub families: Vec<u32>,
    descriptors: vk::DescriptorPool,
    set_layout: vk::DescriptorSetLayout,
    sets: Vec<vk::DescriptorSet>,
    pub layout: vk::PipelineLayout,
    pub pipeline: vk::Pipeline,
    pub idct: vk::Pipeline,
}

impl Pipeline {
    pub fn new(ctx: VideoContext) -> Result<Self> {
        let mut p = Self {
            commands: Commands::new(&ctx, ctx.compute_queue_family(), ctx.compute_queue())?,
            families: consumer_families(&ctx),
            descriptors: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            sets: Vec::new(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            idct: vk::Pipeline::null(),
        };
        let d = ctx.device();
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        let image = vk::DescriptorType::STORAGE_IMAGE;
        let bindings = [buffer, buffer, buffer, image, buffer]
            .into_iter()
            .enumerate()
            .map(|(i, ty)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i as u32)
                    .descriptor_type(ty)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect::<Vec<_>>();
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        unsafe {
            p.set_layout = d
                .create_descriptor_set_layout(&set_info, None)
                .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: buffer,
                    descriptor_count: 16,
                },
                vk::DescriptorPoolSize {
                    ty: image,
                    descriptor_count: 4,
                },
            ];
            p.descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(4)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorPool"))?;
            let layouts = [p.set_layout; 4];
            p.sets = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(p.descriptors)
                        .set_layouts(&layouts),
                )
                .map_err(PixelForgeError::vk("vkAllocateDescriptorSets"))?;
            let range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 32,
            }];
            p.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts[..1])
                        .push_constant_ranges(&range),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;
            let make_pipeline = |bytes: &[u8], specialization: &vk::SpecializationInfo| {
                create_compute_pipeline(&ctx, p.layout, bytes, specialization)
            };
            p.pipeline = make_pipeline(
                include_bytes!("../../../shader/prores.spv"),
                &vk::SpecializationInfo::default(),
            )?;
            let limits = ctx.device_properties().limits;
            let lanes: u32 = if limits
                .max_compute_work_group_invocations
                .min(limits.max_compute_work_group_size[0])
                >= 256
            {
                256
            } else {
                128
            };
            let bytes = lanes.to_ne_bytes();
            let entries = [vk::SpecializationMapEntry {
                constant_id: 0,
                offset: 0,
                size: 4,
            }];
            let spec = vk::SpecializationInfo::default()
                .map_entries(&entries)
                .data(&bytes);
            p.idct = make_pipeline(include_bytes!("../../../shader/prores_idct.spv"), &spec)?;
        }
        Ok(p)
    }
    pub fn bind_plane(
        &self,
        plane: &ProResPlane,
        buffers: &[vk::DescriptorBufferInfo; 4],
        params: [u32; 8],
    ) {
        let set = self.sets[params[0] as usize];
        let d = self.commands.ctx.device();
        let cmd = self.commands.cmd;
        let buffer = |binding, index: usize| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffers[index]))
        };
        let image = [vk::DescriptorImageInfo::default()
            .image_view(plane.view())
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            buffer(0, 0),
            buffer(1, 1),
            buffer(2, 2),
            buffer(4, 3),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&image),
        ];
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            d.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                params.map(u32::to_ne_bytes).as_flattened(),
            );
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            let d = self.commands.ctx.device();
            d.destroy_pipeline(self.idct, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

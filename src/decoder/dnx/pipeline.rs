//! One command buffer, one descriptor set and the compute pipelines of a slot.

use super::super::prores::{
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
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pub entropy: vk::Pipeline,
    /// Reconstruction of the 8-block macroblocks of 4:2:2 and the 12 of 4:4:4.
    pub idct: [vk::Pipeline; 2],
}

impl Pipeline {
    pub fn new(ctx: VideoContext) -> Result<Self> {
        let mut p = Self {
            commands: Commands::new(&ctx, ctx.compute_queue_family(), ctx.compute_queue())?,
            families: consumer_families(&ctx),
            descriptors: vk::DescriptorPool::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            entropy: vk::Pipeline::null(),
            idct: [vk::Pipeline::null(); 2],
        };
        let d = ctx.device();
        let buffer = vk::DescriptorType::STORAGE_BUFFER;
        let image = vk::DescriptorType::STORAGE_IMAGE;
        // Packet, metadata, status, workspace, then Y, Cb and Cr.
        let bindings = [buffer, buffer, buffer, buffer, image, image, image]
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
        // A failure below drops `p`, which destroys what was created so far.
        unsafe {
            p.set_layout = d
                .create_descriptor_set_layout(&set_info, None)
                .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;
            let sizes = [
                vk::DescriptorPoolSize {
                    ty: buffer,
                    descriptor_count: 4,
                },
                vk::DescriptorPoolSize {
                    ty: image,
                    descriptor_count: 3,
                },
            ];
            p.descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreateDescriptorPool"))?;
            let layouts = [p.set_layout];
            p.set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(p.descriptors)
                        .set_layouts(&layouts),
                )
                .map_err(PixelForgeError::vk("vkAllocateDescriptorSets"))?[0];
            let range = [vk::PushConstantRange {
                stage_flags: vk::ShaderStageFlags::COMPUTE,
                offset: 0,
                size: 20,
            }];
            p.layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&range),
                    None,
                )
                .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;
            let make_pipeline = |bytes: &[u8]| {
                create_compute_pipeline(&ctx, p.layout, bytes, &vk::SpecializationInfo::default())
            };
            p.entropy = make_pipeline(include_bytes!("../../../shader/dnx.spv"))?;
            p.idct[0] = make_pipeline(include_bytes!("../../../shader/dnx_idct.spv"))?;
            p.idct[1] = make_pipeline(include_bytes!("../../../shader/dnx_idct444.spv"))?;
        }
        Ok(p)
    }

    /// Point the idle slot's set at this picture and bind it with the shaders'
    /// parameters: macroblocks across and down, blocks per macroblock, sample
    /// depth and level shift.
    pub fn bind(
        &self,
        buffers: &[vk::DescriptorBufferInfo; 4],
        planes: &[ProResPlane],
        parameters: [u32; 5],
    ) {
        let d = self.commands.ctx.device();
        let cmd = self.commands.cmd;
        let images: Vec<_> = planes
            .iter()
            .map(|plane| {
                [vk::DescriptorImageInfo::default()
                    .image_view(plane.view())
                    .image_layout(vk::ImageLayout::GENERAL)]
            })
            .collect();
        let mut writes: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        writes.extend(images.iter().enumerate().map(|(i, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(4 + i as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(info)
        }));
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            d.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                parameters.map(u32::to_ne_bytes).as_flattened(),
            );
        }
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            let d = self.commands.ctx.device();
            for idct in self.idct {
                d.destroy_pipeline(idct, None);
            }
            d.destroy_pipeline(self.entropy, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

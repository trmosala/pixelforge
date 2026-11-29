//! Vulkan compute pipeline creation for color conversion.
//!
//! This module handles the creation of the color converter's Vulkan resources,
//! including the compute pipeline built from the precompiled SPIR-V shader.

use super::{ColorConverter, ColorConverterConfig};
use crate::error::{PixelForgeError, Result};
use crate::video::create_buffer;
use crate::vulkan::VideoContext;
use ash::vk;

/// Precompiled SPIR-V bytecode for the color conversion compute shader.
const COLOR_CONVERT_SPIRV_BYTES: &[u8] = include_bytes!("../../shader/color_convert.spv");

/// Get the SPIR-V bytecode for the color conversion shader.
///
/// The shader expects:
/// - Push constants: width, height, input_format, output_format, source, target, range, reference_white_nits (8 × u32)
/// - Binding 0: Input image (sampler2D)
/// - Binding 1: Output buffer (YUV data)
///
/// Workgroup size: 8x8x1.
pub fn get_spirv_code() -> Result<Vec<u32>> {
    let words = COLOR_CONVERT_SPIRV_BYTES
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();
    Ok(words)
}

/// Create a color converter with all Vulkan resources.
pub fn create_converter(
    context: VideoContext,
    config: ColorConverterConfig,
) -> Result<ColorConverter> {
    if !context.has_push_descriptor() {
        return Err(PixelForgeError::NoSuitableDevice(
            "VK_KHR_push_descriptor is required but not enabled on this device".to_string(),
        ));
    }

    let device = context.device();

    // Create descriptor set layout.
    let bindings = [
        // Binding 0: Source image sampler (replaces the old input buffer).
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
        // Binding 1: Output buffer (YUV)
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE),
    ];

    // Both descriptors change with every frame and there are only two of them,
    // so they are pushed into the command buffer rather than kept in a set or
    // a descriptor buffer: no pool, no memory to manage, and nothing the device
    // has to enable beyond the extension itself.
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
        .bindings(&bindings);

    let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }
        .map_err(PixelForgeError::vk("vkCreateDescriptorSetLayout"))?;

    // Create pipeline layout with push constants.
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(32); // 8 x u32: width, height, input_format, output_format, source, target, range, reference_white_nits(f32)

    let pipeline_layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&descriptor_set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));

    let pipeline_layout = unsafe { device.create_pipeline_layout(&pipeline_layout_info, None) }
        .map_err(PixelForgeError::vk("vkCreatePipelineLayout"))?;

    // Create compute shader module.
    let shader_code = get_spirv_code()?;
    let shader_info = vk::ShaderModuleCreateInfo::default().code(&shader_code);

    let shader_module = unsafe { device.create_shader_module(&shader_info, None) }
        .map_err(PixelForgeError::vk("vkCreateShaderModule"))?;

    // Create compute pipeline.
    let entry_point = std::ffi::CString::new("main").unwrap();
    let stage_info = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader_module)
        .name(&entry_point);

    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage_info)
        .layout(pipeline_layout);

    let pipeline = unsafe {
        device.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
    }
    .map_err(|(_, e)| PixelForgeError::vulkan("vkCreateComputePipelines", e))?[0];

    // Destroy shader module (no longer needed after pipeline creation)
    unsafe { device.destroy_shader_module(shader_module, None) };

    // Calculate output buffer size.
    let output_size = config
        .output_format
        .output_size(config.width, config.height);

    // Create a nearest-neighbor sampler for texelFetch (the sampler state doesn't
    // matter for texelFetch, but Vulkan requires a valid one for combined image sampler).
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);

    let sampler = unsafe { device.create_sampler(&sampler_info, None) }
        .map_err(PixelForgeError::vk("vkCreateSampler"))?;

    // Create output buffer (device local for compute shader output, transfer
    // source for image copy).
    let (output_buffer, output_memory) = create_buffer(
        device,
        context.memory_properties(),
        output_size as vk::DeviceSize,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )?;

    let push_descriptor =
        ash::khr::push_descriptor::Device::load(context.instance(), context.device());
    let timeline = crate::video::TimelineChain::new(&context)?;

    // Create command pool for compute queue.
    let pool_info = vk::CommandPoolCreateInfo::default()
        .queue_family_index(context.compute_queue_family())
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

    let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
        .map_err(PixelForgeError::vk("vkCreateCommandPool"))?;

    // Allocate command buffer.
    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);

    let command_buffer = unsafe { device.allocate_command_buffers(&alloc_info) }
        .map_err(PixelForgeError::vk("vkAllocateCommandBuffers"))?[0];

    // Create fence for synchronization.
    let fence_info = vk::FenceCreateInfo::default();
    let fence = unsafe { device.create_fence(&fence_info, None) }
        .map_err(PixelForgeError::vk("vkCreateFence"))?;

    Ok(ColorConverter {
        context,
        config,
        descriptor_set_layout,
        pipeline_layout,
        pipeline,
        sampler,
        src_view: None,
        output_buffer,
        output_memory,
        output_buffer_size: output_size,
        command_pool,
        command_buffer,
        fence,
        in_flight: false,
        timeline,
        push_descriptor,
    })
}

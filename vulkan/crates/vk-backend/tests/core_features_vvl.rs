//! Live Vulkan 1.3 + VVL + SyncVal tests for core Vulkan 1.0/1.2/1.3 feature parity,
//! `BINDING_SAMPLER` `UPDATE_AFTER_BIND`, `samplerMirrorClampToEdge`, `samplerFilterMinmax`,
//! `textureCompressionBC`, `depthBiasClamp`/`depthClamp`/`fillModeNonSolid`/`logicOp`, and
//! `pipelineStatisticsQuery`.

use std::sync::Arc;

use ash::vk;
use vk_backend::{
    BINDING_SAMPLER, BindlessConfig, DeviceConfig, InstanceConfig, PipelineLayoutMode,
    QuirkOverrides, SurfaceMode, UnifiedPipelineLayout, ValidationMode, VulkanDevice,
    VulkanInstance,
};

fn try_create_vvl_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-core-features-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg).ok()?);
    let devs = instance.enumerate_physical_devices().ok()?;
    if devs.is_empty() {
        return None;
    }
    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        quirk_overrides: QuirkOverrides::default(),
        ..DeviceConfig::default()
    };
    let device = Arc::new(VulkanDevice::new(instance.clone(), &dev_cfg).ok()?);
    Some((instance, device))
}

fn assert_zero_vvl(instance: &VulkanInstance, ctx: &str) {
    let errs = instance.validation_errors();
    assert!(
        errs.is_empty(),
        "expected 0 VVL errors during {ctx}, got {}: {errs:?}",
        errs.len()
    );
}

/// Minimal valid SPIR-V 1.5 vertex shader writing `gl_Position = vec4(0, 0, 0, 1)`.
fn minimal_vs_spirv() -> Vec<u32> {
    vec![
        0x0723_0203,
        0x0001_0500,
        0,
        12,
        0,
        (2 << 16) | 17,
        1, // OpCapability Shader
        (3 << 16) | 14,
        0,
        1, // OpMemoryModel Logical GLSL450
        (6 << 16) | 15,
        0,
        4,
        u32::from_le_bytes(*b"main"),
        0,
        8, // OpEntryPoint Vertex %4 "main" %8
        (4 << 16) | 71,
        8,
        11,
        0, // OpDecorate %8 BuiltIn Position
        (2 << 16) | 19,
        1, // %1 = OpTypeVoid
        (3 << 16) | 33,
        2,
        1, // %2 = OpTypeFunction %1
        (3 << 16) | 22,
        3,
        32, // %3 = OpTypeFloat 32
        (4 << 16) | 23,
        6,
        3,
        4, // %6 = OpTypeVector %3 4
        (4 << 16) | 32,
        7,
        3,
        6, // %7 = OpTypePointer Output %6
        (4 << 16) | 59,
        7,
        8,
        3, // %8 = OpVariable %7 Output
        (4 << 16) | 43,
        3,
        9,
        0.0f32.to_bits(), // %9 = 0.0
        (4 << 16) | 43,
        3,
        10,
        1.0f32.to_bits(), // %10 = 1.0
        (7 << 16) | 44,
        6,
        11,
        9,
        9,
        9,
        10, // %11 = vec4(0,0,0,1)
        (5 << 16) | 54,
        1,
        4,
        0,
        2, // %4 = OpFunction
        (2 << 16) | 248,
        5, // %5 = OpLabel
        (3 << 16) | 62,
        8,
        11, // OpStore %8 %11
        (1 << 16) | 253, // OpReturn
        (1 << 16) | 56, // OpFunctionEnd
    ]
}

/// Minimal valid SPIR-V 1.5 fragment shader writing `location 0 = vec4(1, 0, 0, 1)`.
fn minimal_fs_spirv() -> Vec<u32> {
    vec![
        0x0723_0203,
        0x0001_0500,
        0,
        12,
        0,
        (2 << 16) | 17,
        1, // OpCapability Shader
        (3 << 16) | 14,
        0,
        1, // OpMemoryModel Logical GLSL450
        (6 << 16) | 15,
        4,
        4,
        u32::from_le_bytes(*b"main"),
        0,
        8, // OpEntryPoint Fragment %4 "main" %8
        (3 << 16) | 16,
        4,
        7, // OpExecutionMode %4 OriginUpperLeft
        (4 << 16) | 71,
        8,
        30,
        0, // OpDecorate %8 Location 0
        (2 << 16) | 19,
        1,
        (3 << 16) | 33,
        2,
        1,
        (3 << 16) | 22,
        3,
        32,
        (4 << 16) | 23,
        6,
        3,
        4,
        (4 << 16) | 32,
        7,
        3,
        6,
        (4 << 16) | 59,
        7,
        8,
        3,
        (4 << 16) | 43,
        3,
        9,
        0.0f32.to_bits(),
        (4 << 16) | 43,
        3,
        10,
        1.0f32.to_bits(),
        (7 << 16) | 44,
        6,
        11,
        10,
        9,
        9,
        10,
        (5 << 16) | 54,
        1,
        4,
        0,
        2,
        (2 << 16) | 248,
        5,
        (3 << 16) | 62,
        8,
        11,
        (1 << 16) | 253,
        (1 << 16) | 56,
    ]
}

#[test]
fn probed_core_features_match_physical_device_and_validate_cleanly() {
    let Some((instance, device)) = try_create_vvl_device() else {
        eprintln!("SKIP: Vulkan headless device unavailable");
        return;
    };
    let caps = device.caps();
    let raw = device.raw();

    // 1. Verify exact parity between `device.caps()` and a fresh physical-device query.
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f12)
        .push_next(&mut f13);
    // SAFETY: `device.physical_device()` is a valid handle enumerated from `instance`.
    unsafe {
        instance
            .raw()
            .get_physical_device_features2(device.physical_device(), &mut f2);
    }
    let f10 = f2.features;
    assert_eq!(caps.texture_compression_bc, f10.texture_compression_bc == vk::TRUE);
    assert_eq!(
        caps.shader_sampled_image_array_dynamic_indexing,
        f10.shader_sampled_image_array_dynamic_indexing == vk::TRUE
    );
    assert_eq!(
        caps.shader_storage_image_array_dynamic_indexing,
        f10.shader_storage_image_array_dynamic_indexing == vk::TRUE
    );
    assert_eq!(
        caps.shader_storage_image_extended_formats,
        f10.shader_storage_image_extended_formats == vk::TRUE
    );
    assert_eq!(caps.shader_resource_min_lod, f10.shader_resource_min_lod == vk::TRUE);
    assert_eq!(caps.depth_clamp, f10.depth_clamp == vk::TRUE);
    assert_eq!(caps.depth_bias_clamp, f10.depth_bias_clamp == vk::TRUE);
    assert_eq!(caps.fill_mode_non_solid, f10.fill_mode_non_solid == vk::TRUE);
    assert_eq!(caps.multi_viewport, f10.multi_viewport == vk::TRUE);
    assert_eq!(caps.logic_op, f10.logic_op == vk::TRUE);
    assert_eq!(caps.occlusion_query_precise, f10.occlusion_query_precise == vk::TRUE);
    assert_eq!(caps.pipeline_statistics_query, f10.pipeline_statistics_query == vk::TRUE);
    assert_eq!(
        caps.draw_indirect_first_instance,
        f10.draw_indirect_first_instance == vk::TRUE
    );
    assert_eq!(
        caps.sampler_mirror_clamp_to_edge,
        f12.sampler_mirror_clamp_to_edge == vk::TRUE
    );
    assert_eq!(caps.sampler_filter_minmax, f12.sampler_filter_minmax == vk::TRUE);
    assert_eq!(caps.robust_image_access, f13.robust_image_access == vk::TRUE);

    // 2. Exercise `BINDING_SAMPLER` `UPDATE_AFTER_BIND` + `MIRROR_CLAMP_TO_EDGE` + `FilterMinmax`.
    let bindless_cfg = BindlessConfig::from_capabilities(caps);
    let unified =
        UnifiedPipelineLayout::new(Arc::clone(&device), bindless_cfg, PipelineLayoutMode::Auto)
            .expect("UnifiedPipelineLayout::new must succeed");
    let set0 = unified
        .allocate_set0()
        .expect("allocate_set0 must succeed");

    let addr_mode = if caps.sampler_mirror_clamp_to_edge {
        vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
    } else {
        vk::SamplerAddressMode::CLAMP_TO_EDGE
    };
    let mut red_ci = vk::SamplerReductionModeCreateInfo::default()
        .reduction_mode(vk::SamplerReductionMode::MIN);
    let mut sampler_ci = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(addr_mode)
        .address_mode_v(addr_mode)
        .address_mode_w(addr_mode)
        .min_lod(0.0)
        .max_lod(vk::LOD_CLAMP_NONE);
    if caps.sampler_filter_minmax {
        sampler_ci = sampler_ci.push_next(&mut red_ci);
    }
    // SAFETY: `sampler_ci` features are gated on probed device caps.
    let sampler = unsafe {
        raw.create_sampler(&sampler_ci, None)
            .expect("create_sampler with mirror_clamp_to_edge + minmax must succeed")
    };

    // Bind Set 0 into a recording command buffer, then update `BINDING_SAMPLER` AFTER bind!
    let pool_ci = vk::CommandPoolCreateInfo::default()
        .queue_family_index(device.queues().direct.family_index)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: `device` and queue family are valid.
    let cmd_pool = unsafe { raw.create_command_pool(&pool_ci, None).unwrap() };
    let alloc_ci = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    // SAFETY: `cmd_pool` is valid.
    let cmd = unsafe { raw.allocate_command_buffers(&alloc_ci).unwrap()[0] };
    // SAFETY: Recording a minimal command buffer to test UPDATE_AFTER_BIND on BINDING_SAMPLER.
    unsafe {
        raw.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        raw.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            unified.pipeline_layout(),
            0,
            &[set0.set()],
            &[],
        );
        if caps.descriptor_update_after_bind {
            let img_info = [vk::DescriptorImageInfo::default().sampler(sampler)];
            let write = [vk::WriteDescriptorSet::default()
                .dst_set(set0.set())
                .dst_binding(BINDING_SAMPLER)
                .dst_array_element(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&img_info)];
            raw.update_descriptor_sets(&write, &[]);
        }
        raw.end_command_buffer(cmd).unwrap();
        raw.destroy_command_pool(cmd_pool, None);
        raw.destroy_sampler(sampler, None);
    }
    assert_zero_vvl(&instance, "UPDATE_AFTER_BIND sampler + mirror_clamp_to_edge + minmax");

    // 3. Exercise `textureCompressionBC` image creation (`BC7_UNORM_BLOCK`).
    if caps.texture_compression_bc {
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::BC7_UNORM_BLOCK)
            .extent(vk::Extent3D {
                width: 16,
                height: 16,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `textureCompressionBC` is enabled on `device`.
        unsafe {
            let bc_img = raw
                .create_image(&img_ci, None)
                .expect("BC7_UNORM_BLOCK image creation must succeed");
            raw.destroy_image(bc_img, None);
        }
    }
    assert_zero_vvl(&instance, "textureCompressionBC image");

    // 4. Exercise `depthBiasClamp` + `depthClamp` + `fillModeNonSolid` + `logicOp` graphics PSO.
    let vs_code = minimal_vs_spirv();
    let fs_code = minimal_fs_spirv();
    // SAFETY: Valid SPIR-V 1.5 shader modules.
    let (vs_mod, fs_mod) = unsafe {
        let vs = raw
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vs_code), None)
            .unwrap();
        let fs = raw
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&fs_code), None)
            .unwrap();
        (vs, fs)
    };
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs_mod)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs_mod)
            .name(c"main"),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp_count = if caps.multi_viewport { 2 } else { 1 };
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(vp_count)
        .scissor_count(vp_count);
    let rast = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(caps.depth_clamp)
        .polygon_mode(if caps.fill_mode_non_solid {
            vk::PolygonMode::LINE
        } else {
            vk::PolygonMode::FILL
        })
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::CLOCKWISE)
        .depth_bias_enable(caps.depth_bias_clamp)
        .depth_bias_constant_factor(1.0)
        .depth_bias_clamp(if caps.depth_bias_clamp { 0.05 } else { 0.0 })
        .depth_bias_slope_factor(1.0)
        .line_width(1.0);
    let msaa = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend_att = [vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA)];
    let blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(caps.logic_op)
        .logic_op(vk::LogicOp::COPY)
        .attachments(&blend_att);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let color_fmts = [vk::Format::R8G8B8A8_UNORM];
    let mut rend = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);
    let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rast)
        .multisample_state(&msaa)
        .color_blend_state(&blend)
        .dynamic_state(&dyn_ci)
        .layout(unified.pipeline_layout())
        .push_next(&mut rend)];
    // SAFETY: Every requested pipeline feature (`depthClamp`, `depthBiasClamp`, `fillModeNonSolid`,
    // `multiViewport`, `logicOp`) is strictly gated on probed `caps`.
    unsafe {
        let pipes = raw
            .create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None)
            .expect("graphics pipeline with core features must succeed");
        for p in pipes {
            raw.destroy_pipeline(p, None);
        }
        raw.destroy_shader_module(vs_mod, None);
        raw.destroy_shader_module(fs_mod, None);
    }
    assert_zero_vvl(&instance, "depthBiasClamp + depthClamp + fillModeNonSolid + multiViewport + logicOp PSO");

    // 5. Exercise `pipelineStatisticsQuery` query pool creation.
    if caps.pipeline_statistics_query {
        let qp_ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::PIPELINE_STATISTICS)
            .query_count(2)
            .pipeline_statistics(
                vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES
                    | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS,
            );
        // SAFETY: `pipelineStatisticsQuery` is enabled on `device`.
        unsafe {
            let qp = raw
                .create_query_pool(&qp_ci, None)
                .expect("pipelineStatisticsQuery pool creation must succeed");
            raw.destroy_query_pool(qp, None);
        }
    }
    assert_zero_vvl(&instance, "pipelineStatisticsQuery pool");

    drop(set0);
    drop(unified);
}

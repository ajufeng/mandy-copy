//! Unit tests for capability probing plans and memory-heap classification.

use std::collections::BTreeSet;

use ash::vk;
use vk_memory::{MemoryHeapInfo, MemoryTypeInfo};

use super::{PNextChainPlan, summarize_memory_heaps};

#[test]
fn pnext_chain_plan_strictly_guards_api_versions() {
    let exts = BTreeSet::new();

    let p10 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_0, &exts);
    assert!(!p10.vulkan11_struct);
    assert!(!p10.vulkan12_struct);
    assert!(!p10.vulkan13_struct);
    assert!(!p10.is_vulkan14);

    let p11 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_1, &exts);
    assert!(!p11.vulkan11_struct);
    assert!(!p11.vulkan12_struct);
    assert!(!p11.vulkan13_struct);

    let p12 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_2, &exts);
    assert!(p12.vulkan11_struct);
    assert!(p12.vulkan12_struct);
    assert!(!p12.vulkan13_struct);

    let p13 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(p13.vulkan11_struct);
    assert!(p13.vulkan12_struct);
    assert!(p13.vulkan13_struct);
    assert!(!p13.is_vulkan14);

    let p14 = PNextChainPlan::from_api_and_extensions(vk::make_api_version(0, 1, 4, 0), &exts);
    assert!(p14.vulkan13_struct);
    assert!(p14.is_vulkan14);
}

#[test]
fn pnext_chain_plan_requires_pipeline_library_for_gpl() {
    let mut exts = BTreeSet::new();
    exts.insert("VK_EXT_graphics_pipeline_library".to_owned());
    let without_dep = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(!without_dep.ext_graphics_pipeline_library);

    exts.insert("VK_KHR_pipeline_library".to_owned());
    let with_dep = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(with_dep.ext_graphics_pipeline_library);
}

#[test]
fn pnext_chain_plan_guards_wave2_extension_dependencies() {
    let mut exts = BTreeSet::new();
    exts.insert("VK_EXT_pageable_device_local_memory".to_owned());
    exts.insert("VK_KHR_pipeline_binary".to_owned());
    exts.insert("VK_EXT_vertex_input_dynamic_state".to_owned());
    exts.insert("VK_EXT_shader_object".to_owned());

    // On Vulkan 1.3 without dependencies: pageable & pipeline_binary must stay off.
    let p13_missing = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(!p13_missing.ext_pageable_device_local_memory);
    assert!(!p13_missing.khr_pipeline_binary);
    assert!(p13_missing.ext_vertex_input_dynamic_state);
    assert!(p13_missing.ext_shader_object);

    // On Vulkan 1.4: pipeline_binary is satisfied by core maintenance5.
    let p14 = PNextChainPlan::from_api_and_extensions(vk::make_api_version(0, 1, 4, 0), &exts);
    assert!(p14.khr_pipeline_binary);
    assert!(!p14.ext_pageable_device_local_memory);

    // Adding VK_EXT_memory_priority and VK_KHR_maintenance5 enables both on 1.3.
    exts.insert("VK_EXT_memory_priority".to_owned());
    exts.insert("VK_KHR_maintenance5".to_owned());
    let p13_full = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &exts);
    assert!(p13_full.ext_memory_priority);
    assert!(p13_full.ext_pageable_device_local_memory);
    assert!(p13_full.khr_pipeline_binary);
}

#[test]
fn summarize_memory_heaps_detects_rebar_and_apu() {
    let heaps = vec![
        MemoryHeapInfo {
            size: 16 * 1024 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
        },
        MemoryHeapInfo {
            size: 32 * 1024 * 1024 * 1024,
            flags: vk::MemoryHeapFlags::empty(),
        },
    ];
    let types = vec![
        MemoryTypeInfo {
            index: 0,
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            heap_index: 0,
        },
        MemoryTypeInfo {
            index: 1,
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        },
        MemoryTypeInfo {
            index: 2,
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        },
    ];

    let (rebar, vram, unified) =
        summarize_memory_heaps(vk::PhysicalDeviceType::DISCRETE_GPU, &types, &heaps);
    assert_eq!(rebar, 16 * 1024 * 1024 * 1024);
    assert_eq!(vram, 16 * 1024 * 1024 * 1024);
    assert!(!unified);

    let (apu_rebar, _, apu_unified) =
        summarize_memory_heaps(vk::PhysicalDeviceType::INTEGRATED_GPU, &types, &heaps);
    assert_eq!(apu_rebar, 16 * 1024 * 1024 * 1024);
    assert!(apu_unified);
}

#[test]
fn feature_extension_mask_includes_all_pass2a_core_features() {
    use super::{DescriptorLimits, DeviceCapabilities, DeviceIdentity, DeviceTier};
    use crate::device::compute_cache_identity_hash;
    use crate::quirks::DriverQuirks;

    let base = DeviceCapabilities {
        identity: DeviceIdentity {
            device_name: "unit".into(),
            api_version: vk::API_VERSION_1_3,
            driver_version: 1,
            vendor_id: 0,
            device_id: 0,
            device_type: vk::PhysicalDeviceType::OTHER,
            pipeline_cache_uuid: [0; 16],
            driver_id: vk::DriverId::default(),
            driver_name: String::new(),
            driver_info: String::new(),
        },
        chain_plan: PNextChainPlan::default(),
        tier: DeviceTier::HeadlessBringUp,
        sparse_binding: true,
        sparse_residency_buffer: true,
        sparse_residency_image2_d: false,
        sparse_residency_aliased: false,
        robust_buffer_access: false,
        residency_non_resident_strict: false,
        geometry_shader: false,
        shader_int64: false,
        shader_int16: false,
        shader_float64: false,
        shader_storage_image_read_without_format: false,
        shader_storage_image_write_without_format: false,
        shader_clip_distance: false,
        shader_cull_distance: false,
        sample_rate_shading: false,
        shader_image_gather_extended: false,
        dual_src_blend: false,
        sampler_anisotropy: false,
        depth_bounds: false,
        independent_blend: false,
        fragment_stores_and_atomics: false,
        vertex_pipeline_stores_and_atomics: false,
        image_cube_array: false,
        multi_draw_indirect: false,
        texture_compression_bc: false,
        shader_sampled_image_array_dynamic_indexing: false,
        shader_storage_image_array_dynamic_indexing: false,
        shader_storage_image_extended_formats: false,
        shader_resource_min_lod: false,
        depth_clamp: false,
        depth_bias_clamp: false,
        fill_mode_non_solid: false,
        multi_viewport: false,
        logic_op: false,
        occlusion_query_precise: false,
        pipeline_statistics_query: false,
        draw_indirect_first_instance: false,
        storage_buffer16_bit_access: false,
        uniform_and_storage_buffer16_bit_access: false,
        shader_draw_parameters: false,
        shader_float16: false,
        shader_int8: false,
        storage_buffer8_bit_access: false,
        uniform_and_storage_buffer8_bit_access: false,
        shader_buffer_int64_atomics: false,
        shader_shared_int64_atomics: false,
        shader_output_layer: false,
        shader_output_viewport_index: false,
        timeline_semaphore: true,
        max_timeline_semaphore_value_difference: 1 << 20,
        buffer_device_address: true,
        buffer_device_address_capture_replay: false,
        descriptor_indexing: true,
        descriptor_update_after_bind: false,
        descriptor_partially_bound: false,
        descriptor_variable_count: false,
        runtime_descriptor_array: false,
        sampler_mirror_clamp_to_edge: false,
        sampler_filter_minmax: false,
        scalar_block_layout: true,
        separate_depth_stencil_layouts: true,
        subgroup_extended_types: false,
        vulkan_memory_model: false,
        vulkan_memory_model_device_scope: false,
        host_query_reset: false,
        draw_indirect_count: false,
        denorm_flush_to_zero_f32: false,
        dynamic_rendering: true,
        synchronization2: true,
        maintenance4: false,
        robust_image_access: false,
        shader_demote_to_helper_invocation: true,
        shader_integer_dot_product: false,
        pipeline_creation_cache_control: false,
        subgroup_size_control: false,
        compute_full_subgroups: false,
        subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 32,
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        supported_subgroup_stages: vk::ShaderStageFlags::empty(),
        supported_subgroup_ops: vk::SubgroupFeatureFlags::empty(),
        mesh_shader: false,
        task_shader: false,
        mesh_shader_queries: false,
        image_view_min_lod: false,
        shader_image_atomic_int64: false,
        barycentric: false,
        device_fault: false,
        memory_budget: false,
        ext_external_memory_host: false,
        min_imported_host_pointer_alignment: 4096,
        null_descriptor: false,
        robust_buffer_access2: false,
        conditional_rendering: false,
        dynamic_rendering_unused_attachments: false,
        graphics_pipeline_library: false,
        graphics_pipeline_library_fast_linking: false,
        vertex_input_dynamic_state: false,
        shader_object: false,
        pipeline_binary: false,
        memory_priority: false,
        pageable_device_local_memory: false,
        extended_dynamic_state: true,
        extended_dynamic_state2: true,
        extended_dynamic_state3: false,
        eds3_polygon_mode: false,
        eds3_color_write_mask: false,
        eds3_sample_mask: false,
        eds3_color_blend_enable: false,
        eds3_color_blend_equation: false,
        eds3_depth_clamp_enable: false,
        eds3_depth_clip_enable: false,
        host_image_copy: false,
        host_image_copy_via_vulkan14: false,
        maintenance7: false,
        separate_depth_stencil_attachment_access: false,
        custom_border_color: false,
        custom_border_color_without_format: false,
        max_custom_border_color_samplers: 0,
        vertex_attribute_divisor: false,
        vertex_attribute_zero_divisor: false,
        vertex_attribute_divisor_khr: false,
        vertex_attribute_divisor_via_vulkan14: false,
        max_vertex_attrib_divisor: 1,
        fragment_shader_pixel_interlock: false,
        conservative_rasterization: false,
        image_sliced_view_of_3d: false,
        maintenance5: false,
        maintenance5_via_vulkan14: false,
        a8_unorm_supported: false,
        swapchain: false,
        depth_range_unrestricted: false,
        swapchain_maintenance1: false,
        swapchain_maintenance1_khr: false,
        calibrated_timestamps: false,
        calibrated_timestamps_khr: false,
        transform_feedback: false,
        geometry_streams: false,
        shader_fma_float32: false,
        shader_subgroup_clock: false,
        shader_device_clock: false,
        maintenance8: false,
        maintenance10: false,
        d16_unorm_s8_uint_supported: false,
        ms_fallback_samples: [vk::SampleCountFlags::TYPE_1; 3],
        max_push_constants_size: 160,
        min_uniform_buffer_offset_alignment: 64,
        timestamp_period: 1.0,
        max_buffer_size: 1 << 30,
        sparse_address_space_size: 1 << 32,
        descriptor_limits: DescriptorLimits::default(),
        memory_types: Vec::new(),
        memory_heaps: Vec::new(),
        rebar_heap_bytes: 0,
        is_unified_memory: false,
        total_device_local_bytes: 0,
    };

    let base_mask = base.feature_extension_mask();
    let base_hash = compute_cache_identity_hash(&base, DriverQuirks::default(), &[]);
    type CapToggle = (&'static str, fn(&mut DeviceCapabilities));
    let toggles: [CapToggle; 38] = [
        ("texture_compression_bc", |c| c.texture_compression_bc = true),
        ("shader_sampled_image_array_dynamic_indexing", |c| {
            c.shader_sampled_image_array_dynamic_indexing = true
        }),
        ("shader_storage_image_array_dynamic_indexing", |c| {
            c.shader_storage_image_array_dynamic_indexing = true
        }),
        ("shader_storage_image_extended_formats", |c| {
            c.shader_storage_image_extended_formats = true
        }),
        ("shader_resource_min_lod", |c| c.shader_resource_min_lod = true),
        ("depth_clamp", |c| c.depth_clamp = true),
        ("depth_bias_clamp", |c| c.depth_bias_clamp = true),
        ("fill_mode_non_solid", |c| c.fill_mode_non_solid = true),
        ("multi_viewport", |c| c.multi_viewport = true),
        ("logic_op", |c| c.logic_op = true),
        ("occlusion_query_precise", |c| c.occlusion_query_precise = true),
        ("pipeline_statistics_query", |c| c.pipeline_statistics_query = true),
        ("draw_indirect_first_instance", |c| {
            c.draw_indirect_first_instance = true
        }),
        ("sampler_mirror_clamp_to_edge", |c| {
            c.sampler_mirror_clamp_to_edge = true
        }),
        ("sampler_filter_minmax", |c| c.sampler_filter_minmax = true),
        ("robust_image_access", |c| c.robust_image_access = true),
        ("custom_border_color", |c| c.custom_border_color = true),
        ("custom_border_color_without_format", |c| {
            c.custom_border_color_without_format = true
        }),
        ("vertex_attribute_divisor", |c| {
            c.vertex_attribute_divisor = true
        }),
        ("vertex_attribute_zero_divisor", |c| {
            c.vertex_attribute_zero_divisor = true
        }),
        ("fragment_shader_pixel_interlock", |c| {
            c.fragment_shader_pixel_interlock = true
        }),
        ("conservative_rasterization", |c| {
            c.conservative_rasterization = true
        }),
        ("image_sliced_view_of_3d", |c| c.image_sliced_view_of_3d = true),
        ("maintenance5", |c| c.maintenance5 = true),
        ("a8_unorm_supported", |c| c.a8_unorm_supported = true),
        ("sparse_residency_image2_d", |c| {
            c.sparse_residency_image2_d = true
        }),
        ("robust_buffer_access", |c| c.robust_buffer_access = true),
        ("depth_range_unrestricted", |c| {
            c.depth_range_unrestricted = true
        }),
        ("mesh_shader_queries", |c| c.mesh_shader_queries = true),
        ("robust_buffer_access2", |c| c.robust_buffer_access2 = true),
        ("calibrated_timestamps", |c| c.calibrated_timestamps = true),
        ("transform_feedback", |c| c.transform_feedback = true),
        ("geometry_streams", |c| c.geometry_streams = true),
        ("shader_fma_float32", |c| c.shader_fma_float32 = true),
        ("shader_subgroup_clock", |c| c.shader_subgroup_clock = true),
        ("shader_device_clock", |c| c.shader_device_clock = true),
        ("maintenance8", |c| c.maintenance8 = true),
        ("maintenance10", |c| c.maintenance10 = true),
    ];

    let mut seen_bits = BTreeSet::new();
    for (name, toggle) in toggles {
        let mut c = base.clone();
        toggle(&mut c);
        let diff = c.feature_extension_mask() ^ base_mask;
        assert_eq!(diff.count_ones(), 1, "{name} must toggle exactly 1 unique mask bit");
        assert!(seen_bits.insert(diff), "{name} collided with another mask bit");
        assert_ne!(
            compute_cache_identity_hash(&c, DriverQuirks::default(), &[]),
            base_hash,
            "{name} must affect compute_cache_identity_hash"
        );
    }

    // Presentation/swapchain-only capability toggles and WSI extensions MUST NOT split the
    // `.vkcache` identity hash between headless and windowed runs.
    let mut windowed = base.clone();
    windowed.swapchain = true;
    windowed.swapchain_maintenance1 = true;
    windowed.swapchain_maintenance1_khr = true;
    assert_eq!(windowed.feature_extension_mask(), base_mask);
    let wsi_exts: Vec<String> = [
        "VK_KHR_swapchain",
        "VK_KHR_swapchain_maintenance1",
        "VK_EXT_swapchain_maintenance1",
        "VK_KHR_present_id",
        "VK_KHR_present_wait",
        "VK_KHR_incremental_present",
        "VK_KHR_surface",
        "VK_KHR_wayland_surface",
        "VK_KHR_win32_surface",
        "VK_KHR_xlib_surface",
        "VK_KHR_xcb_surface",
        "VK_EXT_swapchain_colorspace",
        "VK_KHR_get_surface_capabilities2",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    assert_eq!(
        compute_cache_identity_hash(&windowed, DriverQuirks::default(), &wsi_exts),
        base_hash,
        "headless vs windowed presentation extensions must share one cache identity hash"
    );

    // Every non-presentation graphics/compute/driver extension MUST remain sensitive.
    for ext in [
        "VK_EXT_mesh_shader",
        "VK_KHR_pipeline_library",
        "VK_EXT_graphics_pipeline_library",
        "VK_EXT_robustness2",
        "VK_KHR_maintenance5",
        "VK_KHR_shader_fma",
        "VK_EXT_device_fault",
    ] {
        let with_ext = vec![ext.to_owned()];
        assert_ne!(
            compute_cache_identity_hash(&base, DriverQuirks::default(), &with_ext),
            base_hash,
            "graphics/compute extension {ext} must affect compute_cache_identity_hash"
        );
    }
}

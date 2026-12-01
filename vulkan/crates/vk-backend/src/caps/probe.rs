//! Live `vk::PhysicalDevice` feature, property, and format probing (`DeviceCapabilities::probe`).

use std::collections::BTreeSet;

use ash::vk;
use vk_memory::{MemoryHeapInfo, MemoryTypeInfo};

use super::vk_ext::{
    PhysicalDeviceMaintenance7FeaturesKHR, PhysicalDeviceMaintenance7PropertiesKHR,
    PhysicalDeviceMaintenance8FeaturesKHR, PhysicalDeviceMaintenance10FeaturesKHR,
    PhysicalDevicePipelineBinaryFeaturesKHR, PhysicalDeviceShaderFmaFeaturesKHR,
    PhysicalDeviceVulkan14Features,
};
use super::{
    DescriptorLimits, DeviceCapabilities, DeviceIdentity, DeviceTier, PNextChainPlan,
    c_char_array_to_str, summarize_memory_heaps,
};
use crate::error::{BackendError, VkResultExt};

impl DeviceCapabilities {
    /// Probes a live `vk::PhysicalDevice` without mutating device state.
    ///
    /// `instance_api_version` is the `apiVersion` negotiated on `instance` (used to guard
    /// Vulkan 1.4 core feature structs so they are never chained on a 1.3 `VkInstance`).
    ///
    /// # Safety
    /// `physical_device` must be a valid `VkPhysicalDevice` handle enumerated from `instance`.
    pub unsafe fn probe(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        instance_api_version: u32,
    ) -> Result<Self, BackendError> {
        // SAFETY: `physical_device` is a valid handle enumerated from `instance` per caller contract.
        let props10 = unsafe { instance.get_physical_device_properties(physical_device) };
        // SAFETY: `physical_device` is a valid handle enumerated from `instance` per caller contract.
        let ext_props = unsafe {
            instance
                .enumerate_device_extension_properties(physical_device)
                .vk_ctx("vkEnumerateDeviceExtensionProperties")?
        };

        let mut available_exts = BTreeSet::new();
        for ext in &ext_props {
            if let Ok(name) = c_char_array_to_str(&ext.extension_name) {
                available_exts.insert(name.to_owned());
            }
        }

        let effective_api = props10.api_version.min(instance_api_version);
        let chain_plan = PNextChainPlan::from_api_and_extensions(effective_api, &available_exts);

        // --- Query Properties2 chain (strictly gated by `chain_plan`) ---
        let mut props11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut props12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut props13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut ext_host_mem_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
        let mut gpl_props = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut maint7_props = PhysicalDeviceMaintenance7PropertiesKHR::default();
        let mut custom_border_props = vk::PhysicalDeviceCustomBorderColorPropertiesEXT::default();
        let mut vad_props_khr = vk::PhysicalDeviceVertexAttributeDivisorPropertiesKHR::default();
        let mut vad_props_ext = vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT::default();

        let mut props2 = vk::PhysicalDeviceProperties2::default();
        if chain_plan.vulkan11_struct {
            props2 = props2.push_next(&mut props11);
        }
        if chain_plan.vulkan12_struct {
            props2 = props2.push_next(&mut props12);
        }
        if chain_plan.vulkan13_struct {
            props2 = props2.push_next(&mut props13);
        }
        if chain_plan.ext_external_memory_host {
            props2 = props2.push_next(&mut ext_host_mem_props);
        }
        if chain_plan.ext_graphics_pipeline_library {
            props2 = props2.push_next(&mut gpl_props);
        }
        if chain_plan.khr_maintenance7 {
            props2 = props2.push_next(&mut maint7_props);
        }
        if chain_plan.ext_custom_border_color {
            props2 = props2.push_next(&mut custom_border_props);
        }
        if chain_plan.khr_vertex_attribute_divisor || chain_plan.is_vulkan14 {
            props2 = props2.push_next(&mut vad_props_khr);
        } else if chain_plan.ext_vertex_attribute_divisor {
            props2 = props2.push_next(&mut vad_props_ext);
        }
        if effective_api >= vk::API_VERSION_1_1 {
            // SAFETY: Every chained pNext struct is gated on `effective_api` or advertised extensions.
            unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
        }
        let _ = props2;

        // --- Query Features2 chain (strictly gated by `chain_plan`) ---
        let mut feat11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut feat12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut feat13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut feat14 = PhysicalDeviceVulkan14Features::default();
        let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut min_lod_feat = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
        let mut img_atomic64_feat = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut bary_feat = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
        let mut fault_feat = vk::PhysicalDeviceFaultFeaturesEXT::default();
        let mut robust2_feat = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
        let mut cond_render_feat = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let mut gpl_feat = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default();
        let mut vid_feat = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default();
        let mut shader_obj_feat = vk::PhysicalDeviceShaderObjectFeaturesEXT::default();
        let mut pipe_bin_feat = PhysicalDevicePipelineBinaryFeaturesKHR::default();
        let mut mem_prio_feat = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default();
        let mut pageable_mem_feat =
            vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default();
        let mut depth_clip_feat = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
        let mut eds_feat = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
        let mut eds2_feat = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
        let mut eds3_feat = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut host_img_copy_feat = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default();
        let mut maint7_feat = PhysicalDeviceMaintenance7FeaturesKHR::default();
        let mut unused_att_feat =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
        let mut custom_border_feat = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
        let mut vad_feat = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
        let mut interlock_feat = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
        let mut sliced_3d_feat = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default();
        let mut maint5_feat = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
        let mut swapchain_maint1_feat =
            vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default();
        let mut xfb_feat = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
        let mut shader_fma_feat = PhysicalDeviceShaderFmaFeaturesKHR::default();
        let mut shader_clock_feat = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
        let mut maint8_feat = PhysicalDeviceMaintenance8FeaturesKHR::default();
        let mut maint10_feat = PhysicalDeviceMaintenance10FeaturesKHR::default();

        // Never chain both `PhysicalDeviceVulkan14Features` and any promoted-to-1.4 extension
        // feature struct (`HostImageCopyFeaturesEXT`, `Maintenance5FeaturesKHR`,
        // `VertexAttributeDivisorFeaturesKHR`).
        let query_v14_features = chain_plan.is_vulkan14 && !chain_plan.ext_host_image_copy;

        let mut feat2 = vk::PhysicalDeviceFeatures2::default();
        if chain_plan.vulkan11_struct {
            feat2 = feat2.push_next(&mut feat11);
        }
        if chain_plan.vulkan12_struct {
            feat2 = feat2.push_next(&mut feat12);
        }
        if chain_plan.vulkan13_struct {
            feat2 = feat2.push_next(&mut feat13);
        }
        if query_v14_features {
            feat2 = feat2.push_next(&mut feat14);
        }
        if chain_plan.ext_mesh_shader {
            feat2 = feat2.push_next(&mut mesh_feat);
        }
        if chain_plan.ext_image_view_min_lod {
            feat2 = feat2.push_next(&mut min_lod_feat);
        }
        if chain_plan.ext_shader_image_atomic_int64 {
            feat2 = feat2.push_next(&mut img_atomic64_feat);
        }
        if chain_plan.khr_fragment_shader_barycentric {
            feat2 = feat2.push_next(&mut bary_feat);
        }
        if chain_plan.ext_device_fault {
            feat2 = feat2.push_next(&mut fault_feat);
        }
        if chain_plan.ext_robustness2 {
            feat2 = feat2.push_next(&mut robust2_feat);
        }
        if chain_plan.ext_conditional_rendering {
            feat2 = feat2.push_next(&mut cond_render_feat);
        }
        if chain_plan.ext_graphics_pipeline_library {
            feat2 = feat2.push_next(&mut gpl_feat);
        }
        if chain_plan.ext_vertex_input_dynamic_state {
            feat2 = feat2.push_next(&mut vid_feat);
        }
        if chain_plan.ext_shader_object {
            feat2 = feat2.push_next(&mut shader_obj_feat);
        }
        if chain_plan.khr_pipeline_binary {
            feat2 = feat2.push_next(&mut pipe_bin_feat);
        }
        if chain_plan.ext_memory_priority {
            feat2 = feat2.push_next(&mut mem_prio_feat);
        }
        if chain_plan.ext_pageable_device_local_memory {
            feat2 = feat2.push_next(&mut pageable_mem_feat);
        }
        if chain_plan.ext_depth_clip_enable {
            feat2 = feat2.push_next(&mut depth_clip_feat);
        }
        if chain_plan.ext_extended_dynamic_state && !chain_plan.vulkan13_struct {
            feat2 = feat2.push_next(&mut eds_feat);
        }
        if chain_plan.ext_extended_dynamic_state2 && !chain_plan.vulkan13_struct {
            feat2 = feat2.push_next(&mut eds2_feat);
        }
        if chain_plan.ext_extended_dynamic_state3 {
            feat2 = feat2.push_next(&mut eds3_feat);
        }
        if chain_plan.ext_host_image_copy {
            feat2 = feat2.push_next(&mut host_img_copy_feat);
        }
        if chain_plan.khr_maintenance7 {
            feat2 = feat2.push_next(&mut maint7_feat);
        }
        if chain_plan.ext_dynamic_rendering_unused_attachments {
            feat2 = feat2.push_next(&mut unused_att_feat);
        }
        if chain_plan.ext_custom_border_color {
            feat2 = feat2.push_next(&mut custom_border_feat);
        }
        if !query_v14_features
            && (chain_plan.khr_vertex_attribute_divisor || chain_plan.ext_vertex_attribute_divisor)
        {
            feat2 = feat2.push_next(&mut vad_feat);
        }
        if chain_plan.ext_fragment_shader_interlock {
            feat2 = feat2.push_next(&mut interlock_feat);
        }
        if chain_plan.ext_image_sliced_view_of_3d {
            feat2 = feat2.push_next(&mut sliced_3d_feat);
        }
        if !query_v14_features && chain_plan.khr_maintenance5 {
            feat2 = feat2.push_next(&mut maint5_feat);
        }
        if chain_plan.khr_swapchain_maintenance1 || chain_plan.ext_swapchain_maintenance1 {
            feat2 = feat2.push_next(&mut swapchain_maint1_feat);
        }
        if chain_plan.ext_transform_feedback {
            feat2 = feat2.push_next(&mut xfb_feat);
        }
        if chain_plan.khr_shader_fma {
            feat2 = feat2.push_next(&mut shader_fma_feat);
        }
        if chain_plan.khr_shader_clock {
            feat2 = feat2.push_next(&mut shader_clock_feat);
        }
        if chain_plan.khr_maintenance8 {
            feat2 = feat2.push_next(&mut maint8_feat);
        }
        if chain_plan.khr_maintenance10 {
            feat2 = feat2.push_next(&mut maint10_feat);
        }
        let f10 = if effective_api >= vk::API_VERSION_1_1 {
            // SAFETY: Every chained pNext struct is strictly validated against `chain_plan`.
            unsafe { instance.get_physical_device_features2(physical_device, &mut feat2) };
            feat2.features
        } else {
            // SAFETY: `physical_device` is valid per caller contract.
            unsafe { instance.get_physical_device_features(physical_device) }
        };
        let _ = feat2;

        // --- Query Memory Properties ---
        // SAFETY: `physical_device` is valid.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let memory_heaps: Vec<MemoryHeapInfo> = mem_props.memory_heaps
            [..mem_props.memory_heap_count as usize]
            .iter()
            .map(|h| MemoryHeapInfo {
                size: h.size,
                flags: h.flags,
            })
            .collect();
        let memory_types: Vec<MemoryTypeInfo> = mem_props.memory_types
            [..mem_props.memory_type_count as usize]
            .iter()
            .enumerate()
            .map(|(idx, t)| MemoryTypeInfo {
                index: idx as u32,
                property_flags: t.property_flags,
                heap_index: t.heap_index,
            })
            .collect();

        let (rebar_heap_bytes, total_device_local_bytes, is_unified_memory) =
            summarize_memory_heaps(props10.device_type, &memory_types, &memory_heaps);

        // --- Format Probes ---
        // SAFETY: `physical_device` is valid.
        let d16s8_fmt = unsafe {
            instance.get_physical_device_format_properties(
                physical_device,
                vk::Format::D16_UNORM_S8_UINT,
            )
        };
        let d16_unorm_s8_uint_supported = d16s8_fmt
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT);

        // SAFETY: `physical_device` is valid.
        let r64ui_fmt = unsafe {
            instance.get_physical_device_format_properties(physical_device, vk::Format::R64_UINT)
        };
        let r64ui_storage_atomic = r64ui_fmt.optimal_tiling_features.contains(
            vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::STORAGE_IMAGE_ATOMIC,
        );
        let shader_image_atomic_int64 =
            chain_plan.ext_shader_image_atomic_int64
                && img_atomic64_feat.shader_image_int64_atomics == vk::TRUE
                && r64ui_storage_atomic;

        let ms_fallback_samples = probe_ms_fallback_samples(instance, physical_device);

        // --- Assemble Identity & Capabilities ---
        let identity = DeviceIdentity {
            device_name: c_char_array_to_str(&props10.device_name)
                .unwrap_or("unknown")
                .to_owned(),
            api_version: props10.api_version,
            driver_version: props10.driver_version,
            vendor_id: props10.vendor_id,
            device_id: props10.device_id,
            device_type: props10.device_type,
            pipeline_cache_uuid: props10.pipeline_cache_uuid,
            driver_id: if chain_plan.vulkan12_struct {
                props12.driver_id
            } else {
                vk::DriverId::from_raw(0)
            },
            driver_name: if chain_plan.vulkan12_struct {
                c_char_array_to_str(&props12.driver_name)
                    .unwrap_or("")
                    .to_owned()
            } else {
                String::new()
            },
            driver_info: if chain_plan.vulkan12_struct {
                c_char_array_to_str(&props12.driver_info)
                    .unwrap_or("")
                    .to_owned()
            } else {
                String::new()
            },
        };

        let limits = props10.limits;

        let descriptor_update_after_bind = feat12.descriptor_binding_sampled_image_update_after_bind
            == vk::TRUE
            && feat12.descriptor_binding_storage_image_update_after_bind == vk::TRUE
            && feat12.descriptor_binding_storage_buffer_update_after_bind == vk::TRUE;
        let descriptor_indexing = feat12.descriptor_indexing == vk::TRUE
            && feat12.runtime_descriptor_array == vk::TRUE
            && feat12.shader_sampled_image_array_non_uniform_indexing == vk::TRUE
            && feat12.shader_storage_image_array_non_uniform_indexing == vk::TRUE;

        let descriptor_limits = DescriptorLimits {
            max_per_stage_sampled_images: limits.max_per_stage_descriptor_sampled_images,
            max_set_sampled_images: limits.max_descriptor_set_sampled_images,
            max_per_stage_samplers: limits.max_per_stage_descriptor_samplers,
            max_set_samplers: limits.max_descriptor_set_samplers,
            max_per_stage_storage_images: limits.max_per_stage_descriptor_storage_images,
            max_set_storage_images: limits.max_descriptor_set_storage_images,
            max_per_stage_resources: limits.max_per_stage_resources,
            max_color_attachments: limits.max_color_attachments,
            max_sampler_allocation_count: limits.max_sampler_allocation_count,
            max_per_set_descriptors: if chain_plan.vulkan11_struct {
                props11.max_per_set_descriptors
            } else {
                1024
            },
            max_per_stage_uab_sampled_images: props12
                .max_per_stage_descriptor_update_after_bind_sampled_images,
            max_set_uab_sampled_images: props12.max_descriptor_set_update_after_bind_sampled_images,
            max_per_stage_uab_samplers: props12.max_per_stage_descriptor_update_after_bind_samplers,
            max_set_uab_samplers: props12.max_descriptor_set_update_after_bind_samplers,
            max_per_stage_uab_storage_images: props12
                .max_per_stage_descriptor_update_after_bind_storage_images,
            max_set_uab_storage_images: props12.max_descriptor_set_update_after_bind_storage_images,
            max_per_stage_uab_resources: props12.max_per_stage_update_after_bind_resources,
            max_uab_descriptors_in_all_pools: props12.max_update_after_bind_descriptors_in_all_pools,
        };

        let subgroup_size = if chain_plan.vulkan11_struct {
            props11.subgroup_size
        } else {
            0
        };
        let min_subgroup_size = if chain_plan.vulkan13_struct {
            props13.min_subgroup_size
        } else {
            subgroup_size
        };
        let max_subgroup_size = if chain_plan.vulkan13_struct {
            props13.max_subgroup_size
        } else {
            subgroup_size
        };
        let max_buffer_size = if chain_plan.vulkan13_struct && props13.max_buffer_size > 0 {
            props13.max_buffer_size
        } else {
            u64::from(limits.max_storage_buffer_range)
        };

        let extended_dynamic_state =
            chain_plan.vulkan13_struct || eds_feat.extended_dynamic_state == vk::TRUE;
        let extended_dynamic_state2 =
            chain_plan.vulkan13_struct || eds2_feat.extended_dynamic_state2 == vk::TRUE;
        let eds3_polygon_mode = chain_plan.ext_extended_dynamic_state3
            && eds3_feat.extended_dynamic_state3_polygon_mode == vk::TRUE;
        let eds3_color_write_mask = chain_plan.ext_extended_dynamic_state3
            && eds3_feat.extended_dynamic_state3_color_write_mask == vk::TRUE;
        let eds3_sample_mask = chain_plan.ext_extended_dynamic_state3
            && eds3_feat.extended_dynamic_state3_sample_mask == vk::TRUE;
        let eds3_color_blend_enable = chain_plan.ext_extended_dynamic_state3
            && eds3_feat.extended_dynamic_state3_color_blend_enable == vk::TRUE;
        let eds3_color_blend_equation = chain_plan.ext_extended_dynamic_state3
            && eds3_feat.extended_dynamic_state3_color_blend_equation == vk::TRUE;
        let eds3_depth_clamp_enable = chain_plan.ext_extended_dynamic_state3
            && eds3_feat.extended_dynamic_state3_depth_clamp_enable == vk::TRUE;
        let eds3_depth_clip_enable = chain_plan.ext_extended_dynamic_state3
            && chain_plan.ext_depth_clip_enable
            && depth_clip_feat.depth_clip_enable == vk::TRUE
            && eds3_feat.extended_dynamic_state3_depth_clip_enable == vk::TRUE;
        let extended_dynamic_state3 = eds3_polygon_mode
            || eds3_color_write_mask
            || eds3_sample_mask
            || eds3_color_blend_enable
            || eds3_color_blend_equation
            || eds3_depth_clamp_enable
            || eds3_depth_clip_enable;
        let graphics_pipeline_library = chain_plan.ext_graphics_pipeline_library
            && gpl_feat.graphics_pipeline_library == vk::TRUE;
        let graphics_pipeline_library_fast_linking = graphics_pipeline_library
            && gpl_props.graphics_pipeline_library_fast_linking == vk::TRUE;
        let vertex_input_dynamic_state = chain_plan.ext_vertex_input_dynamic_state
            && vid_feat.vertex_input_dynamic_state == vk::TRUE;
        let shader_object =
            chain_plan.ext_shader_object && shader_obj_feat.shader_object == vk::TRUE;
        let pipeline_binary =
            chain_plan.khr_pipeline_binary && pipe_bin_feat.pipeline_binaries == vk::TRUE;
        let memory_priority =
            chain_plan.ext_memory_priority && mem_prio_feat.memory_priority == vk::TRUE;
        let pageable_device_local_memory = memory_priority
            && chain_plan.ext_pageable_device_local_memory
            && pageable_mem_feat.pageable_device_local_memory == vk::TRUE;
        let max_timeline_semaphore_value_difference = if chain_plan.vulkan12_struct {
            props12.max_timeline_semaphore_value_difference
        } else {
            0
        };
        let host_image_copy_via_vulkan14 =
            query_v14_features && feat14.host_image_copy == vk::TRUE;
        let host_image_copy = (chain_plan.ext_host_image_copy
            && host_img_copy_feat.host_image_copy == vk::TRUE)
            || host_image_copy_via_vulkan14;
        let maintenance7 = chain_plan.khr_maintenance7 && maint7_feat.maintenance7 == vk::TRUE;
        let separate_depth_stencil_attachment_access =
            maintenance7 && maint7_props.separate_depth_stencil_attachment_access == vk::TRUE;
        let custom_border_color =
            chain_plan.ext_custom_border_color && custom_border_feat.custom_border_colors == vk::TRUE;
        let custom_border_color_without_format = custom_border_color
            && custom_border_feat.custom_border_color_without_format == vk::TRUE;
        let max_custom_border_color_samplers = if custom_border_color {
            custom_border_props.max_custom_border_color_samplers
        } else {
            0
        };
        let vertex_attribute_divisor_via_vulkan14 =
            query_v14_features && feat14.vertex_attribute_instance_rate_divisor == vk::TRUE;
        let vertex_attribute_divisor = (!query_v14_features
            && (chain_plan.khr_vertex_attribute_divisor || chain_plan.ext_vertex_attribute_divisor)
            && vad_feat.vertex_attribute_instance_rate_divisor == vk::TRUE)
            || vertex_attribute_divisor_via_vulkan14;
        let vertex_attribute_zero_divisor = vertex_attribute_divisor
            && if vertex_attribute_divisor_via_vulkan14 {
                feat14.vertex_attribute_instance_rate_zero_divisor == vk::TRUE
            } else {
                vad_feat.vertex_attribute_instance_rate_zero_divisor == vk::TRUE
            };
        let vertex_attribute_divisor_khr = vertex_attribute_divisor
            && !vertex_attribute_divisor_via_vulkan14
            && chain_plan.khr_vertex_attribute_divisor;
        let max_vertex_attrib_divisor = if !vertex_attribute_divisor {
            1
        } else if chain_plan.khr_vertex_attribute_divisor || chain_plan.is_vulkan14 {
            vad_props_khr.max_vertex_attrib_divisor.max(1)
        } else if chain_plan.ext_vertex_attribute_divisor {
            vad_props_ext.max_vertex_attrib_divisor.max(1)
        } else {
            1
        };
        let fragment_shader_pixel_interlock = chain_plan.ext_fragment_shader_interlock
            && interlock_feat.fragment_shader_pixel_interlock == vk::TRUE;
        let conservative_rasterization = chain_plan.ext_conservative_rasterization;
        // Vulkan spec: `VK_EXT_image_sliced_view_of_3d` requires `robustImageAccess`.
        let image_sliced_view_of_3d = chain_plan.ext_image_sliced_view_of_3d
            && sliced_3d_feat.image_sliced_view_of3_d == vk::TRUE
            && feat13.robust_image_access == vk::TRUE;
        let maintenance5_via_vulkan14 = query_v14_features && feat14.maintenance5 == vk::TRUE;
        let maintenance5 = (!query_v14_features
            && chain_plan.khr_maintenance5
            && maint5_feat.maintenance5 == vk::TRUE)
            || maintenance5_via_vulkan14;
        let a8_unorm_supported = if maintenance5 {
            // SAFETY: `physical_device` is valid and `maintenance5` is supported.
            let a8_fmt = unsafe {
                instance
                    .get_physical_device_format_properties(physical_device, vk::Format::A8_UNORM_KHR)
            };
            a8_fmt.optimal_tiling_features.contains(
                vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE,
            )
        } else {
            false
        };

        let mut caps = Self {
            identity,
            chain_plan,
            tier: DeviceTier::Unsupported,
            sparse_binding: f10.sparse_binding == vk::TRUE,
            sparse_residency_buffer: f10.sparse_residency_buffer == vk::TRUE,
            sparse_residency_image2_d: f10.sparse_binding == vk::TRUE
                && f10.sparse_residency_image2_d == vk::TRUE,
            sparse_residency_aliased: f10.sparse_residency_aliased == vk::TRUE,
            robust_buffer_access: f10.robust_buffer_access == vk::TRUE,
            residency_non_resident_strict: props10.sparse_properties.residency_non_resident_strict
                == vk::TRUE,
            geometry_shader: f10.geometry_shader == vk::TRUE,
            shader_int64: f10.shader_int64 == vk::TRUE,
            shader_int16: f10.shader_int16 == vk::TRUE,
            shader_float64: f10.shader_float64 == vk::TRUE,
            shader_storage_image_read_without_format: f10.shader_storage_image_read_without_format
                == vk::TRUE,
            shader_storage_image_write_without_format: f10
                .shader_storage_image_write_without_format
                == vk::TRUE,
            shader_clip_distance: f10.shader_clip_distance == vk::TRUE,
            shader_cull_distance: f10.shader_cull_distance == vk::TRUE,
            sample_rate_shading: f10.sample_rate_shading == vk::TRUE,
            shader_image_gather_extended: f10.shader_image_gather_extended == vk::TRUE,
            dual_src_blend: f10.dual_src_blend == vk::TRUE,
            sampler_anisotropy: f10.sampler_anisotropy == vk::TRUE,
            depth_bounds: f10.depth_bounds == vk::TRUE,
            independent_blend: f10.independent_blend == vk::TRUE,
            fragment_stores_and_atomics: f10.fragment_stores_and_atomics == vk::TRUE,
            vertex_pipeline_stores_and_atomics: f10.vertex_pipeline_stores_and_atomics == vk::TRUE,
            image_cube_array: f10.image_cube_array == vk::TRUE,
            multi_draw_indirect: f10.multi_draw_indirect == vk::TRUE,
            texture_compression_bc: f10.texture_compression_bc == vk::TRUE,
            shader_sampled_image_array_dynamic_indexing: f10
                .shader_sampled_image_array_dynamic_indexing
                == vk::TRUE,
            shader_storage_image_array_dynamic_indexing: f10
                .shader_storage_image_array_dynamic_indexing
                == vk::TRUE,
            shader_storage_image_extended_formats: f10.shader_storage_image_extended_formats
                == vk::TRUE,
            shader_resource_min_lod: f10.shader_resource_min_lod == vk::TRUE,
            depth_clamp: f10.depth_clamp == vk::TRUE,
            depth_bias_clamp: f10.depth_bias_clamp == vk::TRUE,
            fill_mode_non_solid: f10.fill_mode_non_solid == vk::TRUE,
            multi_viewport: f10.multi_viewport == vk::TRUE,
            logic_op: f10.logic_op == vk::TRUE,
            occlusion_query_precise: f10.occlusion_query_precise == vk::TRUE,
            pipeline_statistics_query: f10.pipeline_statistics_query == vk::TRUE,
            draw_indirect_first_instance: f10.draw_indirect_first_instance == vk::TRUE,
            storage_buffer16_bit_access: feat11.storage_buffer16_bit_access == vk::TRUE,
            uniform_and_storage_buffer16_bit_access: feat11.uniform_and_storage_buffer16_bit_access
                == vk::TRUE,
            shader_draw_parameters: feat11.shader_draw_parameters == vk::TRUE,
            shader_float16: feat12.shader_float16 == vk::TRUE,
            shader_int8: feat12.shader_int8 == vk::TRUE,
            storage_buffer8_bit_access: feat12.storage_buffer8_bit_access == vk::TRUE,
            uniform_and_storage_buffer8_bit_access: feat12.uniform_and_storage_buffer8_bit_access
                == vk::TRUE,
            shader_buffer_int64_atomics: feat12.shader_buffer_int64_atomics == vk::TRUE,
            shader_shared_int64_atomics: feat12.shader_shared_int64_atomics == vk::TRUE,
            shader_output_layer: feat12.shader_output_layer == vk::TRUE,
            shader_output_viewport_index: feat12.shader_output_viewport_index == vk::TRUE,
            timeline_semaphore: feat12.timeline_semaphore == vk::TRUE,
            max_timeline_semaphore_value_difference,
            buffer_device_address: feat12.buffer_device_address == vk::TRUE,
            buffer_device_address_capture_replay: feat12.buffer_device_address_capture_replay
                == vk::TRUE,
            descriptor_indexing,
            descriptor_update_after_bind,
            descriptor_partially_bound: feat12.descriptor_binding_partially_bound == vk::TRUE,
            descriptor_variable_count: feat12.descriptor_binding_variable_descriptor_count
                == vk::TRUE,
            runtime_descriptor_array: feat12.runtime_descriptor_array == vk::TRUE,
            sampler_mirror_clamp_to_edge: feat12.sampler_mirror_clamp_to_edge == vk::TRUE,
            sampler_filter_minmax: feat12.sampler_filter_minmax == vk::TRUE,
            scalar_block_layout: feat12.scalar_block_layout == vk::TRUE,
            separate_depth_stencil_layouts: feat12.separate_depth_stencil_layouts == vk::TRUE,
            subgroup_extended_types: feat12.shader_subgroup_extended_types == vk::TRUE,
            vulkan_memory_model: feat12.vulkan_memory_model == vk::TRUE,
            vulkan_memory_model_device_scope: feat12.vulkan_memory_model_device_scope == vk::TRUE,
            host_query_reset: feat12.host_query_reset == vk::TRUE,
            draw_indirect_count: feat12.draw_indirect_count == vk::TRUE,
            denorm_flush_to_zero_f32: props12.shader_denorm_flush_to_zero_float32 == vk::TRUE,
            dynamic_rendering: feat13.dynamic_rendering == vk::TRUE,
            synchronization2: feat13.synchronization2 == vk::TRUE,
            maintenance4: feat13.maintenance4 == vk::TRUE,
            robust_image_access: feat13.robust_image_access == vk::TRUE,
            shader_demote_to_helper_invocation: feat13.shader_demote_to_helper_invocation
                == vk::TRUE,
            shader_integer_dot_product: feat13.shader_integer_dot_product == vk::TRUE,
            pipeline_creation_cache_control: feat13.pipeline_creation_cache_control == vk::TRUE,
            subgroup_size_control: feat13.subgroup_size_control == vk::TRUE,
            compute_full_subgroups: feat13.compute_full_subgroups == vk::TRUE,
            subgroup_size,
            min_subgroup_size,
            max_subgroup_size,
            required_subgroup_size_stages: props13.required_subgroup_size_stages,
            supported_subgroup_stages: props11.subgroup_supported_stages,
            supported_subgroup_ops: props11.subgroup_supported_operations,
            mesh_shader: chain_plan.ext_mesh_shader && mesh_feat.mesh_shader == vk::TRUE,
            task_shader: chain_plan.ext_mesh_shader && mesh_feat.task_shader == vk::TRUE,
            mesh_shader_queries: chain_plan.ext_mesh_shader
                && mesh_feat.mesh_shader == vk::TRUE
                && mesh_feat.mesh_shader_queries == vk::TRUE,
            image_view_min_lod: chain_plan.ext_image_view_min_lod
                && min_lod_feat.min_lod == vk::TRUE,
            shader_image_atomic_int64,
            barycentric: chain_plan.khr_fragment_shader_barycentric
                && bary_feat.fragment_shader_barycentric == vk::TRUE,
            device_fault: chain_plan.ext_device_fault && fault_feat.device_fault == vk::TRUE,
            memory_budget: chain_plan.ext_memory_budget,
            ext_external_memory_host: chain_plan.ext_external_memory_host,
            min_imported_host_pointer_alignment: ext_host_mem_props
                .min_imported_host_pointer_alignment,
            null_descriptor: chain_plan.ext_robustness2 && robust2_feat.null_descriptor == vk::TRUE,
            robust_buffer_access2: chain_plan.ext_robustness2
                && f10.robust_buffer_access == vk::TRUE
                && robust2_feat.robust_buffer_access2 == vk::TRUE,
            conditional_rendering: chain_plan.ext_conditional_rendering
                && cond_render_feat.conditional_rendering == vk::TRUE,
            dynamic_rendering_unused_attachments: chain_plan
                .ext_dynamic_rendering_unused_attachments
                && unused_att_feat.dynamic_rendering_unused_attachments == vk::TRUE,
            graphics_pipeline_library,
            graphics_pipeline_library_fast_linking,
            vertex_input_dynamic_state,
            shader_object,
            pipeline_binary,
            memory_priority,
            pageable_device_local_memory,
            extended_dynamic_state,
            extended_dynamic_state2,
            extended_dynamic_state3,
            eds3_polygon_mode,
            eds3_color_write_mask,
            eds3_sample_mask,
            eds3_color_blend_enable,
            eds3_color_blend_equation,
            eds3_depth_clamp_enable,
            eds3_depth_clip_enable,
            host_image_copy,
            host_image_copy_via_vulkan14,
            maintenance7,
            separate_depth_stencil_attachment_access,
            custom_border_color,
            custom_border_color_without_format,
            max_custom_border_color_samplers,
            vertex_attribute_divisor,
            vertex_attribute_zero_divisor,
            vertex_attribute_divisor_khr,
            vertex_attribute_divisor_via_vulkan14,
            max_vertex_attrib_divisor,
            fragment_shader_pixel_interlock,
            conservative_rasterization,
            image_sliced_view_of_3d,
            maintenance5,
            maintenance5_via_vulkan14,
            a8_unorm_supported,
            swapchain: chain_plan.khr_swapchain,
            depth_range_unrestricted: chain_plan.ext_depth_range_unrestricted,
            swapchain_maintenance1: (chain_plan.khr_swapchain_maintenance1
                || chain_plan.ext_swapchain_maintenance1)
                && swapchain_maint1_feat.swapchain_maintenance1 == vk::TRUE,
            swapchain_maintenance1_khr: chain_plan.khr_swapchain_maintenance1
                && swapchain_maint1_feat.swapchain_maintenance1 == vk::TRUE,
            calibrated_timestamps: chain_plan.khr_calibrated_timestamps
                || chain_plan.ext_calibrated_timestamps,
            calibrated_timestamps_khr: chain_plan.khr_calibrated_timestamps,
            transform_feedback: chain_plan.ext_transform_feedback
                && xfb_feat.transform_feedback == vk::TRUE,
            geometry_streams: chain_plan.ext_transform_feedback
                && f10.geometry_shader == vk::TRUE
                && xfb_feat.geometry_streams == vk::TRUE,
            shader_fma_float32: chain_plan.khr_shader_fma
                && shader_fma_feat.shader_fma_float32 == vk::TRUE,
            shader_subgroup_clock: chain_plan.khr_shader_clock
                && shader_clock_feat.shader_subgroup_clock == vk::TRUE,
            shader_device_clock: chain_plan.khr_shader_clock
                && shader_clock_feat.shader_device_clock == vk::TRUE,
            maintenance8: chain_plan.khr_maintenance8 && maint8_feat.maintenance8 == vk::TRUE,
            maintenance10: chain_plan.khr_maintenance10 && maint10_feat.maintenance10 == vk::TRUE,
            d16_unorm_s8_uint_supported,
            ms_fallback_samples,
            max_push_constants_size: limits.max_push_constants_size,
            min_uniform_buffer_offset_alignment: limits.min_uniform_buffer_offset_alignment.max(1),
            timestamp_period: limits.timestamp_period,
            max_buffer_size,
            sparse_address_space_size: limits.sparse_address_space_size,
            descriptor_limits,
            memory_types,
            memory_heaps,
            rebar_heap_bytes,
            is_unified_memory,
            total_device_local_bytes,
        };
        caps.tier = caps.classify_tier();
        Ok(caps)
    }
}

fn probe_ms_fallback_samples(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> [vk::SampleCountFlags; 3] {
    const FORMATS: [vk::Format; 3] = [
        vk::Format::R8G8B8A8_UNORM,
        vk::Format::R32_UINT,
        vk::Format::R32_SINT,
    ];
    let mut out = [vk::SampleCountFlags::TYPE_1; 3];
    for (i, &fmt) in FORMATS.iter().enumerate() {
        // SAFETY: `physical_device` is valid.
        let res = unsafe {
            instance.get_physical_device_image_format_properties(
                physical_device,
                fmt,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageCreateFlags::empty(),
            )
        };
        if let Ok(props) = res {
            for candidate in [
                vk::SampleCountFlags::TYPE_4,
                vk::SampleCountFlags::TYPE_2,
                vk::SampleCountFlags::TYPE_8,
            ] {
                if props.sample_counts.contains(candidate) {
                    out[i] = candidate;
                    break;
                }
            }
        }
    }
    out
}


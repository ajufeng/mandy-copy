//! Physical device selection, logical queue ownership, `ash::Device` creation,
//! extension loaders, and clean `Drop` teardown (`VulkanDevice`, plan §3.5 & §3.8).

mod config;
mod queues;
mod select;
mod timestamps;

pub use config::{
    DeviceConfig, DeviceExtensions, DeviceFaultReport, DeviceSelection, ENV_DEVICE_FAULT,
    ENV_VK_DEVICE, MemoryBudgetSnapshot,
};
pub use queues::{DeviceQueues, QueueHandle, QueuePlan, QueueRole, QueueSlotPlan};
pub use select::{compute_cache_identity_hash, select_device_swapchain_maintenance1};
pub use timestamps::{
    CalibratedTimestampSample, CalibratedTimestampsDevice, select_calibrated_host_time_domain,
};

use select::select_physical_device;
use timestamps::{load_calibrated_timestamps, query_calibrated_pair};

use std::collections::BTreeMap;
use std::sync::Arc;

use ash::vk;
use vk_memory::{ArenaCapabilities, LEVEL_SWAPCHAIN, LeveledLock};

use crate::caps::vk_ext::{
    PhysicalDeviceMaintenance7FeaturesKHR, PhysicalDeviceMaintenance8FeaturesKHR,
    PhysicalDeviceMaintenance10FeaturesKHR, PhysicalDevicePipelineBinaryFeaturesKHR,
    PhysicalDeviceShaderFmaFeaturesKHR, PhysicalDeviceVulkan14Features,
};
use crate::caps::{DeviceCapabilities, VulkanMemoryFacts, c_char_array_to_str};
use crate::error::{BackendError, VkResultExt};
use crate::instance::{SurfaceMode, VulkanInstance};
use crate::quirks::DriverQuirks;

/// Logical Vulkan 1.3/1.4 device with probed capabilities, edge-only [`DriverQuirks`],
/// queue handles, extension loaders, and `vk-memory` capability snapshots.
pub struct VulkanDevice {
    instance: Arc<VulkanInstance>,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    caps: DeviceCapabilities,
    quirks: DriverQuirks,
    queues: DeviceQueues,
    extensions: DeviceExtensions,
    memory_facts: VulkanMemoryFacts,
    arena_caps: ArenaCapabilities,
    enabled_extensions: Vec<String>,
}

impl VulkanDevice {
    /// Selects a physical device, probes its capabilities, derives [`DriverQuirks`],
    /// creates the logical `ash::Device`, and probes [`VulkanMemoryFacts`] & [`ArenaCapabilities`].
    pub fn new(instance: Arc<VulkanInstance>, config: &DeviceConfig) -> Result<Self, BackendError> {
        // Vulkan 1.3 core features (`PhysicalDeviceVulkan13Features`) require instance >= 1.3.
        if instance.api_version() < vk::API_VERSION_1_3 {
            return Err(BackendError::UnsupportedCapability(format!(
                "VulkanInstance apiVersion {}.{}.{} is below required minimum 1.3.0",
                vk::api_version_major(instance.api_version()),
                vk::api_version_minor(instance.api_version()),
                vk::api_version_patch(instance.api_version()),
            )));
        }

        let physical_devices = instance.enumerate_physical_devices()?;
        if physical_devices.is_empty() {
            return Err(BackendError::NoSuitableDevice(
                "vkEnumeratePhysicalDevices returned 0 adapters".into(),
            ));
        }

        let mut candidates: Vec<(usize, vk::PhysicalDevice, DeviceCapabilities)> = Vec::new();
        for (idx, &pd) in physical_devices.iter().enumerate() {
            // SAFETY: `pd` was just enumerated from `instance`.
            match unsafe { DeviceCapabilities::probe(instance.raw(), pd, instance.api_version()) } {
                Ok(caps) => candidates.push((idx, pd, caps)),
                Err(err) => {
                    tracing::warn!("skipping physical device #{idx} during probe: {err}");
                }
            }
        }

        let (physical_device, mut caps) = select_physical_device(
            candidates,
            &config.selection,
            config.allow_bring_up_tier,
        )?;

        let quirks = DriverQuirks::from_driver(
            caps.identity.driver_id,
            &caps.identity.driver_info,
            caps.sparse_residency_aliased,
            config.quirk_overrides,
        );

        // Discover logical queue topology.
        // SAFETY: `physical_device` is valid.
        let family_props = unsafe {
            instance
                .raw()
                .get_physical_device_queue_family_properties(physical_device)
        };
        let queue_plan = QueuePlan::discover(&family_props)?;

        let max_queues_in_any_family = queue_plan
            .family_requests
            .iter()
            .map(|&(_, c)| c as usize)
            .max()
            .unwrap_or(1);
        let priorities = vec![1.0f32; max_queues_in_any_family];
        let queue_create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = queue_plan
            .family_requests
            .iter()
            .map(|&(family_index, count)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(family_index)
                    .queue_priorities(&priorities[..count as usize])
            })
            .collect();

        // Build enabled device extensions list strictly from probed capabilities.
        let want_swapchain =
            config.enable_swapchain || instance.surface_mode() != SurfaceMode::Headless;
        let enable_swapchain = want_swapchain && caps.swapchain;
        if want_swapchain && !caps.swapchain {
            return Err(BackendError::MissingExtension {
                name: "VK_KHR_swapchain".into(),
            });
        }
        let enable_mesh_ext = caps.mesh_shader || caps.task_shader || caps.mesh_shader_queries;
        let enable_robustness2 = caps.null_descriptor || caps.robust_buffer_access2;
        let enable_transform_feedback = caps.transform_feedback || caps.geometry_streams;
        let enable_shader_clock = caps.shader_subgroup_clock || caps.shader_device_clock;
        // `VK_KHR_swapchain_maintenance1` strictly requires `VK_KHR_surface_maintenance1`, and
        // `VK_EXT_swapchain_maintenance1` strictly requires `VK_EXT_surface_maintenance1` (+ swapchain).
        // Resolve mutually exclusively against `instance.surface_maintenance1()` so an ICD
        // advertising both KHR & EXT cleanly falls back to EXT when the loader only exposes EXT.
        let (enable_swapchain_maintenance1, enable_swapchain_maintenance1_khr) =
            select_device_swapchain_maintenance1(
                enable_swapchain,
                caps.swapchain_maintenance1,
                caps.chain_plan.khr_swapchain_maintenance1,
                caps.chain_plan.ext_swapchain_maintenance1,
                instance.surface_maintenance1(),
            );
        let enable_capture_replay =
            config.enable_capture_replay && caps.buffer_device_address_capture_replay;
        let enable_device_fault = config.enable_device_fault && caps.device_fault;
        let enable_ext_host_image_copy =
            caps.host_image_copy && !caps.host_image_copy_via_vulkan14;
        let enable_v14_host_image_copy =
            caps.host_image_copy && caps.host_image_copy_via_vulkan14;
        let enable_ext_maintenance5 = caps.maintenance5 && !caps.maintenance5_via_vulkan14;
        let enable_v14_maintenance5 = caps.maintenance5 && caps.maintenance5_via_vulkan14;
        let enable_ext_vad =
            caps.vertex_attribute_divisor && !caps.vertex_attribute_divisor_via_vulkan14;
        let enable_v14_vad =
            caps.vertex_attribute_divisor && caps.vertex_attribute_divisor_via_vulkan14;
        let enable_v14_any = enable_v14_host_image_copy || enable_v14_maintenance5 || enable_v14_vad;
        let enable_ext_maintenance5_for_binary =
            caps.pipeline_binary && !caps.chain_plan.is_vulkan14;

        // Normalize `caps` to the exact feature/extension state enabled on this `VkDevice`
        // so `device.caps()`, `arena_capabilities()`, `cache_identity_hash()`, and `ZeroPage`
        // never diverge.
        caps.swapchain = enable_swapchain;
        caps.swapchain_maintenance1 = enable_swapchain_maintenance1;
        caps.swapchain_maintenance1_khr = enable_swapchain_maintenance1_khr;
        caps.buffer_device_address_capture_replay = enable_capture_replay;
        caps.device_fault = enable_device_fault;
        if !enable_mesh_ext {
            caps.mesh_shader = false;
            caps.task_shader = false;
            caps.mesh_shader_queries = false;
        }

        let (enabled_ext_ptrs, enabled_extensions) = select::collect_device_extensions(
            &caps,
            enable_swapchain,
            enable_mesh_ext,
            enable_device_fault,
            enable_ext_maintenance5_for_binary,
            enable_ext_host_image_copy,
        );

        // Build Vulkan 1.0 + 1.1 + 1.2 + 1.3 + optional extension feature chain (ONLY enabling probed features!).
        let features10 = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(caps.sparse_binding)
            .sparse_residency_buffer(caps.sparse_residency_buffer)
            .sparse_residency_image2_d(caps.sparse_residency_image2_d)
            .sparse_residency_aliased(caps.sparse_residency_aliased)
            .robust_buffer_access(caps.robust_buffer_access)
            .geometry_shader(caps.geometry_shader)
            .shader_int64(caps.shader_int64)
            .shader_int16(caps.shader_int16)
            .shader_float64(caps.shader_float64)
            .shader_storage_image_read_without_format(caps.shader_storage_image_read_without_format)
            .shader_storage_image_write_without_format(
                caps.shader_storage_image_write_without_format,
            )
            .shader_clip_distance(caps.shader_clip_distance)
            .shader_cull_distance(caps.shader_cull_distance)
            .sample_rate_shading(caps.sample_rate_shading)
            .shader_image_gather_extended(caps.shader_image_gather_extended)
            .dual_src_blend(caps.dual_src_blend)
            .sampler_anisotropy(caps.sampler_anisotropy)
            .depth_bounds(caps.depth_bounds)
            .independent_blend(caps.independent_blend)
            .fragment_stores_and_atomics(caps.fragment_stores_and_atomics)
            .vertex_pipeline_stores_and_atomics(caps.vertex_pipeline_stores_and_atomics)
            .image_cube_array(caps.image_cube_array)
            .multi_draw_indirect(caps.multi_draw_indirect)
            .texture_compression_bc(caps.texture_compression_bc)
            .shader_sampled_image_array_dynamic_indexing(
                caps.shader_sampled_image_array_dynamic_indexing,
            )
            .shader_storage_image_array_dynamic_indexing(
                caps.shader_storage_image_array_dynamic_indexing,
            )
            .shader_storage_image_extended_formats(caps.shader_storage_image_extended_formats)
            .shader_resource_min_lod(caps.shader_resource_min_lod)
            .depth_clamp(caps.depth_clamp)
            .depth_bias_clamp(caps.depth_bias_clamp)
            .fill_mode_non_solid(caps.fill_mode_non_solid)
            .multi_viewport(caps.multi_viewport)
            .logic_op(caps.logic_op)
            .occlusion_query_precise(caps.occlusion_query_precise)
            .pipeline_statistics_query(caps.pipeline_statistics_query)
            .draw_indirect_first_instance(caps.draw_indirect_first_instance);

        let mut features11 = vk::PhysicalDeviceVulkan11Features::default()
            .storage_buffer16_bit_access(caps.storage_buffer16_bit_access)
            .uniform_and_storage_buffer16_bit_access(caps.uniform_and_storage_buffer16_bit_access)
            .shader_draw_parameters(caps.shader_draw_parameters);

        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .shader_float16(caps.shader_float16)
            .shader_int8(caps.shader_int8)
            .storage_buffer8_bit_access(caps.storage_buffer8_bit_access)
            .uniform_and_storage_buffer8_bit_access(caps.uniform_and_storage_buffer8_bit_access)
            .shader_buffer_int64_atomics(caps.shader_buffer_int64_atomics)
            .shader_shared_int64_atomics(caps.shader_shared_int64_atomics)
            .shader_output_layer(caps.shader_output_layer)
            .shader_output_viewport_index(caps.shader_output_viewport_index)
            .timeline_semaphore(caps.timeline_semaphore)
            .buffer_device_address(caps.buffer_device_address)
            .buffer_device_address_capture_replay(enable_capture_replay)
            .descriptor_indexing(caps.descriptor_indexing)
            .runtime_descriptor_array(caps.runtime_descriptor_array)
            .shader_sampled_image_array_non_uniform_indexing(caps.descriptor_indexing)
            .shader_storage_image_array_non_uniform_indexing(caps.descriptor_indexing)
            .descriptor_binding_sampled_image_update_after_bind(caps.descriptor_update_after_bind)
            .descriptor_binding_storage_image_update_after_bind(caps.descriptor_update_after_bind)
            .descriptor_binding_storage_buffer_update_after_bind(caps.descriptor_update_after_bind)
            .descriptor_binding_partially_bound(caps.descriptor_partially_bound)
            .descriptor_binding_variable_descriptor_count(caps.descriptor_variable_count)
            .sampler_mirror_clamp_to_edge(caps.sampler_mirror_clamp_to_edge)
            .sampler_filter_minmax(caps.sampler_filter_minmax)
            .scalar_block_layout(caps.scalar_block_layout)
            .separate_depth_stencil_layouts(caps.separate_depth_stencil_layouts)
            .shader_subgroup_extended_types(caps.subgroup_extended_types)
            .vulkan_memory_model(caps.vulkan_memory_model)
            .vulkan_memory_model_device_scope(caps.vulkan_memory_model_device_scope)
            .host_query_reset(caps.host_query_reset)
            .draw_indirect_count(caps.draw_indirect_count);

        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(caps.dynamic_rendering)
            .synchronization2(caps.synchronization2)
            .maintenance4(caps.maintenance4)
            .robust_image_access(caps.robust_image_access)
            .shader_demote_to_helper_invocation(caps.shader_demote_to_helper_invocation)
            .shader_integer_dot_product(caps.shader_integer_dot_product)
            .pipeline_creation_cache_control(caps.pipeline_creation_cache_control)
            .subgroup_size_control(caps.subgroup_size_control)
            .compute_full_subgroups(caps.compute_full_subgroups);

        let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(caps.mesh_shader)
            .task_shader(caps.task_shader)
            .mesh_shader_queries(caps.mesh_shader_queries);
        let mut min_lod_feat =
            vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(caps.image_view_min_lod);
        let mut img_atomic64_feat = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(caps.shader_image_atomic_int64);
        let mut bary_feat = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(caps.barycentric);
        let mut fault_feat =
            vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(enable_device_fault);
        let mut robust2_feat = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
            .robust_buffer_access2(caps.robust_buffer_access2)
            .null_descriptor(caps.null_descriptor);
        let mut cond_render_feat = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
            .conditional_rendering(caps.conditional_rendering);
        let mut unused_att_feat =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
                .dynamic_rendering_unused_attachments(caps.dynamic_rendering_unused_attachments);
        let mut gpl_feat = vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT::default()
            .graphics_pipeline_library(caps.graphics_pipeline_library);
        let mut vid_feat = vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT::default()
            .vertex_input_dynamic_state(caps.vertex_input_dynamic_state);
        let mut shader_obj_feat = vk::PhysicalDeviceShaderObjectFeaturesEXT::default()
            .shader_object(caps.shader_object);
        let mut pipe_bin_feat = PhysicalDevicePipelineBinaryFeaturesKHR::default()
            .pipeline_binaries(caps.pipeline_binary);
        let mut mem_prio_feat = vk::PhysicalDeviceMemoryPriorityFeaturesEXT::default()
            .memory_priority(caps.memory_priority);
        let mut pageable_mem_feat =
            vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT::default()
                .pageable_device_local_memory(caps.pageable_device_local_memory);
        let mut depth_clip_feat = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default()
            .depth_clip_enable(caps.eds3_depth_clip_enable);
        let mut eds3_feat = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_polygon_mode(caps.eds3_polygon_mode)
            .extended_dynamic_state3_color_write_mask(caps.eds3_color_write_mask)
            .extended_dynamic_state3_sample_mask(caps.eds3_sample_mask)
            .extended_dynamic_state3_color_blend_enable(caps.eds3_color_blend_enable)
            .extended_dynamic_state3_color_blend_equation(caps.eds3_color_blend_equation)
            .extended_dynamic_state3_depth_clamp_enable(caps.eds3_depth_clamp_enable)
            .extended_dynamic_state3_depth_clip_enable(caps.eds3_depth_clip_enable);
        let mut host_img_copy_feat = vk::PhysicalDeviceHostImageCopyFeaturesEXT::default()
            .host_image_copy(enable_ext_host_image_copy);
        let mut feat14 = PhysicalDeviceVulkan14Features::default()
            .host_image_copy(enable_v14_host_image_copy)
            .maintenance5(enable_v14_maintenance5)
            .vertex_attribute_instance_rate_divisor(enable_v14_vad)
            .vertex_attribute_instance_rate_zero_divisor(
                enable_v14_vad && caps.vertex_attribute_zero_divisor,
            );
        let mut maint5_feat = vk::PhysicalDeviceMaintenance5FeaturesKHR::default()
            .maintenance5(enable_ext_maintenance5);
        let mut maint7_feat =
            PhysicalDeviceMaintenance7FeaturesKHR::default().maintenance7(caps.maintenance7);
        let mut custom_border_feat = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
            .custom_border_colors(caps.custom_border_color)
            .custom_border_color_without_format(caps.custom_border_color_without_format);
        let mut vad_feat = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default()
            .vertex_attribute_instance_rate_divisor(enable_ext_vad)
            .vertex_attribute_instance_rate_zero_divisor(
                enable_ext_vad && caps.vertex_attribute_zero_divisor,
            );
        let mut interlock_feat = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default()
            .fragment_shader_pixel_interlock(caps.fragment_shader_pixel_interlock);
        let mut sliced_3d_feat = vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT::default()
            .image_sliced_view_of3_d(caps.image_sliced_view_of_3d);
        let mut swapchain_maint1_feat = vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT::default()
            .swapchain_maintenance1(caps.swapchain_maintenance1);
        let mut xfb_feat = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
            .transform_feedback(caps.transform_feedback)
            .geometry_streams(caps.geometry_streams);
        let mut shader_fma_feat = PhysicalDeviceShaderFmaFeaturesKHR::default()
            .shader_fma_float32(caps.shader_fma_float32);
        let mut shader_clock_feat = vk::PhysicalDeviceShaderClockFeaturesKHR::default()
            .shader_subgroup_clock(caps.shader_subgroup_clock)
            .shader_device_clock(caps.shader_device_clock);
        let mut maint8_feat =
            PhysicalDeviceMaintenance8FeaturesKHR::default().maintenance8(caps.maintenance8);
        let mut maint10_feat =
            PhysicalDeviceMaintenance10FeaturesKHR::default().maintenance10(caps.maintenance10);

        let mut features2 = vk::PhysicalDeviceFeatures2::default().features(features10);
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&enabled_ext_ptrs)
            .push_next(&mut features2)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13);

        if enable_mesh_ext {
            create_info = create_info.push_next(&mut mesh_feat);
        }
        if caps.image_view_min_lod {
            create_info = create_info.push_next(&mut min_lod_feat);
        }
        if caps.shader_image_atomic_int64 {
            create_info = create_info.push_next(&mut img_atomic64_feat);
        }
        if caps.barycentric {
            create_info = create_info.push_next(&mut bary_feat);
        }
        if enable_device_fault {
            create_info = create_info.push_next(&mut fault_feat);
        }
        if enable_robustness2 {
            create_info = create_info.push_next(&mut robust2_feat);
        }
        if caps.conditional_rendering {
            create_info = create_info.push_next(&mut cond_render_feat);
        }
        if caps.dynamic_rendering_unused_attachments {
            create_info = create_info.push_next(&mut unused_att_feat);
        }
        if caps.graphics_pipeline_library {
            create_info = create_info.push_next(&mut gpl_feat);
        }
        if caps.vertex_input_dynamic_state {
            create_info = create_info.push_next(&mut vid_feat);
        }
        if caps.shader_object {
            create_info = create_info.push_next(&mut shader_obj_feat);
        }
        if caps.pipeline_binary {
            create_info = create_info.push_next(&mut pipe_bin_feat);
        }
        if caps.memory_priority {
            create_info = create_info.push_next(&mut mem_prio_feat);
        }
        if caps.pageable_device_local_memory {
            create_info = create_info.push_next(&mut pageable_mem_feat);
        }
        if caps.eds3_depth_clip_enable {
            create_info = create_info.push_next(&mut depth_clip_feat);
        }
        if caps.extended_dynamic_state3 {
            create_info = create_info.push_next(&mut eds3_feat);
        }
        if enable_v14_any {
            create_info = create_info.push_next(&mut feat14);
        } else {
            if enable_ext_host_image_copy {
                create_info = create_info.push_next(&mut host_img_copy_feat);
            }
            if enable_ext_maintenance5 {
                create_info = create_info.push_next(&mut maint5_feat);
            }
            if enable_ext_vad {
                create_info = create_info.push_next(&mut vad_feat);
            }
        }
        if caps.maintenance7 {
            create_info = create_info.push_next(&mut maint7_feat);
        }
        if caps.custom_border_color {
            create_info = create_info.push_next(&mut custom_border_feat);
        }
        if caps.fragment_shader_pixel_interlock {
            create_info = create_info.push_next(&mut interlock_feat);
        }
        if caps.image_sliced_view_of_3d {
            create_info = create_info.push_next(&mut sliced_3d_feat);
        }
        if caps.swapchain_maintenance1 {
            create_info = create_info.push_next(&mut swapchain_maint1_feat);
        }
        if enable_transform_feedback {
            create_info = create_info.push_next(&mut xfb_feat);
        }
        if caps.shader_fma_float32 {
            create_info = create_info.push_next(&mut shader_fma_feat);
        }
        if enable_shader_clock {
            create_info = create_info.push_next(&mut shader_clock_feat);
        }
        if caps.maintenance8 {
            create_info = create_info.push_next(&mut maint8_feat);
        }
        if caps.maintenance10 {
            create_info = create_info.push_next(&mut maint10_feat);
        }

        // SAFETY: All enabled extensions and features were probed as supported on `physical_device`.
        let device = unsafe {
            instance
                .raw()
                .create_device(physical_device, &create_info, None)
                .vk_ctx("vkCreateDevice")?
        };

        // Retrieve VkQueue handles and bind shared Level 1 execution locks per (family, index).
        let mut lock_map: BTreeMap<(u32, u32), Arc<LeveledLock<LEVEL_SWAPCHAIN, ()>>> =
            BTreeMap::new();
        let mut make_queue = |role: QueueRole, slot: QueueSlotPlan| -> QueueHandle {
            // SAFETY: `(family_index, queue_index)` was requested in `queue_create_infos`.
            let queue = unsafe { device.get_device_queue(slot.family_index, slot.queue_index) };
            let exec_lock = lock_map
                .entry((slot.family_index, slot.queue_index))
                .or_insert_with(|| Arc::new(LeveledLock::new(())))
                .clone();
            QueueHandle {
                role,
                family_index: slot.family_index,
                queue_index: slot.queue_index,
                queue,
                dedicated: slot.dedicated,
                supports_sparse: slot.supports_sparse,
                queue_flags: slot.queue_flags,
                timestamp_valid_bits: slot.timestamp_valid_bits,
                exec_lock,
            }
        };

        let queues = DeviceQueues {
            direct: make_queue(QueueRole::Direct, queue_plan.direct),
            async_compute: make_queue(QueueRole::AsyncCompute, queue_plan.async_compute),
            async_copy: make_queue(QueueRole::AsyncCopy, queue_plan.async_copy),
            sparse_bind: make_queue(QueueRole::SparseBind, queue_plan.sparse_bind),
            present: make_queue(QueueRole::Present, queue_plan.present),
        };

        // Load enabled optional extension tables.
        let get_device_fault_info = if caps.device_fault {
            // SAFETY: `VK_EXT_device_fault` was enabled on `device`.
            let raw_fn = unsafe {
                instance
                    .raw()
                    .get_device_proc_addr(device.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr())
            };
            // SAFETY: Vulkan guarantees `vkGetDeviceFaultInfoEXT` matches `PFN_vkGetDeviceFaultInfoEXT`.
            raw_fn.map(|fp| unsafe {
                std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(
                    fp,
                )
            })
        } else {
            None
        };

        let (calibrated_timestamps, calibrated_host_time_domain) = if caps.calibrated_timestamps {
            // SAFETY: `physical_device` and `device` are valid and the matching calibrated
            // timestamps extension (`KHR` vs `EXT`) was enabled above.
            match unsafe {
                load_calibrated_timestamps(
                    instance.entry(),
                    instance.raw(),
                    physical_device,
                    &device,
                    caps.calibrated_timestamps_khr,
                )
            } {
                Some((loader, domain)) => (Some(loader), Some(domain)),
                None => (None, None),
            }
        } else {
            (None, None)
        };

        let extensions = DeviceExtensions {
            swapchain: enable_swapchain
                .then(|| ash::khr::swapchain::Device::new(instance.raw(), &device)),
            mesh_shader: enable_mesh_ext
                .then(|| ash::ext::mesh_shader::Device::new(instance.raw(), &device)),
            extended_dynamic_state3: caps
                .extended_dynamic_state3
                .then(|| ash::ext::extended_dynamic_state3::Device::new(instance.raw(), &device)),
            host_image_copy: enable_ext_host_image_copy
                .then(|| ash::ext::host_image_copy::Device::new(instance.raw(), &device)),
            maintenance5: enable_ext_maintenance5
                .then(|| ash::khr::maintenance5::Device::new(instance.raw(), &device)),
            debug_utils: instance
                .is_debug_utils_enabled()
                .then(|| ash::ext::debug_utils::Device::new(instance.raw(), &device)),
            calibrated_timestamps,
            calibrated_host_time_domain,
            get_device_fault_info,
        };

        // Probe real sparse + linear buffer memory requirements for `vk-memory`.
        // SAFETY: `device` was just created from `physical_device` matching `caps`.
        let memory_facts =
            match unsafe { caps.probe_vulkan_memory_facts(&device, enable_capture_replay) } {
                Ok(facts) => facts,
                Err(err) => {
                    // SAFETY: Clean up created `VkDevice` on init error to avoid VVL leaks.
                    unsafe { device.destroy_device(None) };
                    return Err(err);
                }
            };
        let arena_caps = caps.to_arena_capabilities(config.target_aperture_bytes);

        Ok(Self {
            instance,
            physical_device,
            device,
            caps,
            quirks,
            queues,
            extensions,
            memory_facts,
            arena_caps,
            enabled_extensions,
        })
    }

    /// Returns the parent [`VulkanInstance`].
    #[inline]
    pub fn instance(&self) -> &Arc<VulkanInstance> {
        &self.instance
    }

    /// Returns the selected `vk::PhysicalDevice`.
    #[inline]
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// Returns the underlying `ash::Device`.
    #[inline]
    pub fn raw(&self) -> &ash::Device {
        &self.device
    }

    /// Returns the probed [`DeviceCapabilities`].
    #[inline]
    pub fn caps(&self) -> &DeviceCapabilities {
        &self.caps
    }

    /// Returns the edge-only [`DriverQuirks`] derived at device init.
    #[inline]
    pub fn quirks(&self) -> DriverQuirks {
        self.quirks
    }

    /// Returns the logical queue handles.
    #[inline]
    pub fn queues(&self) -> &DeviceQueues {
        &self.queues
    }

    /// Returns loaded device extension tables.
    #[inline]
    pub fn extensions(&self) -> &DeviceExtensions {
        &self.extensions
    }

    /// Returns [`VulkanMemoryFacts`] (`vk_memory::MemoryCapabilities`) directly consumable
    /// by `vk-memory::select_backing_kind` and backing strategies.
    #[inline]
    pub fn vulkan_memory_facts(&self) -> &VulkanMemoryFacts {
        &self.memory_facts
    }

    /// Returns [`vk_memory::ArenaCapabilities`] directly consumable by `vk-memory::arena`.
    #[inline]
    pub fn arena_capabilities(&self) -> ArenaCapabilities {
        self.arena_caps
    }

    /// Returns the list of enabled Vulkan device extension names.
    #[inline]
    pub fn enabled_extensions(&self) -> &[String] {
        &self.enabled_extensions
    }

    /// Computes a deterministic BLAKE3-256 pipeline/shader cache identity hash covering
    /// device/driver identity, `pipeline_cache_uuid`, `enable_device_fault` (NVIDIA 621.40
    /// cache-key sensitivity), subgroup/float/push-constant/pipeline-feature bits, quirks,
    /// and sorted enabled device extensions.
    pub fn cache_identity_hash(&self) -> [u8; 32] {
        compute_cache_identity_hash(&self.caps, self.quirks, &self.enabled_extensions)
    }

    /// Waits for all queues on this device to become idle.
    pub fn wait_idle(&self) -> Result<(), BackendError> {
        // SAFETY: `self.device` is valid.
        unsafe { self.device.device_wait_idle().vk_ctx("vkDeviceWaitIdle") }
    }

    /// Queries live per-heap budget and usage via `VK_EXT_memory_budget` (if enabled).
    pub fn query_memory_budget(&self) -> Option<MemoryBudgetSnapshot> {
        if !self.caps.memory_budget {
            return None;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: `VK_EXT_memory_budget` is supported on `self.physical_device`.
        unsafe {
            self.instance
                .raw()
                .get_physical_device_memory_properties2(self.physical_device, &mut mem_props2);
        }
        let heap_count = (mem_props2.memory_properties.memory_heap_count as usize)
            .min(vk::MAX_MEMORY_HEAPS);
        let heaps = (0..heap_count)
            .map(|i| (budget_props.heap_budget[i], budget_props.heap_usage[i]))
            .collect();
        Some(MemoryBudgetSnapshot { heaps })
    }

    /// Queries a paired hardware GPU + host timestamp via `VK_KHR_calibrated_timestamps` (or
    /// `VK_EXT_calibrated_timestamps` fallback), returning `Ok(None)` if unavailable.
    pub fn query_calibrated_timestamps(
        &self,
    ) -> Result<Option<CalibratedTimestampSample>, BackendError> {
        let (Some(loader), Some(host_domain)) = (
            self.extensions.calibrated_timestamps.as_ref(),
            self.extensions.calibrated_host_time_domain,
        ) else {
            return Ok(None);
        };
        query_calibrated_pair(loader, host_domain).map(Some)
    }

    /// Queries GPU fault diagnostics via `VK_EXT_device_fault` (intended after `DEVICE_LOST`).
    pub fn query_device_fault(&self) -> Result<Option<DeviceFaultReport>, BackendError> {
        let Some(get_fault_fn) = self.extensions.get_device_fault_info else {
            return Ok(None);
        };

        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: First two-step query passes null `p_fault_info` to obtain array counts.
        let res = unsafe { (get_fault_fn)(self.device.handle(), &mut counts, std::ptr::null_mut()) };
        if res != vk::Result::SUCCESS && res != vk::Result::INCOMPLETE {
            return Err(BackendError::vk("vkGetDeviceFaultInfoEXT(counts)", res));
        }

        let mut address_infos =
            vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
        let mut vendor_infos =
            vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
        let mut fault_info = vk::DeviceFaultInfoEXT {
            p_address_infos: if address_infos.is_empty() {
                std::ptr::null_mut()
            } else {
                address_infos.as_mut_ptr()
            },
            p_vendor_infos: if vendor_infos.is_empty() {
                std::ptr::null_mut()
            } else {
                vendor_infos.as_mut_ptr()
            },
            ..Default::default()
        };
        counts.vendor_binary_size = 0;

        // SAFETY: `address_infos` and `vendor_infos` match `counts`; `vendor_binary_size` is 0.
        let res2 = unsafe { (get_fault_fn)(self.device.handle(), &mut counts, &mut fault_info) };
        if res2 != vk::Result::SUCCESS && res2 != vk::Result::INCOMPLETE {
            return Err(BackendError::vk("vkGetDeviceFaultInfoEXT(info)", res2));
        }

        address_infos.truncate(counts.address_info_count as usize);
        vendor_infos.truncate(counts.vendor_info_count as usize);
        let description = c_char_array_to_str(&fault_info.description)
            .unwrap_or("")
            .to_owned();

        Ok(Some(DeviceFaultReport {
            description,
            address_infos,
            vendor_infos,
        }))
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        // Ignore errors (e.g., DEVICE_LOST) during teardown so destruction always runs.
        // SAFETY: `self.device` is valid and `self.instance` outlives it.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
        }
    }
}

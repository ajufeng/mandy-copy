//! Pure capability metadata types, `pNext` probing plans, and memory-heap classification.

use std::collections::BTreeSet;
use std::ffi::CStr;

use ash::vk;
use vk_memory::{MemoryHeapInfo, MemoryTypeInfo};

use super::vk_ext::{
    KHR_MAINTENANCE7_NAME, KHR_MAINTENANCE8_NAME, KHR_MAINTENANCE10_NAME, KHR_PIPELINE_BINARY_NAME,
    KHR_SHADER_FMA_NAME, KHR_SWAPCHAIN_MAINTENANCE1_NAME,
};

/// Hardware capability tier classified strictly from probed features & limits (plan §3.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceTier {
    /// Modern Vulkan 1.3+ GPU with ReBAR / unified memory, strict non-resident sparse
    /// residency, subgroup size control, and Vulkan Memory Model device scope.
    PlayableHardware,
    /// Vulkan 1.3+ headless / software bring-up adapter (e.g. Lavapipe with
    /// `residencyNonResidentStrict == false` or non-ReBAR CI device).
    HeadlessBringUp,
    /// Adapter lacks minimum Vulkan 1.3 core requirements.
    Unsupported,
}

/// Which `pNext` structs may safely be chained during physical-device probing for a given
/// `(api_version, advertised_extensions)` pair.
///
/// Enforces Vulkan spec rules: NEVER chain `Vulkan11`/`Vulkan12`/`Vulkan13` structs on
/// devices advertising an older core `apiVersion`, and NEVER chain extension structs whose
/// extension is not present in `vkEnumerateDeviceExtensionProperties`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PNextChainPlan {
    /// Safe to chain `PhysicalDeviceVulkan11{Features,Properties}` (`apiVersion >= 1.2`).
    pub vulkan11_struct: bool,
    /// Safe to chain `PhysicalDeviceVulkan12{Features,Properties}` (`apiVersion >= 1.2`).
    pub vulkan12_struct: bool,
    /// Safe to chain `PhysicalDeviceVulkan13{Features,Properties}` (`apiVersion >= 1.3`).
    pub vulkan13_struct: bool,
    /// Physical device advertises Vulkan 1.4 (`apiVersion >= 1.4`).
    pub is_vulkan14: bool,
    /// `VK_EXT_mesh_shader` advertised.
    pub ext_mesh_shader: bool,
    /// `VK_EXT_image_view_min_lod` advertised.
    pub ext_image_view_min_lod: bool,
    /// `VK_EXT_shader_image_atomic_int64` advertised.
    pub ext_shader_image_atomic_int64: bool,
    /// `VK_KHR_fragment_shader_barycentric` advertised.
    pub khr_fragment_shader_barycentric: bool,
    /// `VK_EXT_device_fault` advertised.
    pub ext_device_fault: bool,
    /// `VK_EXT_memory_budget` advertised.
    pub ext_memory_budget: bool,
    /// `VK_EXT_external_memory_host` advertised.
    pub ext_external_memory_host: bool,
    /// `VK_EXT_robustness2` advertised.
    pub ext_robustness2: bool,
    /// `VK_EXT_conditional_rendering` advertised.
    pub ext_conditional_rendering: bool,
    /// `VK_EXT_graphics_pipeline_library` + `VK_KHR_pipeline_library` both advertised.
    pub ext_graphics_pipeline_library: bool,
    /// `VK_EXT_vertex_input_dynamic_state` advertised.
    pub ext_vertex_input_dynamic_state: bool,
    /// `VK_EXT_shader_object` advertised.
    pub ext_shader_object: bool,
    /// `VK_KHR_pipeline_binary` advertised (with `VK_KHR_maintenance5` or Vulkan 1.4).
    pub khr_pipeline_binary: bool,
    /// `VK_EXT_memory_priority` advertised.
    pub ext_memory_priority: bool,
    /// `VK_EXT_pageable_device_local_memory` + `VK_EXT_memory_priority` both advertised.
    pub ext_pageable_device_local_memory: bool,
    /// `VK_EXT_depth_clip_enable` advertised (companion for `eds3_depth_clip_enable`).
    pub ext_depth_clip_enable: bool,
    /// `VK_EXT_extended_dynamic_state` advertised (promoted in 1.3).
    pub ext_extended_dynamic_state: bool,
    /// `VK_EXT_extended_dynamic_state2` advertised (partially promoted in 1.3).
    pub ext_extended_dynamic_state2: bool,
    /// `VK_EXT_extended_dynamic_state3` advertised.
    pub ext_extended_dynamic_state3: bool,
    /// `VK_EXT_host_image_copy` advertised (promoted in 1.4).
    pub ext_host_image_copy: bool,
    /// `VK_KHR_maintenance7` advertised.
    pub khr_maintenance7: bool,
    /// `VK_EXT_dynamic_rendering_unused_attachments` advertised.
    pub ext_dynamic_rendering_unused_attachments: bool,
    /// `VK_EXT_custom_border_color` advertised.
    pub ext_custom_border_color: bool,
    /// `VK_KHR_vertex_attribute_divisor` advertised (preferred over EXT).
    pub khr_vertex_attribute_divisor: bool,
    /// `VK_EXT_vertex_attribute_divisor` advertised (strictly mutually exclusive with KHR).
    pub ext_vertex_attribute_divisor: bool,
    /// `VK_EXT_fragment_shader_interlock` advertised.
    pub ext_fragment_shader_interlock: bool,
    /// `VK_EXT_conservative_rasterization` advertised.
    pub ext_conservative_rasterization: bool,
    /// `VK_EXT_image_sliced_view_of_3d` advertised.
    pub ext_image_sliced_view_of_3d: bool,
    /// `VK_KHR_maintenance5` advertised.
    pub khr_maintenance5: bool,
    /// `VK_KHR_swapchain` advertised.
    pub khr_swapchain: bool,
    /// `VK_EXT_depth_range_unrestricted` advertised.
    pub ext_depth_range_unrestricted: bool,
    /// `VK_KHR_swapchain_maintenance1` + `VK_KHR_swapchain` advertised.
    pub khr_swapchain_maintenance1: bool,
    /// `VK_EXT_swapchain_maintenance1` + `VK_KHR_swapchain` advertised (mutually-exclusive
    /// selection against `instance.surface_maintenance1()` happens in `VulkanDevice::new`).
    pub ext_swapchain_maintenance1: bool,
    /// `VK_KHR_calibrated_timestamps` advertised (preferred over EXT).
    pub khr_calibrated_timestamps: bool,
    /// `VK_EXT_calibrated_timestamps` advertised (mutually exclusive with KHR).
    pub ext_calibrated_timestamps: bool,
    /// `VK_EXT_transform_feedback` advertised.
    pub ext_transform_feedback: bool,
    /// `VK_KHR_shader_fma` advertised.
    pub khr_shader_fma: bool,
    /// `VK_KHR_shader_clock` advertised.
    pub khr_shader_clock: bool,
    /// `VK_KHR_maintenance8` advertised.
    pub khr_maintenance8: bool,
    /// `VK_KHR_maintenance10` advertised (gated on Vulkan 1.3 core `format_feature_flags2`).
    pub khr_maintenance10: bool,
}

impl PNextChainPlan {
    /// Computes a spec-safe `pNext` probing plan from the device's `apiVersion` and
    /// advertised extension names.
    pub fn from_api_and_extensions(api_version: u32, extensions: &BTreeSet<String>) -> Self {
        let has = |cstr: &CStr| {
            cstr.to_str()
                .map(|s| extensions.contains(s))
                .unwrap_or(false)
        };
        let has_name = |name: &str| extensions.contains(name);

        let v12 = api_version >= vk::API_VERSION_1_2;
        let v13 = api_version >= vk::API_VERSION_1_3;
        let v14 = api_version >= vk::make_api_version(0, 1, 4, 0);
        let khr_vad = has(vk::KHR_VERTEX_ATTRIBUTE_DIVISOR_NAME);
        let khr_swapchain = has(ash::khr::swapchain::NAME);
        let khr_cal_ts = has(vk::KHR_CALIBRATED_TIMESTAMPS_NAME);

        Self {
            // PhysicalDeviceVulkan11Features/Properties were introduced in Vulkan 1.2!
            vulkan11_struct: v12,
            vulkan12_struct: v12,
            vulkan13_struct: v13,
            is_vulkan14: v14,
            ext_mesh_shader: has(ash::ext::mesh_shader::NAME),
            ext_image_view_min_lod: has(vk::EXT_IMAGE_VIEW_MIN_LOD_NAME),
            ext_shader_image_atomic_int64: has(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME),
            khr_fragment_shader_barycentric: has(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME),
            ext_device_fault: has(vk::EXT_DEVICE_FAULT_NAME),
            ext_memory_budget: has(vk::EXT_MEMORY_BUDGET_NAME),
            ext_external_memory_host: has(vk::EXT_EXTERNAL_MEMORY_HOST_NAME),
            ext_robustness2: has(vk::EXT_ROBUSTNESS2_NAME),
            ext_conditional_rendering: has(vk::EXT_CONDITIONAL_RENDERING_NAME),
            ext_graphics_pipeline_library: has(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME)
                && has_name("VK_KHR_pipeline_library"),
            ext_vertex_input_dynamic_state: has(vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME),
            ext_shader_object: has(vk::EXT_SHADER_OBJECT_NAME),
            khr_pipeline_binary: has(KHR_PIPELINE_BINARY_NAME)
                && (v14 || has(vk::KHR_MAINTENANCE5_NAME)),
            ext_memory_priority: has(vk::EXT_MEMORY_PRIORITY_NAME),
            ext_pageable_device_local_memory: has(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME)
                && has(vk::EXT_MEMORY_PRIORITY_NAME),
            ext_depth_clip_enable: has(vk::EXT_DEPTH_CLIP_ENABLE_NAME),
            ext_extended_dynamic_state: has(ash::ext::extended_dynamic_state::NAME),
            ext_extended_dynamic_state2: has(ash::ext::extended_dynamic_state2::NAME),
            ext_extended_dynamic_state3: has(ash::ext::extended_dynamic_state3::NAME),
            ext_host_image_copy: has(ash::ext::host_image_copy::NAME),
            khr_maintenance7: has(KHR_MAINTENANCE7_NAME),
            ext_dynamic_rendering_unused_attachments: has(
                vk::EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_NAME,
            ),
            ext_custom_border_color: has(vk::EXT_CUSTOM_BORDER_COLOR_NAME),
            khr_vertex_attribute_divisor: khr_vad,
            ext_vertex_attribute_divisor: !khr_vad && has(vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME),
            ext_fragment_shader_interlock: has(vk::EXT_FRAGMENT_SHADER_INTERLOCK_NAME),
            ext_conservative_rasterization: has(vk::EXT_CONSERVATIVE_RASTERIZATION_NAME),
            ext_image_sliced_view_of_3d: has(vk::EXT_IMAGE_SLICED_VIEW_OF_3D_NAME),
            khr_maintenance5: has(vk::KHR_MAINTENANCE5_NAME),
            khr_swapchain,
            ext_depth_range_unrestricted: has(vk::EXT_DEPTH_RANGE_UNRESTRICTED_NAME),
            khr_swapchain_maintenance1: khr_swapchain && has(KHR_SWAPCHAIN_MAINTENANCE1_NAME),
            ext_swapchain_maintenance1: khr_swapchain && has(vk::EXT_SWAPCHAIN_MAINTENANCE1_NAME),
            khr_calibrated_timestamps: khr_cal_ts,
            ext_calibrated_timestamps: !khr_cal_ts && has(vk::EXT_CALIBRATED_TIMESTAMPS_NAME),
            ext_transform_feedback: has(vk::EXT_TRANSFORM_FEEDBACK_NAME),
            khr_shader_fma: has(KHR_SHADER_FMA_NAME),
            khr_shader_clock: has(vk::KHR_SHADER_CLOCK_NAME),
            khr_maintenance8: has(KHR_MAINTENANCE8_NAME),
            khr_maintenance10: v13 && has(KHR_MAINTENANCE10_NAME),
        }
    }
}

/// Identifying metadata of a physical device (for logging, selection, and pipeline cache keys).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceIdentity {
    /// Human-readable device name (`VkPhysicalDeviceProperties::deviceName`).
    pub device_name: String,
    /// Vulkan `apiVersion` supported by the physical device.
    pub api_version: u32,
    /// Driver version word.
    pub driver_version: u32,
    /// PCI vendor ID (strictly for logging & pipeline-cache keys — never capability branching!).
    pub vendor_id: u32,
    /// PCI device ID (strictly for logging & pipeline-cache keys).
    pub device_id: u32,
    /// Physical device type (`DISCRETE_GPU`, `INTEGRATED_GPU`, `CPU`, etc.).
    pub device_type: vk::PhysicalDeviceType,
    /// Pipeline cache UUID (`VkPhysicalDeviceProperties::pipelineCacheUUID`).
    pub pipeline_cache_uuid: [u8; vk::UUID_SIZE],
    /// Vulkan 1.2 `VkDriverId` (default `0` if `< 1.2`).
    pub driver_id: vk::DriverId,
    /// Vulkan 1.2 `driverName`.
    pub driver_name: String,
    /// Vulkan 1.2 `driverInfo`.
    pub driver_info: String,
}

/// Descriptor-indexing & plain descriptor limits used to size Set 0 bindless arrays (`0..=29`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorLimits {
    /// `limits.maxPerStageDescriptorSampledImages`.
    pub max_per_stage_sampled_images: u32,
    /// `limits.maxDescriptorSetSampledImages`.
    pub max_set_sampled_images: u32,
    /// `limits.maxPerStageDescriptorSamplers`.
    pub max_per_stage_samplers: u32,
    /// `limits.maxDescriptorSetSamplers`.
    pub max_set_samplers: u32,
    /// `limits.maxPerStageDescriptorStorageImages`.
    pub max_per_stage_storage_images: u32,
    /// `limits.maxDescriptorSetStorageImages`.
    pub max_set_storage_images: u32,
    /// `limits.maxPerStageResources`.
    pub max_per_stage_resources: u32,
    /// `limits.maxColorAttachments`.
    pub max_color_attachments: u32,
    /// `limits.maxSamplerAllocationCount`.
    pub max_sampler_allocation_count: u32,
    /// `v11.maxPerSetDescriptors`.
    pub max_per_set_descriptors: u32,
    /// `v12.maxPerStageDescriptorUpdateAfterBindSampledImages`.
    pub max_per_stage_uab_sampled_images: u32,
    /// `v12.maxDescriptorSetUpdateAfterBindSampledImages`.
    pub max_set_uab_sampled_images: u32,
    /// `v12.maxPerStageDescriptorUpdateAfterBindSamplers`.
    pub max_per_stage_uab_samplers: u32,
    /// `v12.maxDescriptorSetUpdateAfterBindSamplers`.
    pub max_set_uab_samplers: u32,
    /// `v12.maxPerStageDescriptorUpdateAfterBindStorageImages`.
    pub max_per_stage_uab_storage_images: u32,
    /// `v12.maxDescriptorSetUpdateAfterBindStorageImages`.
    pub max_set_uab_storage_images: u32,
    /// `v12.maxPerStageUpdateAfterBindResources`.
    pub max_per_stage_uab_resources: u32,
    /// `v12.maxUpdateAfterBindDescriptorsInAllPools`.
    pub max_uab_descriptors_in_all_pools: u32,
}

impl Default for DescriptorLimits {
    fn default() -> Self {
        Self {
            max_per_stage_sampled_images: 16_384,
            max_set_sampled_images: 16_384,
            max_per_stage_samplers: 4_096,
            max_set_samplers: 4_096,
            max_per_stage_storage_images: 4_096,
            max_set_storage_images: 4_096,
            max_per_stage_resources: 65_536,
            max_color_attachments: 8,
            max_sampler_allocation_count: 4_000,
            max_per_set_descriptors: 16_384,
            max_per_stage_uab_sampled_images: 500_000,
            max_set_uab_sampled_images: 500_000,
            max_per_stage_uab_samplers: 500_000,
            max_set_uab_samplers: 500_000,
            max_per_stage_uab_storage_images: 500_000,
            max_set_uab_storage_images: 500_000,
            max_per_stage_uab_resources: 500_000,
            max_uab_descriptors_in_all_pools: 500_000,
        }
    }
}

/// Computes `(rebar_heap_bytes, total_device_local_bytes, is_unified_memory)` from probed memory
/// heaps and memory types.
pub fn summarize_memory_heaps(
    device_type: vk::PhysicalDeviceType,
    memory_types: &[MemoryTypeInfo],
    memory_heaps: &[MemoryHeapInfo],
) -> (u64, u64, bool) {
    let mut rebar_heap_mask = 0u32;
    for mt in memory_types {
        if mt.heap_index < 32
            && mt
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            rebar_heap_mask |= 1u32 << mt.heap_index;
        }
    }

    let mut rebar_bytes = 0u64;
    let mut total_device_local = 0u64;
    let mut all_device_local = !memory_heaps.is_empty();
    for (idx, heap) in memory_heaps.iter().enumerate() {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            total_device_local = total_device_local.saturating_add(heap.size);
        } else {
            all_device_local = false;
        }
        if idx < 32 && (rebar_heap_mask & (1u32 << idx)) != 0 {
            rebar_bytes = rebar_bytes.saturating_add(heap.size);
        }
    }

    let is_unified = all_device_local
        || (device_type == vk::PhysicalDeviceType::INTEGRATED_GPU && rebar_bytes > 0);
    (rebar_bytes, total_device_local, is_unified)
}

pub(crate) fn c_char_array_to_str(buf: &[std::ffi::c_char]) -> Result<&str, std::str::Utf8Error> {
    let nul_pos = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    // SAFETY: `c_char` and `u8` have identical size and alignment; slice is bounded by `nul_pos`.
    let bytes = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), nul_pos) };
    std::str::from_utf8(bytes)
}

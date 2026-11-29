//! Capability probing and `vk-memory` integration (`DeviceCapabilities`, plan §2.2.1 & §3.5).
//!
//! Probes Vulkan 1.3/1.4 properties, features, limits, memory heaps, and format support
//! ONCE at `VkDevice` creation, strictly checking `apiVersion` BEFORE chaining 1.1/1.2/1.3
//! `pNext` structs and checking advertised extensions BEFORE chaining extension structs.
//! Produces `vk_memory::MemoryCapabilities` ([`VulkanMemoryFacts`]) and
//! `vk_memory::ArenaCapabilities` directly with zero vendor-ID branching.

use std::collections::BTreeSet;
use std::ffi::CStr;

use ash::vk;
use vk_memory::{ArenaCapabilities, MemoryCapabilities, MemoryHeapInfo, MemoryTypeInfo};

use crate::error::{BackendError, VkResultExt};
mod probe;
pub(crate) mod vk_ext;

pub use vk_ext::{KHR_MAINTENANCE7_NAME, KHR_PIPELINE_BINARY_NAME};


/// Alias matching architecture plan terminology for `vk_memory::MemoryCapabilities`.
pub type VulkanMemoryFacts = MemoryCapabilities;

/// Threshold above which a `DEVICE_LOCAL | HOST_VISIBLE` heap is considered Resizable BAR
/// rather than a legacy 256 MiB fixed PCIe BAR (plan §3.5).
pub const REBAR_MIN_HEAP_BYTES: u64 = 512 * 1024 * 1024;

/// Default sparse VA headroom reserved for sparse images and driver internals (plan §3.3).
pub const DEFAULT_SPARSE_HEADROOM_BYTES: u64 = 512 * 1024 * 1024 * 1024;

/// Default target guest VA aperture (512 GiB, clamped down to usable sparse space).
pub const DEFAULT_TARGET_APERTURE_BYTES: u64 = 512 * 1024 * 1024 * 1024;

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
    /// `VK_KHR_swapchain` advertised.
    pub khr_swapchain: bool,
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
            khr_swapchain: has(ash::khr::swapchain::NAME),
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

/// Complete, capability-driven hardware & Vulkan 1.3/1.4 feature snapshot probed once at init.
#[derive(Clone, Debug)]
pub struct DeviceCapabilities {
    /// Device identity metadata.
    pub identity: DeviceIdentity,
    /// `pNext` plan derived from `apiVersion` and advertised extensions.
    pub chain_plan: PNextChainPlan,
    /// Classified capability tier.
    pub tier: DeviceTier,

    // --- Core 1.0 / 1.2 / 1.3 features ---
    /// Core `sparseBinding`.
    pub sparse_binding: bool,
    /// Core `sparseResidencyBuffer`.
    pub sparse_residency_buffer: bool,
    /// Core `sparseResidencyAliased`.
    pub sparse_residency_aliased: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`.
    pub residency_non_resident_strict: bool,
    /// Core `geometryShader`.
    pub geometry_shader: bool,
    /// Core `shaderInt64`.
    pub shader_int64: bool,
    /// Core `samplerAnisotropy`.
    pub sampler_anisotropy: bool,
    /// Core `depthBounds`.
    pub depth_bounds: bool,
    /// Core `independentBlend`.
    pub independent_blend: bool,
    /// Core `fragmentStoresAndAtomics`.
    pub fragment_stores_and_atomics: bool,
    /// Core `vertexPipelineStoresAndAtomics`.
    pub vertex_pipeline_stores_and_atomics: bool,
    /// Core `imageCubeArray`.
    pub image_cube_array: bool,
    /// Core `multiDrawIndirect`.
    pub multi_draw_indirect: bool,

    // --- Vulkan 1.2 core features ---
    /// `timelineSemaphore`.
    pub timeline_semaphore: bool,
    /// `VkPhysicalDeviceVulkan12Properties::maxTimelineSemaphoreValueDifference`.
    pub max_timeline_semaphore_value_difference: u64,
    /// `bufferDeviceAddress`.
    pub buffer_device_address: bool,
    /// `bufferDeviceAddressCaptureReplay`.
    pub buffer_device_address_capture_replay: bool,
    /// `descriptorIndexing` (composite support for runtime array + non-uniform indexing).
    pub descriptor_indexing: bool,
    /// `descriptorBindingSampledImageUpdateAfterBind` & storage image/buffer update-after-bind.
    pub descriptor_update_after_bind: bool,
    /// `descriptorBindingPartiallyBound`.
    pub descriptor_partially_bound: bool,
    /// `descriptorBindingVariableDescriptorCount`.
    pub descriptor_variable_count: bool,
    /// `runtimeDescriptorArray`.
    pub runtime_descriptor_array: bool,
    /// `scalarBlockLayout`.
    pub scalar_block_layout: bool,
    /// `separateDepthStencilLayouts`.
    pub separate_depth_stencil_layouts: bool,
    /// `shaderSubgroupExtendedTypes`.
    pub subgroup_extended_types: bool,
    /// `vulkanMemoryModel`.
    pub vulkan_memory_model: bool,
    /// `vulkanMemoryModelDeviceScope`.
    pub vulkan_memory_model_device_scope: bool,
    /// `hostQueryReset`.
    pub host_query_reset: bool,
    /// `drawIndirectCount`.
    pub draw_indirect_count: bool,
    /// `shaderDenormFlushToZeroFloat32`.
    pub denorm_flush_to_zero_f32: bool,

    // --- Vulkan 1.3 core features & subgroup size control ---
    /// `dynamicRendering`.
    pub dynamic_rendering: bool,
    /// `synchronization2`.
    pub synchronization2: bool,
    /// `maintenance4`.
    pub maintenance4: bool,
    /// `shaderDemoteToHelperInvocation`.
    pub shader_demote_to_helper_invocation: bool,
    /// `shaderIntegerDotProduct`.
    pub shader_integer_dot_product: bool,
    /// `pipelineCreationCacheControl`.
    pub pipeline_creation_cache_control: bool,
    /// `subgroupSizeControl`.
    pub subgroup_size_control: bool,
    /// `computeFullSubgroups`.
    pub compute_full_subgroups: bool,
    /// `v11.subgroupSize`.
    pub subgroup_size: u32,
    /// `v13.minSubgroupSize` (equals `subgroup_size` if `< 1.3`).
    pub min_subgroup_size: u32,
    /// `v13.maxSubgroupSize` (equals `subgroup_size` if `< 1.3`).
    pub max_subgroup_size: u32,
    /// `v13.requiredSubgroupSizeStages`.
    pub required_subgroup_size_stages: vk::ShaderStageFlags,
    /// `v11.subgroupSupportedStages`.
    pub supported_subgroup_stages: vk::ShaderStageFlags,
    /// `v11.subgroupSupportedOperations`.
    pub supported_subgroup_ops: vk::SubgroupFeatureFlags,

    // --- Optional extensions ---
    /// `VK_EXT_mesh_shader::meshShader`.
    pub mesh_shader: bool,
    /// `VK_EXT_mesh_shader::taskShader` (strictly separate from `mesh_shader`!).
    pub task_shader: bool,
    /// `VK_EXT_image_view_min_lod::minLod`.
    pub image_view_min_lod: bool,
    /// `VK_EXT_shader_image_atomic_int64::shaderImageInt64Atomics` AND `R64_UINT` optimal storage atomic support.
    pub shader_image_atomic_int64: bool,
    /// `VK_KHR_fragment_shader_barycentric::fragmentShaderBarycentric`.
    pub barycentric: bool,
    /// `VK_EXT_device_fault::deviceFault`.
    pub device_fault: bool,
    /// `VK_EXT_memory_budget` supported.
    pub memory_budget: bool,
    /// `VK_EXT_external_memory_host` supported.
    pub ext_external_memory_host: bool,
    /// `VkPhysicalDeviceExternalMemoryHostPropertiesEXT::minImportedHostPointerAlignment`.
    pub min_imported_host_pointer_alignment: u64,
    /// `VK_EXT_robustness2::nullDescriptor`.
    pub null_descriptor: bool,
    /// `VK_EXT_conditional_rendering::conditionalRendering`.
    pub conditional_rendering: bool,
    /// `VK_EXT_graphics_pipeline_library::graphicsPipelineLibrary`.
    pub graphics_pipeline_library: bool,
    /// `VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::graphicsPipelineLibraryFastLinking`.
    pub graphics_pipeline_library_fast_linking: bool,
    /// `VK_EXT_vertex_input_dynamic_state::vertexInputDynamicState`.
    pub vertex_input_dynamic_state: bool,
    /// `VK_EXT_shader_object::shaderObject`.
    pub shader_object: bool,
    /// `VK_KHR_pipeline_binary::pipelineBinaries`.
    pub pipeline_binary: bool,
    /// `VK_EXT_memory_priority::memoryPriority`.
    pub memory_priority: bool,
    /// `VK_EXT_pageable_device_local_memory::pageableDeviceLocalMemory`.
    pub pageable_device_local_memory: bool,
    /// `VK_EXT_extended_dynamic_state` (core in 1.3).
    pub extended_dynamic_state: bool,
    /// `VK_EXT_extended_dynamic_state2` (core in 1.3).
    pub extended_dynamic_state2: bool,
    /// `VK_EXT_extended_dynamic_state3` enabled (at least one sub-feature below supported).
    pub extended_dynamic_state3: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3PolygonMode`.
    pub eds3_polygon_mode: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3ColorWriteMask`.
    pub eds3_color_write_mask: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3SampleMask`.
    pub eds3_sample_mask: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3ColorBlendEnable`.
    pub eds3_color_blend_enable: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3ColorBlendEquation`.
    pub eds3_color_blend_equation: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3DepthClampEnable`.
    pub eds3_depth_clamp_enable: bool,
    /// `VK_EXT_extended_dynamic_state3::extendedDynamicState3DepthClipEnable`.
    pub eds3_depth_clip_enable: bool,
    /// `VK_EXT_host_image_copy::hostImageCopy` (or Vulkan 1.4 core `hostImageCopy`).
    pub host_image_copy: bool,
    /// `true` when `host_image_copy` comes from Vulkan 1.4 core rather than `VK_EXT_host_image_copy`.
    pub host_image_copy_via_vulkan14: bool,
    /// `VK_KHR_maintenance7::maintenance7`.
    pub maintenance7: bool,
    /// `VkPhysicalDeviceMaintenance7PropertiesKHR::separateDepthStencilAttachmentAccess`
    /// (plan §3.4 / §3.5 read-only DSV + concurrent bindless SRV safety).
    pub separate_depth_stencil_attachment_access: bool,
    /// `VK_KHR_swapchain` available / enabled.
    pub swapchain: bool,

    // --- Formats, Limits & Memory ---
    /// Native `VK_FORMAT_D16_UNORM_S8_UINT` depth-stencil attachment support.
    pub d16_unorm_s8_uint_supported: bool,
    /// Fallback MSAA sample counts for `[RGBA8_UNORM, R32_UINT, R32_SINT]` (1 = omit MS bindings).
    pub ms_fallback_samples: [vk::SampleCountFlags; 3],
    /// `limits.maxPushConstantsSize`.
    pub max_push_constants_size: u32,
    /// `limits.minUniformBufferOffsetAlignment`.
    pub min_uniform_buffer_offset_alignment: u64,
    /// `limits.timestampPeriod` (nanoseconds per GPU timestamp tick).
    pub timestamp_period: f32,
    /// `v13.maxBufferSize` (or fallback from `maxStorageBufferRange` / `sparseAddressSpaceSize`).
    pub max_buffer_size: u64,
    /// `limits.sparseAddressSpaceSize`.
    pub sparse_address_space_size: u64,
    /// Descriptor indexing limits for Set 0 bindless sizing.
    pub descriptor_limits: DescriptorLimits,
    /// Probed memory types.
    pub memory_types: Vec<MemoryTypeInfo>,
    /// Probed memory heaps.
    pub memory_heaps: Vec<MemoryHeapInfo>,
    /// Total bytes across `DEVICE_LOCAL | HOST_VISIBLE` memory heaps (ReBAR / unified APU).
    pub rebar_heap_bytes: u64,
    /// `true` if all memory heaps are `DEVICE_LOCAL` (unified-memory APU) or `INTEGRATED_GPU` with ReBAR.
    pub is_unified_memory: bool,
    /// Total `DEVICE_LOCAL` VRAM heap bytes.
    pub total_device_local_bytes: u64,
}

impl DeviceCapabilities {
    /// Classifies the device into [`DeviceTier`] strictly from probed features and limits.
    pub fn classify_tier(&self) -> DeviceTier {
        let has_bring_up = self.identity.api_version >= vk::API_VERSION_1_3
            && self.sparse_binding
            && self.sparse_residency_buffer
            && self.sparse_residency_aliased
            && self.dynamic_rendering
            && self.synchronization2
            && self.timeline_semaphore
            && self.buffer_device_address
            && self.descriptor_indexing
            && self.separate_depth_stencil_layouts
            && self.scalar_block_layout
            && self.shader_demote_to_helper_invocation
            && self.extended_dynamic_state
            && self.extended_dynamic_state2;
        if !has_bring_up {
            return DeviceTier::Unsupported;
        }

        let has_rebar_or_apu = self.is_unified_memory || self.rebar_heap_bytes >= REBAR_MIN_HEAP_BYTES;
        let has_playable = self.residency_non_resident_strict
            && self.subgroup_size_control
            && self.pipeline_creation_cache_control
            && self.shader_integer_dot_product
            && self.vulkan_memory_model
            && self.vulkan_memory_model_device_scope
            && has_rebar_or_apu;
        if has_playable {
            DeviceTier::PlayableHardware
        } else {
            DeviceTier::HeadlessBringUp
        }
    }

    /// Returns the VUID-safe shader stage flags for push constants and Set 1 tail UBO
    /// (`VUID-VkPushConstantRange-stageFlags-00296`, plan §3.5).
    #[inline]
    pub fn active_pipeline_stages(&self) -> vk::ShaderStageFlags {
        let mut stages = vk::ShaderStageFlags::VERTEX
            | vk::ShaderStageFlags::FRAGMENT
            | vk::ShaderStageFlags::COMPUTE;
        if self.geometry_shader {
            stages |= vk::ShaderStageFlags::GEOMETRY;
        }
        if self.mesh_shader {
            stages |= vk::ShaderStageFlags::MESH_EXT;
        }
        if self.task_shader {
            stages |= vk::ShaderStageFlags::TASK_EXT;
        }
        stages
    }

    /// Constructs [`vk_memory::ArenaCapabilities`] directly from probed device limits.
    pub fn to_arena_capabilities(&self, target_aperture_bytes: u64) -> ArenaCapabilities {
        // On smaller sparse VA spaces (e.g., 2 GiB Lavapipe), scale headroom proportionally
        // so usable sparse VA stays positive.
        let headroom = if self.sparse_address_space_size > DEFAULT_SPARSE_HEADROOM_BYTES * 2 {
            DEFAULT_SPARSE_HEADROOM_BYTES
        } else {
            self.sparse_address_space_size / 2
        };
        ArenaCapabilities {
            max_buffer_size: self.max_buffer_size,
            sparse_address_space_size: self.sparse_address_space_size,
            sparse_headroom_bytes: headroom,
            target_aperture_bytes,
            supports_capture_replay: self.buffer_device_address_capture_replay,
            supports_conditional_rendering: self.conditional_rendering,
            supports_acceleration_structure: false,
        }
    }

    /// Constructs [`VulkanMemoryFacts`] (`vk_memory::MemoryCapabilities`) from probed heaps/types
    /// and buffer memory requirements (`sparse_memory_type_bits`, `linear_memory_type_bits`).
    pub fn to_vulkan_memory_facts(
        &self,
        sparse_memory_type_bits: u32,
        linear_memory_type_bits: u32,
        sparse_block_size: u64,
    ) -> VulkanMemoryFacts {
        MemoryCapabilities {
            sparse_memory_type_bits,
            linear_memory_type_bits,
            memory_types: self.memory_types.clone(),
            memory_heaps: self.memory_heaps.clone(),
            residency_non_resident_strict: self.residency_non_resident_strict,
            has_memory_budget: self.memory_budget,
            sparse_block_size,
        }
    }

    /// Probes real sparse and linear `VkBuffer` memory requirements on a live `ash::Device`
    /// and returns [`VulkanMemoryFacts`] (`vk_memory::MemoryCapabilities`).
    ///
    /// # Safety
    /// `device` must be a valid logical Vulkan device created from the physical device
    /// represented by `self`, and must remain alive for the duration of this call.
    pub unsafe fn probe_vulkan_memory_facts(
        &self,
        device: &ash::Device,
        capture_replay: bool,
    ) -> Result<VulkanMemoryFacts, BackendError> {
        let arena_caps = self.to_arena_capabilities(DEFAULT_TARGET_APERTURE_BYTES);
        let sparse_flags = vk_memory::arena_buffer_create_flags(
            capture_replay && self.buffer_device_address_capture_replay,
        );
        let sparse_usage = vk_memory::arena_buffer_usage_flags(&arena_caps);

        let sparse_ci = vk::BufferCreateInfo::default()
            .flags(sparse_flags)
            .size(vk_memory::PAGE_SIZE)
            .usage(sparse_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `device` is a valid logical device and `sparse_ci` uses queried supported flags.
        let sparse_buf = unsafe {
            device
                .create_buffer(&sparse_ci, None)
                .vk_ctx("vkCreateBuffer(sparse_probe)")?
        };
        // SAFETY: `sparse_buf` was just created from `device`.
        let sparse_req = unsafe { device.get_buffer_memory_requirements(sparse_buf) };
        // SAFETY: `sparse_buf` is unused and immediately destroyed.
        unsafe { device.destroy_buffer(sparse_buf, None) };

        let linear_ci = vk::BufferCreateInfo::default()
            .size(vk_memory::PAGE_SIZE)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `device` is a valid logical device.
        let linear_buf = unsafe {
            device
                .create_buffer(&linear_ci, None)
                .vk_ctx("vkCreateBuffer(linear_probe)")?
        };
        // SAFETY: `linear_buf` was just created from `device`.
        let linear_req = unsafe { device.get_buffer_memory_requirements(linear_buf) };
        // SAFETY: `linear_buf` is unused and immediately destroyed.
        unsafe { device.destroy_buffer(linear_buf, None) };

        Ok(self.to_vulkan_memory_facts(
            sparse_req.memory_type_bits,
            linear_req.memory_type_bits,
            sparse_req.alignment,
        ))
    }

    /// Computes a deterministic feature/extension bitmask for pipeline-cache identity keying.
    pub fn feature_extension_mask(&self) -> u64 {
        let flags = [
            self.sparse_residency_aliased,
            self.residency_non_resident_strict,
            self.geometry_shader,
            self.shader_int64,
            self.buffer_device_address_capture_replay,
            self.descriptor_update_after_bind,
            self.descriptor_partially_bound,
            self.subgroup_extended_types,
            self.vulkan_memory_model,
            self.vulkan_memory_model_device_scope,
            self.denorm_flush_to_zero_f32,
            self.subgroup_size_control,
            self.compute_full_subgroups,
            self.mesh_shader,
            self.task_shader,
            self.image_view_min_lod,
            self.shader_image_atomic_int64,
            self.barycentric,
            self.device_fault,
            self.memory_budget,
            self.ext_external_memory_host,
            self.null_descriptor,
            self.conditional_rendering,
            self.graphics_pipeline_library,
            self.graphics_pipeline_library_fast_linking,
            self.vertex_input_dynamic_state,
            self.shader_object,
            self.pipeline_binary,
            self.memory_priority,
            self.pageable_device_local_memory,
            self.extended_dynamic_state3,
            self.eds3_polygon_mode,
            self.eds3_color_write_mask,
            self.eds3_sample_mask,
            self.eds3_color_blend_enable,
            self.eds3_color_blend_equation,
            self.eds3_depth_clamp_enable,
            self.eds3_depth_clip_enable,
            self.host_image_copy,
            self.maintenance7,
            self.separate_depth_stencil_attachment_access,
            self.d16_unorm_s8_uint_supported,
        ];
        let mut mask = 0u64;
        for (bit, &enabled) in flags.iter().enumerate() {
            if enabled {
                mask |= 1u64 << bit;
            }
        }
        mask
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

#[cfg(test)]
mod tests {
    use super::*;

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
}

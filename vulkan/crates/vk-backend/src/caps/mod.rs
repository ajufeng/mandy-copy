//! Capability probing and `vk-memory` integration (`DeviceCapabilities`, plan §2.2.1 & §3.5).
//!
//! Probes Vulkan 1.3/1.4 properties, features, limits, memory heaps, and format support
//! ONCE at `VkDevice` creation, strictly checking `apiVersion` BEFORE chaining 1.1/1.2/1.3
//! `pNext` structs and checking advertised extensions BEFORE chaining extension structs.
//! Produces `vk_memory::MemoryCapabilities` ([`VulkanMemoryFacts`]) and
//! `vk_memory::ArenaCapabilities` directly with zero vendor-ID branching.

use ash::vk;
use vk_memory::{ArenaCapabilities, MemoryCapabilities, MemoryHeapInfo, MemoryTypeInfo};

use crate::error::{BackendError, VkResultExt};
mod probe;
#[cfg(test)]
mod tests;
mod types;
pub(crate) mod vk_ext;

pub(crate) use types::c_char_array_to_str;
pub use types::{
    DescriptorLimits, DeviceIdentity, DeviceTier, PNextChainPlan, summarize_memory_heaps,
};
pub use vk_ext::{
    KHR_MAINTENANCE7_NAME, KHR_MAINTENANCE8_NAME, KHR_MAINTENANCE10_NAME, KHR_PIPELINE_BINARY_NAME,
    KHR_SHADER_FMA_NAME, KHR_SURFACE_MAINTENANCE1_NAME, KHR_SWAPCHAIN_MAINTENANCE1_NAME,
};

/// Alias matching architecture plan terminology for `vk_memory::MemoryCapabilities`.
pub type VulkanMemoryFacts = MemoryCapabilities;

/// Threshold above which a `DEVICE_LOCAL | HOST_VISIBLE` heap is considered Resizable BAR
/// rather than a legacy 256 MiB fixed PCIe BAR (plan §3.5).
pub const REBAR_MIN_HEAP_BYTES: u64 = 512 * 1024 * 1024;

/// Default sparse VA headroom reserved for sparse images and driver internals (plan §3.3).
pub const DEFAULT_SPARSE_HEADROOM_BYTES: u64 = 512 * 1024 * 1024 * 1024;

/// Default target guest VA aperture (512 GiB, clamped down to usable sparse space).
pub const DEFAULT_TARGET_APERTURE_BYTES: u64 = 512 * 1024 * 1024 * 1024;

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
    /// Core `sparseResidencyImage2D` (gated on `sparseBinding`).
    pub sparse_residency_image2_d: bool,
    /// Core `sparseResidencyAliased`.
    pub sparse_residency_aliased: bool,
    /// Core `robustBufferAccess`.
    pub robust_buffer_access: bool,
    /// `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`.
    pub residency_non_resident_strict: bool,
    /// Core `geometryShader`.
    pub geometry_shader: bool,
    /// Core `shaderInt64`.
    pub shader_int64: bool,
    /// Core `shaderInt16`.
    pub shader_int16: bool,
    /// Core `shaderFloat64`.
    pub shader_float64: bool,
    /// Core `shaderStorageImageReadWithoutFormat`.
    pub shader_storage_image_read_without_format: bool,
    /// Core `shaderStorageImageWriteWithoutFormat`.
    pub shader_storage_image_write_without_format: bool,
    /// Core `shaderClipDistance`.
    pub shader_clip_distance: bool,
    /// Core `shaderCullDistance`.
    pub shader_cull_distance: bool,
    /// Core `sampleRateShading`.
    pub sample_rate_shading: bool,
    /// Core `shaderImageGatherExtended`.
    pub shader_image_gather_extended: bool,
    /// Core `dualSrcBlend`.
    pub dual_src_blend: bool,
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
    /// Core `textureCompressionBC`.
    pub texture_compression_bc: bool,
    /// Core `shaderSampledImageArrayDynamicIndexing`.
    pub shader_sampled_image_array_dynamic_indexing: bool,
    /// Core `shaderStorageImageArrayDynamicIndexing`.
    pub shader_storage_image_array_dynamic_indexing: bool,
    /// Core `shaderStorageImageExtendedFormats`.
    pub shader_storage_image_extended_formats: bool,
    /// Core `shaderResourceMinLod`.
    pub shader_resource_min_lod: bool,
    /// Core `depthClamp`.
    pub depth_clamp: bool,
    /// Core `depthBiasClamp`.
    pub depth_bias_clamp: bool,
    /// Core `fillModeNonSolid`.
    pub fill_mode_non_solid: bool,
    /// Core `multiViewport`.
    pub multi_viewport: bool,
    /// Core `logicOp`.
    pub logic_op: bool,
    /// Core `occlusionQueryPrecise`.
    pub occlusion_query_precise: bool,
    /// Core `pipelineStatisticsQuery`.
    pub pipeline_statistics_query: bool,
    /// Core `drawIndirectFirstInstance`.
    pub draw_indirect_first_instance: bool,

    // --- Vulkan 1.1 core features ---
    /// `storageBuffer16BitAccess`.
    pub storage_buffer16_bit_access: bool,
    /// `uniformAndStorageBuffer16BitAccess`.
    pub uniform_and_storage_buffer16_bit_access: bool,
    /// `shaderDrawParameters`.
    pub shader_draw_parameters: bool,

    // --- Vulkan 1.2 core features ---
    /// `shaderFloat16`.
    pub shader_float16: bool,
    /// `shaderInt8`.
    pub shader_int8: bool,
    /// `storageBuffer8BitAccess`.
    pub storage_buffer8_bit_access: bool,
    /// `uniformAndStorageBuffer8BitAccess`.
    pub uniform_and_storage_buffer8_bit_access: bool,
    /// `shaderBufferInt64Atomics`.
    pub shader_buffer_int64_atomics: bool,
    /// `shaderSharedInt64Atomics`.
    pub shader_shared_int64_atomics: bool,
    /// `shaderOutputLayer`.
    pub shader_output_layer: bool,
    /// `shaderOutputViewportIndex`.
    pub shader_output_viewport_index: bool,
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
    /// `descriptorBindingSampledImageUpdateAfterBind` (governs `SAMPLED_IMAGE`, `SAMPLER`, and
    /// `COMBINED_IMAGE_SAMPLER` per Vulkan 1.2 spec), `descriptorBindingStorageImageUpdateAfterBind`,
    /// and `descriptorBindingStorageBufferUpdateAfterBind`.
    pub descriptor_update_after_bind: bool,
    /// `descriptorBindingPartiallyBound`.
    pub descriptor_partially_bound: bool,
    /// `descriptorBindingVariableDescriptorCount`.
    pub descriptor_variable_count: bool,
    /// `runtimeDescriptorArray`.
    pub runtime_descriptor_array: bool,
    /// `samplerMirrorClampToEdge`.
    pub sampler_mirror_clamp_to_edge: bool,
    /// `samplerFilterMinmax`.
    pub sampler_filter_minmax: bool,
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
    /// `robustImageAccess`.
    pub robust_image_access: bool,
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
    /// `VK_EXT_mesh_shader::meshShaderQueries`.
    pub mesh_shader_queries: bool,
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
    /// `VK_EXT_robustness2::robustBufferAccess2` (requires Core 1.0 `robustBufferAccess`).
    pub robust_buffer_access2: bool,
    /// `VK_EXT_conditional_rendering::conditionalRendering`.
    pub conditional_rendering: bool,
    /// `VK_EXT_dynamic_rendering_unused_attachments::dynamicRenderingUnusedAttachments`.
    pub dynamic_rendering_unused_attachments: bool,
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
    /// `VK_EXT_custom_border_color::customBorderColors`.
    pub custom_border_color: bool,
    /// `VK_EXT_custom_border_color::customBorderColorWithoutFormat`.
    pub custom_border_color_without_format: bool,
    /// `VkPhysicalDeviceCustomBorderColorPropertiesEXT::maxCustomBorderColorSamplers`.
    pub max_custom_border_color_samplers: u32,
    /// `VK_KHR_vertex_attribute_divisor` / `VK_EXT_vertex_attribute_divisor` (or 1.4 core)
    /// `vertexAttributeInstanceRateDivisor`.
    pub vertex_attribute_divisor: bool,
    /// `vertexAttributeInstanceRateZeroDivisor` (allows `divisor == 0`).
    pub vertex_attribute_zero_divisor: bool,
    /// `true` when `VK_KHR_vertex_attribute_divisor` was selected (vs EXT fallback or 1.4 core).
    pub vertex_attribute_divisor_khr: bool,
    /// `true` when `vertex_attribute_divisor` comes from Vulkan 1.4 core rather than extension.
    pub vertex_attribute_divisor_via_vulkan14: bool,
    /// Maximum supported vertex attribute instance-rate divisor (`>= 1`).
    pub max_vertex_attrib_divisor: u32,
    /// `VK_EXT_fragment_shader_interlock::fragmentShaderPixelInterlock`.
    pub fragment_shader_pixel_interlock: bool,
    /// `VK_EXT_conservative_rasterization` supported.
    pub conservative_rasterization: bool,
    /// `VK_EXT_image_sliced_view_of_3d::imageSlicedViewOf3D` (strictly gated on `robustImageAccess`).
    pub image_sliced_view_of_3d: bool,
    /// `VK_KHR_maintenance5::maintenance5` (or Vulkan 1.4 core `maintenance5`).
    pub maintenance5: bool,
    /// `true` when `maintenance5` comes from Vulkan 1.4 core rather than `VK_KHR_maintenance5`.
    pub maintenance5_via_vulkan14: bool,
    /// Native `VK_FORMAT_A8_UNORM_KHR` render-target + sampled-image support (requires `maintenance5`).
    pub a8_unorm_supported: bool,
    /// `VK_KHR_swapchain` available / enabled.
    pub swapchain: bool,
    /// `VK_EXT_depth_range_unrestricted` available / enabled.
    pub depth_range_unrestricted: bool,
    /// `VK_KHR_swapchain_maintenance1` or `VK_EXT_swapchain_maintenance1` (`swapchainMaintenance1`).
    pub swapchain_maintenance1: bool,
    /// `true` when `VK_KHR_swapchain_maintenance1` is selected (vs EXT fallback).
    pub swapchain_maintenance1_khr: bool,
    /// `VK_KHR_calibrated_timestamps` or `VK_EXT_calibrated_timestamps` available / enabled.
    pub calibrated_timestamps: bool,
    /// `true` when `VK_KHR_calibrated_timestamps` is selected (vs EXT fallback).
    pub calibrated_timestamps_khr: bool,
    /// `VK_EXT_transform_feedback::transformFeedback`.
    pub transform_feedback: bool,
    /// `VK_EXT_transform_feedback::geometryStreams` (gated on `geometryShader`).
    pub geometry_streams: bool,
    /// `VK_KHR_shader_fma::shaderFmaFloat32`.
    pub shader_fma_float32: bool,
    /// `VK_KHR_shader_clock::shaderSubgroupClock`.
    pub shader_subgroup_clock: bool,
    /// `VK_KHR_shader_clock::shaderDeviceClock`.
    pub shader_device_clock: bool,
    /// `VK_KHR_maintenance8::maintenance8`.
    pub maintenance8: bool,
    /// `VK_KHR_maintenance10::maintenance10`.
    pub maintenance10: bool,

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
    pub fn feature_extension_mask(&self) -> u128 {
        let flags = [
            self.sparse_residency_aliased,
            self.residency_non_resident_strict,
            self.geometry_shader,
            self.shader_int64,
            self.shader_int16,
            self.shader_float16,
            self.shader_int8,
            self.shader_float64,
            self.storage_buffer16_bit_access,
            self.uniform_and_storage_buffer16_bit_access,
            self.shader_draw_parameters,
            self.storage_buffer8_bit_access,
            self.uniform_and_storage_buffer8_bit_access,
            self.shader_buffer_int64_atomics,
            self.shader_shared_int64_atomics,
            self.shader_output_layer,
            self.shader_output_viewport_index,
            self.shader_storage_image_read_without_format,
            self.shader_storage_image_write_without_format,
            self.shader_clip_distance,
            self.shader_cull_distance,
            self.sample_rate_shading,
            self.shader_image_gather_extended,
            self.dual_src_blend,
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
            self.dynamic_rendering_unused_attachments,
            self.texture_compression_bc,
            self.shader_sampled_image_array_dynamic_indexing,
            self.shader_storage_image_array_dynamic_indexing,
            self.shader_storage_image_extended_formats,
            self.shader_resource_min_lod,
            self.depth_clamp,
            self.depth_bias_clamp,
            self.fill_mode_non_solid,
            self.multi_viewport,
            self.logic_op,
            self.occlusion_query_precise,
            self.pipeline_statistics_query,
            self.draw_indirect_first_instance,
            self.sampler_mirror_clamp_to_edge,
            self.sampler_filter_minmax,
            self.robust_image_access,
            self.custom_border_color,
            self.custom_border_color_without_format,
            self.vertex_attribute_divisor,
            self.vertex_attribute_zero_divisor,
            self.fragment_shader_pixel_interlock,
            self.conservative_rasterization,
            self.image_sliced_view_of_3d,
            self.maintenance5,
            self.a8_unorm_supported,
            self.sparse_residency_image2_d,
            self.robust_buffer_access,
            self.depth_range_unrestricted,
            self.mesh_shader_queries,
            self.robust_buffer_access2,
            // Presentation-only WSI flags (`swapchain`, `swapchain_maintenance1`) are
            // intentionally omitted so headless and windowed runs share one `.vkcache` namespace.
            self.calibrated_timestamps,
            self.transform_feedback,
            self.geometry_streams,
            self.shader_fma_float32,
            self.shader_subgroup_clock,
            self.shader_device_clock,
            self.maintenance8,
            self.maintenance10,
        ];
        debug_assert!(flags.len() <= 128);
        let mut mask = 0u128;
        for (bit, &enabled) in flags.iter().enumerate() {
            if enabled {
                mask |= 1u128 << bit;
            }
        }
        mask
    }
}

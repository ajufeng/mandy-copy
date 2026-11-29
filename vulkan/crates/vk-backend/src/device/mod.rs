//! Physical device selection, logical queue ownership, `ash::Device` creation,
//! extension loaders, and clean `Drop` teardown (`VulkanDevice`, plan §3.5 & §3.8).

mod queues;

pub use queues::{DeviceQueues, QueueHandle, QueuePlan, QueueRole, QueueSlotPlan};

use std::collections::BTreeMap;
use std::ffi::CStr;
use std::sync::Arc;

use ash::vk;
use vk_memory::{ArenaCapabilities, LEVEL_SWAPCHAIN, LeveledLock};

use crate::caps::vk_ext::{
    KHR_MAINTENANCE7_NAME, KHR_PIPELINE_BINARY_NAME, PhysicalDeviceMaintenance7FeaturesKHR,
    PhysicalDevicePipelineBinaryFeaturesKHR, PhysicalDeviceVulkan14Features,
};
use crate::caps::{
    DEFAULT_TARGET_APERTURE_BYTES, DeviceCapabilities, DeviceTier, VulkanMemoryFacts,
    c_char_array_to_str,
};
use crate::error::{BackendError, VkResultExt};
use crate::instance::{SurfaceMode, VulkanInstance};
use crate::quirks::{DriverQuirks, QuirkOverrides};

/// Environment variable overriding physical device selection:
/// accepts an integer index (`0`), PCI ID (`1002:164e`), or case-insensitive name substring.
pub const ENV_VK_DEVICE: &str = "LEONIDA_VK_DEVICE";

/// Environment variable opting into `VK_EXT_device_fault` (`1`/`true`/`on`, default `false`).
///
/// Kept default-OFF because enabling `VK_EXT_device_fault` alters NVIDIA pipeline cache keys
/// (`docs/d3d12_vulkan.md:2815-2818`).
pub const ENV_DEVICE_FAULT: &str = "LEONIDA_DEVICE_FAULT";

fn env_flag_enabled(var: &str) -> bool {
    std::env::var(var)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Physical device selection rule.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DeviceSelection {
    /// Prefer highest tier (`PlayableHardware` > `HeadlessBringUp`) and
    /// `DISCRETE_GPU` > `INTEGRATED_GPU` > `VIRTUAL_GPU` > `CPU`.
    #[default]
    Auto,
    /// Select physical device by enumeration index.
    Index(usize),
    /// Select physical device matching `(vendor_id, device_id)`.
    PciId { vendor_id: u32, device_id: u32 },
    /// Select first physical device whose `deviceName` contains the substring (case-insensitive).
    NameSubstring(String),
}

impl DeviceSelection {
    /// Parses a selection string (index, `VVVV:DDDD` hex PCI ID, or device-name substring).
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
            return Self::Auto;
        }
        if let Ok(idx) = trimmed.parse::<usize>() {
            return Self::Index(idx);
        }
        if let Some((v, d)) = trimmed.split_once(':') {
            let v_hex = v.trim_start_matches("0x").trim_start_matches("0X");
            let d_hex = d
                .trim_end_matches('!')
                .trim_start_matches("0x")
                .trim_start_matches("0X");
            if let (Ok(vendor_id), Ok(device_id)) =
                (u32::from_str_radix(v_hex, 16), u32::from_str_radix(d_hex, 16))
            {
                return Self::PciId {
                    vendor_id,
                    device_id,
                };
            }
        }
        Self::NameSubstring(trimmed.to_owned())
    }

    /// Reads [`DeviceSelection`] from `LEONIDA_VK_DEVICE` (defaults to `Auto`).
    pub fn from_env() -> Self {
        std::env::var(ENV_VK_DEVICE)
            .ok()
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// Configuration for [`VulkanDevice::new`].
#[derive(Clone, Debug)]
pub struct DeviceConfig {
    /// Physical device selection rule.
    pub selection: DeviceSelection,
    /// Allow `DeviceTier::HeadlessBringUp` adapters (e.g., Lavapipe or non-ReBAR CI GPUs).
    pub allow_bring_up_tier: bool,
    /// Explicit overrides for [`DriverQuirks`].
    pub quirk_overrides: QuirkOverrides,
    /// Request `VK_KHR_swapchain` when available (automatically enabled if surface != Headless).
    pub enable_swapchain: bool,
    /// Request `bufferDeviceAddressCaptureReplay` when supported by hardware.
    pub enable_capture_replay: bool,
    /// Opt-in to `VK_EXT_device_fault` when supported by hardware (default `false`, or
    /// `LEONIDA_DEVICE_FAULT=1`). Kept default-OFF because enabling `VK_EXT_device_fault`
    /// changes NVIDIA pipeline cache keys.
    pub enable_device_fault: bool,
    /// Target guest VA aperture in bytes for [`ArenaCapabilities`].
    pub target_aperture_bytes: u64,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        Self {
            selection: DeviceSelection::from_env(),
            allow_bring_up_tier: true,
            quirk_overrides: QuirkOverrides::from_env(),
            enable_swapchain: false,
            enable_capture_replay: true,
            enable_device_fault: env_flag_enabled(ENV_DEVICE_FAULT),
            target_aperture_bytes: DEFAULT_TARGET_APERTURE_BYTES,
        }
    }
}

/// Optional device-level extension function loaders loaded on `VulkanDevice` creation.
///
/// Note: Vulkan 1.2/1.3 core entry points (`timelineSemaphore`, `synchronization2`,
/// `dynamicRendering`) live directly on `ash::Device` (`VulkanDevice::raw()`).
pub struct DeviceExtensions {
    /// `VK_KHR_swapchain` loader (when swapchain is enabled).
    pub swapchain: Option<ash::khr::swapchain::Device>,
    /// `VK_EXT_mesh_shader` loader (when `mesh_shader` is enabled).
    pub mesh_shader: Option<ash::ext::mesh_shader::Device>,
    /// `VK_EXT_extended_dynamic_state3` loader (when enabled).
    pub extended_dynamic_state3: Option<ash::ext::extended_dynamic_state3::Device>,
    /// `VK_EXT_host_image_copy` loader (when enabled).
    pub host_image_copy: Option<ash::ext::host_image_copy::Device>,
    /// `vkGetDeviceFaultInfoEXT` function pointer (when `VK_EXT_device_fault` is enabled).
    pub get_device_fault_info: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
}

/// Per-heap budget and usage snapshot from `VK_EXT_memory_budget`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    /// Per-heap `(budget_bytes, usage_bytes)` indexed by Vulkan heap index.
    pub heaps: Vec<(u64, u64)>,
}

/// Fault diagnostics retrieved via `VK_EXT_device_fault` after `VK_ERROR_DEVICE_LOST`.
#[derive(Clone, Debug)]
pub struct DeviceFaultReport {
    /// Driver-supplied human-readable fault description.
    pub description: String,
    /// Faulting GPU address records.
    pub address_infos: Vec<vk::DeviceFaultAddressInfoEXT>,
    /// Vendor-specific fault records.
    pub vendor_infos: Vec<vk::DeviceFaultVendorInfoEXT>,
}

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
        let mut enabled_ext_ptrs: Vec<*const std::ffi::c_char> = Vec::new();
        let mut enabled_extensions: Vec<String> = Vec::new();
        let mut push_ext = |cstr: &'static CStr| {
            enabled_ext_ptrs.push(cstr.as_ptr());
            if let Ok(s) = cstr.to_str() {
                enabled_extensions.push(s.to_owned());
            }
        };

        let want_swapchain =
            config.enable_swapchain || instance.surface_mode() != SurfaceMode::Headless;
        let enable_swapchain = want_swapchain && caps.swapchain;
        if want_swapchain && !caps.swapchain {
            return Err(BackendError::MissingExtension {
                name: "VK_KHR_swapchain".into(),
            });
        }
        let enable_mesh_ext = caps.mesh_shader || caps.task_shader;
        let enable_capture_replay =
            config.enable_capture_replay && caps.buffer_device_address_capture_replay;
        let enable_device_fault = config.enable_device_fault && caps.device_fault;
        let enable_ext_host_image_copy =
            caps.host_image_copy && !caps.host_image_copy_via_vulkan14;
        let enable_v14_host_image_copy =
            caps.host_image_copy && caps.host_image_copy_via_vulkan14;
        let enable_ext_maintenance5_for_binary =
            caps.pipeline_binary && !caps.chain_plan.is_vulkan14;

        // Normalize `caps` to the exact feature/extension state enabled on this `VkDevice`
        // so `device.caps()`, `arena_capabilities()`, `cache_identity_hash()`, and `ZeroPage`
        // never diverge.
        caps.swapchain = enable_swapchain;
        caps.buffer_device_address_capture_replay = enable_capture_replay;
        caps.device_fault = enable_device_fault;
        if !enable_mesh_ext {
            caps.mesh_shader = false;
            caps.task_shader = false;
        }

        if enable_swapchain {
            push_ext(ash::khr::swapchain::NAME);
        }
        if enable_mesh_ext {
            push_ext(ash::ext::mesh_shader::NAME);
        }
        if caps.image_view_min_lod {
            push_ext(vk::EXT_IMAGE_VIEW_MIN_LOD_NAME);
        }
        if caps.shader_image_atomic_int64 {
            push_ext(vk::EXT_SHADER_IMAGE_ATOMIC_INT64_NAME);
        }
        if caps.barycentric {
            push_ext(vk::KHR_FRAGMENT_SHADER_BARYCENTRIC_NAME);
        }
        if enable_device_fault {
            push_ext(vk::EXT_DEVICE_FAULT_NAME);
        }
        if caps.memory_budget {
            push_ext(vk::EXT_MEMORY_BUDGET_NAME);
        }
        if caps.ext_external_memory_host {
            push_ext(vk::EXT_EXTERNAL_MEMORY_HOST_NAME);
        }
        if caps.null_descriptor {
            push_ext(vk::EXT_ROBUSTNESS2_NAME);
        }
        if caps.conditional_rendering {
            push_ext(vk::EXT_CONDITIONAL_RENDERING_NAME);
        }
        if caps.graphics_pipeline_library {
            push_ext(vk::KHR_PIPELINE_LIBRARY_NAME);
            push_ext(vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME);
        }
        if caps.vertex_input_dynamic_state {
            push_ext(vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME);
        }
        if caps.shader_object {
            push_ext(vk::EXT_SHADER_OBJECT_NAME);
        }
        if enable_ext_maintenance5_for_binary {
            push_ext(vk::KHR_MAINTENANCE5_NAME);
        }
        if caps.pipeline_binary {
            push_ext(KHR_PIPELINE_BINARY_NAME);
        }
        if caps.memory_priority {
            push_ext(vk::EXT_MEMORY_PRIORITY_NAME);
        }
        if caps.pageable_device_local_memory {
            push_ext(vk::EXT_PAGEABLE_DEVICE_LOCAL_MEMORY_NAME);
        }
        if caps.eds3_depth_clip_enable {
            push_ext(vk::EXT_DEPTH_CLIP_ENABLE_NAME);
        }
        if caps.extended_dynamic_state3 {
            push_ext(ash::ext::extended_dynamic_state3::NAME);
        }
        if enable_ext_host_image_copy {
            push_ext(ash::ext::host_image_copy::NAME);
        }
        if caps.maintenance7 {
            push_ext(KHR_MAINTENANCE7_NAME);
        }

        // Build Vulkan 1.0 + 1.2 + 1.3 + optional extension feature chain (ONLY enabling probed features!).
        let features10 = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(caps.sparse_binding)
            .sparse_residency_buffer(caps.sparse_residency_buffer)
            .sparse_residency_aliased(caps.sparse_residency_aliased)
            .geometry_shader(caps.geometry_shader)
            .shader_int64(caps.shader_int64)
            .sampler_anisotropy(caps.sampler_anisotropy)
            .depth_bounds(caps.depth_bounds)
            .independent_blend(caps.independent_blend)
            .fragment_stores_and_atomics(caps.fragment_stores_and_atomics)
            .vertex_pipeline_stores_and_atomics(caps.vertex_pipeline_stores_and_atomics)
            .image_cube_array(caps.image_cube_array)
            .multi_draw_indirect(caps.multi_draw_indirect);

        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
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
            .shader_demote_to_helper_invocation(caps.shader_demote_to_helper_invocation)
            .shader_integer_dot_product(caps.shader_integer_dot_product)
            .pipeline_creation_cache_control(caps.pipeline_creation_cache_control)
            .subgroup_size_control(caps.subgroup_size_control)
            .compute_full_subgroups(caps.compute_full_subgroups);

        let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
            .mesh_shader(caps.mesh_shader)
            .task_shader(caps.task_shader);
        let mut min_lod_feat =
            vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(caps.image_view_min_lod);
        let mut img_atomic64_feat = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
            .shader_image_int64_atomics(caps.shader_image_atomic_int64);
        let mut bary_feat = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
            .fragment_shader_barycentric(caps.barycentric);
        let mut fault_feat =
            vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(enable_device_fault);
        let mut robust2_feat =
            vk::PhysicalDeviceRobustness2FeaturesEXT::default().null_descriptor(caps.null_descriptor);
        let mut cond_render_feat = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
            .conditional_rendering(caps.conditional_rendering);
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
        let mut feat14 =
            PhysicalDeviceVulkan14Features::default().host_image_copy(enable_v14_host_image_copy);
        let mut maint7_feat =
            PhysicalDeviceMaintenance7FeaturesKHR::default().maintenance7(caps.maintenance7);

        let mut features2 = vk::PhysicalDeviceFeatures2::default().features(features10);
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_create_infos)
            .enabled_extension_names(&enabled_ext_ptrs)
            .push_next(&mut features2)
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
        if caps.null_descriptor {
            create_info = create_info.push_next(&mut robust2_feat);
        }
        if caps.conditional_rendering {
            create_info = create_info.push_next(&mut cond_render_feat);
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
        if enable_ext_host_image_copy {
            create_info = create_info.push_next(&mut host_img_copy_feat);
        } else if enable_v14_host_image_copy {
            create_info = create_info.push_next(&mut feat14);
        }
        if caps.maintenance7 {
            create_info = create_info.push_next(&mut maint7_feat);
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

/// Pure BLAKE3-256 pipeline/shader cache identity digest helper used by
/// [`VulkanDevice::cache_identity_hash`].
pub fn compute_cache_identity_hash(
    caps: &DeviceCapabilities,
    quirks: DriverQuirks,
    enabled_extensions: &[String],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"leonida-vk-cache-identity-v1\0");
    h.update(&caps.identity.vendor_id.to_le_bytes());
    h.update(&caps.identity.device_id.to_le_bytes());
    h.update(&caps.identity.driver_id.as_raw().to_le_bytes());
    h.update(&caps.identity.driver_version.to_le_bytes());
    h.update(&caps.identity.pipeline_cache_uuid);
    h.update(&[u8::from(caps.device_fault)]);
    h.update(&caps.subgroup_size.to_le_bytes());
    h.update(&[u8::from(caps.denorm_flush_to_zero_f32)]);
    h.update(&caps.max_push_constants_size.to_le_bytes());
    h.update(&[u8::from(caps.mesh_shader)]);
    h.update(&[u8::from(caps.barycentric)]);
    h.update(&[u8::from(caps.graphics_pipeline_library_fast_linking)]);
    h.update(&[u8::from(caps.pipeline_binary)]);
    h.update(&caps.feature_extension_mask().to_le_bytes());
    h.update(&quirks.to_bitmask().to_le_bytes());

    let mut sorted_exts: Vec<&str> = enabled_extensions.iter().map(String::as_str).collect();
    sorted_exts.sort_unstable();
    h.update(&(sorted_exts.len() as u32).to_le_bytes());
    for ext in sorted_exts {
        h.update(&(ext.len() as u32).to_le_bytes());
        h.update(ext.as_bytes());
    }

    *h.finalize().as_bytes()
}

fn select_physical_device(
    candidates: Vec<(usize, vk::PhysicalDevice, DeviceCapabilities)>,
    selection: &DeviceSelection,
    allow_bring_up_tier: bool,
) -> Result<(vk::PhysicalDevice, DeviceCapabilities), BackendError> {
    let eligible = |caps: &DeviceCapabilities| match caps.tier {
        DeviceTier::PlayableHardware => true,
        DeviceTier::HeadlessBringUp => allow_bring_up_tier,
        DeviceTier::Unsupported => false,
    };

    let filtered: Vec<_> = match selection {
        DeviceSelection::Auto => candidates
            .into_iter()
            .filter(|(_, _, c)| eligible(c))
            .collect(),
        DeviceSelection::Index(wanted) => candidates
            .into_iter()
            .filter(|(idx, _, c)| *idx == *wanted && eligible(c))
            .collect(),
        DeviceSelection::PciId {
            vendor_id,
            device_id,
        } => candidates
            .into_iter()
            .filter(|(_, _, c)| {
                c.identity.vendor_id == *vendor_id
                    && c.identity.device_id == *device_id
                    && eligible(c)
            })
            .collect(),
        DeviceSelection::NameSubstring(needle) => {
            let low = needle.to_ascii_lowercase();
            candidates
                .into_iter()
                .filter(|(_, _, c)| {
                    c.identity.device_name.to_ascii_lowercase().contains(&low) && eligible(c)
                })
                .collect()
        }
    };

    let best = filtered
        .into_iter()
        .max_by_key(|(_, _, c)| device_rank(c))
        .ok_or_else(|| {
            BackendError::NoSuitableDevice(format!(
                "no Vulkan 1.3+ adapter matched selection {selection:?} (allow_bring_up_tier={allow_bring_up_tier})"
            ))
        })?;

    Ok((best.1, best.2))
}

fn device_rank(caps: &DeviceCapabilities) -> (u8, u8, u64) {
    let tier_rank = match caps.tier {
        DeviceTier::PlayableHardware => 2,
        DeviceTier::HeadlessBringUp => 1,
        DeviceTier::Unsupported => 0,
    };
    let type_rank = match caps.identity.device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 4,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
        vk::PhysicalDeviceType::CPU => 1,
        _ => 0,
    };
    (tier_rank, type_rank, caps.total_device_local_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_selection_parsing() {
        assert_eq!(DeviceSelection::parse("auto"), DeviceSelection::Auto);
        assert_eq!(DeviceSelection::parse("2"), DeviceSelection::Index(2));
        assert_eq!(
            DeviceSelection::parse("1234:5678!"),
            DeviceSelection::PciId {
                vendor_id: 0x1234,
                device_id: 0x5678,
            }
        );
        assert_eq!(
            DeviceSelection::parse("llvmpipe"),
            DeviceSelection::NameSubstring("llvmpipe".into())
        );
    }

    #[test]
    fn device_config_default_disables_device_fault_when_env_unset() {
        if std::env::var_os(ENV_DEVICE_FAULT).is_none() {
            assert!(!DeviceConfig::default().enable_device_fault);
        }
    }
}

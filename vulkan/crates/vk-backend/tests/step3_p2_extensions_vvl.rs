//! Clean-room unit and live Vulkan 1.3/1.4 + VVL + SyncVal tests for Step 3 P2 extensions &
//! core feature parity:
//! - `VK_EXT_debug_utils` enabled even when `ValidationMode::Disabled` (no validation messenger,
//!   object naming & command labels succeed cleanly).
//! - `VK_KHR_get_surface_capabilities2` + mutually-exclusive `VK_KHR/EXT_surface_maintenance1`
//!   and matching `VK_KHR/EXT_swapchain_maintenance1` gating.
//! - Core 1.0 `sparseResidencyImage2D` & `robustBufferAccess` parity (`probed == enabled`).
//! - P2 device extensions: `VK_EXT_depth_range_unrestricted`, `VK_EXT_mesh_shader`
//!   (`meshShaderQueries`), `VK_EXT_robustness2` (`robustBufferAccess2`),
//!   `VK_KHR/EXT_calibrated_timestamps` (live monotonic query), `VK_EXT_transform_feedback`
//!   (`transformFeedback`, `geometryStreams`), `VK_KHR_shader_fma` (`shaderFmaFloat32`),
//!   `VK_KHR_shader_clock` (`shaderSubgroupClock`, `shaderDeviceClock`),
//!   `VK_KHR_maintenance8` (`maintenance8`), and `VK_KHR_maintenance10` (`maintenance10`).

use std::collections::BTreeSet;
use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::sync::Arc;

use ash::vk;
use ash::vk::Handle;
use vk_backend::{
    DeviceConfig, InstanceConfig, PNextChainPlan, QuirkOverrides, SurfaceMaintenance1Variant,
    SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance,
    select_device_swapchain_maintenance1, select_surface_maintenance1,
};

#[repr(C)]
struct RawShaderFmaFeatures<'a> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    shader_fma_float16: vk::Bool32,
    shader_fma_float32: vk::Bool32,
    shader_fma_float64: vk::Bool32,
    _marker: PhantomData<&'a ()>,
}

// SAFETY: Layout matches `VkPhysicalDeviceShaderFmaFeaturesKHR` (`sType = 1000579000`).
unsafe impl vk::TaggedStructure for RawShaderFmaFeatures<'_> {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_579_000);
}
// SAFETY: Spec defines `VkPhysicalDeviceShaderFmaFeaturesKHR` extending `PhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for RawShaderFmaFeatures<'_> {}

#[repr(C)]
struct RawMaint8Features<'a> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    maintenance8: vk::Bool32,
    _marker: PhantomData<&'a ()>,
}

// SAFETY: Layout matches `VkPhysicalDeviceMaintenance8FeaturesKHR` (`sType = 1000574000`).
unsafe impl vk::TaggedStructure for RawMaint8Features<'_> {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_574_000);
}
// SAFETY: Spec defines `VkPhysicalDeviceMaintenance8FeaturesKHR` extending `PhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for RawMaint8Features<'_> {}

#[repr(C)]
struct RawMaint10Features<'a> {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    maintenance10: vk::Bool32,
    _marker: PhantomData<&'a ()>,
}

// SAFETY: Layout matches `VkPhysicalDeviceMaintenance10FeaturesKHR` (`sType = 1000630000`).
unsafe impl vk::TaggedStructure for RawMaint10Features<'_> {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_630_000);
}
// SAFETY: Spec defines `VkPhysicalDeviceMaintenance10FeaturesKHR` extending `PhysicalDeviceFeatures2`.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for RawMaint10Features<'_> {}

fn assert_zero_vvl(instance: &VulkanInstance, ctx: &str) {
    let errs = instance.validation_errors();
    assert!(
        errs.is_empty(),
        "expected 0 VVL errors during {ctx}, got {}: {errs:?}",
        errs.len()
    );
}

fn create_vvl_headless_device() -> (Arc<VulkanInstance>, Arc<VulkanDevice>) {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-step3-p2-vvl".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg).expect("create VVL VulkanInstance"));
    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        quirk_overrides: QuirkOverrides::default(),
        ..DeviceConfig::default()
    };
    let device = Arc::new(
        VulkanDevice::new(Arc::clone(&instance), &dev_cfg).expect("create VVL VulkanDevice"),
    );
    (instance, device)
}

#[test]
fn surface_and_device_p2_mutual_exclusions_and_prerequisites() {
    let all_inst: BTreeSet<String> = [
        "VK_KHR_get_surface_capabilities2",
        "VK_KHR_surface_maintenance1",
        "VK_EXT_surface_maintenance1",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    assert_eq!(
        select_surface_maintenance1(&all_inst, false),
        SurfaceMaintenance1Variant::None,
        "surface_maintenance1 must require VK_KHR_get_surface_capabilities2"
    );
    assert_eq!(
        select_surface_maintenance1(&all_inst, true),
        SurfaceMaintenance1Variant::Khr,
        "VK_KHR_surface_maintenance1 must be preferred over EXT"
    );

    let mut ext_only_inst = all_inst.clone();
    ext_only_inst.remove("VK_KHR_surface_maintenance1");
    assert_eq!(
        select_surface_maintenance1(&ext_only_inst, true),
        SurfaceMaintenance1Variant::Ext,
        "EXT fallback must activate when KHR is absent"
    );

    let all_dev: BTreeSet<String> = [
        "VK_KHR_swapchain",
        "VK_KHR_swapchain_maintenance1",
        "VK_EXT_swapchain_maintenance1",
        "VK_KHR_calibrated_timestamps",
        "VK_EXT_calibrated_timestamps",
        "VK_EXT_depth_range_unrestricted",
        "VK_EXT_transform_feedback",
        "VK_KHR_shader_fma",
        "VK_KHR_shader_clock",
        "VK_KHR_maintenance8",
        "VK_KHR_maintenance10",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let plan13 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &all_dev);
    assert!(plan13.khr_swapchain_maintenance1);
    assert!(
        plan13.ext_swapchain_maintenance1,
        "PNextChainPlan must preserve both KHR and EXT swapchain_maintenance1 advertisements so VulkanDevice can match instance.surface_maintenance1()"
    );
    assert!(plan13.khr_calibrated_timestamps);
    assert!(!plan13.ext_calibrated_timestamps);
    assert!(plan13.ext_depth_range_unrestricted);
    assert!(plan13.ext_transform_feedback);
    assert!(plan13.khr_shader_fma);
    assert!(plan13.khr_shader_clock);
    assert!(plan13.khr_maintenance8);
    assert!(plan13.khr_maintenance10);

    // Mutually-exclusive device swapchain_maintenance1 resolution against instance surface_maintenance1:
    // - (instance=Khr, device={KHR, EXT}) -> KHR
    assert_eq!(
        select_device_swapchain_maintenance1(
            true,
            true,
            plan13.khr_swapchain_maintenance1,
            plan13.ext_swapchain_maintenance1,
            SurfaceMaintenance1Variant::Khr
        ),
        (true, true)
    );
    // - (instance=Ext, device={KHR, EXT}) -> EXT fallback (never silently dropped!)
    assert_eq!(
        select_device_swapchain_maintenance1(
            true,
            true,
            plan13.khr_swapchain_maintenance1,
            plan13.ext_swapchain_maintenance1,
            SurfaceMaintenance1Variant::Ext
        ),
        (true, false)
    );
    // - Mismatched variants or missing swapchain / feature / surface_maintenance1 -> disabled.
    assert_eq!(
        select_device_swapchain_maintenance1(
            true,
            true,
            true,
            false,
            SurfaceMaintenance1Variant::Ext
        ),
        (false, false)
    );
    assert_eq!(
        select_device_swapchain_maintenance1(
            true,
            true,
            false,
            true,
            SurfaceMaintenance1Variant::Khr
        ),
        (false, false)
    );
    assert_eq!(
        select_device_swapchain_maintenance1(
            true,
            true,
            true,
            true,
            SurfaceMaintenance1Variant::None
        ),
        (false, false)
    );
    assert_eq!(
        select_device_swapchain_maintenance1(
            false,
            true,
            true,
            true,
            SurfaceMaintenance1Variant::Khr
        ),
        (false, false)
    );
    assert_eq!(
        select_device_swapchain_maintenance1(
            true,
            false,
            true,
            true,
            SurfaceMaintenance1Variant::Khr
        ),
        (false, false)
    );

    // Without VK_KHR_swapchain, neither swapchain_maintenance1 variant may activate.
    let mut no_sc = all_dev.clone();
    no_sc.remove("VK_KHR_swapchain");
    let plan_no_sc = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &no_sc);
    assert!(!plan_no_sc.khr_swapchain_maintenance1);
    assert!(!plan_no_sc.ext_swapchain_maintenance1);

    // Below Vulkan 1.3, maintenance10 must remain gated off.
    let plan12 = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_2, &all_dev);
    assert!(!plan12.khr_maintenance10);

    // Removing KHR variants falls back cleanly to EXT variants.
    let mut ext_dev = all_dev.clone();
    ext_dev.remove("VK_KHR_swapchain_maintenance1");
    ext_dev.remove("VK_KHR_calibrated_timestamps");
    let plan_ext = PNextChainPlan::from_api_and_extensions(vk::API_VERSION_1_3, &ext_dev);
    assert!(!plan_ext.khr_swapchain_maintenance1);
    assert!(plan_ext.ext_swapchain_maintenance1);
    assert!(!plan_ext.khr_calibrated_timestamps);
    assert!(plan_ext.ext_calibrated_timestamps);
}

#[test]
fn debug_utils_enabled_without_validation_and_object_labels_succeed() {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-debug-utils-no-vvl".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Disabled,
        synchronization_validation: false,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg).expect("create non-VVL instance"));
    assert!(!instance.is_validation_active());
    assert!(
        !instance.is_debug_messenger_active(),
        "validation messenger must NOT be registered when validation == Disabled"
    );

    // Check loader availability independently; on Raphael / Mesa loader VK_EXT_debug_utils is offered.
    // SAFETY: `instance.entry()` is a valid loaded Vulkan entry table.
    let loader_exts = unsafe {
        instance
            .entry()
            .enumerate_instance_extension_properties(None)
            .expect("enumerate instance extensions")
    };
    let loader_has_debug_utils = loader_exts.iter().any(|e| {
        // SAFETY: `extension_name` is a NUL-terminated ASCII C string from the loader.
        let name = unsafe { CStr::from_ptr(e.extension_name.as_ptr()) };
        name == ash::ext::debug_utils::NAME
    });
    assert_eq!(instance.is_debug_utils_enabled(), loader_has_debug_utils);

    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        ..DeviceConfig::default()
    };
    let device = Arc::new(VulkanDevice::new(Arc::clone(&instance), &dev_cfg).expect("device"));
    assert_eq!(
        device.extensions().debug_utils.is_some(),
        loader_has_debug_utils
    );

    if let Some(ref du) = device.extensions().debug_utils {
        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: `device.raw()` is a live logical Vulkan device.
        let fence = unsafe {
            device
                .raw()
                .create_fence(&fence_ci, None)
                .expect("create fence")
        };
        let name_info = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(fence)
            .object_name(c"step3_non_vvl_labeled_fence");
        // SAFETY: `VK_EXT_debug_utils` is enabled on `instance` and `fence` is valid.
        unsafe {
            du.set_debug_utils_object_name(&name_info)
                .expect("vkSetDebugUtilsObjectNameEXT must succeed without validation");
            device.raw().destroy_fence(fence, None);
        }

        // Also test queue label insertion in non-validation mode.
        let label = vk::DebugUtilsLabelEXT::default()
            .label_name(c"step3_queue_marker")
            .color([0.1, 0.6, 0.9, 1.0]);
        device.queues().direct.with_exec_lock(|vk_q| {
            // SAFETY: Queue lock held and `VK_EXT_debug_utils` is enabled on `instance`.
            unsafe { du.queue_insert_debug_utils_label(vk_q, &label) };
        });
    }
    let _ = fence_handle_smoke(&device);
}

fn fence_handle_smoke(device: &VulkanDevice) -> u64 {
    device.queues().direct.queue.as_raw()
}

#[test]
fn vvl_p2_core_features_extensions_parity_and_calibrated_timestamps() {
    let (instance, device) = create_vvl_headless_device();
    let raw_inst = instance.raw();
    let pd = device.physical_device();
    let caps = device.caps();

    // Independently enumerate physical-device extensions & features to verify `probed == enabled`.
    // SAFETY: `pd` was enumerated from `raw_inst`.
    let dev_exts: BTreeSet<String> = unsafe {
        raw_inst
            .enumerate_device_extension_properties(pd)
            .expect("enumerate device extensions")
    }
    .into_iter()
    .filter_map(|e| {
        // SAFETY: NUL-terminated ASCII C string from Vulkan driver.
        unsafe { CStr::from_ptr(e.extension_name.as_ptr()) }
            .to_str()
            .ok()
            .map(str::to_owned)
    })
    .collect();

    let has = |name: &str| dev_exts.contains(name);
    let mut mesh_feat = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut robust2_feat = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut xfb_feat = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
    let mut clock_feat = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
    let mut fma_feat = RawShaderFmaFeatures {
        s_type: vk::StructureType::from_raw(1_000_579_000),
        p_next: std::ptr::null_mut(),
        shader_fma_float16: vk::FALSE,
        shader_fma_float32: vk::FALSE,
        shader_fma_float64: vk::FALSE,
        _marker: PhantomData,
    };
    let mut m8_feat = RawMaint8Features {
        s_type: vk::StructureType::from_raw(1_000_574_000),
        p_next: std::ptr::null_mut(),
        maintenance8: vk::FALSE,
        _marker: PhantomData,
    };
    let mut m10_feat = RawMaint10Features {
        s_type: vk::StructureType::from_raw(1_000_630_000),
        p_next: std::ptr::null_mut(),
        maintenance10: vk::FALSE,
        _marker: PhantomData,
    };

    let mut feat2 = vk::PhysicalDeviceFeatures2::default();
    if has("VK_EXT_mesh_shader") {
        feat2 = feat2.push_next(&mut mesh_feat);
    }
    if has("VK_EXT_robustness2") {
        feat2 = feat2.push_next(&mut robust2_feat);
    }
    if has("VK_EXT_transform_feedback") {
        feat2 = feat2.push_next(&mut xfb_feat);
    }
    if has("VK_KHR_shader_clock") {
        feat2 = feat2.push_next(&mut clock_feat);
    }
    if has("VK_KHR_shader_fma") {
        feat2 = feat2.push_next(&mut fma_feat);
    }
    if has("VK_KHR_maintenance8") {
        feat2 = feat2.push_next(&mut m8_feat);
    }
    if caps.identity.api_version >= vk::API_VERSION_1_3 && has("VK_KHR_maintenance10") {
        feat2 = feat2.push_next(&mut m10_feat);
    }
    // SAFETY: Every chained struct was gated on `dev_exts` / `api_version`.
    unsafe { raw_inst.get_physical_device_features2(pd, &mut feat2) };
    let f10 = feat2.features;

    // 1. Core 1.0 parity (`probed == enabled`).
    assert_eq!(
        caps.sparse_residency_image2_d,
        f10.sparse_binding == vk::TRUE && f10.sparse_residency_image2_d == vk::TRUE
    );
    assert_eq!(caps.robust_buffer_access, f10.robust_buffer_access == vk::TRUE);

    // 2. P2 extension feature parity (`probed == enabled`).
    assert_eq!(
        caps.depth_range_unrestricted,
        has("VK_EXT_depth_range_unrestricted")
    );
    assert_eq!(
        caps.mesh_shader_queries,
        has("VK_EXT_mesh_shader")
            && mesh_feat.mesh_shader == vk::TRUE
            && mesh_feat.mesh_shader_queries == vk::TRUE
    );
    assert_eq!(
        caps.robust_buffer_access2,
        has("VK_EXT_robustness2")
            && f10.robust_buffer_access == vk::TRUE
            && robust2_feat.robust_buffer_access2 == vk::TRUE
    );
    assert_eq!(
        caps.calibrated_timestamps,
        has("VK_KHR_calibrated_timestamps") || has("VK_EXT_calibrated_timestamps")
    );
    assert_eq!(
        caps.transform_feedback,
        has("VK_EXT_transform_feedback") && xfb_feat.transform_feedback == vk::TRUE
    );
    assert_eq!(
        caps.geometry_streams,
        has("VK_EXT_transform_feedback")
            && f10.geometry_shader == vk::TRUE
            && xfb_feat.geometry_streams == vk::TRUE
    );
    assert_eq!(
        caps.shader_fma_float32,
        has("VK_KHR_shader_fma") && fma_feat.shader_fma_float32 == vk::TRUE
    );
    assert_eq!(
        caps.shader_subgroup_clock,
        has("VK_KHR_shader_clock") && clock_feat.shader_subgroup_clock == vk::TRUE
    );
    assert_eq!(
        caps.shader_device_clock,
        has("VK_KHR_shader_clock") && clock_feat.shader_device_clock == vk::TRUE
    );
    assert_eq!(
        caps.maintenance8,
        has("VK_KHR_maintenance8") && m8_feat.maintenance8 == vk::TRUE
    );
    assert_eq!(
        caps.maintenance10,
        caps.identity.api_version >= vk::API_VERSION_1_3
            && has("VK_KHR_maintenance10")
            && m10_feat.maintenance10 == vk::TRUE
    );

    // 3. Headless instance has no surface_maintenance1, so swapchain_maintenance1 MUST be off.
    assert_eq!(
        instance.surface_maintenance1(),
        SurfaceMaintenance1Variant::None
    );
    assert!(!caps.swapchain_maintenance1);

    // 4. Verify enabled_extensions() contains strictly one KHR/EXT calibrated_timestamps variant.
    let enabled: BTreeSet<&str> = device
        .enabled_extensions()
        .iter()
        .map(String::as_str)
        .collect();
    assert!(
        !(enabled.contains("VK_KHR_calibrated_timestamps")
            && enabled.contains("VK_EXT_calibrated_timestamps")),
        "KHR and EXT calibrated_timestamps must be mutually exclusive"
    );
    assert_eq!(
        enabled.contains("VK_EXT_depth_range_unrestricted"),
        caps.depth_range_unrestricted
    );
    assert_eq!(enabled.contains("VK_KHR_shader_fma"), caps.shader_fma_float32);
    assert_eq!(enabled.contains("VK_KHR_maintenance8"), caps.maintenance8);
    assert_eq!(enabled.contains("VK_KHR_maintenance10"), caps.maintenance10);

    // 5. Live calibrated timestamps query (monotonic & non-zero on Raphael).
    if caps.calibrated_timestamps {
        let s1 = device
            .query_calibrated_timestamps()
            .expect("first calibrated timestamp query")
            .expect("calibrated timestamps active");
        let s2 = device
            .query_calibrated_timestamps()
            .expect("second calibrated timestamp query")
            .expect("calibrated timestamps active");
        assert!(s1.gpu_timestamp > 0, "gpu_timestamp must be non-zero");
        assert!(s1.host_timestamp > 0, "host_timestamp must be non-zero");
        assert!(
            s2.gpu_timestamp >= s1.gpu_timestamp,
            "gpu_timestamp must be monotonic: {} -> {}",
            s1.gpu_timestamp,
            s2.gpu_timestamp
        );
        assert!(
            s2.host_timestamp >= s1.host_timestamp,
            "host_timestamp must be monotonic: {} -> {}",
            s1.host_timestamp,
            s2.host_timestamp
        );
    }

    drop(device);
    assert_zero_vvl(&instance, "step3 P2 extensions parity & calibrated timestamps");
}

#[cfg(target_os = "linux")]
#[test]
fn vvl_wayland_surface_and_swapchain_maintenance1_gating() {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-step3-surface-maint1-vvl".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Wayland,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: true,
    };
    let instance = Arc::new(
        VulkanInstance::new(&inst_cfg).expect("create Wayland-surface VVL VulkanInstance"),
    );
    assert!(instance.is_get_surface_capabilities2_enabled());
    assert_ne!(
        instance.surface_maintenance1(),
        SurfaceMaintenance1Variant::None,
        "Wayland instance on Mesa/RADV must enable KHR or EXT surface_maintenance1"
    );

    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        enable_swapchain: true,
        ..DeviceConfig::default()
    };
    let device = Arc::new(
        VulkanDevice::new(Arc::clone(&instance), &dev_cfg)
            .expect("create swapchain-enabled VVL VulkanDevice"),
    );
    let enabled: BTreeSet<&str> = device
        .enabled_extensions()
        .iter()
        .map(String::as_str)
        .collect();
    assert!(enabled.contains("VK_KHR_swapchain"));
    assert!(
        !(enabled.contains("VK_KHR_swapchain_maintenance1")
            && enabled.contains("VK_EXT_swapchain_maintenance1")),
        "KHR and EXT swapchain_maintenance1 must be mutually exclusive"
    );
    if device.caps().swapchain_maintenance1 {
        match instance.surface_maintenance1() {
            SurfaceMaintenance1Variant::Khr => {
                assert!(device.caps().swapchain_maintenance1_khr);
                assert!(enabled.contains("VK_KHR_swapchain_maintenance1"));
            }
            SurfaceMaintenance1Variant::Ext => {
                assert!(!device.caps().swapchain_maintenance1_khr);
                assert!(enabled.contains("VK_EXT_swapchain_maintenance1"));
            }
            SurfaceMaintenance1Variant::None => {
                panic!("swapchain_maintenance1 must never enable without surface_maintenance1")
            }
        }
    }

    drop(device);
    assert_zero_vvl(&instance, "Wayland surface_maintenance1 + swapchain_maintenance1");
}

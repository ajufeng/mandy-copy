//! Live Vulkan + VVL + SyncVal test for `shaderFloat16` / `shaderInt16` and 16-bit storage
//! feature enablement in `vk-backend`.

use std::sync::Arc;

use ash::vk;
use vk_backend::{
    DeviceConfig, InstanceConfig, QuirkOverrides, SurfaceMode, ValidationMode, VulkanDevice,
    VulkanInstance,
};

fn try_create_vvl_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-fp16-int16-vvl-test".to_owned(),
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

/// Minimal valid SPIR-V 1.5 compute shader declaring `OpCapability Shader`, `OpCapability Float16`,
/// and `OpCapability Int16` with an empty `main` entry point (`LocalSize 1 1 1`).
fn minimal_fp16_int16_compute_spirv() -> Vec<u32> {
    let mut spv = vec![
        0x0723_0203, // SPIR-V magic
        0x0001_0500, // SPIR-V 1.5
        0,           // generator
        8,           // bound
        0,           // schema
        // OpCapability Shader (1)
        (2 << 16) | 17,
        1,
        // OpCapability Float16 (9)
        (2 << 16) | 17,
        9,
        // OpCapability Int16 (22)
        (2 << 16) | 17,
        22,
        // OpMemoryModel Logical (0) GLSL450 (1)
        (3 << 16) | 14,
        0,
        1,
        // OpEntryPoint GLCompute (5) %4 "main"
        (5 << 16) | 15,
        5,
        4,
        u32::from_le_bytes(*b"main"),
        0,
        // OpExecutionMode %4 LocalSize (17) 1 1 1
        (6 << 16) | 16,
        4,
        17,
        1,
        1,
        1,
        // %1 = OpTypeVoid
        (2 << 16) | 19,
        1,
        // %2 = OpTypeFunction %1
        (3 << 16) | 33,
        2,
        1,
        // %3 = OpTypeFloat 16
        (3 << 16) | 22,
        3,
        16,
        // %6 = OpTypeInt 16 0
        (4 << 16) | 21,
        6,
        16,
        0,
        // %4 = OpFunction %1 None %2
        (5 << 16) | 54,
        1,
        4,
        0,
        2,
        // %5 = OpLabel
        (2 << 16) | 248,
        5,
        // OpReturn
        (1 << 16) | 253,
        // OpFunctionEnd
        (1 << 16) | 56,
    ];
    let _ = &mut spv;
    spv
}

#[test]
fn shader_float16_and_int16_module_creates_with_zero_vvl_errors() {
    let Some((instance, device)) = try_create_vvl_device() else {
        eprintln!("SKIP: Vulkan headless device unavailable");
        return;
    };
    let caps = device.caps();
    if !caps.shader_float16 || !caps.shader_int16 {
        eprintln!(
            "SKIP: adapter lacks shaderFloat16 ({}) or shaderInt16 ({})",
            caps.shader_float16, caps.shader_int16
        );
        return;
    }

    let code = minimal_fp16_int16_compute_spirv();
    let ci = vk::ShaderModuleCreateInfo::default().code(&code);
    // SAFETY: `code` is a valid SPIR-V 1.5 module and `device` is live with both `shaderFloat16`
    // and `shaderInt16` enabled.
    let module = unsafe {
        device
            .raw()
            .create_shader_module(&ci, None)
            .expect("create_shader_module with Float16 + Int16 must succeed")
    };
    // SAFETY: `module` was just created by `device` and is not referenced by any pipeline.
    unsafe {
        device.raw().destroy_shader_module(module, None);
    }

    let vvl_errors = instance.validation_error_count();
    assert_eq!(
        vvl_errors,
        0,
        "expected 0 VVL errors for Float16+Int16 shader module (08740), got: {:?}",
        instance.validation_errors()
    );
}

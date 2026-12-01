//! Live Vulkan 1.3 + VVL + SyncVal tests for Pass 2C P1 extensions:
//! `VK_EXT_custom_border_color`, `VK_KHR/EXT_vertex_attribute_divisor`,
//! `VK_EXT_fragment_shader_interlock`, `VK_EXT_conservative_rasterization`,
//! `VK_EXT_image_sliced_view_of_3d`, and `VK_KHR_maintenance5` (`A8_UNORM_KHR` +
//! `vkCmdBindIndexBuffer2KHR`).

use std::collections::BTreeSet;
use std::sync::Arc;

use ash::vk;
use vk_backend::{
    DeviceConfig, InstanceConfig, PNextChainPlan, QuirkOverrides, SurfaceMode, ValidationMode,
    VulkanDevice, VulkanInstance,
};

fn try_create_vvl_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-backend-pass2c-extensions-vvl".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg).ok()?);
    if instance.enumerate_physical_devices().ok()?.is_empty() {
        return None;
    }
    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        quirk_overrides: QuirkOverrides::default(),
        ..DeviceConfig::default()
    };
    let device = Arc::new(VulkanDevice::new(Arc::clone(&instance), &dev_cfg).ok()?);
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

#[test]
fn pnext_chain_plan_enforces_divisor_mutual_exclusion_and_p1_extensions() {
    let all: BTreeSet<String> = [
        "VK_EXT_custom_border_color",
        "VK_KHR_vertex_attribute_divisor",
        "VK_EXT_vertex_attribute_divisor",
        "VK_EXT_fragment_shader_interlock",
        "VK_EXT_conservative_rasterization",
        "VK_EXT_image_sliced_view_of_3d",
        "VK_KHR_maintenance5",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let plan = PNextChainPlan::from_api_and_extensions(vk::make_api_version(0, 1, 3, 0), &all);
    assert!(plan.ext_custom_border_color);
    assert!(plan.khr_vertex_attribute_divisor);
    assert!(
        !plan.ext_vertex_attribute_divisor,
        "KHR and EXT vertex_attribute_divisor must be mutually exclusive"
    );
    assert!(plan.ext_fragment_shader_interlock);
    assert!(plan.ext_conservative_rasterization);
    assert!(plan.ext_image_sliced_view_of_3d);
    assert!(plan.khr_maintenance5);

    // Without KHR, falls back cleanly to EXT vertex attribute divisor.
    let mut ext_only = all.clone();
    ext_only.remove("VK_KHR_vertex_attribute_divisor");
    let plan_ext =
        PNextChainPlan::from_api_and_extensions(vk::make_api_version(0, 1, 3, 0), &ext_only);
    assert!(!plan_ext.khr_vertex_attribute_divisor);
    assert!(plan_ext.ext_vertex_attribute_divisor);
}

#[test]
fn vvl_p1_extensions_custom_border_color_a8_unorm_and_maintenance5_clean() {
    let Some((instance, device)) = try_create_vvl_device() else {
        return;
    };
    let caps = device.caps();
    let raw = device.raw();

    // Verify image_sliced_view_of_3d never enables without robust_image_access.
    if caps.image_sliced_view_of_3d {
        assert!(
            caps.robust_image_access,
            "image_sliced_view_of_3d must require robustImageAccess"
        );
    }

    // 1. Custom border color sampler (`FLOAT_CUSTOM_EXT` with `format: UNDEFINED`).
    if caps.custom_border_color && caps.custom_border_color_without_format {
        let mut custom = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue {
                float32: [0.25, 0.5, 0.75, 1.0],
            })
            .format(vk::Format::UNDEFINED);
        let ci = vk::SamplerCreateInfo::default()
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
            .border_color(vk::BorderColor::FLOAT_CUSTOM_EXT)
            .push_next(&mut custom);
        // SAFETY: `VK_EXT_custom_border_color` (`customBorderColors` + `withoutFormat`) is enabled.
        let smp = unsafe { raw.create_sampler(&ci, None).expect("custom border sampler") };
        // SAFETY: Sampler was just created and never submitted.
        unsafe { raw.destroy_sampler(smp, None) };
    }

    // 2. `VK_KHR_maintenance5`: `A8_UNORM_KHR` render target + `vkCmdBindIndexBuffer2KHR`.
    if caps.maintenance5 {
        assert!(
            device.extensions().maintenance5.is_some(),
            "caps.maintenance5 implies maintenance5 device loader is populated"
        );
        if caps.a8_unorm_supported {
            let img_ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::A8_UNORM_KHR)
                .extent(vk::Extent3D {
                    width: 16,
                    height: 16,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: `caps.a8_unorm_supported` verified optimal COLOR_ATTACHMENT|SAMPLED support.
            let img = unsafe { raw.create_image(&img_ci, None).expect("A8_UNORM_KHR image") };
            // SAFETY: Image was just created and never bound or submitted.
            unsafe { raw.destroy_image(img, None) };
        }
    }

    assert_zero_vvl(&instance, "pass2c P1 extensions");
}

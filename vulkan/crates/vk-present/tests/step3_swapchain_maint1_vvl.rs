//! Live VVL tests for `VK_KHR/EXT_swapchain_maintenance1` present-mode negotiation and
//! clean fallback when unsupported (headless mode).

use std::sync::Arc;

use ash::vk;
use vk_backend::{
    DeviceConfig, InstanceConfig, SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance,
};
use vk_present::{
    HeadlessSurfaceHost, SwapchainConfig, SwapchainManager, SwapchainState,
    can_switch_present_mode_inline, negotiate_compatible_present_modes,
};

#[test]
fn vvl_headless_swapchain_manager_present_mode_fallback_clean() {
    let inst_cfg = InstanceConfig {
        app_name: "vk-present-step3-swm1-vvl".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = Arc::new(VulkanInstance::new(&inst_cfg).expect("create VVL instance"));
    let device = Arc::new(
        VulkanDevice::new(
            Arc::clone(&instance),
            &DeviceConfig {
                allow_bring_up_tier: true,
                ..DeviceConfig::default()
            },
        )
        .expect("create VVL device"),
    );

    // Headless mode has no surface_maintenance1, so swapchain_maintenance1 stays cleanly disabled.
    assert!(!device.caps().swapchain_maintenance1);

    {
        let host = Arc::new(HeadlessSurfaceHost::new(64, 64));
        let mut mgr = SwapchainManager::new(
            Arc::clone(&device),
            host,
            SwapchainConfig {
                vsync: true,
                enable_readback: true,
                headless_format: vk::Format::R8G8B8A8_UNORM,
            },
        )
        .expect("create headless SwapchainManager");

        assert_eq!(mgr.state(), SwapchainState::Ready);
        assert!(mgr.compatible_present_modes().is_empty());
        assert_eq!(mgr.active_present_mode(), vk::PresentModeKHR::FIFO);
        assert_eq!(mgr.pending_present_mode(), None);
        let initial_recreates = mgr.stats().recreate_count;

        // Toggling vsync when swapchain_maintenance1 is unsupported cleanly falls back to recreate.
        assert!(mgr.ensure_ready(false).expect("toggle vsync off"));
        assert_eq!(mgr.stats().recreate_count, initial_recreates + 1);
        assert_eq!(mgr.stats().present_mode_switches, 0);
        assert_eq!(mgr.active_present_mode(), vk::PresentModeKHR::IMMEDIATE);
    }

    // Verify present-mode negotiation contract across FIFO/MAILBOX/IMMEDIATE combinations.
    let surface_modes = [
        vk::PresentModeKHR::FIFO,
        vk::PresentModeKHR::MAILBOX,
        vk::PresentModeKHR::IMMEDIATE,
    ];
    let compat = negotiate_compatible_present_modes(
        vk::PresentModeKHR::FIFO,
        &surface_modes,
        &[vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE],
    );
    assert_eq!(
        compat,
        vec![vk::PresentModeKHR::FIFO, vk::PresentModeKHR::IMMEDIATE]
    );
    assert!(can_switch_present_mode_inline(
        true,
        vk::PresentModeKHR::IMMEDIATE,
        &compat
    ));
    assert!(!can_switch_present_mode_inline(
        true,
        vk::PresentModeKHR::MAILBOX,
        &compat
    ));
    assert!(!can_switch_present_mode_inline(
        false,
        vk::PresentModeKHR::IMMEDIATE,
        &compat
    ));

    drop(device);
    assert_eq!(
        instance.validation_error_count(),
        0,
        "expected 0 VVL errors: {:?}",
        instance.validation_errors()
    );
}

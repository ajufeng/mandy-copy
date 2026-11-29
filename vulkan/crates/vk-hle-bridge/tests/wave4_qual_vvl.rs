//! Wave 4.1 — Hardware Qualification & Forced-Strategy Stress Matrix (Layer 2).
//!
//! Live Vulkan 1.3/1.4 + Khronos Validation Layers (VVL) + Synchronization Validation tests
//! verifying:
//! 1. Forced memory strategy matrix (`RebarHostSparse` & `DeviceLocalStagedSparse`).
//! 2. Multi-threaded `SUBMIT_ASYNC` 1 µs overwrite isolation under BOTH strategies.
//! 3. All 8 Title Quirk contracts (§3.10) end-to-end on real GPU.
//! 4. RDNA2 shader wave modes (`NativeWave64` & `Wave32Emulated`) + `OMSetSampleMaskX`
//!    masked twin patching on BOTH `Full160` (160 B) AND `TailUbo128` (128 B).
//! 5. Per-subresource `D16`/`R16` shadow coherence + `VK_KHR_maintenance7` policy (`true` &
//!    forced `false`), headless 3-slot mailbox resize/recreate, and simulated
//!    `VK_ERROR_DEVICE_LOST` clean shutdown (`FenceX` Slot 12 `u64::MAX`, 0 hangs, 0 leaks).

mod wave4_common;

use std::sync::Arc;

use vk_hle_bridge::RuntimeConfig;

use wave4_common::{
    assert_zero_vvl_and_quiescence, quirks_high, quirks_low, shadow_and_devlost, strategy_stress,
    try_boot_vvl_host, wave_sample_mask,
};

#[test]
fn w4_forced_strategy_matrix_rebar_and_device_local_staged() {
    strategy_stress::run_forced_strategy_matrix();
}

#[test]
fn w4_submit_async_1us_overwrite_isolation_both_strategies() {
    strategy_stress::run_submit_async_1us_overwrite_isolation();
}

#[test]
fn w4_all_eight_title_quirk_contracts_gpu() {
    let Some(host) = try_boot_vvl_host(RuntimeConfig {
        app_name: "w4-eight-quirks".to_owned(),
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    quirks_low::run_quirks_1_to_4(&host);
    quirks_high::run_quirks_5_to_8(&host);

    let gstats = host.scheduler_handle().stats().expect("stats").gates;
    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_and_quiescence(&inst, Some(gstats), "w4_all_eight_title_quirk_contracts_gpu");
}

#[test]
fn w4_shader_wave_modes_and_sample_mask_160_vs_128() {
    wave_sample_mask::run_shader_wave_modes_and_sample_mask();
}

#[test]
fn w4_maintenance7_dsv_shadow_and_device_lost_recovery() {
    shadow_and_devlost::run_maintenance7_dsv_shadow_and_device_lost();
}

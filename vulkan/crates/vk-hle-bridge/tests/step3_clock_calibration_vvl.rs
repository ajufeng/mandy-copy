//! Live Vulkan 1.3/1.4 + VVL + SyncVal test verifying `QueueX::GetClockCalibration` routes through
//! `LiveVulkanSubmitter` -> `VulkanDevice::query_calibrated_timestamps()` (`VK_KHR/EXT_calibrated_timestamps`).

use std::ffi::c_void;

use vk_backend::{DeviceSelection, SurfaceMode, ValidationMode};
use vk_d3d12x::abi::{ConsoleAbiEra, device_slots, queue_slots, vtable_fn};
use vk_d3d12x::com::ComPtr;
use vk_d3d12x::device::DeviceXObject;
use vk_d3d12x::queue::QueueXObject;
use vk_d3d12x::types::{
    D3d12CommandQueueDesc, Guid, HResult, IID_ID3D12_COMMAND_QUEUE, S_OK,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};

#[test]
fn vvl_queue_get_clock_calibration_returns_live_monotonic_calibrated_timestamps() {
    let cfg = RuntimeConfig {
        app_name: "vk-hle-bridge-step3-cal-ts-vvl".to_owned(),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        abi_era: ConsoleAbiEra::Newer,
        ..RuntimeConfig::default()
    };
    let host = VulkanRuntimeHost::new_headless(cfg).expect("boot VVL VulkanRuntimeHost");
    let dev_raw = host.device_x_raw();

    type CreateQueueFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    let desc = D3d12CommandQueueDesc::default();
    let mut raw_q: *mut c_void = std::ptr::null_mut();
    // SAFETY: `dev_raw` is a live `DeviceXObject` owned by `host`.
    let hr = unsafe {
        let f: CreateQueueFn = vtable_fn(dev_raw, device_slots::CREATE_COMMAND_QUEUE);
        f(dev_raw, &desc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q)
    };
    assert_eq!(hr, S_OK);
    // SAFETY: `CreateCommandQueue` returned an owned COM pointer with refcount 1.
    let queue =
        unsafe { ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()) }.expect("non-null QueueX");

    type GetClockCalFn =
        unsafe extern "win64" fn(*mut QueueXObject, *mut u64, *mut u64) -> HResult;
    let slot = ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_GET_CLOCK_CALIBRATION);

    let (mut g1, mut c1, mut g2, mut c2) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: `queue` is live and out-pointers are valid stack locals.
    unsafe {
        let f: GetClockCalFn = vtable_fn(queue.as_raw(), slot);
        assert_eq!(f(queue.as_raw(), &mut g1, &mut c1), S_OK);
        assert_eq!(f(queue.as_raw(), &mut g2, &mut c2), S_OK);
    }

    assert!(g1 > 0, "first GPU timestamp must be non-zero");
    assert!(c1 > 0, "first CPU timestamp must be non-zero");
    assert!(g2 >= g1, "GPU timestamp must be monotonic: {g1} -> {g2}");
    assert!(c2 >= c1, "CPU timestamp must be monotonic: {c1} -> {c2}");

    // When hardware calibrated timestamps are active, the host counter should be on the same
    // monotonic epoch as `device.query_calibrated_timestamps()`.
    if let Ok(Some(direct)) = host.device().query_calibrated_timestamps() {
        assert!(
            direct.gpu_timestamp >= g2,
            "direct calibrated GPU timestamp {} should be >= earlier QueueX sample {}",
            direct.gpu_timestamp,
            g2
        );
        assert!(
            direct.host_timestamp >= c2,
            "direct calibrated host timestamp {} should be >= earlier QueueX sample {}",
            direct.host_timestamp,
            c2
        );
    }

    drop(queue);
    assert_eq!(
        host.validation_error_count(),
        0,
        "expected 0 VVL errors during calibrated GetClockCalibration: {:?}",
        host.validation_errors()
    );
}

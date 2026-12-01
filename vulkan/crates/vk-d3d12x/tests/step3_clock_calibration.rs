//! Unit tests for `QueueX::GetClockCalibration` calibrated-timestamp hook wiring & fallback.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use vk_backend::QueueRole;
use vk_cmd_ir::RecordedCommandList;
use vk_d3d12x::abi::{ConsoleAbiEra, device_slots, queue_slots, vtable_fn};
use vk_d3d12x::com::ComPtr;
use vk_d3d12x::device::DeviceXObject;
use vk_d3d12x::hooks::CommandReplayHook;
use vk_d3d12x::queue::QueueXObject;
use vk_d3d12x::state::DeviceRuntimeConfig;
use vk_d3d12x::types::{
    D3d12CommandQueueDesc, Guid, HResult, IID_ID3D12_COMMAND_QUEUE, S_OK,
};
use vk_d3d12x::create_device_x;
use vk_memory::SubmissionSnapshot;
use vk_scheduler::{SchedulerError, SubmissionReceipt};

struct MockCalibratedHook {
    step: AtomicU64,
}

impl CommandReplayHook for MockCalibratedHook {
    fn submit_recorded_list(
        &self,
        _role: QueueRole,
        _list: Arc<RecordedCommandList>,
        _snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError> {
        Ok(Vec::new())
    }

    fn query_clock_calibration(&self) -> Option<(u64, u64)> {
        let n = self.step.fetch_add(1, Ordering::Relaxed) + 1;
        Some((10_000 * n, 50_000 * n))
    }
}

fn create_queue(dev: *mut DeviceXObject) -> ComPtr<vk_d3d12x::queue::QueueVtable, vk_d3d12x::queue::QueueXInner> {
    type CreateQueueFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    let desc = D3d12CommandQueueDesc::default();
    let mut raw_q: *mut c_void = std::ptr::null_mut();
    // SAFETY: `dev` is a live `DeviceXObject`; slot matches `CreateCommandQueue`.
    let hr = unsafe {
        let f: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        f(dev, &desc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q)
    };
    assert_eq!(hr, S_OK);
    // SAFETY: `CreateCommandQueue` returned an owned COM pointer with refcount 1.
    unsafe { ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()) }.expect("non-null QueueX")
}

fn call_get_clock_calibration(q: *mut QueueXObject, era: ConsoleAbiEra) -> (u64, u64) {
    type GetClockCalFn =
        unsafe extern "win64" fn(*mut QueueXObject, *mut u64, *mut u64) -> HResult;
    let slot = era.queue_slot(queue_slots::OLDER_GET_CLOCK_CALIBRATION);
    let mut gpu = 0u64;
    let mut cpu = 0u64;
    // SAFETY: `q` is a live `QueueXObject` and out-pointers are valid stack locals.
    let hr = unsafe {
        let f: GetClockCalFn = vtable_fn(q, slot);
        f(q, &mut gpu, &mut cpu)
    };
    assert_eq!(hr, S_OK);
    (gpu, cpu)
}

#[test]
fn queue_get_clock_calibration_uses_hook_and_falls_back_monotonically() {
    // 1. With calibrated hook wired: returns exact hardware-calibrated timestamps.
    let hook = Arc::new(MockCalibratedHook {
        step: AtomicU64::new(0),
    });
    let dev = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Newer,
        command_replay: Some(hook),
        ..Default::default()
    });
    let q = create_queue(dev.as_raw());
    assert_eq!(
        call_get_clock_calibration(q.as_raw(), ConsoleAbiEra::Newer),
        (10_000, 50_000)
    );
    assert_eq!(
        call_get_clock_calibration(q.as_raw(), ConsoleAbiEra::Newer),
        (20_000, 100_000)
    );

    // 2. Without hook: falls back cleanly to non-zero monotonic synthetic timestamps.
    let dev_fb = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Older,
        ..Default::default()
    });
    let q_fb = create_queue(dev_fb.as_raw());
    let (g1, c1) = call_get_clock_calibration(q_fb.as_raw(), ConsoleAbiEra::Older);
    let (g2, c2) = call_get_clock_calibration(q_fb.as_raw(), ConsoleAbiEra::Older);
    assert!(g1 > 0 && c1 > 0);
    assert!(g2 >= g1 && c2 >= c1);
}

//! `FenceX` (`ID3D12Fence` / `ID3D12Fence1`) with Console Slot 12 addressable `*const AtomicU64`
//! value word wired directly to [`vk_scheduler::FenceRegistry`].
//!
//! Matches Plan v5.1 §3.2 and v4.1 Triage §1.2:
//! - **Slot 8** (`GetCompletedValue`): atomic load of the live `FenceRegistry` word (`u64::MAX`
//!   when device-lost).
//! - **Slot 9** (`SetEventOnCompletion`): locks waiter list BEFORE checking `completed_value`
//!   (zero lost-wakeup race); wakes reliably on CPU signal, GPU retirement, AND `DeviceLost`.
//! - **Slot 10** (`Signal`): synchronous CPU signal via `SchedulerHandle::signal_fence_cpu` /
//!   `FenceRegistry::store` supporting **virtual rewind without `.max()` clamping**.
//! - **Slot 11** (`GetCreationFlags`): returns creation flags.
//! - **Slot 12** (`GetCompletedValueAddress`): returns the permanently stable `*const AtomicU64`
//!   pointer from `FenceRegistry::word` so retail Xbox titles can poll it directly in memory and
//!   immediately observe GPU retirement, CPU rewinds, and `u64::MAX` on `DeviceLost`.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};
use vk_scheduler::{FENCE_DEVICE_LOST_VALUE, FenceId};

use crate::abi::{VtableBuilder, fence_slots};
use crate::com::{ComClass, ComObject, RawVtable, VtableSlot};
use crate::ffi::{checked_ref, ffi_guard};
use crate::state::DeviceState;
use crate::types::{
    DXGI_ERROR_DEVICE_REMOVED, E_FAIL, E_INVALIDARG, Guid, HResult, IID_ID3D12_DEVICE_CHILD,
    IID_ID3D12_FENCE, IID_ID3D12_FENCE1, IID_ID3D12_OBJECT, IID_ID3D12_PAGEABLE, S_OK,
};

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "win64" {
    fn SetEvent(h_event: *mut c_void) -> i32;
}

/// Type alias for the `FenceX` vtable (`24` slots).
pub type FenceVtable = RawVtable<{ fence_slots::TABLE_LEN }>;
/// Type alias for a `FenceX` COM object.
pub type FenceXObject = ComObject<FenceVtable, FenceXInner>;

/// Registered event waiter waiting for a fence to reach `target_value`.
struct EventWaiter {
    target_value: u64,
    event_handle: usize,
}

/// Shared waiter + value-word hub held by both [`FenceXInner`] and (weakly) [`DeviceState`] so
/// `DeviceState::mark_device_lost()` and the lazy GPU fence watcher can wake waiters cleanly.
pub struct FenceWaitHub {
    /// Stable heap-allocated `Arc<AtomicU64>` owned in lockstep with `vk_scheduler::FenceRegistry`.
    /// Its raw address (`Arc::as_ptr`) is handed out directly by Console Fence Slot 12.
    pub value_word: Arc<AtomicU64>,
    waiters: Mutex<Vec<EventWaiter>>,
    wait_cv: Condvar,
}

impl FenceWaitHub {
    fn new(value_word: Arc<AtomicU64>) -> Arc<Self> {
        Arc::new(Self {
            value_word,
            waiters: Mutex::new(Vec::new()),
            wait_cv: Condvar::new(),
        })
    }

    /// Returns `true` if at least one asynchronous event waiter is currently registered.
    pub(crate) fn has_pending_waiters(&self) -> bool {
        !self.waiters.lock().is_empty()
    }

    /// Wakes all pending waiters whose target value has been reached (or all waiters on device loss).
    pub(crate) fn notify_waiters(
        &self,
        current: u64,
        on_event_signal: Option<&(dyn Fn(usize) + Send + Sync)>,
    ) {
        let mut to_signal = Vec::new();
        {
            let mut waiters = self.waiters.lock();
            waiters.retain(|w| {
                let reached = current >= w.target_value || current == FENCE_DEVICE_LOST_VALUE;
                if reached && w.event_handle != 0 {
                    to_signal.push(w.event_handle);
                }
                !reached
            });
            self.wait_cv.notify_all();
        }
        for handle in to_signal {
            signal_os_event(handle, on_event_signal);
        }
    }
}

/// Payload of an Xbox `ID3D12Fence` / `ID3D12Fence1` + Console Slot 12 object.
pub struct FenceXInner {
    pub device: Arc<DeviceState>,
    pub id: FenceId,
    pub flags: u32,
    /// Stable heap-allocated `Arc<AtomicU64>` owned in lockstep with `vk_scheduler::FenceRegistry`.
    pub value_word: Arc<AtomicU64>,
    pub hub: Arc<FenceWaitHub>,
}

impl FenceXInner {
    /// Creates a new [`FenceXInner`] registered in `device.scheduler` (or `device.fences` when
    /// running standalone without a scheduler) with zero split-brain between value words.
    pub fn new(device: Arc<DeviceState>, initial_value: u64, flags: u32) -> Self {
        let id = device.alloc_fence_id();
        let value_word = if let Some(ref sched) = device.scheduler {
            let word = sched.register_fence(id, initial_value);
            if device.is_device_lost() {
                word.store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
            }
            word
        } else {
            device.fences.register(id, initial_value)
        };
        let hub = FenceWaitHub::new(Arc::clone(&value_word));
        device.register_live_fence(&hub);
        Self {
            device,
            id,
            flags,
            value_word,
            hub,
        }
    }

    /// Returns the permanently stable `*const AtomicU64` address for Console Fence Slot 12.
    #[inline]
    pub fn value_word_ptr(&self) -> *const AtomicU64 {
        Arc::as_ptr(&self.value_word)
    }

    /// Loads the current completed value (`u64::MAX` if device-lost).
    #[inline]
    pub fn completed_value(&self) -> u64 {
        if self.device.is_device_lost() {
            self.value_word
                .store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
            FENCE_DEVICE_LOST_VALUE
        } else {
            self.value_word.load(Ordering::Acquire)
        }
    }

    /// Wakes all pending waiters whose target value has been reached (or all waiters on device loss).
    pub fn notify_waiters(&self, current: u64) {
        self.hub
            .notify_waiters(current, self.device.on_event_signal.as_deref());
    }

    /// Nudges the lazy fence watcher after a GPU queue signal has been enqueued.
    pub(crate) fn notify_gpu_signal_queued(&self) {
        if self.hub.has_pending_waiters() {
            self.device.nudge_fence_watcher();
        }
    }

    /// Performs a synchronous CPU signal (supporting virtual rewind without `.max()` clamping).
    pub fn signal_cpu(&self, value: u64) -> HResult {
        if self.device.is_device_lost() {
            self.value_word
                .store(FENCE_DEVICE_LOST_VALUE, Ordering::Release);
            self.notify_waiters(FENCE_DEVICE_LOST_VALUE);
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        if let Some(ref sched) = self.device.scheduler {
            if let Err(err) = sched.signal_fence_cpu(self.id, value)
                && err.is_device_lost()
            {
                self.device.mark_device_lost();
                self.notify_waiters(FENCE_DEVICE_LOST_VALUE);
                return DXGI_ERROR_DEVICE_REMOVED;
            }
        } else {
            self.device.fences.store(self.id, value);
        }
        self.notify_waiters(value);
        S_OK
    }
}

impl ComClass for FenceXInner {
    const NAME: &'static str = "FenceX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_FENCE,
        IID_ID3D12_FENCE1,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

fn signal_os_event(handle: usize, on_event_signal: Option<&(dyn Fn(usize) + Send + Sync)>) {
    if let Some(cb) = on_event_signal {
        cb(handle);
    }
    #[cfg(windows)]
    {
        // SAFETY: Guest passed a Win32 event `HANDLE` to `SetEventOnCompletion`.
        unsafe {
            let _ = SetEvent(handle as *mut c_void);
        }
    }
    #[cfg(not(windows))]
    {
        let _ = handle;
    }
}

unsafe extern "win64" fn fence_get_device(
    this: *mut FenceXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

/// Slot 8: `ID3D12Fence::GetCompletedValue`.
unsafe extern "win64" fn fence_get_completed_value(this: *mut FenceXObject) -> u64 {
    ffi_guard(FENCE_DEVICE_LOST_VALUE, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return FENCE_DEVICE_LOST_VALUE;
        };
        obj.inner.completed_value()
    })
}

/// Slot 9: `ID3D12Fence::SetEventOnCompletion`.
unsafe extern "win64" fn fence_set_event_on_completion(
    this: *mut FenceXObject,
    value: u64,
    h_event: *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let inner = &obj.inner;
        let on_event = inner.device.on_event_signal.as_deref();

        // Lock `waiters` BEFORE checking `completed_value()` to eliminate lost-wakeup races
        // against concurrent `Signal` or `mark_device_lost()`.
        let mut waiters = inner.hub.waiters.lock();
        let current = inner.completed_value();
        if current == FENCE_DEVICE_LOST_VALUE {
            drop(waiters);
            if !h_event.is_null() {
                signal_os_event(h_event as usize, on_event);
            }
            return DXGI_ERROR_DEVICE_REMOVED;
        }
        if current >= value {
            drop(waiters);
            if !h_event.is_null() {
                signal_os_event(h_event as usize, on_event);
            }
            return S_OK;
        }
        if h_event.is_null() {
            // Blocking wait: wakes immediately on CPU `Signal` / `mark_device_lost()` via
            // `wait_cv`, and polls the live scheduler `value_word` every 1 ms so GPU retirement
            // or direct `SchedulerHandle::inject_device_lost()` can never hang.
            loop {
                let cur = inner.completed_value();
                if cur == FENCE_DEVICE_LOST_VALUE {
                    return DXGI_ERROR_DEVICE_REMOVED;
                }
                if cur >= value {
                    return S_OK;
                }
                if inner.device.scheduler.is_some() {
                    let _ = inner
                        .hub
                        .wait_cv
                        .wait_for(&mut waiters, Duration::from_millis(1));
                } else {
                    inner.hub.wait_cv.wait(&mut waiters);
                }
            }
        }
        waiters.push(EventWaiter {
            target_value: value,
            event_handle: h_event as usize,
        });
        drop(waiters);
        inner.device.nudge_fence_watcher();
        S_OK
    })
}

/// Slot 10: `ID3D12Fence::Signal` (synchronous CPU signal supporting virtual rewind).
unsafe extern "win64" fn fence_signal(this: *mut FenceXObject, value: u64) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.inner.signal_cpu(value)
    })
}

/// Slot 11: `ID3D12Fence1::GetCreationFlags`.
unsafe extern "win64" fn fence_get_creation_flags(this: *mut FenceXObject) -> u32 {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner.flags
    })
}

/// Slot 12: Console Fence addressable value word (`*const AtomicU64`).
///
/// Accepts the retail Xbox 4-arg call shape `(this, value, desc, flags)` AND 1-arg `(this)`
/// cleanly under Microsoft x64 ABI (caller owns register cleanup).
unsafe extern "win64" fn fence_get_completed_value_address(
    this: *mut FenceXObject,
    _value: u64,
    _desc: *const c_void,
    _flags: u32,
) -> *const AtomicU64 {
    ffi_guard(std::ptr::null(), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return std::ptr::null();
        };
        obj.inner.value_word_ptr()
    })
}

/// Static vtable for [`FenceXObject`].
pub static FENCE_VTABLE: FenceVtable =
    VtableBuilder::<{ fence_slots::TABLE_LEN }>::new_d3d12_object::<FenceXInner>()
        .with_slot(fence_slots::GET_DEVICE, fence_get_device as VtableSlot)
        .with_slot(
            fence_slots::GET_COMPLETED_VALUE,
            fence_get_completed_value as VtableSlot,
        )
        .with_slot(
            fence_slots::SET_EVENT_ON_COMPLETION,
            fence_set_event_on_completion as VtableSlot,
        )
        .with_slot(fence_slots::SIGNAL, fence_signal as VtableSlot)
        .with_slot(
            fence_slots::GET_CREATION_FLAGS,
            fence_get_creation_flags as VtableSlot,
        )
        .with_slot(
            fence_slots::GET_COMPLETED_VALUE_ADDRESS,
            fence_get_completed_value_address as VtableSlot,
        )
        .build();

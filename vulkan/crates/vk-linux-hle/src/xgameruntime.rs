//! Xbox Console Runtime (`xgameruntime.dll`) HLE shims (`extern "win64"`):
//! - `XTaskQueue`: `Create`, `DuplicateHandle`, `CloseHandle`, `SubmitCallback`,
//!   `SubmitDelayedCallback`, `Dispatch`, `Terminate`.
//! - `XUser`: offline-only local user (`XUserAddAsync`, `XUserAddResult`, `XUserGetGamertag`,
//!   `XUserGetLocalId`, `XUserCloseHandle`) — ZERO Xbox Live or online networking.
//! - `XSystem` & `XGameRuntime`: `XSystemGetDeviceType` (configurable Series X = `7` /
//!   Series S = `6` on [`crate::host_state::HleHostState`]), `XSystemGetAnalyticsInfo`,
//!   `XGameRuntimeInitialize`, `XGameRuntimeUninitialize`.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, HResult, S_OK};

use crate::abi::{
    ConsoleDeviceType, E_HANDLE, checked_mut, checked_ref, checked_slice_mut, checked_write,
    hle_ffi_guard,
};
use crate::host_state::with_active_host;
pub use crate::xtaskqueue::TaskQueueTable;
use crate::xtaskqueue::{QueuedItem, TaskQueueObject};

/// `XTaskQueueDispatchMode` values.
pub const XTASK_QUEUE_DISPATCH_MANUAL: u32 = 0;
pub const XTASK_QUEUE_DISPATCH_THREAD_POOL: u32 = 1;
pub const XTASK_QUEUE_DISPATCH_SERIALIZED_THREAD_POOL: u32 = 2;
pub const XTASK_QUEUE_DISPATCH_IMMEDIATE: u32 = 3;

/// `XTaskQueuePort` values.
pub const XTASK_QUEUE_PORT_WORK: u32 = 0;
pub const XTASK_QUEUE_PORT_COMPLETION: u32 = 1;

/// `XUserGamertagComponent` values.
pub const XUSER_GAMERTAG_CLASSIC: u32 = 0;
pub const XUSER_GAMERTAG_MODERN: u32 = 1;
pub const XUSER_GAMERTAG_MODERN_SUFFIX: u32 = 2;
pub const XUSER_GAMERTAG_UNIQUE_MODERN: u32 = 3;

/// Error HRESULTs returned by `XTaskQueue` / `XUser`.
pub const E_ABORT: HResult = 0x8000_4004u32 as i32;
pub const E_PENDING: HResult = 0x8000_000Au32 as i32;
pub const HRESULT_INSUFFICIENT_BUFFER: HResult = 0x8007_007Au32 as i32;

/// Stable offline local user handle & ID (zero online / Xbox Live).
pub const OFFLINE_LOCAL_USER_HANDLE: usize = 0x5855_0001;
pub const OFFLINE_LOCAL_USER_ID: u64 = 1;
const OFFLINE_GAMERTAG: &str = "Player";

/// Guest `XTaskQueueCallback` signature (`extern "win64"`).
pub type XTaskQueueCallback = unsafe extern "win64" fn(context: *mut c_void, canceled: u8);
/// Guest `XTaskQueueTerminatedCallback` signature (`extern "win64"`).
pub type XTaskQueueTerminatedCallback = unsafe extern "win64" fn(context: *mut c_void);
/// Guest `XAsyncCompletionRoutine` signature (`extern "win64"`).
pub type XAsyncCompletionRoutine = unsafe extern "win64" fn(async_block: *mut XAsyncBlock);

/// Console `XVersion` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XVersion {
    pub major: u16,
    pub minor: u16,
    pub build: u16,
    pub revision: u16,
}

/// Console `XSystemAnalyticsInfo` (144 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XSystemAnalyticsInfo {
    pub os_version: XVersion,
    pub hosting_os_version: XVersion,
    pub family: [u8; 64],
    pub form: [u8; 64],
}

impl Default for XSystemAnalyticsInfo {
    fn default() -> Self {
        Self {
            os_version: XVersion::default(),
            hosting_os_version: XVersion::default(),
            family: [0u8; 64],
            form: [0u8; 64],
        }
    }
}

/// Console `XAsyncBlock` (56 bytes on x64: `queue`, `context`, `callback`, `internal[4]`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XAsyncBlock {
    pub queue: usize,
    pub context: *mut c_void,
    pub callback: Option<XAsyncCompletionRoutine>,
    pub internal: [usize; 4],
}

impl Default for XAsyncBlock {
    fn default() -> Self {
        Self {
            queue: 0,
            context: ptr::null_mut(),
            callback: None,
            internal: [0usize; 4],
        }
    }
}

const _: () = {
    assert!(size_of::<XVersion>() == 8);
    assert!(size_of::<XSystemAnalyticsInfo>() == 144);
    assert!(offset_of!(XSystemAnalyticsInfo, os_version) == 0);
    assert!(offset_of!(XSystemAnalyticsInfo, hosting_os_version) == 8);
    assert!(offset_of!(XSystemAnalyticsInfo, family) == 16);
    assert!(offset_of!(XSystemAnalyticsInfo, form) == 80);

    assert!(size_of::<XAsyncBlock>() == 56);
    assert!(offset_of!(XAsyncBlock, queue) == 0);
    assert!(offset_of!(XAsyncBlock, context) == 8);
    assert!(offset_of!(XAsyncBlock, callback) == 16);
    assert!(offset_of!(XAsyncBlock, internal) == 24);
};

// ============================================================================
// XTaskQueue Exported `extern "win64"` Shims
// ============================================================================

/// `xgameruntime!XTaskQueueCreate` (`extern "win64"`).
///
/// # Safety
/// `queue_out` must be a valid 8-byte aligned writable `*mut usize`.
pub unsafe extern "win64" fn XTaskQueueCreate(
    work_dispatch_mode: u32,
    completion_dispatch_mode: u32,
    queue_out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if queue_out.is_null() || !queue_out.is_aligned() {
            return E_POINTER;
        }
        if work_dispatch_mode > XTASK_QUEUE_DISPATCH_IMMEDIATE
            || completion_dispatch_mode > XTASK_QUEUE_DISPATCH_IMMEDIATE
        {
            return E_INVALIDARG;
        }
        with_active_host(E_FAIL, |host| {
            let obj = match TaskQueueObject::create(
                work_dispatch_mode,
                completion_dispatch_mode,
                Arc::downgrade(host),
            ) {
                Ok(o) => o,
                Err(hr) => return hr,
            };
            let handle = host.task_queues.lock().insert(obj);
            // SAFETY: `queue_out` verified non-null and aligned above.
            unsafe { checked_write(queue_out, handle) };
            S_OK
        })
    })
}

/// `xgameruntime!XTaskQueueDuplicateHandle` (`extern "win64"`).
///
/// # Safety
/// `duplicated_handle` must be a valid 8-byte aligned writable `*mut usize`.
pub unsafe extern "win64" fn XTaskQueueDuplicateHandle(
    queue_handle: usize,
    duplicated_handle: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if duplicated_handle.is_null() || !duplicated_handle.is_aligned() {
            return E_POINTER;
        }
        with_active_host(E_HANDLE, |host| {
            let mut tbl = host.task_queues.lock();
            let Some(obj) = tbl.get(queue_handle) else {
                return E_HANDLE;
            };
            let dup = tbl.insert(obj);
            // SAFETY: `duplicated_handle` verified non-null and aligned above.
            unsafe { checked_write(duplicated_handle, dup) };
            S_OK
        })
    })
}

/// `xgameruntime!XTaskQueueCloseHandle` (`extern "win64"`).
pub extern "win64" fn XTaskQueueCloseHandle(queue_handle: usize) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            let removed = host.task_queues.lock().remove(queue_handle);
            drop(removed);
        });
    });
}

/// `xgameruntime!XTaskQueueSubmitCallback` (`extern "win64"`).
///
/// # Safety
/// `callback` (when `Some`) must be a valid `extern "win64"` function pointer compatible with `context`.
pub unsafe extern "win64" fn XTaskQueueSubmitCallback(
    queue: usize,
    port: u32,
    context: *mut c_void,
    callback: Option<XTaskQueueCallback>,
) -> HResult {
    // SAFETY: Delegates directly with zero delay.
    unsafe { XTaskQueueSubmitDelayedCallback(queue, port, 0, context, callback) }
}

/// `xgameruntime!XTaskQueueSubmitDelayedCallback` (`extern "win64"`).
///
/// # Safety
/// `callback` (when `Some`) must be a valid `extern "win64"` function pointer compatible with `context`.
pub unsafe extern "win64" fn XTaskQueueSubmitDelayedCallback(
    queue: usize,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<XTaskQueueCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(cb) = callback else {
            return E_INVALIDARG;
        };
        with_active_host(E_HANDLE, |host| {
            let Some(q) = host.task_queues.lock().get(queue) else {
                return E_HANDLE;
            };
            let Some(p) = q.port(port) else {
                return E_INVALIDARG;
            };
            if p.terminated.load(Ordering::Acquire) {
                return E_ABORT;
            }
            if p.mode == XTASK_QUEUE_DISPATCH_IMMEDIATE {
                if delay_ms == 0 {
                    p.invoke_immediate(cb, context);
                    return S_OK;
                }
                if let Err(hr) = p.ensure_delay_worker(q.host_weak.clone()) {
                    return hr;
                }
            }
            let due = Instant::now() + Duration::from_millis(u64::from(delay_ms));
            let hr = p.push(QueuedItem {
                due,
                context: context as usize,
                callback: cb,
            });
            if hr == S_OK {
                p.notify_monitors(queue, port);
            }
            hr
        })
    })
}

/// `xgameruntime!XTaskQueueDispatch` (`extern "win64"`): dispatches at most one callback from
/// a `Manual` port within `timeout_in_ms`, returning `1` if a callback ran or `0` otherwise.
pub extern "win64" fn XTaskQueueDispatch(queue: usize, port: u32, timeout_in_ms: u32) -> u8 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            let Some(q) = host.task_queues.lock().get(queue) else {
                return 0;
            };
            let Some(p) = q.port(port) else {
                return 0;
            };
            u8::from(p.dispatch_one(timeout_in_ms))
        })
    })
}

/// `xgameruntime!XTaskQueueTerminate` (`extern "win64"`).
///
/// # Safety
/// `callback` (when `Some`) must be a valid `extern "win64"` function pointer compatible with `context`.
pub unsafe extern "win64" fn XTaskQueueTerminate(
    queue: usize,
    wait: u8,
    context: *mut c_void,
    callback: Option<XTaskQueueTerminatedCallback>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        with_active_host(E_HANDLE, |host| {
            let Some(q) = host.task_queues.lock().get(queue) else {
                return E_HANDLE;
            };
            q.terminate(wait != 0, context, callback)
        })
    })
}

// ============================================================================
// XUser (Offline-Only Local User, Zero Xbox Live)
// ============================================================================

const ASYNC_USER_MAGIC: u64 = 0x4C45_4F4E_5553_4552; // "LEONUSER"

unsafe extern "win64" fn xuser_completion_trampoline(context: *mut c_void, _canceled: u8) {
    let block_ptr = context.cast::<XAsyncBlock>();
    // SAFETY: `XUserAddAsync` submitted a valid `*mut XAsyncBlock` as context.
    if let Some(block) = (unsafe { checked_ref(block_ptr) })
        && let Some(cb) = block.callback
    {
        // SAFETY: Guest provided a valid `XAsyncCompletionRoutine`.
        unsafe { cb(block_ptr) };
    }
}

/// `xgameruntime!XUserAddAsync` (`extern "win64"`): adds the single offline local user
/// immediately with zero online / Xbox Live activity.
///
/// # Safety
/// `async_block` must point to a valid writable [`XAsyncBlock`].
pub unsafe extern "win64" fn XUserAddAsync(_options: u32, async_block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // Scope `&mut XAsyncBlock` strictly before invoking any queue submission or callback so
        // no active Rust mutable reference aliases `async_block` during the callback.
        let (queue, callback) = {
            // SAFETY: Validated non-null and aligned.
            let Some(block) = (unsafe { checked_mut(async_block) }) else {
                return E_INVALIDARG;
            };
            block.internal[0] = ASYNC_USER_MAGIC as usize;
            block.internal[1] = OFFLINE_LOCAL_USER_HANDLE;
            block.internal[2] = size_of::<usize>();
            block.internal[3] = 0;
            (block.queue, block.callback)
        };

        if queue != 0 {
            // SAFETY: Submitting our internal `extern "win64"` completion trampoline.
            let hr = unsafe {
                XTaskQueueSubmitCallback(
                    queue,
                    XTASK_QUEUE_PORT_COMPLETION,
                    async_block.cast::<c_void>(),
                    Some(xuser_completion_trampoline),
                )
            };
            if hr != S_OK {
                // SAFETY: Submission failed synchronously; clear magic so `XUserAddResult`
                // does not treat the aborted block as completed.
                if let Some(block) = unsafe { checked_mut(async_block) } {
                    block.internal[0] = 0;
                }
            }
            return hr;
        }
        if let Some(cb) = callback {
            // SAFETY: Guest supplied a valid completion callback; `&mut XAsyncBlock` already dropped.
            unsafe { cb(async_block) };
        }
        S_OK
    })
}

/// `xgameruntime!XUserAddResult` (`extern "win64"`): retrieves the offline local user handle
/// produced by [`XUserAddAsync`].
///
/// # Safety
/// `async_block` and `new_user` must be valid aligned pointers.
pub unsafe extern "win64" fn XUserAddResult(
    async_block: *mut XAsyncBlock,
    new_user: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(block) = (unsafe { checked_ref(async_block) }) else {
            return E_INVALIDARG;
        };
        if new_user.is_null() || !new_user.is_aligned() {
            return E_POINTER;
        }
        let magic = block.internal[0] as u64;
        if magic != ASYNC_USER_MAGIC {
            return E_PENDING;
        }
        let handle = block.internal[1];
        // SAFETY: `new_user` verified non-null and aligned above.
        unsafe { checked_write(new_user, handle) };
        S_OK
    })
}

/// `xgameruntime!XUserGetGamertag` (`extern "win64"`).
///
/// # Safety
/// `gamertag` must point to `gamertag_size` writable bytes; `gamertag_used` may be null or writable.
pub unsafe extern "win64" fn XUserGetGamertag(
    user: usize,
    component: u32,
    gamertag_size: usize,
    gamertag: *mut u8,
    gamertag_used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if user != OFFLINE_LOCAL_USER_HANDLE {
            return E_HANDLE;
        }
        let text = match component {
            XUSER_GAMERTAG_MODERN_SUFFIX => "",
            XUSER_GAMERTAG_CLASSIC | XUSER_GAMERTAG_MODERN | XUSER_GAMERTAG_UNIQUE_MODERN => {
                OFFLINE_GAMERTAG
            }
            _ => return E_INVALIDARG,
        };
        let bytes = text.as_bytes();
        let needed = bytes.len() + 1;
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(gamertag_used, needed) };
        if gamertag_size < needed {
            return HRESULT_INSUFFICIENT_BUFFER;
        }
        // SAFETY: Validated non-null and bounded.
        let Some(dst) = (unsafe { checked_slice_mut(gamertag, gamertag_size) }) else {
            return E_INVALIDARG;
        };
        dst[..bytes.len()].copy_from_slice(bytes);
        dst[bytes.len()] = 0;
        S_OK
    })
}

/// `xgameruntime!XUserGetLocalId` (`extern "win64"`).
///
/// # Safety
/// `user_local_id` must be a valid 8-byte aligned writable `*mut u64`.
pub unsafe extern "win64" fn XUserGetLocalId(user: usize, user_local_id: *mut u64) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if user != OFFLINE_LOCAL_USER_HANDLE {
            return E_HANDLE;
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(user_local_id, OFFLINE_LOCAL_USER_ID) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

/// `xgameruntime!XUserCloseHandle` (`extern "win64"`).
pub extern "win64" fn XUserCloseHandle(_user: usize) {
    hle_ffi_guard((), || {});
}

// ============================================================================
// XSystem & XGameRuntime Lifecycle
// ============================================================================

/// `xgameruntime!XSystemGetDeviceType` (`extern "win64"`): returns configured Xbox Series X (`7`)
/// or Xbox Series S (`6`) from [`crate::host_state::HleHostState`].
pub extern "win64" fn XSystemGetDeviceType() -> u32 {
    hle_ffi_guard(ConsoleDeviceType::XboxSeriesX as u32, || {
        with_active_host(ConsoleDeviceType::XboxSeriesX as u32, |host| {
            host.console_device_type() as u32
        })
    })
}

/// `xgameruntime!XSystemGetAnalyticsInfo` (`extern "win64"`): writes the 144-byte
/// [`XSystemAnalyticsInfo`] struct to the hidden Win64 return-value buffer `out` and returns `out`.
///
/// # Safety
/// `out` must point to a valid writable [`XSystemAnalyticsInfo`].
pub unsafe extern "win64" fn XSystemGetAnalyticsInfo(
    out: *mut XSystemAnalyticsInfo,
) -> *mut XSystemAnalyticsInfo {
    hle_ffi_guard(out, || {
        let dev = with_active_host(ConsoleDeviceType::XboxSeriesX, |host| {
            host.console_device_type()
        });
        let os = XVersion {
            major: 10,
            minor: 0,
            build: 22000,
            revision: 0,
        };
        let mut family = [0u8; 64];
        family[..4].copy_from_slice(b"Xbox");
        let mut form = [0u8; 64];
        let form_bytes = dev.form_name().as_bytes();
        form[..form_bytes.len()].copy_from_slice(form_bytes);
        let info = XSystemAnalyticsInfo {
            os_version: os,
            hosting_os_version: os,
            family,
            form,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(out, info) };
        out
    })
}

/// `xgameruntime!XGameRuntimeInitialize` (`extern "win64"`): returns `S_OK` (`0`).
pub extern "win64" fn XGameRuntimeInitialize() -> HResult {
    hle_ffi_guard(S_OK, || S_OK)
}

/// `xgameruntime!XGameRuntimeUninitialize` (`extern "win64"`): clean no-op shutdown.
pub extern "win64" fn XGameRuntimeUninitialize() {
    hle_ffi_guard((), || {});
}

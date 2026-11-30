//! `XThreadingImpl` (`073b7dcb-1fcf-4030-94be-e3c9eb623428`): 31-slot COM vtable serving
//! `XAsync*`, `XTaskQueue*`, and `XThread*` (`extern "win64"`), bridged to [`crate::xgameruntime`]
//! and [`crate::xtaskqueue`].

use std::cell::Cell;
use std::ffi::c_void;
use std::sync::Arc;

use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{E_HANDLE, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::xgameruntime::{
    XAsyncBlock, XTaskQueueCallback, XTaskQueueCloseHandle, XTaskQueueCreate, XTaskQueueDispatch,
    XTaskQueueDuplicateHandle, XTaskQueueSubmitDelayedCallback, XTaskQueueTerminate,
    XTaskQueueTerminatedCallback,
};
use crate::xgameruntime_api::xasync::{
    OP_BEGIN, OP_DO_WORK, get_process_task_queue_impl, xasync_begin, xasync_cancel,
    xasync_complete, xasync_get_status, xasync_schedule,
};
use crate::xgameruntime_api::{
    RuntimeBinding, RuntimeObject, RuntimeVtable, missing_slot, runtime_add_ref,
    runtime_query_interface, runtime_release,
};
use crate::xtaskqueue::{TaskQueueObject, XTaskQueueMonitorCallback};

pub(crate) use crate::xgameruntime_api::xasync::{
    XAsyncProvider, XAsyncProviderData, XAsyncWork, finish_async, finish_async_bytes,
    get_async_typed_result, xasync_get_result, xasync_get_result_size,
};

/// `XThreadingImpl` class/interface GUID (`073b7dcb-1fcf-4030-94be-e3c9eb623428`).
pub const CLSID_XTHREADING: Guid = Guid::new(
    0x073b_7dcb,
    0x1fcf,
    0x4030,
    [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
);

thread_local! {
    static TIME_SENSITIVE: Cell<bool> = const { Cell::new(false) };
}

// ---- XThreadingImpl 31-slot COM vtable methods -----------------------------

type This = *const RuntimeObject;

unsafe extern "win64" fn m_get_status(_: This, b: *mut XAsyncBlock, wait: u8) -> HResult {
    hle_ffi_guard(E_FAIL, || xasync_get_status(b, wait != 0))
}
unsafe extern "win64" fn m_get_result_size(_: This, b: *mut XAsyncBlock, out: *mut usize) -> HResult {
    hle_ffi_guard(E_FAIL, || xasync_get_result_size(b, out))
}
unsafe extern "win64" fn m_cancel(_: This, b: *mut XAsyncBlock) {
    hle_ffi_guard((), || xasync_cancel(b));
}

unsafe extern "win64" fn run_work_provider(op: u32, data: *const XAsyncProviderData) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if data.is_null() || !data.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Passed by `AsyncCall::invoke`.
        let d = unsafe { &*data };
        match op {
            OP_BEGIN => xasync_schedule(d.block, 0),
            OP_DO_WORK => {
                // SAFETY: `d.context` stores the `XAsyncWork` pointer passed to `m_run`.
                let work: XAsyncWork = unsafe { std::mem::transmute(d.context) };
                // SAFETY: Guest provided a valid `extern "win64"` work function.
                unsafe { work(d.block) }
            }
            _ => S_OK,
        }
    })
}

unsafe extern "win64" fn m_run(_: This, b: *mut XAsyncBlock, work: Option<XAsyncWork>) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(w) = work else {
            return E_INVALIDARG;
        };
        xasync_begin(
            b,
            w as *mut c_void,
            m_run as *const () as *const c_void,
            Some(run_work_provider),
        )
    })
}

unsafe extern "win64" fn m_begin(
    _: This,
    b: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _name: *const u8,
    provider: Option<XAsyncProvider>,
) -> HResult {
    hle_ffi_guard(E_FAIL, || xasync_begin(b, context, identity, provider))
}

unsafe extern "win64" fn m_schedule(_: This, b: *mut XAsyncBlock, delay_ms: u32) -> HResult {
    hle_ffi_guard(E_FAIL, || xasync_schedule(b, delay_ms))
}

unsafe extern "win64" fn m_complete(_: This, b: *mut XAsyncBlock, hr: HResult, size: usize) {
    hle_ffi_guard((), || xasync_complete(b, hr, size));
}

unsafe extern "win64" fn m_get_result(
    _: This,
    b: *mut XAsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || xasync_get_result(b, identity, size, buffer, used))
}

unsafe extern "win64" fn m_create(
    _: This,
    work_mode: u32,
    comp_mode: u32,
    out: *mut usize,
) -> HResult {
    // SAFETY: Delegates directly to `XTaskQueueCreate` which validates `out`.
    unsafe { XTaskQueueCreate(work_mode, comp_mode, out) }
}

unsafe extern "win64" fn m_create_composite(
    _: This,
    work_port: usize,
    comp_port: usize,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        with_active_host(E_HANDLE, |host| {
            let mut tbl = host.task_queues.lock();
            let (Some(w), Some(c)) = (tbl.get_port(work_port), tbl.get_port(comp_port)) else {
                return E_HANDLE;
            };
            let obj = TaskQueueObject::create_composite(w, c, Arc::downgrade(host));
            let h = tbl.insert(obj);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(h) };
            S_OK
        })
    })
}

unsafe extern "win64" fn m_get_port(
    _: This,
    queue: usize,
    port: u32,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        with_active_host(E_HANDLE, |host| {
            let mut tbl = host.task_queues.lock();
            let Some(q) = tbl.get(queue) else {
                return E_HANDLE;
            };
            let Some(p) = q.port(port).cloned() else {
                return E_INVALIDARG;
            };
            let h = tbl.insert_port(p);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(h) };
            S_OK
        })
    })
}

unsafe extern "win64" fn m_duplicate(_: This, q: usize, out: *mut usize) -> HResult {
    // SAFETY: Delegates to `XTaskQueueDuplicateHandle`.
    unsafe { XTaskQueueDuplicateHandle(q, out) }
}

unsafe extern "win64" fn m_dispatch(_: This, q: usize, port: u32, timeout_ms: u32) -> u8 {
    XTaskQueueDispatch(q, port, timeout_ms)
}

unsafe extern "win64" fn m_close(_: This, q: usize) {
    XTaskQueueCloseHandle(q);
}

unsafe extern "win64" fn m_submit(
    _: This,
    q: usize,
    port: u32,
    ctx: *mut c_void,
    cb: Option<XTaskQueueCallback>,
) -> HResult {
    // SAFETY: Delegates to `XTaskQueueSubmitDelayedCallback`.
    unsafe { XTaskQueueSubmitDelayedCallback(q, port, 0, ctx, cb) }
}

unsafe extern "win64" fn m_submit_delayed(
    _: This,
    q: usize,
    port: u32,
    delay_ms: u32,
    ctx: *mut c_void,
    cb: Option<XTaskQueueCallback>,
) -> HResult {
    // SAFETY: Delegates to `XTaskQueueSubmitDelayedCallback`.
    unsafe { XTaskQueueSubmitDelayedCallback(q, port, delay_ms, ctx, cb) }
}

unsafe extern "win64" fn m_terminate(
    _: This,
    q: usize,
    wait: u8,
    ctx: *mut c_void,
    cb: Option<XTaskQueueTerminatedCallback>,
) -> HResult {
    // SAFETY: Delegates to `XTaskQueueTerminate`.
    unsafe { XTaskQueueTerminate(q, wait, ctx, cb) }
}

unsafe extern "win64" fn m_register_monitor(
    _: This,
    q: usize,
    ctx: *mut c_void,
    cb: Option<XTaskQueueMonitorCallback>,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let Some(callback) = cb else {
            return E_INVALIDARG;
        };
        if out_token.is_null() || !out_token.is_aligned() {
            return E_POINTER;
        }
        with_active_host(E_HANDLE, |host| {
            let mut tbl = host.task_queues.lock();
            let Some(obj) = tbl.get(q) else {
                return E_HANDLE;
            };
            let tok = tbl.alloc_monitor_token();
            obj.work.add_monitor(tok, ctx, callback);
            obj.completion.add_monitor(tok, ctx, callback);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out_token.write(tok) };
            S_OK
        })
    })
}

unsafe extern "win64" fn m_unregister_monitor(_: This, q: usize, token: u64) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            if let Some(obj) = host.task_queues.lock().get(q) {
                obj.work.remove_monitor(token);
                obj.completion.remove_monitor(token);
            }
        });
    });
}

unsafe extern "win64" fn m_get_process_queue(_: This, out: *mut usize) -> u8 {
    hle_ffi_guard(0, || get_process_task_queue_impl(out))
}

unsafe extern "win64" fn m_set_process_queue(_: This, q: usize) {
    hle_ffi_guard((), || {
        with_active_host((), |host| {
            let mut tbl = host.task_queues.lock();
            let obj = if q == 0 { None } else { tbl.get(q) };
            tbl.set_process_queue(obj);
        });
    });
}

unsafe extern "win64" fn m_is_time_sensitive(_: This) -> u8 {
    u8::from(TIME_SENSITIVE.with(Cell::get))
}

unsafe extern "win64" fn m_set_time_sensitive(_: This, sensitive: u8) -> HResult {
    TIME_SENSITIVE.with(|c| c.set(sensitive != 0));
    S_OK
}

unsafe extern "win64" fn m_assert_not_time_sensitive(_: This) {}

static THREADING_VTABLE: RuntimeVtable<31> = RuntimeVtable([
    runtime_query_interface as *const (),      // 0: QueryInterface
    runtime_add_ref as *const (),              // 1: AddRef
    runtime_release as *const (),              // 2: Release
    m_get_status as *const (),                 // 3: XAsyncGetStatus
    m_get_result_size as *const (),            // 4: XAsyncGetResultSize
    m_cancel as *const (),                     // 5: XAsyncCancel
    m_run as *const (),                        // 6: XAsyncRun
    m_begin as *const (),                      // 7: XAsyncBegin
    missing_slot::<8> as *const (),            // 8: XAsyncBeginAlloc
    m_schedule as *const (),                   // 9: XAsyncSchedule
    m_complete as *const (),                   // 10: XAsyncComplete
    m_get_result as *const (),                 // 11: XAsyncGetResult
    m_create as *const (),                     // 12: XTaskQueueCreate
    m_create_composite as *const (),           // 13: XTaskQueueCreateComposite
    m_get_port as *const (),                   // 14: XTaskQueueGetPort
    m_duplicate as *const (),                  // 15: XTaskQueueDuplicateHandle
    m_dispatch as *const (),                   // 16: XTaskQueueDispatch
    m_close as *const (),                      // 17: XTaskQueueCloseHandle
    m_submit as *const (),                     // 18: XTaskQueueSubmitCallback
    m_submit_delayed as *const (),             // 19: XTaskQueueSubmitDelayedCallback
    missing_slot::<20> as *const (),           // 20: XTaskQueueRegisterWaiter
    missing_slot::<21> as *const (),           // 21: XTaskQueueUnregisterWaiter
    m_terminate as *const (),                  // 22: XTaskQueueTerminate
    m_register_monitor as *const (),           // 23: XTaskQueueRegisterMonitor
    m_unregister_monitor as *const (),         // 24: XTaskQueueUnregisterMonitor
    m_get_process_queue as *const (),          // 25: XTaskQueueGetCurrentProcessTaskQueue
    m_set_process_queue as *const (),          // 26: XTaskQueueSetCurrentProcessTaskQueue
    m_is_time_sensitive as *const (),          // 27: XThreadIsTimeSensitive
    m_set_time_sensitive as *const (),         // 28: XThreadSetTimeSensitive
    m_assert_not_time_sensitive as *const (),  // 29: XThreadAssertNotTimeSensitive
    missing_slot::<30> as *const (),           // 30: reserved
]);

pub static THREADING_OBJECT: RuntimeObject =
    RuntimeObject::new("threading", CLSID_XTHREADING, &[], &THREADING_VTABLE);

pub const BINDINGS: &[RuntimeBinding] = &[(CLSID_XTHREADING, CLSID_XTHREADING, &THREADING_OBJECT)];

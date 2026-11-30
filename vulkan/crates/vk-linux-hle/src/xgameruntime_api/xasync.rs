//! `XAsync*` state machine and typed-result helpers backing [`super::threading`] and all
//! offline async runtime classes (`extern "win64"`).

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use parking_lot::{Condvar, Mutex};
use rustc_hash::FxHashMap;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, HResult, S_OK};

use crate::abi::{checked_write, hle_ffi_guard};
use crate::host_state::with_active_host;
use crate::xgameruntime::{
    E_ABORT, E_PENDING, HRESULT_INSUFFICIENT_BUFFER, XAsyncBlock, XTaskQueueCloseHandle,
    XTaskQueueSubmitDelayedCallback, XTASK_QUEUE_PORT_COMPLETION, XTASK_QUEUE_PORT_WORK,
};

pub(crate) const OP_BEGIN: u32 = 0;
pub(crate) const OP_DO_WORK: u32 = 1;
pub(crate) const OP_GET_RESULT: u32 = 2;
pub(crate) const OP_CANCEL: u32 = 3;
pub(crate) const OP_CLEANUP: u32 = 4;

const ASYNC_MAGIC: usize = 0x4C45_4F4E_4153_594E;

/// `XAsyncProviderData` passed to `XAsyncProvider` callbacks.
#[repr(C)]
pub struct XAsyncProviderData {
    pub block: *mut XAsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

/// Guest `XAsyncProvider` callback (`extern "win64"`).
pub type XAsyncProvider =
    unsafe extern "win64" fn(op: u32, data: *const XAsyncProviderData) -> HResult;

/// Guest `XAsyncWork` callback for `XAsyncRun` (`extern "win64"`).
pub type XAsyncWork = unsafe extern "win64" fn(block: *mut XAsyncBlock) -> HResult;

struct AsyncCall {
    provider: XAsyncProvider,
    context: usize,
    identity: usize,
    done: Mutex<bool>,
    finished: Condvar,
}

impl AsyncCall {
    fn invoke(&self, op: u32, block: *mut XAsyncBlock, size: usize, buffer: *mut c_void) -> HResult {
        let data = XAsyncProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        // SAFETY: `self.provider` is a valid `extern "win64"` callback supplied to `xasync_begin`.
        unsafe { (self.provider)(op, &data) }
    }
}

static ASYNC_CALLS: LazyLock<Mutex<FxHashMap<usize, Arc<AsyncCall>>>> =
    LazyLock::new(|| Mutex::new(FxHashMap::default()));

#[inline]
fn load_block_word(block: *mut XAsyncBlock, index: usize) -> usize {
    // SAFETY: Caller guarantees `block` is non-null, aligned, and `index < 4`.
    unsafe {
        let slot = ptr::addr_of!((*block).internal)
            .cast::<AtomicUsize>()
            .add(index);
        (*slot).load(Ordering::Acquire)
    }
}

#[inline]
fn store_block_word(block: *mut XAsyncBlock, index: usize, value: usize) {
    // SAFETY: Caller guarantees `block` is non-null, aligned, and `index < 4`.
    unsafe {
        let slot = ptr::addr_of_mut!((*block).internal)
            .cast::<AtomicUsize>()
            .add(index);
        (*slot).store(value, Ordering::Release);
    }
}

fn block_status(block: *mut XAsyncBlock) -> HResult {
    load_block_word(block, 1) as u32 as i32
}

fn block_zeroed(block: *mut XAsyncBlock) -> bool {
    // SAFETY: Caller guarantees `block` is non-null and aligned.
    unsafe { ptr::addr_of!((*block).internal).read_volatile() == [0usize; 4] }
}

fn current_call(block: *mut XAsyncBlock) -> Option<Arc<AsyncCall>> {
    ASYNC_CALLS.lock().get(&(block as usize)).cloned()
}

fn is_same_call(call: &Arc<AsyncCall>, block: *mut XAsyncBlock) -> bool {
    ASYNC_CALLS
        .lock()
        .get(&(block as usize))
        .is_some_and(|cur| Arc::ptr_eq(cur, call))
}

fn release_call(block: *mut XAsyncBlock) {
    let removed = ASYNC_CALLS.lock().remove(&(block as usize));
    if let Some(call) = removed {
        let _ = call.invoke(OP_CLEANUP, block, 0, ptr::null_mut());
    }
}

pub(crate) fn get_process_task_queue_impl(out: *mut usize) -> u8 {
    if out.is_null() || !out.is_aligned() {
        return 0;
    }
    with_active_host(0, |host| {
        let mut tbl = host.task_queues.lock();
        let Some(q) = tbl.get_or_init_process_queue(Arc::downgrade(host)) else {
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(0) };
            return 0;
        };
        let handle = tbl.insert(q);
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(handle) };
        1
    })
}

fn resolve_queue_for_async(queue_handle: usize) -> Option<usize> {
    if queue_handle != 0 {
        return Some(queue_handle);
    }
    let mut handle = 0usize;
    if get_process_task_queue_impl(&mut handle) != 0 && handle != 0 {
        Some(handle)
    } else {
        None
    }
}

unsafe extern "win64" fn completion_trampoline(context: *mut c_void, _canceled: u8) {
    hle_ffi_guard((), || {
        let block = context.cast::<XAsyncBlock>();
        if block.is_null() {
            return;
        }
        // SAFETY: `block` stays live until its completion routine returns.
        if let Some(cb) = unsafe { (*block).callback } {
            // SAFETY: Guest provided a valid `extern "win64"` completion routine.
            unsafe { cb(block) };
        }
    });
}

fn complete_call(call: &AsyncCall, block: *mut XAsyncBlock, result: HResult, required_size: usize) {
    if result == E_PENDING {
        return;
    }
    let mut done = call.done.lock();
    if *done {
        return;
    }
    // SAFETY: `block` is live while in-flight; read queue and callback BEFORE publishing status.
    let (queue_handle, routine) = unsafe { ((*block).queue, (*block).callback) };
    if result < 0 || required_size == 0 {
        release_call(block);
    }
    store_block_word(block, 2, required_size);
    store_block_word(block, 1, result as u32 as usize);
    *done = true;
    call.finished.notify_all();
    drop(done);

    if let Some(cb) = routine {
        let mut submitted = false;
        if let Some(qh) = resolve_queue_for_async(queue_handle) {
            // SAFETY: `completion_trampoline` is a valid `extern "win64"` callback.
            submitted = unsafe {
                XTaskQueueSubmitDelayedCallback(
                    qh,
                    XTASK_QUEUE_PORT_COMPLETION,
                    0,
                    block.cast(),
                    Some(completion_trampoline),
                )
            } == S_OK;
            if queue_handle == 0 {
                XTaskQueueCloseHandle(qh);
            }
        }
        if !submitted {
            // SAFETY: No queue available; invoke guest completion callback directly.
            unsafe { cb(block) };
        }
    }
}

/// Begins an `XAsync` operation backed by `provider`.
pub(crate) fn xasync_begin(
    block: *mut XAsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    provider: Option<XAsyncProvider>,
) -> HResult {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() || !block.is_aligned() {
        return E_INVALIDARG;
    }
    if let Some(prev) = current_call(block) {
        let over = *prev.done.lock();
        if !(over && block_zeroed(block)) {
            return E_INVALIDARG;
        }
        release_call(block);
    }
    store_block_word(block, 0, ASYNC_MAGIC);
    store_block_word(block, 1, E_PENDING as u32 as usize);
    store_block_word(block, 2, 0);
    store_block_word(block, 3, identity as usize);
    let call = Arc::new(AsyncCall {
        provider,
        context: context as usize,
        identity: identity as usize,
        done: Mutex::new(false),
        finished: Condvar::new(),
    });
    ASYNC_CALLS.lock().insert(block as usize, Arc::clone(&call));
    let hr = call.invoke(OP_BEGIN, block, 0, ptr::null_mut());
    if hr < 0 {
        complete_call(&call, block, hr, 0);
        return hr;
    }
    S_OK
}

struct ScheduledWork {
    call: Arc<AsyncCall>,
    block: *mut XAsyncBlock,
}

unsafe extern "win64" fn scheduled_work_trampoline(context: *mut c_void, canceled: u8) {
    hle_ffi_guard((), || {
        if context.is_null() {
            return;
        }
        // SAFETY: Boxed in `xasync_schedule` and executed exactly once.
        let work = unsafe { Box::from_raw(context.cast::<ScheduledWork>()) };
        if !is_same_call(&work.call, work.block) {
            return;
        }
        let hr = if canceled != 0 {
            E_ABORT
        } else {
            work.call.invoke(OP_DO_WORK, work.block, 0, ptr::null_mut())
        };
        complete_call(&work.call, work.block, hr, 0);
    });
}

pub(crate) fn xasync_schedule(block: *mut XAsyncBlock, delay_ms: u32) -> HResult {
    if block.is_null() || !block.is_aligned() {
        return E_INVALIDARG;
    }
    let Some(call) = current_call(block) else {
        return E_INVALIDARG;
    };
    // SAFETY: `block` is live and aligned.
    let raw_queue = unsafe { (*block).queue };
    let Some(qh) = resolve_queue_for_async(raw_queue) else {
        return E_INVALIDARG;
    };
    let boxed = Box::into_raw(Box::new(ScheduledWork { call, block }));
    // SAFETY: `scheduled_work_trampoline` is a valid `extern "win64"` callback.
    let hr = unsafe {
        XTaskQueueSubmitDelayedCallback(
            qh,
            XTASK_QUEUE_PORT_WORK,
            delay_ms,
            boxed.cast(),
            Some(scheduled_work_trampoline),
        )
    };
    if raw_queue == 0 {
        XTaskQueueCloseHandle(qh);
    }
    if hr < 0 {
        // SAFETY: Submission failed, so the callback will never run; reclaim box.
        drop(unsafe { Box::from_raw(boxed) });
    }
    hr
}

pub(crate) fn xasync_complete(block: *mut XAsyncBlock, result: HResult, required_size: usize) {
    if block.is_null() || !block.is_aligned() {
        return;
    }
    if let Some(call) = current_call(block) {
        complete_call(&call, block, result, required_size);
    }
}

pub(crate) fn xasync_get_status(block: *mut XAsyncBlock, wait: bool) -> HResult {
    if block.is_null() || !block.is_aligned() {
        return E_INVALIDARG;
    }
    if wait && let Some(call) = current_call(block) {
        let mut done = call.done.lock();
        while !*done {
            call.finished.wait(&mut done);
        }
    }
    block_status(block)
}

pub(crate) fn xasync_get_result_size(block: *mut XAsyncBlock, out: *mut usize) -> HResult {
    if block.is_null() || !block.is_aligned() || out.is_null() || !out.is_aligned() {
        return E_INVALIDARG;
    }
    if load_block_word(block, 0) != ASYNC_MAGIC {
        return E_INVALIDARG;
    }
    let hr = block_status(block);
    if hr >= 0 {
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(load_block_word(block, 2)) };
    }
    hr
}

pub(crate) fn xasync_get_result(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HResult {
    if block.is_null() || !block.is_aligned() {
        return E_INVALIDARG;
    }
    if load_block_word(block, 0) != ASYNC_MAGIC {
        return E_INVALIDARG;
    }
    if load_block_word(block, 3) != identity as usize {
        return E_INVALIDARG;
    }
    let hr = block_status(block);
    if hr < 0 {
        return hr;
    }
    let needed = load_block_word(block, 2);
    if needed == 0 {
        if !used.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(used, 0) };
        }
        return hr;
    }
    if buffer.is_null() || buffer_size < needed {
        return HRESULT_INSUFFICIENT_BUFFER;
    }
    let Some(call) = current_call(block) else {
        return E_INVALIDARG;
    };
    if call.identity != identity as usize {
        return E_INVALIDARG;
    }
    let res_hr = call.invoke(OP_GET_RESULT, block, buffer_size, buffer);
    if res_hr >= 0 {
        if !used.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(used, needed) };
        }
        release_call(block);
    }
    res_hr
}

pub(crate) fn xasync_cancel(block: *mut XAsyncBlock) {
    if block.is_null() || !block.is_aligned() {
        return;
    }
    if let Some(call) = current_call(block) {
        let _ = call.invoke(OP_CANCEL, block, 0, ptr::null_mut());
        complete_call(&call, block, E_ABORT, 0);
    }
}

/// Completes an async block immediately with a status code and zero payload bytes.
pub(crate) fn finish_async(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    hr: HResult,
) -> HResult {
    finish_async_bytes(block, identity, if hr < 0 { Err(hr) } else { Ok(Vec::new()) })
}

struct FinishedPayload {
    result: Result<Vec<u8>, HResult>,
}

unsafe extern "win64" fn finished_payload_provider(
    op: u32,
    data: *const XAsyncProviderData,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if data.is_null() || !data.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: Passed by `AsyncCall::invoke`.
        let d = unsafe { &*data };
        let payload_ptr = d.context.cast::<FinishedPayload>();
        match op {
            OP_BEGIN => {
                // Compute `(hr, len)` and end the `&FinishedPayload` borrow BEFORE calling
                // `xasync_complete`, which synchronously invokes `OP_CLEANUP` (`Box::from_raw`)
                // whenever `len == 0` or `hr < 0`.
                let (hr, len) = {
                    // SAFETY: Valid `Box` created in `finish_async_bytes`.
                    let payload = unsafe { &*payload_ptr };
                    match &payload.result {
                        Ok(bytes) => (S_OK, bytes.len()),
                        Err(hr) => (*hr, 0),
                    }
                };
                xasync_complete(d.block, hr, len);
                S_OK
            }
            OP_GET_RESULT => {
                // SAFETY: Valid `Box` created in `finish_async_bytes`.
                let payload = unsafe { &*payload_ptr };
                match &payload.result {
                    Ok(bytes) => {
                        if d.buffer.is_null() || d.buffer_size < bytes.len() {
                            return HRESULT_INSUFFICIENT_BUFFER;
                        }
                        // SAFETY: Caller supplies `d.buffer` of at least `bytes.len()` bytes.
                        unsafe {
                            ptr::copy_nonoverlapping(
                                bytes.as_ptr(),
                                d.buffer.cast::<u8>(),
                                bytes.len(),
                            );
                        }
                        S_OK
                    }
                    Err(hr) => *hr,
                }
            }
            OP_CLEANUP => {
                if !payload_ptr.is_null() {
                    // SAFETY: Reclaimed once on `OP_CLEANUP`.
                    drop(unsafe { Box::from_raw(payload_ptr) });
                }
                S_OK
            }
            _ => S_OK,
        }
    })
}

/// Completes an async block immediately with an optional byte payload (retrieved via `xasync_get_result`).
pub(crate) fn finish_async_bytes(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HResult>,
) -> HResult {
    let boxed = Box::into_raw(Box::new(FinishedPayload { result }));
    let hr = xasync_begin(block, boxed.cast(), identity, Some(finished_payload_provider));
    if hr < 0 {
        // SAFETY: `xasync_begin` rejected the call before registering `OP_CLEANUP`.
        drop(unsafe { Box::from_raw(boxed) });
    }
    hr
}

/// Copies a fixed-size `Copy` result out of an async block completed by [`finish_async_bytes`].
pub(crate) fn get_async_typed_result<T: Copy>(
    block: *mut XAsyncBlock,
    identity: *const c_void,
    out: *mut T,
) -> HResult {
    if out.is_null() || !out.is_aligned() {
        return E_INVALIDARG;
    }
    let mut tmp = std::mem::MaybeUninit::<T>::uninit();
    let mut used = 0usize;
    let hr = xasync_get_result(
        block,
        identity,
        std::mem::size_of::<T>(),
        tmp.as_mut_ptr().cast(),
        &mut used,
    );
    if hr < 0 {
        return hr;
    }
    if used != std::mem::size_of::<T>() {
        return E_INVALIDARG;
    }
    // SAFETY: `xasync_get_result` succeeded and initialized all `size_of::<T>()` bytes (`used == size_of::<T>()`).
    unsafe { out.write(tmp.assume_init()) };
    hr
}

//! `IDStorageQueueX` / `IDStorageQueueX1` / `IDStorageQueueX2` COM vtable, worker thread,
//! and request execution engine (uncompressed, ZLIB, BCPack, ZLIB+BCPack, `FenceX` & event
//! signaling) for [`crate::dstorage`].

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};
use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, Guid, HResult, RawVtable, S_OK, VtableSlot,
    com_add_ref, com_query_interface, com_release,
};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_ascii_z};
use crate::dstorage::{DStorageStatusArrayShared, DStorageStatusArrayXObject, RetainedFence};
use crate::dstorage_abi::*;
use crate::dstorage_worker::{CapturedRequest, WorkerScratch, execute_request};
use crate::host_state::{HandleEntry, HleHostState};
use crate::xbox_shims_dispatch::dstorage_ext::{
    ExtendedDStorageRequest, execute_extended_request,
};

/// Vtable type for `IDStorageQueueX` / `X1` / `X2` (14 slots).
pub type DStorageQueueVtable = RawVtable<14>;
/// COM object for `IDStorageQueueX`.
pub type DStorageQueueXObject = ComObject<DStorageQueueVtable, DStorageQueueInner>;

/// Minimum BC block count above which a registered [`GpuBcpackHook`] is invoked before falling
/// back to parallel CPU `bcpack` decoding.
pub const GPU_BCPACK_MIN_BLOCKS: usize = 64;

/// Per-`HleHostState` GPU Async-Compute BCPack decompression hook.
///
/// Arguments: `(bc_mode, compressed_src, destination_out)`.
/// - Return `Some(Ok(()))` when GPU Async-Compute decompressed the full stream into `destination_out`.
/// - Return `Some(Err(hr))` to propagate a fatal decompression error without CPU retry.
/// - Return `None` to fall back cleanly to parallel CPU `bcpack` decompression.
pub type GpuBcpackHook =
    Arc<dyn Fn(u8, &[u8], &mut [u8]) -> Option<Result<(), HResult>> + Send + Sync>;

static GPU_BCPACK_HOOKS: Mutex<Vec<(Weak<HleHostState>, GpuBcpackHook)>> = Mutex::new(Vec::new());

/// Registers a GPU Async-Compute BCPack decompression hook scoped strictly to `host`
/// (tracked via `Weak<HleHostState>` with dead-host pruning so dropped hosts never leak or
/// alias across concurrent tests/runtimes).
pub fn register_gpu_bcpack_hook(host: &Arc<HleHostState>, hook: GpuBcpackHook) {
    let target = Arc::downgrade(host);
    let mut table = GPU_BCPACK_HOOKS.lock();
    table.retain(|(w, _)| w.strong_count() > 0 && !w.ptr_eq(&target));
    table.push((target, hook));
}

/// Unregisters any GPU Async-Compute BCPack hook previously bound to `host` (pruning dead hosts).
/// Returns `true` if a live hook was removed.
pub fn unregister_gpu_bcpack_hook(host: &Arc<HleHostState>) -> bool {
    let target = Arc::downgrade(host);
    let mut table = GPU_BCPACK_HOOKS.lock();
    let mut removed = false;
    table.retain(|(w, _)| {
        if w.strong_count() == 0 {
            return false;
        }
        if w.ptr_eq(&target) {
            removed = true;
            return false;
        }
        true
    });
    removed
}

pub(crate) fn lookup_gpu_bcpack_hook(host: &Weak<HleHostState>) -> Option<GpuBcpackHook> {
    if host.strong_count() == 0 {
        return None;
    }
    let mut table = GPU_BCPACK_HOOKS.lock();
    table.retain(|(w, _)| w.strong_count() > 0);
    table
        .iter()
        .find(|(w, _)| w.ptr_eq(host))
        .map(|(_, hook)| Arc::clone(hook))
}

struct QueueDescStored {
    source_type: u64,
    capacity: u16,
    priority: i8,
    owned_name: Option<CString>,
    options: u64,
}

impl QueueDescStored {
    fn from_desc1(d: DStorageQueueDesc1) -> Self {
        // Copy guest ASCII name string up front so `Query()` never returns a dangling stack pointer.
        // SAFETY: Bounded NUL-terminated ASCII read validating non-null.
        let owned_name = unsafe { read_ascii_z(d.name, DSTORAGE_REQUEST_MAX_NAME) }
            .and_then(|s| CString::new(s).ok());
        Self {
            source_type: d.source_type,
            capacity: d.capacity,
            priority: d.priority,
            owned_name,
            options: d.options,
        }
    }

    fn name_ptr(&self) -> *const u8 {
        self.owned_name
            .as_ref()
            .map_or(ptr::null(), |s| s.as_ptr().cast::<u8>())
    }

    fn to_desc(&self) -> DStorageQueueDesc {
        DStorageQueueDesc {
            source_type: self.source_type,
            capacity: self.capacity,
            priority: self.priority,
            _pad: [0; 5],
            name: self.name_ptr(),
        }
    }

    fn to_desc1(&self) -> DStorageQueueDesc1 {
        DStorageQueueDesc1 {
            source_type: self.source_type,
            capacity: self.capacity,
            priority: self.priority,
            _pad: [0; 5],
            name: self.name_ptr(),
            options: self.options,
        }
    }
}

enum QueuedCommand {
    Request {
        req: CapturedRequest,
        dest_page_offset: u16,
    },
    Status {
        array: Arc<DStorageStatusArrayShared>,
        index: u32,
    },
    Signal {
        fence: RetainedFence,
        value: u64,
    },
    Event {
        event_handle: usize,
    },
}

struct QueueMutableState {
    staged: Vec<QueuedCommand>,
    submitted: VecDeque<QueuedCommand>,
    in_flight_requests: usize,
    barrier_pending: bool,
    batch_hr: HResult,
    error_record: DStorageErrorRecord,
    shutdown: bool,
}

pub(crate) struct QueueShared {
    desc: QueueDescStored,
    host: Weak<HleHostState>,
    error_event_handle: usize,
    live_queue_count: Arc<AtomicU32>,
    counted_closed: AtomicBool,
    state: Mutex<QueueMutableState>,
    wake_cv: Condvar,
    barrier_cv: Condvar,
    closed: AtomicBool,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl QueueShared {
    pub(crate) fn shutdown_and_join(&self) {
        self.closed.store(true, Ordering::Release);
        {
            let mut st = self.state.lock();
            st.shutdown = true;
            st.staged.clear();
            self.wake_cv.notify_all();
            self.barrier_cv.notify_all();
        }
        let handles = std::mem::take(&mut *self.workers.lock());
        let cur_id = thread::current().id();
        for handle in handles {
            if handle.thread().id() != cur_id {
                let _ = handle.join();
            }
        }
        self.state.lock().submitted.clear();
        if !self.counted_closed.swap(true, Ordering::AcqRel) {
            self.live_queue_count.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn record_failure(&self, hr: HResult, cmd_type: i32) {
        tracing::warn!(
            hr = format_args!("{:#010x}", hr as u32),
            cmd_type,
            "DirectStorage queue request/command failed"
        );
        let mut st = self.state.lock();
        if st.batch_hr == S_OK {
            st.batch_hr = hr;
        }
        st.error_record.failure_count = st.error_record.failure_count.saturating_add(1);
        if st.error_record.failure_count == 1 {
            st.error_record.first_hresult = hr;
            st.error_record.first_command_type = cmd_type;
        }
        drop(st);
        if self.error_event_handle != 0 {
            let signaled_hle = self.host.upgrade().is_some_and(|host| {
                if let Some(ev) = host.handles.lock().get_event(self.error_event_handle) {
                    let _ = ev.set_event();
                    true
                } else {
                    false
                }
            });
            if !signaled_hle {
                let _ = vk_os_pal::signal_native_event_handle(self.error_event_handle);
            }
        }
    }

    fn execute_barrier(&self, cmd: QueuedCommand) {
        match cmd {
            QueuedCommand::Request { .. } => {}
            QueuedCommand::Status { array, index } => {
                let hr = {
                    let mut st = self.state.lock();
                    let cur = st.batch_hr;
                    st.batch_hr = S_OK;
                    cur
                };
                array.complete(index as usize, hr);
            }
            QueuedCommand::Signal { fence, value } => {
                let hr = fence.signal_and_release(value);
                if hr != S_OK {
                    self.record_failure(hr, DSTORAGE_COMMAND_TYPE_SIGNAL);
                }
            }
            QueuedCommand::Event { event_handle } => {
                let signaled_hle = self.host.upgrade().is_some_and(|host| {
                    if let Some(ev) = host.handles.lock().get_event(event_handle) {
                        let _ = ev.set_event();
                        true
                    } else {
                        false
                    }
                });
                if !signaled_hle && !vk_os_pal::signal_native_event_handle(event_handle) {
                    self.record_failure(E_INVALIDARG, DSTORAGE_COMMAND_TYPE_EVENT);
                }
            }
        }
    }

    fn worker_loop(&self) {
        let mut scratch = WorkerScratch::default();
        loop {
            let next_cmd = {
                let mut st = self.state.lock();
                loop {
                    if !st.barrier_pending {
                        match st.submitted.front() {
                            Some(QueuedCommand::Request { .. }) => {
                                st.in_flight_requests += 1;
                                break st.submitted.pop_front();
                            }
                            Some(_) => {
                                st.barrier_pending = true;
                                let barrier = st.submitted.pop_front();
                                while st.in_flight_requests > 0 {
                                    self.barrier_cv.wait(&mut st);
                                }
                                break barrier;
                            }
                            None => {}
                        }
                    }
                    if st.shutdown && st.submitted.is_empty() {
                        break None;
                    }
                    self.wake_cv.wait(&mut st);
                }
            };
            match next_cmd {
                Some(QueuedCommand::Request {
                    req,
                    dest_page_offset,
                }) => {
                    let hr = if req.options.dest_pages()
                        || req.options.source_pages()
                        || req.options.swizzle_mode() != DSTORAGE_SWIZZLE_MODE_NONE
                    {
                        let host = self.host.upgrade();
                        let ext = ExtendedDStorageRequest {
                            options: req.options,
                            dest_addr: req.dest_addr,
                            dest_page_offset,
                            dest_size: req.dest_size,
                            file: req.file,
                            file_offset: req.file_offset,
                            source_addr: req.source_addr,
                            source_size: req.source_size,
                            intermediate_size: req.intermediate_size,
                        };
                        execute_extended_request(host.as_ref(), &ext, self.desc.source_type)
                    } else {
                        let host = self.host.upgrade();
                        let gpu_hook = if req.options.bcpack_mode() != DSTORAGE_BCPACK_MODE_NONE {
                            lookup_gpu_bcpack_hook(&self.host)
                        } else {
                            None
                        };
                        execute_request(
                            host.as_deref(),
                            &req,
                            self.desc.source_type,
                            &mut scratch,
                            gpu_hook.as_ref(),
                        )
                    };
                    scratch.trim_oversized();
                    if hr != S_OK {
                        self.record_failure(hr, DSTORAGE_COMMAND_TYPE_REQUEST);
                    }
                    let mut st = self.state.lock();
                    st.in_flight_requests -= 1;
                    if st.in_flight_requests == 0 {
                        self.barrier_cv.notify_all();
                    }
                }
                Some(barrier) => {
                    self.execute_barrier(barrier);
                    let mut st = self.state.lock();
                    st.barrier_pending = false;
                    self.wake_cv.notify_all();
                }
                None => break,
            }
        }
    }
}

/// Payload of [`DStorageQueueXObject`].
pub struct DStorageQueueInner {
    shared: Arc<QueueShared>,
}

impl DStorageQueueInner {
    pub(crate) fn spawn(
        host: &Arc<HleHostState>,
        desc: DStorageQueueDesc1,
        live_queue_count: Arc<AtomicU32>,
    ) -> Result<Box<DStorageQueueXObject>, HResult> {
        let error_event_handle = host
            .ntsync
            .create_event(true, false)
            .map(|ev| host.handles.lock().insert(HandleEntry::Event(Arc::new(ev))))
            .unwrap_or(0);

        live_queue_count.fetch_add(1, Ordering::AcqRel);
        let shared = Arc::new(QueueShared {
            desc: QueueDescStored::from_desc1(desc),
            host: Arc::downgrade(host),
            error_event_handle,
            live_queue_count: Arc::clone(&live_queue_count),
            counted_closed: AtomicBool::new(false),
            state: Mutex::new(QueueMutableState {
                staged: Vec::new(),
                submitted: VecDeque::new(),
                in_flight_requests: 0,
                barrier_pending: false,
                batch_hr: S_OK,
                error_record: DStorageErrorRecord::default(),
                shutdown: false,
            }),
            wake_cv: Condvar::new(),
            barrier_cv: Condvar::new(),
            closed: AtomicBool::new(false),
            workers: Mutex::new(Vec::new()),
        });

        let pool_size = thread::available_parallelism()
            .map(|n| n.get().clamp(2, 4))
            .unwrap_or(2);
        let mut handles = Vec::with_capacity(pool_size);
        for idx in 0..pool_size {
            let worker_shared = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("leonida-dstorage-w{idx}"))
                .spawn(move || worker_shared.worker_loop())
            {
                Ok(h) => handles.push(h),
                Err(_) => {
                    *shared.workers.lock() = handles;
                    shared.shutdown_and_join();
                    if error_event_handle != 0 {
                        let _ = host.handles.lock().remove(error_event_handle);
                    }
                    return Err(E_FAIL);
                }
            }
        }

        *shared.workers.lock() = handles;
        {
            let mut list = host.dstorage_queues.lock();
            list.retain(|w| w.strong_count() > 0);
            list.push(Arc::downgrade(&shared));
        }

        Ok(ComObject::new_boxed(&DSTORAGE_QUEUE_VTABLE, Self { shared }))
    }
}

impl Drop for DStorageQueueInner {
    fn drop(&mut self) {
        self.shared.shutdown_and_join();
        if self.shared.error_event_handle != 0
            && let Some(host) = self.shared.host.upgrade()
        {
            let _ = host.handles.lock().remove(self.shared.error_event_handle);
        }
    }
}

impl ComClass for DStorageQueueInner {
    const NAME: &'static str = "IDStorageQueueX";
    const IIDS: &'static [Guid] = &[
        IID_IDSTORAGE_QUEUE_X,
        IID_IDSTORAGE_QUEUE_X1,
        IID_IDSTORAGE_QUEUE_X2,
    ];
}

unsafe extern "win64" fn queue_enqueue_request(
    this: *mut DStorageQueueXObject,
    request: *const DStorageRequest,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        if obj.inner.shared.closed.load(Ordering::Acquire) {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_QUEUE_CLOSED, DSTORAGE_COMMAND_TYPE_REQUEST);
            return;
        }
        // SAFETY: Validated non-null and aligned.
        let Some(req) = (unsafe { checked_ref(request) }) else {
            obj.inner
                .shared
                .record_failure(E_INVALIDARG, DSTORAGE_COMMAND_TYPE_REQUEST);
            return;
        };
        // Strictly check `req.options.source_type()` (never blind-cast memory buffers!) AND
        // verify `IDStorageFileX*` provenance against `host.dstorage_files`.
        let file_arc = if req.options.source_type() == DSTORAGE_REQUEST_SOURCE_FILE
            && (req.options.as_u64 & DSTORAGE_OPT_SOURCE_PAGES) == 0
        {
            let addr = req.file_or_source as usize;
            obj.inner
                .shared
                .host
                .upgrade()
                .and_then(|h| h.dstorage_files.lock().get(&addr).cloned())
        } else {
            None
        };
        let captured = CapturedRequest {
            options: req.options,
            dest_addr: req.destination as usize,
            dest_size: req.destination_size as usize,
            file: file_arc,
            file_offset: req.file_offset,
            source_addr: req.file_or_source as usize,
            source_size: req.source_size as usize,
            intermediate_size: req.intermediate_size as usize,
            cancellation_tag: req.cancellation_tag,
        };
        obj.inner
            .shared
            .state
            .lock()
            .staged
            .push(QueuedCommand::Request {
                req: captured,
                dest_page_offset: req.destination_page_offset,
            });
    });
}

unsafe extern "win64" fn queue_enqueue_status(
    this: *mut DStorageQueueXObject,
    status_array: *mut DStorageStatusArrayXObject,
    index: u32,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        if obj.inner.shared.closed.load(Ordering::Acquire) {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_QUEUE_CLOSED, DSTORAGE_COMMAND_TYPE_STATUS);
            return;
        }
        let addr = status_array as usize;
        let Some(shared_arr) = obj
            .inner
            .shared
            .host
            .upgrade()
            .and_then(|h| h.dstorage_status_arrays.lock().get(&addr).cloned())
        else {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_INVALID_STATUS_ARRAY, DSTORAGE_COMMAND_TYPE_STATUS);
            return;
        };
        if !shared_arr.mark_pending(index as usize) {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_INDEX_BOUND, DSTORAGE_COMMAND_TYPE_STATUS);
            return;
        }
        obj.inner
            .shared
            .state
            .lock()
            .staged
            .push(QueuedCommand::Status {
                array: shared_arr,
                index,
            });
    });
}

unsafe extern "win64" fn queue_enqueue_signal(
    this: *mut DStorageQueueXObject,
    fence: *mut c_void,
    value: u64,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        if obj.inner.shared.closed.load(Ordering::Acquire) {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_QUEUE_CLOSED, DSTORAGE_COMMAND_TYPE_SIGNAL);
            return;
        }
        let Some(retained) = RetainedFence::acquire(fence) else {
            obj.inner
                .shared
                .record_failure(E_INVALIDARG, DSTORAGE_COMMAND_TYPE_SIGNAL);
            return;
        };
        obj.inner
            .shared
            .state
            .lock()
            .staged
            .push(QueuedCommand::Signal {
                fence: retained,
                value,
            });
    });
}

unsafe extern "win64" fn queue_submit(this: *mut DStorageQueueXObject) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        if obj.inner.shared.closed.load(Ordering::Acquire) {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_QUEUE_CLOSED, DSTORAGE_COMMAND_TYPE_NONE);
            return;
        }
        let mut st = obj.inner.shared.state.lock();
        let staged = std::mem::take(&mut st.staged);
        st.submitted.extend(staged);
        obj.inner.shared.wake_cv.notify_all();
    });
}

unsafe extern "win64" fn queue_cancel_requests_with_tag(
    this: *mut DStorageQueueXObject,
    mask: u64,
    value: u64,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let mut st = obj.inner.shared.state.lock();
        let keep = |cmd: &QueuedCommand| match cmd {
            QueuedCommand::Request { req, .. } => (req.cancellation_tag & mask) != value,
            _ => true,
        };
        st.staged.retain(keep);
        st.submitted.retain(keep);
    });
}

unsafe extern "win64" fn queue_close(this: *mut DStorageQueueXObject) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.shared.shutdown_and_join();
        }
    });
}

unsafe extern "win64" fn queue_get_error_event(this: *mut DStorageQueueXObject) -> usize {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        unsafe { checked_ref(this) }.map_or(0, |o| o.inner.shared.error_event_handle)
    })
}

unsafe extern "win64" fn queue_retrieve_error_record(
    this: *mut DStorageQueueXObject,
    record: *mut DStorageErrorRecord,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let mut st = obj.inner.shared.state.lock();
        let snap = st.error_record;
        st.error_record = DStorageErrorRecord::default();
        drop(st);
        if obj.inner.shared.error_event_handle != 0
            && let Some(host) = obj.inner.shared.host.upgrade()
            && let Some(ev) = host
                .handles
                .lock()
                .get_event(obj.inner.shared.error_event_handle)
        {
            let _ = ev.reset_event();
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(record, snap) };
    });
}

unsafe extern "win64" fn queue_query(
    this: *mut DStorageQueueXObject,
    info: *mut DStorageQueueInfo,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let st = obj.inner.shared.state.lock();
        let used = st.staged.len().saturating_add(st.submitted.len());
        let cap = obj.inner.shared.desc.capacity;
        let empty = cap.saturating_sub(used.min(usize::from(cap)) as u16);
        drop(st);
        let out = DStorageQueueInfo {
            desc: obj.inner.shared.desc.to_desc(),
            empty_slot_count: empty,
            request_count_until_auto_submit: cap / 2,
            _pad: 0,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(info, out) };
    });
}

unsafe extern "win64" fn queue_enqueue_set_event(
    this: *mut DStorageQueueXObject,
    h_event: usize,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        if obj.inner.shared.closed.load(Ordering::Acquire) {
            obj.inner
                .shared
                .record_failure(E_DSTORAGE_QUEUE_CLOSED, DSTORAGE_COMMAND_TYPE_EVENT);
            return;
        }
        obj.inner
            .shared
            .state
            .lock()
            .staged
            .push(QueuedCommand::Event {
                event_handle: h_event,
            });
    });
}

unsafe extern "win64" fn queue_query1(
    this: *mut DStorageQueueXObject,
    info: *mut DStorageQueueInfo1,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let st = obj.inner.shared.state.lock();
        let used = st.staged.len().saturating_add(st.submitted.len());
        let cap = obj.inner.shared.desc.capacity;
        let empty = cap.saturating_sub(used.min(usize::from(cap)) as u16);
        drop(st);
        let out = DStorageQueueInfo1 {
            desc: obj.inner.shared.desc.to_desc1(),
            empty_slot_count: empty,
            request_count_until_auto_submit: cap / 2,
            _pad: 0,
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(info, out) };
    });
}

/// Static `extern "win64"` vtable for [`DStorageQueueXObject`].
pub static DSTORAGE_QUEUE_VTABLE: DStorageQueueVtable = RawVtable([
    com_query_interface::<DStorageQueueVtable, DStorageQueueInner> as VtableSlot,
    com_add_ref::<DStorageQueueVtable, DStorageQueueInner> as VtableSlot,
    com_release::<DStorageQueueVtable, DStorageQueueInner> as VtableSlot,
    queue_enqueue_request as VtableSlot,
    queue_enqueue_status as VtableSlot,
    queue_enqueue_signal as VtableSlot,
    queue_submit as VtableSlot,
    queue_cancel_requests_with_tag as VtableSlot,
    queue_close as VtableSlot,
    queue_get_error_event as VtableSlot,
    queue_retrieve_error_record as VtableSlot,
    queue_query as VtableSlot,
    queue_enqueue_set_event as VtableSlot,
    queue_query1 as VtableSlot,
]);

//! `IDStorageQueueX` / `IDStorageQueueX1` / `IDStorageQueueX2` COM vtable, worker thread,
//! and request execution engine (uncompressed, ZLIB, BCPack, ZLIB+BCPack, `FenceX` & event
//! signaling) for [`crate::dstorage`].

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::ffi::{CString, c_void};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Weak};
use std::thread::{self, JoinHandle};

use parking_lot::{Condvar, Mutex};
use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, E_NOTIMPL, Guid, HResult, RawVtable, S_OK,
    VtableSlot, com_add_ref, com_query_interface, com_release,
};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_ascii_z};
use crate::bcpack;
use crate::dstorage::{DStorageStatusArrayShared, DStorageStatusArrayXObject, RetainedFence};
use crate::dstorage_abi::*;
use crate::host_state::{HandleEntry, HleHostState};
use crate::zlib_inflate::{self, ZlibError};

/// Vtable type for `IDStorageQueueX` / `X1` / `X2` (14 slots).
pub type DStorageQueueVtable = RawVtable<14>;
/// COM object for `IDStorageQueueX`.
pub type DStorageQueueXObject = ComObject<DStorageQueueVtable, DStorageQueueInner>;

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
    Request(CapturedRequest),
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

struct CapturedRequest {
    options: DStorageRequestOptions,
    dest_addr: usize,
    dest_size: usize,
    file: Option<Arc<Mutex<Option<File>>>>,
    file_offset: u64,
    source_addr: usize,
    source_size: usize,
    intermediate_size: usize,
    cancellation_tag: u64,
}

struct QueueMutableState {
    staged: Vec<QueuedCommand>,
    submitted: VecDeque<QueuedCommand>,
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
    closed: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl QueueShared {
    pub(crate) fn shutdown_and_join(&self) {
        self.closed.store(true, Ordering::Release);
        {
            let mut st = self.state.lock();
            st.shutdown = true;
            // Drop unsubmitted staged commands (releasing any RetainedFence references cleanly).
            st.staged.clear();
            self.wake_cv.notify_all();
        }
        if let Some(handle) = self.worker.lock().take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
        // Drain any residual submitted commands (e.g. if shutdown raced) cleanly.
        self.state.lock().submitted.clear();
        if !self.counted_closed.swap(true, Ordering::AcqRel) {
            self.live_queue_count.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn record_failure(&self, hr: HResult, cmd_type: i32) {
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
        if self.error_event_handle != 0
            && let Some(host) = self.host.upgrade()
            && let Some(ev) = host.handles.lock().get_event(self.error_event_handle)
        {
            let _ = ev.set_event();
        }
    }

    fn execute_command(&self, cmd: QueuedCommand) {
        match cmd {
            QueuedCommand::Request(req) => {
                let hr = execute_request(&req, self.desc.source_type);
                if hr != S_OK {
                    self.record_failure(hr, DSTORAGE_COMMAND_TYPE_REQUEST);
                }
            }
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
                if let Some(host) = self.host.upgrade()
                    && let Some(ev) = host.handles.lock().get_event(event_handle)
                {
                    let _ = ev.set_event();
                } else {
                    self.record_failure(E_INVALIDARG, DSTORAGE_COMMAND_TYPE_EVENT);
                }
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
                batch_hr: S_OK,
                error_record: DStorageErrorRecord::default(),
                shutdown: false,
            }),
            wake_cv: Condvar::new(),
            closed: AtomicBool::new(false),
            worker: Mutex::new(None),
        });

        let worker_shared = Arc::clone(&shared);
        let handle = match thread::Builder::new()
            .name("leonida-dstorage-worker".to_string())
            .spawn(move || {
                loop {
                    let cmd = {
                        let mut st = worker_shared.state.lock();
                        loop {
                            if let Some(c) = st.submitted.pop_front() {
                                break Some(c);
                            }
                            if st.shutdown {
                                break None;
                            }
                            worker_shared.wake_cv.wait(&mut st);
                        }
                    };
                    match cmd {
                        Some(c) => worker_shared.execute_command(c),
                        None => break,
                    }
                }
            }) {
            Ok(h) => h,
            Err(_) => {
                if !shared.counted_closed.swap(true, Ordering::AcqRel) {
                    live_queue_count.fetch_sub(1, Ordering::AcqRel);
                }
                if error_event_handle != 0 {
                    let _ = host.handles.lock().remove(error_event_handle);
                }
                return Err(E_FAIL);
            }
        };

        *shared.worker.lock() = Some(handle);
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

fn execute_request(req: &CapturedRequest, queue_source_type: u64) -> HResult {
    if (req.options.as_u64 & DSTORAGE_OPT_RESERVED_MASK) != 0 {
        return E_DSTORAGE_RESERVED_FIELDS;
    }
    if (req.options.as_u64 & (DSTORAGE_OPT_DEST_PAGES | DSTORAGE_OPT_SOURCE_PAGES)) != 0 {
        return E_NOTIMPL;
    }
    if (req.options.as_u64 & DSTORAGE_OPT_SWIZZLE_MASK) != 0 {
        return E_DSTORAGE_INVALID_SWIZZLE_MODE;
    }
    if req.options.source_type() != queue_source_type {
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    }
    if req.dest_addr == 0 || req.dest_size == 0 {
        return E_DSTORAGE_INVALID_DESTINATION_SIZE;
    }
    if (req.source_size as u64).saturating_add(req.dest_size as u64) > DSTORAGE_MAX_REQUEST_SIZE {
        return E_DSTORAGE_REQUEST_TOO_LARGE;
    }

    let bc_mode = req.options.bcpack_mode();
    if bc_mode != DSTORAGE_BCPACK_MODE_NONE
        && !matches!(
            bc_mode,
            DSTORAGE_BCPACK_MODE_BC1
                | DSTORAGE_BCPACK_MODE_BC3
                | DSTORAGE_BCPACK_MODE_BC4
                | DSTORAGE_BCPACK_MODE_BC5
                | DSTORAGE_BCPACK_MODE_BC6H
                | DSTORAGE_BCPACK_MODE_BC7
        )
    {
        return E_DSTORAGE_INVALID_BCPACK_MODE;
    }

    let mut src_buf = vec![0u8; req.source_size];
    if queue_source_type == DSTORAGE_REQUEST_SOURCE_FILE {
        let Some(ref file_arc) = req.file else {
            return E_DSTORAGE_INVALID_FILE_HANDLE;
        };
        let mut guard = file_arc.lock();
        let Some(file) = guard.as_mut() else {
            return E_DSTORAGE_FILE_NOT_OPEN;
        };
        let Ok(meta) = file.metadata() else {
            return E_DSTORAGE_FILE_NOT_OPEN;
        };
        let Some(end_off) = req.file_offset.checked_add(req.source_size as u64) else {
            return E_DSTORAGE_INVALID_FILE_OFFSET;
        };
        if end_off > meta.len() {
            return E_DSTORAGE_END_OF_FILE;
        }
        if file.seek(SeekFrom::Start(req.file_offset)).is_err() {
            return E_DSTORAGE_INVALID_FILE_OFFSET;
        }
        if file.read_exact(&mut src_buf).is_err() {
            return E_DSTORAGE_END_OF_FILE;
        }
    } else {
        if req.source_addr == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Caller supplied readable guest source buffer `[source_addr, source_addr + source_size)`.
        unsafe {
            ptr::copy_nonoverlapping(
                req.source_addr as *const u8,
                src_buf.as_mut_ptr(),
                req.source_size,
            );
        }
    }

    // SAFETY: Caller supplied writable guest destination buffer `[dest_addr, dest_addr + dest_size)`.
    let dst = unsafe { std::slice::from_raw_parts_mut(req.dest_addr as *mut u8, req.dest_size) };
    let use_zlib = req.options.zlib();
    let use_bc = bc_mode != DSTORAGE_BCPACK_MODE_NONE;

    match (use_zlib, use_bc) {
        (false, false) => {
            if req.source_size != req.dest_size {
                return E_DSTORAGE_INVALID_DESTINATION_SIZE;
            }
            dst.copy_from_slice(&src_buf);
            S_OK
        }
        (true, false) => match zlib_inflate::zlib_decompress(&src_buf, dst) {
            Ok(_) => S_OK,
            Err(ZlibError::BadHeader) => E_DSTORAGE_ZLIB_BAD_HEADER,
            Err(ZlibError::BadData) => E_DSTORAGE_ZLIB_BAD_DATA,
            Err(ZlibError::ParityFail) => E_DSTORAGE_ZLIB_PARITY_FAIL,
            Err(ZlibError::OutputTooSmall) => E_DSTORAGE_INVALID_DESTINATION_SIZE,
        },
        (false, true) => match bcpack::decode_builtin(bc_mode as u8, &src_buf, dst) {
            Ok(()) => S_OK,
            Err(_) => E_DSTORAGE_DECOMPRESSION_ERROR,
        },
        (true, true) => {
            let inter_len = if req.intermediate_size != 0 {
                req.intermediate_size
            } else {
                req.dest_size
            };
            if inter_len == 0 || (inter_len as u64) > DSTORAGE_MAX_REQUEST_SIZE {
                return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;
            }
            let mut inter = vec![0u8; inter_len];
            let inflated = match zlib_inflate::zlib_decompress(&src_buf, &mut inter) {
                Ok(n) => n,
                Err(ZlibError::BadHeader) => return E_DSTORAGE_ZLIB_BAD_HEADER,
                Err(ZlibError::BadData) => return E_DSTORAGE_ZLIB_BAD_DATA,
                Err(ZlibError::ParityFail) => return E_DSTORAGE_ZLIB_PARITY_FAIL,
                Err(ZlibError::OutputTooSmall) => return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE,
            };
            match bcpack::decode_builtin(bc_mode as u8, &inter[..inflated], dst) {
                Ok(()) => S_OK,
                Err(_) => E_DSTORAGE_DECOMPRESSION_ERROR,
            }
        }
    }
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
            .push(QueuedCommand::Request(captured));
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
            QueuedCommand::Request(r) => (r.cancellation_tag & mask) != value,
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

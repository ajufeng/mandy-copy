//! Clean-room Xbox Series DirectStorage (`dstorage.dll` / `dstorage_xs.dll`) with 100%
//! `extern "win64"` COM vtables (`IDStorageFactoryX`/`X1`/`X2`, `IDStorageQueueX`/`X1`/`X2`,
//! `IDStorageFileX`, `IDStorageStatusArrayX`).
//!
//! All file opens route strictly through [`crate::vfs::SandboxedVfs`] (zero path traversal) and
//! every factory / creator method validates the requested interface GUID against the exact
//! console `X` COM IIDs.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::fs::File;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use parking_lot::Mutex;
use vk_d3d12x::{
    ComClass, ComObject, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult,
    IID_IUNKNOWN, RawVtable, S_OK, VtableSlot, com_add_ref, com_query_interface, com_release,
};

use crate::abi::{
    ERROR_FILE_NOT_FOUND, INVALID_HANDLE_VALUE, checked_ref, checked_write, hle_ffi_guard,
    read_utf16_z,
};
pub use crate::dstorage_abi::*;
pub use crate::dstorage_queue::{
    DSTORAGE_QUEUE_VTABLE, DStorageQueueInner, DStorageQueueVtable, DStorageQueueXObject,
};
use crate::host_state::{HandleEntry, HleHostState, with_active_host};

const MAX_DSTORAGE_PATH_UNITS: usize = 4096;

/// Vtable type for `IDStorageStatusArrayX` (5 slots).
pub type DStorageStatusArrayVtable = RawVtable<5>;
/// COM object for `IDStorageStatusArrayX`.
pub type DStorageStatusArrayXObject = ComObject<DStorageStatusArrayVtable, DStorageStatusArrayInner>;

/// Vtable type for `IDStorageFileX` (5 slots).
pub type DStorageFileVtable = RawVtable<5>;
/// COM object for `IDStorageFileX`.
pub type DStorageFileXObject = ComObject<DStorageFileVtable, DStorageFileInner>;

/// Vtable type for `IDStorageFactoryX` / `X1` / `X2` (11 slots).
pub type DStorageFactoryVtable = RawVtable<11>;
/// COM object for `IDStorageFactoryX`.
pub type DStorageFactoryXObject = ComObject<DStorageFactoryVtable, DStorageFactoryInner>;

struct StatusSlot {
    complete: AtomicBool,
    hresult: AtomicI32,
}

/// Shared status-array backing store.
pub struct DStorageStatusArrayShared {
    slots: Vec<StatusSlot>,
}

impl DStorageStatusArrayShared {
    fn new(capacity: usize) -> Arc<Self> {
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(StatusSlot {
                complete: AtomicBool::new(true),
                hresult: AtomicI32::new(S_OK),
            });
        }
        Arc::new(Self { slots })
    }

    pub(crate) fn mark_pending(&self, index: usize) -> bool {
        let Some(slot) = self.slots.get(index) else {
            return false;
        };
        slot.hresult.store(E_PENDING, Ordering::Release);
        slot.complete.store(false, Ordering::Release);
        true
    }

    pub(crate) fn complete(&self, index: usize, hr: HResult) {
        if let Some(slot) = self.slots.get(index) {
            slot.hresult.store(hr, Ordering::Release);
            slot.complete.store(true, Ordering::Release);
        }
    }
}

/// Payload of [`DStorageStatusArrayXObject`].
pub struct DStorageStatusArrayInner {
    pub shared: Arc<DStorageStatusArrayShared>,
    host: Weak<HleHostState>,
    self_addr: AtomicUsize,
}

impl Drop for DStorageStatusArrayInner {
    fn drop(&mut self) {
        let addr = self.self_addr.load(Ordering::Acquire);
        if addr != 0
            && let Some(host) = self.host.upgrade()
        {
            host.dstorage_status_arrays.lock().remove(&addr);
        }
    }
}

impl ComClass for DStorageStatusArrayInner {
    const NAME: &'static str = "IDStorageStatusArrayX";
    const IIDS: &'static [Guid] = &[IID_IDSTORAGE_STATUS_ARRAY_X, IID_IDSTORAGE_STATUS_ARRAY_PC];
}

/// Payload of [`DStorageFileXObject`].
pub struct DStorageFileInner {
    pub(crate) file: Arc<Mutex<Option<File>>>,
    host: Weak<HleHostState>,
    cached_handle: Mutex<Option<usize>>,
    open_file_count: Arc<AtomicU32>,
    closed: AtomicBool,
    self_addr: AtomicUsize,
}

impl DStorageFileInner {
    fn close_internal(&self) {
        *self.file.lock() = None;
        if let Some(h) = self.cached_handle.lock().take()
            && let Some(host) = self.host.upgrade()
        {
            let _ = host.handles.lock().remove(h);
        }
        if !self.closed.swap(true, Ordering::AcqRel) {
            self.open_file_count.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for DStorageFileInner {
    fn drop(&mut self) {
        self.close_internal();
        let addr = self.self_addr.load(Ordering::Acquire);
        if addr != 0
            && let Some(host) = self.host.upgrade()
        {
            host.dstorage_files.lock().remove(&addr);
        }
    }
}

impl ComClass for DStorageFileInner {
    const NAME: &'static str = "IDStorageFileX";
    const IIDS: &'static [Guid] = &[IID_IDSTORAGE_FILE_X];
}

/// Payload of [`DStorageFactoryXObject`].
pub struct DStorageFactoryInner {
    host: Arc<HleHostState>,
    staging_buffer_size: AtomicU32,
    debug_flags: AtomicU32,
    cpu_affinity: Mutex<u64>,
    open_file_count: Arc<AtomicU32>,
    live_queue_count: Arc<AtomicU32>,
    total_queues: AtomicU32,
}

impl ComClass for DStorageFactoryInner {
    const NAME: &'static str = "IDStorageFactoryX";
    const IIDS: &'static [Guid] = &[
        IID_IDSTORAGE_FACTORY_X,
        IID_IDSTORAGE_FACTORY_X1,
        IID_IDSTORAGE_FACTORY_X2,
    ];
}

// ============================================================================
// IDStorageStatusArrayX Vtable Methods
// ============================================================================

unsafe extern "win64" fn status_is_complete(
    this: *mut DStorageStatusArrayXObject,
    index: u32,
) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner
            .shared
            .slots
            .get(index as usize)
            .map_or(0, |s| u8::from(s.complete.load(Ordering::Acquire)))
    })
}

unsafe extern "win64" fn status_get_hresult(
    this: *mut DStorageStatusArrayXObject,
    index: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        obj.inner
            .shared
            .slots
            .get(index as usize)
            .map_or(E_DSTORAGE_INDEX_BOUND, |s| s.hresult.load(Ordering::Acquire))
    })
}

/// Static `extern "win64"` vtable for [`DStorageStatusArrayXObject`].
pub static DSTORAGE_STATUS_ARRAY_VTABLE: DStorageStatusArrayVtable = RawVtable([
    com_query_interface::<DStorageStatusArrayVtable, DStorageStatusArrayInner> as VtableSlot,
    com_add_ref::<DStorageStatusArrayVtable, DStorageStatusArrayInner> as VtableSlot,
    com_release::<DStorageStatusArrayVtable, DStorageStatusArrayInner> as VtableSlot,
    status_is_complete as VtableSlot,
    status_get_hresult as VtableSlot,
]);

// ============================================================================
// IDStorageFileX Vtable Methods
// ============================================================================

unsafe extern "win64" fn file_close(this: *mut DStorageFileXObject) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.close_internal();
        }
    });
}

unsafe extern "win64" fn file_get_handle(this: *mut DStorageFileXObject) -> usize {
    hle_ffi_guard(INVALID_HANDLE_VALUE, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return INVALID_HANDLE_VALUE;
        };
        let mut cached = obj.inner.cached_handle.lock();
        if let Some(h) = *cached {
            return h;
        }
        let Some(host) = obj.inner.host.upgrade() else {
            return INVALID_HANDLE_VALUE;
        };
        let guard = obj.inner.file.lock();
        let Some(ref file) = *guard else {
            return INVALID_HANDLE_VALUE;
        };
        let Ok(dup) = file.try_clone() else {
            return INVALID_HANDLE_VALUE;
        };
        let h = host
            .handles
            .lock()
            .insert(HandleEntry::File(Arc::new(Mutex::new(dup))));
        *cached = Some(h);
        h
    })
}

/// Static `extern "win64"` vtable for [`DStorageFileXObject`].
pub static DSTORAGE_FILE_VTABLE: DStorageFileVtable = RawVtable([
    com_query_interface::<DStorageFileVtable, DStorageFileInner> as VtableSlot,
    com_add_ref::<DStorageFileVtable, DStorageFileInner> as VtableSlot,
    com_release::<DStorageFileVtable, DStorageFileInner> as VtableSlot,
    file_close as VtableSlot,
    file_get_handle as VtableSlot,
]);

/// Returns `true` if `iid` is `IID_IUNKNOWN` or one of `T::IIDS`.
fn iid_matches<T: ComClass>(iid: &Guid) -> bool {
    *iid == IID_IUNKNOWN || T::IIDS.contains(iid)
}

/// Validates that `obj` is a non-null, pointer-aligned COM object with a non-null,
/// pointer-aligned vtable pointer.
pub(crate) fn validate_com_vtable(obj: *mut c_void) -> Option<*const VtableSlot> {
    let ptr_to_vtbl = obj.cast::<*const VtableSlot>();
    if ptr_to_vtbl.is_null() || !ptr_to_vtbl.is_aligned() {
        return None;
    }
    // SAFETY: Validated non-null and 8-byte aligned COM object header (`+0x00 = vtable`).
    let vtbl = unsafe { *ptr_to_vtbl };
    if vtbl.is_null() || !vtbl.is_aligned() {
        return None;
    }
    Some(vtbl)
}

/// RAII wrapper holding one COM `AddRef` on an `ID3D12Fence*` until either signaled or dropped,
/// preventing COM reference leaks on unsubmitted staged commands, cancellation, or queue drop.
pub(crate) struct RetainedFence {
    addr: usize,
}

impl RetainedFence {
    pub(crate) fn acquire(fence: *mut c_void) -> Option<Self> {
        let vtbl = validate_com_vtable(fence)?;
        // SAFETY: `vtbl` verified non-null & aligned; COM slot 1 is `IUnknown::AddRef`.
        unsafe {
            let add_ref_fn =
                std::mem::transmute::<VtableSlot, unsafe extern "win64" fn(*mut c_void) -> u32>(
                    *vtbl.add(1),
                );
            let _ = add_ref_fn(fence);
        }
        Some(Self {
            addr: fence as usize,
        })
    }

    pub(crate) fn signal_and_release(mut self, value: u64) -> HResult {
        let fence = self.addr as *mut c_void;
        self.addr = 0;
        let Some(vtbl) = validate_com_vtable(fence) else {
            return E_INVALIDARG;
        };
        // SAFETY: `vtbl` verified non-null & aligned; slot 10 is `ID3D12Fence::Signal` and
        // slot 2 is `IUnknown::Release` matching our acquired `AddRef`.
        unsafe {
            let signal_fn = std::mem::transmute::<
                VtableSlot,
                unsafe extern "win64" fn(*mut c_void, u64) -> HResult,
            >(*vtbl.add(10));
            let hr = signal_fn(fence, value);
            let release_fn =
                std::mem::transmute::<VtableSlot, unsafe extern "win64" fn(*mut c_void) -> u32>(
                    *vtbl.add(2),
                );
            let _ = release_fn(fence);
            hr
        }
    }
}

impl Drop for RetainedFence {
    fn drop(&mut self) {
        if self.addr == 0 {
            return;
        }
        let fence = self.addr as *mut c_void;
        self.addr = 0;
        if let Some(vtbl) = validate_com_vtable(fence) {
            // SAFETY: Releasing our retained `AddRef` on COM slot 2 (`IUnknown::Release`).
            unsafe {
                let release_fn =
                    std::mem::transmute::<VtableSlot, unsafe extern "win64" fn(*mut c_void) -> u32>(
                        *vtbl.add(2),
                    );
                let _ = release_fn(fence);
            }
        }
    }
}

// ============================================================================
// IDStorageFactoryX / X1 / X2 Vtable Methods & Entry Point
// ============================================================================

fn create_queue_impl(
    factory: &DStorageFactoryInner,
    desc: DStorageQueueDesc1,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    if ppv.is_null() || !ppv.is_aligned() {
        return E_POINTER;
    }
    // SAFETY: `ppv` verified non-null and aligned.
    unsafe { ppv.write(ptr::null_mut()) };
    // SAFETY: Validated non-null and aligned.
    let Some(iid) = (unsafe { checked_ref(riid) }) else {
        return E_INVALIDARG;
    };
    if is_pc_only_dstorage_iid(iid) || !iid_matches::<DStorageQueueInner>(iid) {
        return E_NOINTERFACE;
    }
    if desc.source_type != DSTORAGE_REQUEST_SOURCE_FILE
        && desc.source_type != DSTORAGE_REQUEST_SOURCE_MEMORY
    {
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    }
    if desc.capacity < DSTORAGE_MIN_QUEUE_CAPACITY || desc.capacity > DSTORAGE_MAX_QUEUE_CAPACITY {
        return E_DSTORAGE_INVALID_QUEUE_CAPACITY;
    }
    if desc.priority < DSTORAGE_PRIORITY_LOW || desc.priority > DSTORAGE_PRIORITY_REALTIME {
        return E_DSTORAGE_INVALID_QUEUE_PRIORITY;
    }

    match DStorageQueueInner::spawn(&factory.host, desc, Arc::clone(&factory.live_queue_count)) {
        Ok(obj) => {
            factory.total_queues.fetch_add(1, Ordering::Relaxed);
            // SAFETY: `ppv` verified non-null and aligned above.
            unsafe { ppv.write(Box::into_raw(obj).cast::<c_void>()) };
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe extern "win64" fn factory_create_queue(
    this: *mut DStorageFactoryXObject,
    desc: *const DStorageQueueDesc,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated non-null and aligned.
        let Some(d) = (unsafe { checked_ref(desc) }) else {
            return E_INVALIDARG;
        };
        let d1 = DStorageQueueDesc1 {
            source_type: d.source_type,
            capacity: d.capacity,
            priority: d.priority,
            _pad: [0; 5],
            name: d.name,
            options: 0,
        };
        create_queue_impl(&obj.inner, d1, riid, ppv)
    })
}

unsafe extern "win64" fn factory_open_file(
    this: *mut DStorageFactoryXObject,
    path: *const u16,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if ppv.is_null() || !ppv.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: `ppv` verified non-null and aligned.
        unsafe { ppv.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated non-null and aligned.
        let Some(iid) = (unsafe { checked_ref(riid) }) else {
            return E_INVALIDARG;
        };
        if is_pc_only_dstorage_iid(iid) || !iid_matches::<DStorageFileInner>(iid) {
            return E_NOINTERFACE;
        }
        let Some(vfs) = obj.inner.host.vfs.as_ref() else {
            return E_ACCESSDENIED;
        };
        // SAFETY: Bounded UTF-16LE read with null/alignment checks.
        let Some(raw_path) = (unsafe { read_utf16_z(path, MAX_DSTORAGE_PATH_UNITS) }) else {
            return E_INVALIDARG;
        };
        let file = match vfs.open_read_only(&raw_path) {
            Ok(f) => f,
            Err(ERROR_FILE_NOT_FOUND) => return HRESULT_ERROR_FILE_NOT_FOUND,
            Err(_) => return E_ACCESSDENIED,
        };
        obj.inner.open_file_count.fetch_add(1, Ordering::AcqRel);
        let file_arc = Arc::new(Mutex::new(Some(file)));
        let file_obj = ComObject::new_boxed(
            &DSTORAGE_FILE_VTABLE,
            DStorageFileInner {
                file: Arc::clone(&file_arc),
                host: Arc::downgrade(&obj.inner.host),
                cached_handle: Mutex::new(None),
                open_file_count: Arc::clone(&obj.inner.open_file_count),
                closed: AtomicBool::new(false),
                self_addr: AtomicUsize::new(0),
            },
        );
        let raw = Box::into_raw(file_obj);
        let addr = raw as usize;
        // SAFETY: `raw` was just allocated and is exclusively owned before publication.
        unsafe { (*raw).inner.self_addr.store(addr, Ordering::Release) };
        obj.inner.host.dstorage_files.lock().insert(addr, file_arc);
        // SAFETY: `ppv` verified non-null and aligned above.
        unsafe { ppv.write(raw.cast::<c_void>()) };
        S_OK
    })
}

unsafe extern "win64" fn factory_create_status_array(
    this: *mut DStorageFactoryXObject,
    capacity: u32,
    _name: *const u8,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if ppv.is_null() || !ppv.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: `ppv` verified non-null and aligned.
        unsafe { ppv.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if capacity == 0 || capacity > 65_536 {
            return E_INVALIDARG;
        }
        // SAFETY: Validated non-null and aligned.
        let Some(iid) = (unsafe { checked_ref(riid) }) else {
            return E_INVALIDARG;
        };
        if is_pc_only_dstorage_iid(iid) || !iid_matches::<DStorageStatusArrayInner>(iid) {
            return E_NOINTERFACE;
        }
        let shared = DStorageStatusArrayShared::new(capacity as usize);
        let arr = ComObject::new_boxed(
            &DSTORAGE_STATUS_ARRAY_VTABLE,
            DStorageStatusArrayInner {
                shared: Arc::clone(&shared),
                host: Arc::downgrade(&obj.inner.host),
                self_addr: AtomicUsize::new(0),
            },
        );
        let raw = Box::into_raw(arr);
        let addr = raw as usize;
        // SAFETY: `raw` was just allocated and is exclusively owned before publication.
        unsafe { (*raw).inner.self_addr.store(addr, Ordering::Release) };
        obj.inner
            .host
            .dstorage_status_arrays
            .lock()
            .insert(addr, shared);
        // SAFETY: `ppv` verified non-null and aligned above.
        unsafe { ppv.write(raw.cast::<c_void>()) };
        S_OK
    })
}

unsafe extern "win64" fn factory_set_cpu_affinity(
    this: *mut DStorageFactoryXObject,
    affinity: u64,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        *obj.inner.cpu_affinity.lock() = affinity;
        S_OK
    })
}

unsafe extern "win64" fn factory_set_debug_flags(
    this: *mut DStorageFactoryXObject,
    flags: u32,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        if let Some(obj) = unsafe { checked_ref(this) } {
            obj.inner.debug_flags.store(flags, Ordering::Release);
        }
    });
}

unsafe extern "win64" fn factory_set_staging_buffer_size(
    this: *mut DStorageFactoryXObject,
    size: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !DSTORAGE_VALID_STAGING_SIZES.contains(&size) {
            return E_DSTORAGE_INVALID_STAGING_BUFFER_SIZE;
        }
        if obj.inner.open_file_count.load(Ordering::Acquire) > 0
            || obj.inner.live_queue_count.load(Ordering::Acquire) > 0
        {
            return E_DSTORAGE_STAGING_BUFFER_LOCKED;
        }
        obj.inner.staging_buffer_size.store(size, Ordering::Release);
        S_OK
    })
}

unsafe extern "win64" fn factory_get_stats(
    this: *mut DStorageFactoryXObject,
    stats: *mut DStorageStats,
) {
    hle_ffi_guard((), || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return;
        };
        let out = DStorageStats {
            current_open_file_count: obj.inner.open_file_count.load(Ordering::Acquire),
            normal_priority: DStoragePriorityStats {
                current_queue_count: obj.inner.live_queue_count.load(Ordering::Acquire),
                cumulative_queue_count: obj.inner.total_queues.load(Ordering::Relaxed),
                ..Default::default()
            },
            ..Default::default()
        };
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(stats, out) };
    });
}

unsafe extern "win64" fn factory_create_queue1(
    this: *mut DStorageFactoryXObject,
    desc: *const DStorageQueueDesc1,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Validated non-null and aligned.
        let Some(d) = (unsafe { checked_ref(desc) }) else {
            return E_INVALIDARG;
        };
        create_queue_impl(&obj.inner, *d, riid, ppv)
    })
}

/// Static `extern "win64"` vtable for [`DStorageFactoryXObject`].
pub static DSTORAGE_FACTORY_VTABLE: DStorageFactoryVtable = RawVtable([
    com_query_interface::<DStorageFactoryVtable, DStorageFactoryInner> as VtableSlot,
    com_add_ref::<DStorageFactoryVtable, DStorageFactoryInner> as VtableSlot,
    com_release::<DStorageFactoryVtable, DStorageFactoryInner> as VtableSlot,
    factory_create_queue as VtableSlot,
    factory_open_file as VtableSlot,
    factory_create_status_array as VtableSlot,
    factory_set_cpu_affinity as VtableSlot,
    factory_set_debug_flags as VtableSlot,
    factory_set_staging_buffer_size as VtableSlot,
    factory_get_stats as VtableSlot,
    factory_create_queue1 as VtableSlot,
]);

/// `dstorage!DStorageGetFactory` / `dstorage_xs!DStorageGetFactory` (`extern "win64"`).
///
/// # Safety
/// `riid` must point to a readable [`Guid`] and `ppv` must point to a writable `*mut c_void`.
pub unsafe extern "win64" fn DStorageGetFactory(
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if ppv.is_null() || !ppv.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: `ppv` verified non-null and aligned.
        unsafe { ppv.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned.
        let Some(iid) = (unsafe { checked_ref(riid) }) else {
            return E_INVALIDARG;
        };
        if is_pc_only_dstorage_iid(iid) || !iid_matches::<DStorageFactoryInner>(iid) {
            return E_NOINTERFACE;
        }

        with_active_host(E_FAIL, |host| {
            let factory = ComObject::new_boxed(
                &DSTORAGE_FACTORY_VTABLE,
                DStorageFactoryInner {
                    host: Arc::clone(host),
                    staging_buffer_size: AtomicU32::new(32u32 << 20),
                    debug_flags: AtomicU32::new(0),
                    cpu_affinity: Mutex::new(0),
                    open_file_count: Arc::new(AtomicU32::new(0)),
                    live_queue_count: Arc::new(AtomicU32::new(0)),
                    total_queues: AtomicU32::new(0),
                },
            );
            // SAFETY: `ppv` verified non-null and aligned above.
            unsafe { ppv.write(Box::into_raw(factory).cast::<c_void>()) };
            S_OK
        })
    })
}

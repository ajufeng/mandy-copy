//! Direct 1-layer `#[repr(C)]` COM object wrapper (`ComObject<V, T>`), RAII [`ComPtr`],
//! `extern "win64"` `IUnknown` / `ID3D12Object` methods, and per-object private data store.
//!
//! Every guest-facing COM vtable function strictly uses `extern "win64"` so Microsoft x64 ABI
//! registers (`RCX`, `RDX`, `R8`, `R9`, `XMM0..3`) are preserved identically on Windows and
//! Native Linux x86-64, and is wrapped in [`crate::ffi::ffi_guard`] so no Rust panic can ever
//! unwind across FFI.

use std::ffi::c_void;
use std::mem::{align_of, offset_of, size_of};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
use rustc_hash::FxHashMap;

use crate::ffi::{checked_mut, checked_ref, checked_slice, checked_write, ffi_guard};
use crate::types::{
    DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND, E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_NOTIMPL,
    E_POINTER, Guid, HResult, IID_IUNKNOWN, S_FALSE, S_OK,
};

/// Single type-erased vtable entry pointer.
pub type VtableSlot = *const ();

/// Fixed-size raw COM vtable array guaranteed `Sync` for static placement.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct RawVtable<const N: usize>(pub [VtableSlot; N]);

// SAFETY: Every slot in a `RawVtable` is an immutable static function address.
unsafe impl<const N: usize> Sync for RawVtable<N> {}

impl<const N: usize> RawVtable<N> {
    /// Returns the raw function pointer stored at `slot_index`.
    #[inline]
    pub const fn slot(&self, slot_index: usize) -> VtableSlot {
        self.0[slot_index]
    }
}

/// Trait implemented by typed inner payloads of [`ComObject<V, T>`].
pub trait ComClass: Sized {
    /// Human-readable debug class name (for diagnostics).
    const NAME: &'static str;
    /// Interface GUIDs accepted by `QueryInterface` (in addition to `IID_IUNKNOWN`).
    const IIDS: &'static [Guid];
}

/// 1-layer COM object header + typed payload (`#[repr(C)]`).
///
/// Exact retail Xbox console header layout (`d3d12/crates/leonida-gpu/src/object.rs:42-48`):
/// - `+0x00`: `vtable: &'static V` (8 bytes)
/// - `+0x08`: `object_flags: u32` (4 bytes; bits 0..=2 carry the console device index = `0`)
/// - `+0x0C`: `ref_count: AtomicU32` (4 bytes)
/// - `+0x10`: `inner: T`
#[repr(C)]
pub struct ComObject<V: 'static, T> {
    pub vtable: &'static V,
    pub object_flags: u32,
    pub ref_count: AtomicU32,
    pub inner: T,
}

// Compile-time header offset verification matching retail Xbox console object headers (`0x10` B).
const _: () = {
    type SampleObj = ComObject<RawVtable<4>, u64>;
    assert!(offset_of!(SampleObj, vtable) == 0x00);
    assert!(offset_of!(SampleObj, object_flags) == 0x08);
    assert!(offset_of!(SampleObj, ref_count) == 0x0C);
    assert!(offset_of!(SampleObj, inner) == 0x10);
    assert!(size_of::<ComObject<RawVtable<4>, ()>>() == 0x10);
};

impl<V: 'static, T> ComObject<V, T> {
    /// Heap-allocates a new [`ComObject`] with `object_flags = 0` and an initial refcount of `1`.
    pub fn new_boxed(vtable: &'static V, inner: T) -> Box<Self> {
        Box::new(Self {
            vtable,
            object_flags: 0,
            ref_count: AtomicU32::new(1),
            inner,
        })
    }

    /// Returns the current reference count (acquire load for diagnostics/tests).
    #[inline]
    pub fn ref_count(&self) -> u32 {
        self.ref_count.load(Ordering::Acquire)
    }

    /// Atomically increments `ref_count` without wrapping past `u32::MAX`, returning the new count.
    #[inline]
    pub fn saturating_add_ref(&self) -> u32 {
        let mut cur = self.ref_count.load(Ordering::Relaxed);
        loop {
            if cur == u32::MAX {
                return u32::MAX;
            }
            match self.ref_count.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return cur + 1,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Attempts to increment `ref_count` only if it is currently `> 0` (never resurrecting a
    /// dying object), returning `true` on success.
    #[inline]
    pub fn try_add_ref_alive(&self) -> bool {
        let mut cur = self.ref_count.load(Ordering::Acquire);
        while cur > 0 {
            if cur == u32::MAX {
                return true;
            }
            match self.ref_count.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
        false
    }
}

/// RAII smart pointer owning one COM reference to a [`ComObject<V, T>`].
pub struct ComPtr<V: 'static, T> {
    ptr: NonNull<ComObject<V, T>>,
}

// SAFETY: `ComPtr` transfers ownership of a COM reference to thread-safe `ComObject` payloads.
unsafe impl<V: 'static + Sync, T: Send + Sync> Send for ComPtr<V, T> {}
// SAFETY: Shared references to `ComPtr` only expose `&ComObject<V, T>`.
unsafe impl<V: 'static + Sync, T: Send + Sync> Sync for ComPtr<V, T> {}

impl<V: 'static, T> ComPtr<V, T> {
    /// Creates a new [`ComPtr`] from a freshly allocated `Box<ComObject<V, T>>` (refcount = 1).
    pub fn from_box(boxed: Box<ComObject<V, T>>) -> Self {
        let raw = Box::into_raw(boxed);
        // SAFETY: `Box::into_raw` always returns a non-null aligned pointer.
        let ptr = unsafe { NonNull::new_unchecked(raw) };
        Self { ptr }
    }

    /// Adopts an already-owned raw COM pointer without incrementing its reference count.
    ///
    /// # Safety
    /// `raw` must be null or a valid live `ComObject<V, T>` allocated via [`ComObject::new_boxed`]
    /// whose ownership of one reference is being transferred to this [`ComPtr`].
    pub unsafe fn from_raw_owned(raw: *mut ComObject<V, T>) -> Option<Self> {
        NonNull::new(raw).map(|ptr| Self { ptr })
    }

    /// Wraps a borrowed raw COM pointer, incrementing its reference count via saturating `AddRef`.
    ///
    /// # Safety
    /// `raw` must be null or a valid live `ComObject<V, T>` with `ref_count >= 1`.
    pub unsafe fn from_raw_addref(raw: *mut ComObject<V, T>) -> Option<Self> {
        let ptr = NonNull::new(raw)?;
        if !raw.is_aligned() {
            return None;
        }
        // SAFETY: Caller guarantees `raw` is a live `ComObject<V, T>`.
        unsafe { ptr.as_ref() }.saturating_add_ref();
        Some(Self { ptr })
    }

    /// Returns the raw COM pointer without altering the reference count.
    #[inline]
    pub fn as_raw(&self) -> *mut ComObject<V, T> {
        self.ptr.as_ptr()
    }

    /// Returns the type-erased `*mut c_void` COM interface pointer.
    #[inline]
    pub fn as_void_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr().cast()
    }

    /// Consumes this [`ComPtr`] and returns the raw pointer, transferring the reference to the caller.
    #[inline]
    pub fn into_raw(self) -> *mut ComObject<V, T> {
        let raw = self.ptr.as_ptr();
        std::mem::forget(self);
        raw
    }
}

impl<V: 'static, T> Deref for ComPtr<V, T> {
    type Target = ComObject<V, T>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `ComPtr` holds a live COM reference for its entire lifetime.
        unsafe { self.ptr.as_ref() }
    }
}

impl<V: 'static, T> Clone for ComPtr<V, T> {
    fn clone(&self) -> Self {
        self.saturating_add_ref();
        Self { ptr: self.ptr }
    }
}

impl<V: 'static, T> Drop for ComPtr<V, T> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` is a valid live `ComObject<V, T>` with at least 1 reference.
        unsafe {
            release_raw(self.ptr.as_ptr());
        }
    }
}

/// Decrements a [`ComObject`]'s refcount and frees it + its private data when reaching 0.
///
/// # Safety
/// `this` must be null or a valid pointer allocated via [`ComObject::new_boxed`].
pub unsafe fn release_raw<V: 'static, T>(this: *mut ComObject<V, T>) -> u32 {
    if this.is_null() || !this.is_aligned() {
        return 0;
    }
    // SAFETY: Caller guarantees `this` is a valid live `ComObject<V, T>`.
    let refs = unsafe { &(*this).ref_count };
    let mut cur = refs.load(Ordering::Acquire);
    while cur > 0 {
        match refs.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(1) => {
                clear_private_data_for(this as usize);
                // SAFETY: Reference count transitioned `1 -> 0`; we hold unique ownership.
                drop(unsafe { Box::from_raw(this) });
                return 0;
            }
            Ok(prev) => return prev - 1,
            Err(actual) => cur = actual,
        }
    }
    0
}

/// Checks whether `iid` matches `IID_IUNKNOWN` or any GUID in `known`.
///
/// # Safety
/// `iid` must be null or point to a valid, readable 16-byte [`Guid`].
pub unsafe fn matches_iid(iid: *const Guid, known: &[Guid]) -> bool {
    // SAFETY: Caller guarantees `iid` is null or points to a readable 16-byte `Guid`.
    let Some(g) = (unsafe { checked_ref(iid) }) else {
        return false;
    };
    *g == IID_IUNKNOWN || known.contains(g)
}

/// Hands a newly created [`ComObject<V, T>`] out through a COM `(riid, ppv_out)` pair.
///
/// - If `riid` is unrecognized, writes null (when `ppv_out` is non-null) and returns `E_NOINTERFACE`.
/// - If `ppv_out` is null (COM creation probe), drops `obj` and returns `S_FALSE`.
/// - Otherwise writes the raw pointer (refcount = 1) to `*ppv_out` and returns `S_OK`.
///
/// # Safety
/// `riid` must be null or a valid readable `Guid`; `ppv_out` must be null or a valid writable slot.
pub unsafe fn hand_out_com<V: 'static, T: ComClass>(
    obj: Box<ComObject<V, T>>,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    // SAFETY: Caller guarantees `riid` is null or readable.
    if !unsafe { matches_iid(riid, T::IIDS) } {
        if crate::trace::d3d12_trace_enabled() {
            // SAFETY: Validated for non-null and alignment.
            let g = unsafe { checked_ref(riid) };
            eprintln!("[d3d12x] hand_out_com({}) E_NOINTERFACE riid={g:?}", T::NAME);
        }
        // SAFETY: `checked_write` validates non-null and alignment before writing.
        unsafe { checked_write(ppv_out, std::ptr::null_mut()) };
        return E_NOINTERFACE;
    }
    if ppv_out.is_null() {
        return S_FALSE;
    }
    if !ppv_out.is_aligned() {
        return E_INVALIDARG;
    }
    let raw = Box::into_raw(obj).cast::<c_void>();
    // SAFETY: Checked non-null and aligned output slot.
    unsafe { ppv_out.write(raw) };
    S_OK
}

/// Generic `extern "win64"` `IUnknown::QueryInterface` (slot 0).
///
/// # Safety
/// `this`, `riid`, and `ppv_out` may be null (validated safely); when non-null they must point
/// to valid COM object / GUID / output pointer memory.
pub unsafe extern "win64" fn com_query_interface<V: 'static, T: ComClass>(
    this: *mut ComObject<V, T>,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if ppv_out.is_null() {
            return E_POINTER;
        }
        if !ppv_out.is_aligned() {
            return E_INVALIDARG;
        }
        // SAFETY: `this` validated for null and alignment by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        // SAFETY: Caller guarantees `riid` is null or a valid `Guid`.
        if unsafe { matches_iid(riid, T::IIDS) } {
            obj.saturating_add_ref();
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(this.cast()) };
            S_OK
        } else {
            if crate::trace::d3d12_trace_enabled() {
                // SAFETY: Validated for non-null and alignment.
                let g = unsafe { checked_ref(riid) };
                eprintln!("[d3d12x] {}::QueryInterface E_NOINTERFACE riid={g:?}", T::NAME);
            }
            // SAFETY: `ppv_out` verified non-null and aligned above.
            unsafe { ppv_out.write(std::ptr::null_mut()) };
            E_NOINTERFACE
        }
    })
}

/// Generic `extern "win64"` `IUnknown::AddRef` (slot 1).
///
/// # Safety
/// `this` must be null or a valid live `ComObject<V, T>`.
pub unsafe extern "win64" fn com_add_ref<V: 'static, T>(this: *mut ComObject<V, T>) -> u32 {
    ffi_guard(0, || {
        // SAFETY: `checked_ref` validates null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.saturating_add_ref()
    })
}

/// Generic `extern "win64"` `IUnknown::Release` (slot 2).
///
/// # Safety
/// `this` must be null or a valid live `ComObject<V, T>` allocated via [`ComObject::new_boxed`].
pub unsafe extern "win64" fn com_release<V: 'static, T>(this: *mut ComObject<V, T>) -> u32 {
    ffi_guard(0, || {
        // SAFETY: Caller passes a valid COM object pointer (or null, handled inside `release_raw`).
        unsafe { release_raw(this) }
    })
}

/// Fallback `extern "win64"` thunk for unimplemented vtable slots returning `E_NOTIMPL`.
///
/// # Safety
/// Always safe to invoke under `extern "win64"`; takes no arguments and returns `E_NOTIMPL`.
pub unsafe extern "win64" fn unimplemented_slot() -> HResult {
    E_NOTIMPL
}

/// Per-`(ComClass, SLOT)` diagnostic fallback `extern "win64"` thunk returning `E_NOTIMPL` while
/// reporting the exact class name and vtable slot index on first call (or every call when
/// `LEONIDA_VK_TRACE_D3D12=1`).
///
/// # Safety
/// Always safe to invoke under `extern "win64"`; inspects only the four integer register args
/// without dereferencing them and returns `E_NOTIMPL`.
pub unsafe extern "win64" fn unimplemented_vtable_slot<T: ComClass, const SLOT: usize>(
    a0: usize,
    a1: usize,
    a2: usize,
    a3: usize,
) -> HResult {
    ffi_guard(E_NOTIMPL, || {
        crate::trace::note_unimplemented_slot(T::NAME, SLOT, a0, a1, a2, a3);
        E_NOTIMPL
    })
}

/// Thread-safe wrapper around a guest `IUnknown*` stored via `SetPrivateDataInterface`.
struct SendComInterface(*mut c_void);

// SAFETY: COM interface pointers stored in `SetPrivateDataInterface` are accessed exclusively via
// `IUnknown::AddRef` / `IUnknown::Release` outside all internal locks.
unsafe impl Send for SendComInterface {}

enum PrivateEntry {
    Bytes(Vec<u8>),
    Interface(SendComInterface),
}

type PrivateDataMap = FxHashMap<(usize, Guid), PrivateEntry>;

/// Invokes `IUnknown::AddRef` (vtable slot 1, `extern "win64"`) on an arbitrary COM interface.
///
/// # Safety
/// `iface` must be a live COM interface pointer whose `+0x00` word points to an `IUnknown` vtable.
unsafe fn iunknown_add_ref(iface: *mut c_void) {
    if iface.is_null() || !(iface as usize).is_multiple_of(align_of::<usize>()) {
        return;
    }
    // SAFETY: Non-null, pointer-aligned COM interface; slot 0 of object is vtable pointer.
    let vtable = unsafe { *(iface as *const *const VtableSlot) };
    if vtable.is_null() || !(vtable as usize).is_multiple_of(align_of::<usize>()) {
        return;
    }
    // SAFETY: `IUnknown` vtable slot 1 is `AddRef(this) -> u32` (`extern "win64"`).
    let slot_ptr = unsafe { *vtable.add(1) };
    // SAFETY: Thin function pointer matches `extern "win64" fn(*mut c_void) -> u32`.
    let add_ref: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(slot_ptr) };
    // SAFETY: Invoking `IUnknown::AddRef` on caller-supplied live interface.
    let _ = unsafe { add_ref(iface) };
}

/// Invokes `IUnknown::Release` (vtable slot 2, `extern "win64"`) on an arbitrary COM interface.
///
/// # Safety
/// `iface` must be a live COM interface pointer previously retained via `AddRef`.
unsafe fn iunknown_release(iface: *mut c_void) {
    if iface.is_null() || !(iface as usize).is_multiple_of(align_of::<usize>()) {
        return;
    }
    // SAFETY: Non-null, pointer-aligned COM interface; slot 0 of object is vtable pointer.
    let vtable = unsafe { *(iface as *const *const VtableSlot) };
    if vtable.is_null() || !(vtable as usize).is_multiple_of(align_of::<usize>()) {
        return;
    }
    // SAFETY: `IUnknown` vtable slot 2 is `Release(this) -> u32` (`extern "win64"`).
    let slot_ptr = unsafe { *vtable.add(2) };
    // SAFETY: Thin function pointer matches `extern "win64" fn(*mut c_void) -> u32`.
    let release: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(slot_ptr) };
    // SAFETY: Invoking `IUnknown::Release` outside all internal locks.
    let _ = unsafe { release(iface) };
}

fn release_evicted_entry(entry: Option<PrivateEntry>) {
    if let Some(PrivateEntry::Interface(iface)) = entry {
        // SAFETY: `iface.0` was retained via `iunknown_add_ref` when inserted and lock is dropped.
        unsafe { iunknown_release(iface.0) };
    }
}

/// Global private-data table backing `ID3D12Object` slots 3–6 (`GetPrivateData`,
/// `SetPrivateData`, `SetPrivateDataInterface`, `SetName`).
fn private_data_store() -> &'static Mutex<PrivateDataMap> {
    static STORE: OnceLock<Mutex<PrivateDataMap>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(FxHashMap::default()))
}

fn clear_private_data_for(addr: usize) {
    let mut to_release = Vec::new();
    {
        let mut map = private_data_store().lock();
        let keys: Vec<(usize, Guid)> = map
            .keys()
            .copied()
            .filter(|&(obj_addr, _)| obj_addr == addr)
            .collect();
        for key in keys {
            if let Some(PrivateEntry::Interface(iface)) = map.remove(&key) {
                to_release.push(iface);
            }
        }
    }
    // Release attached COM interfaces strictly outside `private_data_store()` lock to prevent
    // re-entrant deadlocks if a released interface also destroys a `ComObject`.
    for iface in to_release {
        // SAFETY: Each `iface` was retained via `AddRef` when stored and lock is not held.
        unsafe { iunknown_release(iface.0) };
    }
}

/// Standard `ID3D12Object::GetPrivateData` (`extern "win64"`, slot 3).
///
/// # Safety
/// All pointers may be null (validated safely); non-null pointers must be valid for the requested size.
pub unsafe extern "win64" fn object_get_private_data(
    this: *mut c_void,
    guid: *const Guid,
    p_data_size: *mut u32,
    p_data: *mut u8,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: Checked non-null and alignment via `checked_ref` / `checked_mut`.
        let (Some(&key), Some(size_ref)) = (unsafe { checked_ref(guid) }, unsafe {
            checked_mut(p_data_size)
        }) else {
            return E_INVALIDARG;
        };
        let mut addref_iface: *mut c_void = std::ptr::null_mut();
        let hr = {
            let map = private_data_store().lock();
            let Some(entry) = map.get(&(this as usize, key)) else {
                *size_ref = 0;
                return DXGI_ERROR_NOT_FOUND;
            };
            match entry {
                PrivateEntry::Bytes(bytes) => {
                    let len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
                    let room = std::mem::replace(size_ref, len);
                    if p_data.is_null() {
                        S_OK
                    } else if room < len {
                        DXGI_ERROR_MORE_DATA
                    } else {
                        // SAFETY: Caller supplied `room >= len` writable bytes at `p_data`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p_data, bytes.len());
                        }
                        S_OK
                    }
                }
                PrivateEntry::Interface(iface) => {
                    let len = size_of::<*mut c_void>() as u32;
                    let room = std::mem::replace(size_ref, len);
                    if p_data.is_null() {
                        S_OK
                    } else if room < len {
                        DXGI_ERROR_MORE_DATA
                    } else {
                        addref_iface = iface.0;
                        S_OK
                    }
                }
            }
        };
        if hr == S_OK && !addref_iface.is_null() && !p_data.is_null() {
            // SAFETY: AddRef strictly outside lock, then write pointer to caller's buffer.
            unsafe {
                iunknown_add_ref(addref_iface);
                p_data.cast::<*mut c_void>().write_unaligned(addref_iface);
            }
        }
        hr
    })
}

/// Standard `ID3D12Object::SetPrivateData` (`extern "win64"`, slot 4).
///
/// # Safety
/// All pointers may be null (validated safely); non-null `p_data` must hold `data_size` readable bytes.
pub unsafe extern "win64" fn object_set_private_data(
    this: *mut c_void,
    guid: *const Guid,
    data_size: u32,
    p_data: *const u8,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(&key) = (unsafe { checked_ref(guid) }) else {
            return E_INVALIDARG;
        };
        if data_size > 0 && p_data.is_null() {
            return E_INVALIDARG;
        }
        let evicted = {
            let mut map = private_data_store().lock();
            if data_size == 0 || p_data.is_null() {
                map.remove(&(this as usize, key))
            } else {
                // SAFETY: Non-null byte slice validated for `isize::MAX` bounds.
                let Some(slice) = (unsafe { checked_slice(p_data, data_size as usize) }) else {
                    return E_INVALIDARG;
                };
                map.insert((this as usize, key), PrivateEntry::Bytes(slice.to_vec()))
            }
        };
        release_evicted_entry(evicted);
        S_OK
    })
}

/// Standard `ID3D12Object::SetPrivateDataInterface` (`extern "win64"`, slot 5).
///
/// Retains `p_data` via `IUnknown::AddRef` (when non-null) and releases any replaced interface
/// strictly outside internal locks.
///
/// # Safety
/// Pointers are validated against null and alignment before any use; non-null `p_data` must point
/// to a valid COM `IUnknown` object.
pub unsafe extern "win64" fn object_set_private_data_interface(
    this: *mut c_void,
    guid: *const Guid,
    p_data: *const c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let Some(&key) = (unsafe { checked_ref(guid) }) else {
            return E_INVALIDARG;
        };
        if !p_data.is_null() {
            if !(p_data as usize).is_multiple_of(align_of::<usize>()) {
                return E_INVALIDARG;
            }
            // SAFETY: Caller passed a live COM `IUnknown*`; retain outside lock.
            unsafe { iunknown_add_ref(p_data.cast_mut()) };
        }
        let evicted = {
            let mut map = private_data_store().lock();
            if p_data.is_null() {
                map.remove(&(this as usize, key))
            } else {
                map.insert(
                    (this as usize, key),
                    PrivateEntry::Interface(SendComInterface(p_data.cast_mut())),
                )
            }
        };
        release_evicted_entry(evicted);
        S_OK
    })
}

/// GUID used internally to store `ID3D12Object::SetName` UTF-16 debug names.
const IID_DEBUG_OBJECT_NAME_W: Guid = Guid::new(
    0x429b_8c22,
    0x9188,
    0x4b0c,
    [0x87, 0x42, 0xac, 0xb0, 0xbf, 0x85, 0xc2, 0x00],
);

/// Standard `ID3D12Object::SetName` (`extern "win64"`, slot 6).
///
/// # Safety
/// `name` must be null or point to a NUL-terminated UTF-16 string.
pub unsafe extern "win64" fn object_set_name(this: *mut c_void, name: *const u16) -> HResult {
    ffi_guard(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        if name.is_null() {
            let evicted = private_data_store()
                .lock()
                .remove(&(this as usize, IID_DEBUG_OBJECT_NAME_W));
            release_evicted_entry(evicted);
            return S_OK;
        }
        if !name.is_aligned() {
            return E_INVALIDARG;
        }
        // Cap length defensively so an unterminated guest pointer cannot scan forever.
        let mut len = 0usize;
        while len < 1024 {
            // SAFETY: Reading bounded NUL-terminated UTF-16 string supplied by caller.
            if unsafe { *name.add(len) } == 0 {
                break;
            }
            len += 1;
        }
        // SAFETY: `len` aligned u16 elements were verified readable above.
        let words = unsafe { std::slice::from_raw_parts(name, len) };
        let mut bytes = Vec::with_capacity(len * 2);
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        let evicted = private_data_store()
            .lock()
            .insert((this as usize, IID_DEBUG_OBJECT_NAME_W), PrivateEntry::Bytes(bytes));
        release_evicted_entry(evicted);
        S_OK
    })
}

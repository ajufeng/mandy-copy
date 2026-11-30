//! `xgameruntime.dll` & `gameplatformservices.dll` dynamic runtime thunk entrypoints
//! (`InitializeApiImpl`, `InitializeApiImplEx`, `InitializeApiImplEx2`, `UninitializeApiImpl`,
//! `QueryApiImpl`, `GetApiVersionImpl`, `XErrorReport`) and offline COM runtime classes
//! (`extern "win64"`).
//!
//! Titles statically linked against `xgameruntime.lib` load `xgameruntime.dll` dynamically via
//! `LoadLibraryExW` and resolve runtime classes via `QueryApiImpl`. Every class served here
//! operates strictly offline (zero Xbox Live or network access).

#![allow(non_snake_case)]

pub(crate) mod gamesave;
mod gamesave_fs;
pub(crate) mod p2_stubs;
pub(crate) mod pkg_sys;
pub(crate) mod store;
pub(crate) mod store_ui;
pub(crate) mod threading;
pub(crate) mod user_net;
pub(crate) mod xasync;

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use parking_lot::Mutex;
use vk_d3d12x::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_ascii_z};
use crate::xgameruntime::{
    HRESULT_INSUFFICIENT_BUFFER, XGameRuntimeInitialize, XGameRuntimeUninitialize,
};

/// `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)` (`0x8007_0032`).
pub const HRESULT_NOT_SUPPORTED: HResult = 0x8007_0032u32 as i32;
/// `E_NOTIMPL` (`0x8000_4001`).
pub const E_NOTIMPL: HResult = 0x8000_4001u32 as i32;
/// Standard `IID_IUnknown` (`00000000-0000-0000-c000-000000000046`).
pub const IID_IUNKNOWN: Guid = Guid::new(0x0000_0000, 0x0000, 0x0000, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);

/// `XErrorImpl` class/interface GUID (`8ca467f7-22e8-4096-8456-bb8aa13f79d8`).
pub const CLSID_XERROR: Guid = Guid::new(
    0x8ca4_67f7,
    0x22e8,
    0x4096,
    [0x84, 0x56, 0xbb, 0x8a, 0xa1, 0x3f, 0x79, 0xd8],
);

const OFFLINE_API_VERSION: u64 = 1;
const MAX_ERR_MSG_BYTES: usize = 512;

static API_INIT_REFS: AtomicU32 = AtomicU32::new(0);
static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

/// A static COM vtable backing a process-wide offline `xgameruntime` runtime class.
#[repr(transparent)]
pub struct RuntimeVtable<const N: usize>(pub [*const (); N]);

// SAFETY: Static arrays of `extern "win64"` function pointers are immutable and thread-safe.
unsafe impl<const N: usize> Sync for RuntimeVtable<N> {}

/// Process-wide singleton COM object handed out by `QueryApiImpl`.
#[repr(C)]
pub struct RuntimeObject {
    pub vtable: *const *const (),
    pub area: &'static str,
    pub class_id: Guid,
    pub iids: &'static [Guid],
    pub refs: AtomicU32,
}

// SAFETY: `vtable` points to a static `RuntimeVtable`, `area`/`iids` are `'static`, and `refs` is atomic.
unsafe impl Sync for RuntimeObject {}

impl RuntimeObject {
    pub const fn new<const N: usize>(
        area: &'static str,
        class_id: Guid,
        iids: &'static [Guid],
        vtable: &'static RuntimeVtable<N>,
    ) -> Self {
        Self {
            vtable: vtable.0.as_ptr(),
            area,
            class_id,
            iids,
            refs: AtomicU32::new(1),
        }
    }

    pub fn supports_iid(&self, iid: &Guid) -> bool {
        *iid == IID_IUNKNOWN || *iid == self.class_id || self.iids.contains(iid)
    }
}

/// One `(class_id, interface_id, object)` binding served by [`QueryApiImpl`].
pub type RuntimeBinding = (Guid, Guid, &'static RuntimeObject);

/// `IUnknown::QueryInterface` (`extern "win64"`) for [`RuntimeObject`].
///
/// # Safety
/// `this`, `iid`, and `out` must obey Win64 COM pointer contracts.
pub unsafe extern "win64" fn runtime_query_interface(
    this: *const RuntimeObject,
    iid: *const Guid,
    out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_NOINTERFACE, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(obj), Some(req_iid)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if obj.supports_iid(req_iid) {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write((obj as *const RuntimeObject).cast_mut().cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

/// `IUnknown::AddRef` (`extern "win64"`) for singleton [`RuntimeObject`].
///
/// # Safety
/// `this` must be null or point to a valid [`RuntimeObject`].
pub unsafe extern "win64" fn runtime_add_ref(this: *const RuntimeObject) -> u32 {
    hle_ffi_guard(1, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(1, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

/// `IUnknown::Release` (`extern "win64"`) for singleton [`RuntimeObject`] (never frees static object).
///
/// # Safety
/// `this` must be null or point to a valid [`RuntimeObject`].
pub unsafe extern "win64" fn runtime_release(this: *const RuntimeObject) -> u32 {
    hle_ffi_guard(1, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 1;
        };
        let mut prev = obj.refs.load(Ordering::Relaxed);
        while prev > 1 {
            match obj
                .refs
                .compare_exchange_weak(prev, prev - 1, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return prev - 1,
                Err(next) => prev = next,
            }
        }
        1
    })
}

/// Fallback slot for unimplemented optional methods on runtime classes.
///
/// # Safety
/// `this` must be null or point to a valid [`RuntimeObject`].
pub unsafe extern "win64" fn missing_slot<const SLOT: usize>(this: *const RuntimeObject) -> HResult {
    hle_ffi_guard(E_NOTIMPL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let area = unsafe { checked_ref(this) }.map_or("unknown", |o| o.area);
        tracing::warn!(
            area,
            slot = SLOT,
            offset = format_args!("{:#x}", SLOT * 8),
            "xgameruntime runtime method not implemented (offline)"
        );
        E_NOTIMPL
    })
}

/// Writes `value` into `out` after checking non-null and alignment.
pub(crate) fn put_out<T>(out: *mut T, value: T) -> HResult {
    // SAFETY: `checked_write` validates non-null and alignment.
    if unsafe { checked_write(out, value) } {
        S_OK
    } else {
        E_INVALIDARG
    }
}

/// Copies a NUL-terminated UTF-8 string into a caller buffer, writing `used` when non-null.
pub(crate) fn put_c_string(
    text: &str,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HResult {
    let needed = text.len() + 1;
    if buffer.is_null() || size < needed {
        return HRESULT_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `buffer` is non-null and caller guarantees `size >= needed` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(text.as_ptr(), buffer, text.len());
        buffer.add(text.len()).write(0);
    }
    if !used.is_null() {
        // SAFETY: `checked_write` validates non-null and alignment.
        let _ = unsafe { checked_write(used, needed) };
    }
    S_OK
}

/// Allocates a non-zero callback registration token for offline events that never fire.
pub(crate) fn next_token() -> u64 {
    NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)
}

// ---- XErrorImpl (8ca467f7-22e8-4096-8456-bb8aa13f79d8) ---------------------

type XErrorCallback = unsafe extern "win64" fn(hr: HResult, message: *const u8, ctx: *mut c_void) -> u8;

static ERROR_CALLBACK: Mutex<Option<(XErrorCallback, usize)>> = Mutex::new(None);

unsafe extern "win64" fn error_report_slot(
    _this: *const RuntimeObject,
    hr: HResult,
    message: *const u8,
) -> u8 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and bounded by `read_ascii_z`.
        let msg = unsafe { read_ascii_z(message, MAX_ERR_MSG_BYTES) }.unwrap_or_default();
        tracing::warn!(
            hr = format_args!("{:#010x}", hr as u32),
            message = %msg,
            "xgameruntime::XErrorImpl::Report"
        );
        let cb = *ERROR_CALLBACK.lock();
        if let Some((func, ctx)) = cb {
            // SAFETY: Guest registered a valid `extern "win64"` callback and context.
            return unsafe { func(hr, message, ctx as *mut c_void) };
        }
        0
    })
}

unsafe extern "win64" fn error_set_callback_slot(
    _this: *const RuntimeObject,
    callback: Option<XErrorCallback>,
    context: *mut c_void,
) {
    hle_ffi_guard((), || {
        *ERROR_CALLBACK.lock() = callback.map(|cb| (cb, context as usize));
    });
}

unsafe extern "win64" fn error_set_options_slot(
    _this: *const RuntimeObject,
    _opts_debug: u32,
    _opts_release: u32,
) {
}

static ERROR_VTABLE: RuntimeVtable<6> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    error_report_slot as *const (),       // 3: XErrorReport
    error_set_callback_slot as *const (), // 4: XErrorSetCallback
    error_set_options_slot as *const (),  // 5: XErrorSetOptions
]);

static ERROR_OBJECT: RuntimeObject =
    RuntimeObject::new("error", CLSID_XERROR, &[], &ERROR_VTABLE);

const ERROR_BINDINGS: &[RuntimeBinding] = &[(CLSID_XERROR, CLSID_XERROR, &ERROR_OBJECT)];

const ALL_BINDINGS: &[&[RuntimeBinding]] = &[
    threading::BINDINGS,
    ERROR_BINDINGS,
    user_net::BINDINGS,
    pkg_sys::BINDINGS,
    gamesave::BINDINGS,
    store_ui::BINDINGS,
    p2_stubs::BINDINGS,
];

fn lookup_runtime_object(class_id: &Guid, interface_id: &Guid) -> Option<&'static RuntimeObject> {
    for group in ALL_BINDINGS {
        for &(cls, iid, obj) in *group {
            if cls == *class_id && (iid == *interface_id || *interface_id == IID_IUNKNOWN) {
                return Some(obj);
            }
        }
    }
    None
}

fn format_guid(g: &Guid) -> String {
    format!(
        "{:08x}-{:04x}-{:04x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        g.data1,
        g.data2,
        g.data3,
        g.data4[0],
        g.data4[1],
        g.data4[2],
        g.data4[3],
        g.data4[4],
        g.data4[5],
        g.data4[6],
        g.data4[7],
    )
}

/// `xgameruntime!InitializeApiImpl` (`extern "win64"`).
pub extern "win64" fn InitializeApiImpl(gdk_ver: u32, gs_ver: u32) -> HResult {
    hle_ffi_guard(S_OK, || {
        if API_INIT_REFS.fetch_add(1, Ordering::AcqRel) == 0 {
            tracing::info!(gdk_ver, gs_ver, "xgameruntime::InitializeApiImpl (offline)");
        }
        XGameRuntimeInitialize()
    })
}

/// `xgameruntime!InitializeApiImplEx` (`extern "win64"`).
pub extern "win64" fn InitializeApiImplEx(gdk_ver: u32, gs_ver: u32, mode: u8) -> HResult {
    hle_ffi_guard(S_OK, || {
        if API_INIT_REFS.fetch_add(1, Ordering::AcqRel) == 0 {
            tracing::info!(
                gdk_ver,
                gs_ver,
                mode,
                "xgameruntime::InitializeApiImplEx (offline)"
            );
        }
        XGameRuntimeInitialize()
    })
}

/// `xgameruntime!InitializeApiImplEx2` (`extern "win64"`).
pub extern "win64" fn InitializeApiImplEx2(
    gdk_ver: u32,
    gs_ver: u32,
    mode: u8,
    _options: *const c_void,
) -> HResult {
    hle_ffi_guard(S_OK, || {
        if API_INIT_REFS.fetch_add(1, Ordering::AcqRel) == 0 {
            tracing::info!(
                gdk_ver,
                gs_ver,
                mode,
                "xgameruntime::InitializeApiImplEx2 (offline)"
            );
        }
        XGameRuntimeInitialize()
    })
}

/// `xgameruntime!UninitializeApiImpl` (`extern "win64"`).
pub extern "win64" fn UninitializeApiImpl() -> HResult {
    hle_ffi_guard(S_OK, || {
        let mut cur = API_INIT_REFS.load(Ordering::Acquire);
        while cur > 0 {
            match API_INIT_REFS.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
        XGameRuntimeUninitialize();
        S_OK
    })
}

/// `xgameruntime!QueryApiImpl` / `gameplatformservices!QueryApiImpl` (`extern "win64"`).
///
/// # Safety
/// `class_id` and `interface_id` may be null or readable `Guid` pointers; `out` may be null or
/// an aligned writable `*mut *mut c_void`.
pub unsafe extern "win64" fn QueryApiImpl(
    class_id: *const Guid,
    interface_id: *const Guid,
    out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(HRESULT_NOT_SUPPORTED, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(out, ptr::null_mut()) };
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let (Some(cls), Some(iid)) = (
            unsafe { checked_ref(class_id) },
            unsafe { checked_ref(interface_id) },
        ) else {
            return HRESULT_NOT_SUPPORTED;
        };
        if let Some(obj) = lookup_runtime_object(cls, iid) {
            if out.is_null() || !out.is_aligned() {
                return E_POINTER;
            }
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write((obj as *const RuntimeObject).cast_mut().cast()) };
            return S_OK;
        }
        tracing::warn!(
            class_id = %format_guid(cls),
            interface_id = %format_guid(iid),
            "xgameruntime::QueryApiImpl requested unimplemented runtime class (offline)"
        );
        HRESULT_NOT_SUPPORTED
    })
}

/// `gameplatformservices!GetApiVersionImpl` (`extern "win64"`).
///
/// # Safety
/// `first` and `second` may be null or aligned writable `*mut u64`.
pub unsafe extern "win64" fn GetApiVersionImpl(first: *mut u64, second: *mut u64) -> HResult {
    hle_ffi_guard(S_OK, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe {
            checked_write(first, OFFLINE_API_VERSION);
            checked_write(second, OFFLINE_API_VERSION);
        }
        S_OK
    })
}

/// `xgameruntime!XErrorReport` (`extern "win64"`): logs an error report locally and returns `S_OK`.
///
/// # Safety
/// `message` may be null or a readable NUL-terminated ASCII/UTF-8 string.
pub unsafe extern "win64" fn XErrorReport(hr: HResult, message: *const u8) -> HResult {
    hle_ffi_guard(S_OK, || {
        // SAFETY: Validated non-null and bounded by `read_ascii_z`.
        let msg = unsafe { read_ascii_z(message, MAX_ERR_MSG_BYTES) }.unwrap_or_default();
        tracing::warn!(
            hr = format_args!("{:#010x}", hr as u32),
            message = %msg,
            "xgameruntime::XErrorReport"
        );
        S_OK
    })
}

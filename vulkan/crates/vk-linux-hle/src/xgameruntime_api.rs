//! `xgameruntime.dll` & `gameplatformservices.dll` dynamic runtime thunk entrypoints
//! (`InitializeApiImpl`, `InitializeApiImplEx`, `InitializeApiImplEx2`, `UninitializeApiImpl`,
//! `QueryApiImpl`, `GetApiVersionImpl`, `XErrorReport`) (`extern "win64"`).
//!
//! Titles statically linked against `xgameruntime.lib` load `xgameruntime.dll` dynamically via
//! `LoadLibraryExW` and resolve these entrypoints via `GetProcAddress`. All operations stay
//! strictly offline (zero Xbox Live or network access).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use vk_d3d12x::{Guid, HResult, S_OK};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_ascii_z};
use crate::xgameruntime::{XGameRuntimeInitialize, XGameRuntimeUninitialize};

/// `HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED)` (`0x8007_0032`).
pub const HRESULT_NOT_SUPPORTED: HResult = 0x8007_0032u32 as i32;

const OFFLINE_API_VERSION: u64 = 1;
const MAX_ERR_MSG_BYTES: usize = 512;

static API_INIT_REFS: AtomicU32 = AtomicU32::new(0);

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
        let cls_str = unsafe { checked_ref(class_id) }
            .map(format_guid)
            .unwrap_or_else(|| String::from("(null)"));
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let iid_str = unsafe { checked_ref(interface_id) }
            .map(format_guid)
            .unwrap_or_else(|| String::from("(null)"));
        tracing::warn!(
            class_id = %cls_str,
            interface_id = %iid_str,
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

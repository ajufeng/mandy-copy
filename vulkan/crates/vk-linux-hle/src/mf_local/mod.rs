//! Clean-room local-only Media Foundation (`MFPlat.DLL`, `MFReadWrite.dll`) COM objects
//! (`extern "win64"`): `IMFAttributes`, `IMFMediaType`, `IMFSourceResolver`, `IMFMediaSource`,
//! and `IMFSourceReader`.
//!
//! Strictly offline: blocks `http`, `https`, `rtsp`, `ftp`, `mms`, UNC shares (`\\server\share`,
//! `//server/share`, `\\?\UNC\...`, `file://remote/...`), and all non-local URL schemes with
//! [`MF_E_UNSUPPORTED_SCHEME`], and jails every local path strictly through [`crate::vfs::SandboxedVfs`].

use std::ffi::c_void;
use std::fs::File;
use std::path::PathBuf;
use std::ptr;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::Mutex;
mod attributes;

use rustc_hash::FxHashSet;
use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{checked_ref, checked_write, hle_ffi_guard, read_utf16_z};
use crate::dstorage_abi::{E_ACCESSDENIED, HRESULT_ERROR_FILE_NOT_FOUND};
use crate::host_state::with_active_host;
use crate::vfs::{DriveTarget, classify_guest_drive};
use crate::win32_ntuser_mf::MF_E_UNSUPPORTED_BYTESTREAM_TYPE;

/// `MF_E_UNSUPPORTED_SCHEME` (`0xC00D_36C3`).
pub const MF_E_UNSUPPORTED_SCHEME: HResult = 0xC00D_36C3u32 as i32;
/// `MF_E_ATTRIBUTENOTFOUND` (`0xC00D_36E6`).
pub const MF_E_ATTRIBUTENOTFOUND: HResult = 0xC00D_36E6u32 as i32;
/// `MF_E_INVALIDTYPE` (`0xC00D_36BD`).
pub const MF_E_INVALIDTYPE: HResult = 0xC00D_36BDu32 as i32;
/// `MF_E_INVALIDSTREAMNUMBER` (`0xC00D_36B3`).
pub const MF_E_INVALIDSTREAMNUMBER: HResult = 0xC00D_36B3u32 as i32;
/// `E_NOTIMPL` (`0x8000_4001`).
pub(super) const E_NOTIMPL: HResult = 0x8000_4001u32 as i32;

/// `MF_OBJECT_MEDIASOURCE` (`0`).
pub const MF_OBJECT_MEDIASOURCE: u32 = 0;
/// `MF_SOURCE_READERF_ENDOFSTREAM` (`0x0000_0002`).
pub const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x0000_0002;

pub(super) const IID_IUNKNOWN: Guid = Guid::new(0x0000_0000, 0x0000, 0x0000, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
/// `IID_IMFAttributes` (`2cd2d921-c447-44a7-a13c-4adabfc247e3`).
pub const IID_IMF_ATTRIBUTES: Guid = Guid::new(
    0x2cd2_d921,
    0xc447,
    0x44a7,
    [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3],
);
/// `IID_IMFMediaType` (`44ae0fa8-ea31-4109-8d2e-4cae4997c555`).
pub const IID_IMF_MEDIA_TYPE: Guid = Guid::new(
    0x44ae_0fa8,
    0xea31,
    0x4109,
    [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55],
);
/// `IID_IMFSourceResolver` (`fbe5a32d-a497-4b61-bb85-97b1a848a6e3`).
pub const IID_IMF_SOURCE_RESOLVER: Guid = Guid::new(
    0xfbe5_a32d,
    0xa497,
    0x4b61,
    [0xbb, 0x85, 0x97, 0xb1, 0xa8, 0x48, 0xa6, 0xe3],
);
/// `IID_IMFMediaSource` (`279a808d-aec7-40c8-9c6b-a6b492c78a66`).
pub const IID_IMF_MEDIA_SOURCE: Guid = Guid::new(
    0x279a_808d,
    0xaec7,
    0x40c8,
    [0x9c, 0x6b, 0xa6, 0xb4, 0x92, 0xc7, 0x8a, 0x66],
);
/// `IID_IMFSourceReader` (`70ae66f2-c809-4e4f-8915-bdcb406b7993`).
pub const IID_IMF_SOURCE_READER: Guid = Guid::new(
    0x70ae_66f2,
    0xc809,
    0x4e4f,
    [0x89, 0x15, 0xbd, 0xcb, 0x40, 0x6b, 0x79, 0x93],
);
/// `MF_MT_MAJOR_TYPE` (`48eba18e-f8c9-4687-bf11-0a74c9f96a8f`).
pub const MF_MT_MAJOR_TYPE: Guid = Guid::new(
    0x48eb_a18e,
    0xf8c9,
    0x4687,
    [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f],
);

pub(super) const MAX_URL_UNITS: usize = 4096;

static LIVE_SOURCES: LazyLock<Mutex<FxHashSet<usize>>> =
    LazyLock::new(|| Mutex::new(FxHashSet::default()));

// ============================================================================
// URL Validation & VFS Jail Resolution
// ============================================================================

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(hex) = b.get(i + 1..i + 3)
            && hex.iter().all(|c| c.is_ascii_hexdigit())
            && let Ok(hs) = std::str::from_utf8(hex)
            && let Ok(v) = u8::from_str_radix(hs, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Validates a Media Foundation URL and strips local `file://` schemes, rejecting all network
/// schemes (`http`, `https`, `rtsp`, `ftp`, etc.) and UNC paths with [`MF_E_UNSUPPORTED_SCHEME`].
pub fn extract_local_mf_guest_path(raw: &str) -> Result<String, HResult> {
    if raw.contains('\0') {
        return Err(E_INVALIDARG);
    }
    let raw = raw.trim_start();
    if raw.is_empty() {
        return Err(E_INVALIDARG);
    }
    let is_drive = |s: &str| {
        let b = s.as_bytes();
        b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
    };
    let is_share = |s: &str| {
        let b = s.as_bytes();
        b.len() >= 2 && b[..2].iter().all(|c| *c == b'/' || *c == b'\\')
    };

    if let Some(rest) = raw
        .strip_prefix(r"\\?\")
        .or_else(|| raw.strip_prefix(r"\??\"))
    {
        if !is_drive(rest) {
            return Err(MF_E_UNSUPPORTED_SCHEME);
        }
        return Ok(raw.to_owned());
    }
    if is_share(raw) {
        return Err(MF_E_UNSUPPORTED_SCHEME);
    }
    if is_drive(raw) {
        return Ok(raw.to_owned());
    }
    if let Some((scheme, rest)) = raw.split_once(':').filter(|(s, _)| {
        s.len() > 1
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
    }) {
        if !scheme.eq_ignore_ascii_case("file") {
            return Err(MF_E_UNSUPPORTED_SCHEME);
        }
        let path_part = if let Some(after) = rest.strip_prefix("//") {
            let host = after.split(['/', '\\']).next().unwrap_or("");
            if !host.is_empty() && !host.eq_ignore_ascii_case("localhost") {
                return Err(MF_E_UNSUPPORTED_SCHEME);
            }
            &after[host.len()..]
        } else {
            rest
        };
        let whole = percent_decode(path_part);
        if is_share(&whole) {
            return Err(MF_E_UNSUPPORTED_SCHEME);
        }
        let cleaned = percent_decode(path_part.trim_start_matches(['/', '\\'])).replace('/', "\\");
        if cleaned.is_empty() || cleaned.contains('\0') {
            return Err(E_INVALIDARG);
        }
        return Ok(cleaned);
    }
    Ok(raw.to_owned())
}

fn resolve_jailed_local_file(guest_path: &str) -> Result<PathBuf, HResult> {
    with_active_host(Err(E_ACCESSDENIED), |host| {
        let overlay = host.fs_extra.lock().writable_overlay.clone();
        let game = host.vfs.as_ref();
        let res = match classify_guest_drive(guest_path) {
            DriveTarget::GameReadOnly => game
                .ok_or(crate::abi::ERROR_ACCESS_DENIED)
                .and_then(|v| v.resolve_existing_file(guest_path)),
            DriveTarget::WritableOverlay => overlay
                .as_ref()
                .ok_or(crate::abi::ERROR_ACCESS_DENIED)
                .and_then(|v| v.resolve_existing_file(guest_path)),
            DriveTarget::Default => {
                if let Some(ref ov) = overlay {
                    match ov.resolve_existing_file(guest_path) {
                        Ok(p) => Ok(p),
                        Err(crate::abi::ERROR_FILE_NOT_FOUND) => game
                            .ok_or(crate::abi::ERROR_FILE_NOT_FOUND)
                            .and_then(|v| v.resolve_existing_file(guest_path)),
                        Err(e) => Err(e),
                    }
                } else {
                    game.ok_or(crate::abi::ERROR_ACCESS_DENIED)
                        .and_then(|v| v.resolve_existing_file(guest_path))
                }
            }
        };
        res.map_err(|err| match err {
            crate::abi::ERROR_FILE_NOT_FOUND => HRESULT_ERROR_FILE_NOT_FOUND,
            crate::abi::ERROR_INVALID_PARAMETER => E_INVALIDARG,
            _ => E_ACCESSDENIED,
        })
    })
}


#[repr(transparent)]
pub(super) struct MfVtable<const N: usize>(pub(super) [*const (); N]);
// SAFETY: Static arrays of `extern "win64"` function pointers are immutable and thread-safe.
unsafe impl<const N: usize> Sync for MfVtable<N> {}

// ============================================================================
// IMFMediaSource (Local Jailed File)
// ============================================================================

#[repr(C)]
struct LocalMediaSource {
    vtable: *const *const (),
    refs: AtomicU32,
    path: PathBuf,
    byte_len: u64,
}

unsafe extern "win64" fn src_qi(
    this: *mut LocalMediaSource,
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
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if *req == IID_IUNKNOWN || *req == IID_IMF_MEDIA_SOURCE {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn src_add_ref(this: *mut LocalMediaSource) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn src_release(this: *mut LocalMediaSource) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            LIVE_SOURCES.lock().remove(&(this as usize));
            // SAFETY: Heap-allocated via `Box::into_raw` in `resolver_create_from_url`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn src_get_characteristics(
    _this: *mut LocalMediaSource,
    out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out, 0u32) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn src_noop_ok(_: *mut LocalMediaSource) -> HResult {
    S_OK
}

unsafe extern "win64" fn src_not_impl(_: *mut LocalMediaSource) -> HResult {
    E_NOTIMPL
}

static MEDIA_SOURCE_VTABLE: MfVtable<13> = MfVtable([
    src_qi as *const (),                  // 0: QueryInterface
    src_add_ref as *const (),             // 1: AddRef
    src_release as *const (),             // 2: Release
    src_not_impl as *const (),            // 3: GetEvent
    src_not_impl as *const (),            // 4: BeginGetEvent
    src_not_impl as *const (),            // 5: EndGetEvent
    src_not_impl as *const (),            // 6: QueueEvent
    src_get_characteristics as *const (), // 7: GetCharacteristics
    src_not_impl as *const (),            // 8: CreatePresentationDescriptor
    src_noop_ok as *const (),             // 9: Start
    src_noop_ok as *const (),             // 10: Stop
    src_noop_ok as *const (),             // 11: Pause
    src_noop_ok as *const (),             // 12: Shutdown
]);

// ============================================================================
// IMFSourceResolver (Local-Only)
// ============================================================================

#[repr(C)]
struct LocalSourceResolver {
    vtable: *const *const (),
    refs: AtomicU32,
}

unsafe extern "win64" fn res_qi(
    this: *mut LocalSourceResolver,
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
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if *req == IID_IUNKNOWN || *req == IID_IMF_SOURCE_RESOLVER {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn res_add_ref(this: *mut LocalSourceResolver) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn res_release(this: *mut LocalSourceResolver) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Heap-allocated via `Box::into_raw` in `create_source_resolver`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn res_create_from_url(
    _this: *mut LocalSourceResolver,
    url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    out_obj_type: *mut u32,
    out_object: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out_object.is_null() || !out_object.is_aligned() {
            return E_POINTER;
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_object.write(ptr::null_mut()) };
        if !out_obj_type.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(out_obj_type, 0u32) };
        }
        if url.is_null() {
            return E_POINTER;
        }
        // SAFETY: Bounded NUL-terminated UTF-16 read.
        let Some(url_str) = (unsafe { read_utf16_z(url, MAX_URL_UNITS) }) else {
            return E_INVALIDARG;
        };
        let guest_path = match extract_local_mf_guest_path(&url_str) {
            Ok(p) => p,
            Err(hr) => return hr,
        };
        let host_path = match resolve_jailed_local_file(&guest_path) {
            Ok(p) => p,
            Err(hr) => return hr,
        };
        let Ok(file) = File::open(&host_path) else {
            return E_ACCESSDENIED;
        };
        let byte_len = file.metadata().map_or(0, |m| m.len());
        let src = Box::into_raw(Box::new(LocalMediaSource {
            vtable: MEDIA_SOURCE_VTABLE.0.as_ptr(),
            refs: AtomicU32::new(1),
            path: host_path,
            byte_len,
        }));
        LIVE_SOURCES.lock().insert(src as usize);
        if !out_obj_type.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(out_obj_type, MF_OBJECT_MEDIASOURCE) };
        }
        // SAFETY: Validated non-null and aligned above.
        unsafe { out_object.write(src.cast()) };
        S_OK
    })
}

unsafe extern "win64" fn res_create_from_stream(
    _this: *mut LocalSourceResolver,
    _stream: *mut c_void,
    _url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    _out_type: *mut u32,
    out_object: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(MF_E_UNSUPPORTED_BYTESTREAM_TYPE, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(out_object, ptr::null_mut()) };
        MF_E_UNSUPPORTED_BYTESTREAM_TYPE
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn res_begin_from_url(
    _this: *mut LocalSourceResolver,
    url: *const u16,
    _flags: u32,
    _props: *mut c_void,
    _cancel_cookie: *mut *mut c_void,
    _callback: *mut c_void,
    _state: *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if url.is_null() {
            return E_POINTER;
        }
        // SAFETY: Bounded NUL-terminated UTF-16 read.
        let Some(url_str) = (unsafe { read_utf16_z(url, MAX_URL_UNITS) }) else {
            return E_INVALIDARG;
        };
        if let Err(hr) = extract_local_mf_guest_path(&url_str) {
            return hr;
        }
        E_NOTIMPL
    })
}

unsafe extern "win64" fn res_not_impl(_: *mut LocalSourceResolver) -> HResult {
    E_NOTIMPL
}

static SOURCE_RESOLVER_VTABLE: MfVtable<10> = MfVtable([
    res_qi as *const (),                 // 0: QueryInterface
    res_add_ref as *const (),            // 1: AddRef
    res_release as *const (),            // 2: Release
    res_create_from_url as *const (),    // 3: CreateObjectFromURL
    res_create_from_stream as *const (), // 4: CreateObjectFromByteStream
    res_begin_from_url as *const (),     // 5: BeginCreateObjectFromURL
    res_not_impl as *const (),           // 6: EndCreateObjectFromURL
    res_not_impl as *const (),           // 7: BeginCreateObjectFromByteStream
    res_not_impl as *const (),           // 8: EndCreateObjectFromByteStream
    res_not_impl as *const (),           // 9: CancelObjectCreation
]);

// ============================================================================
// IMFSourceReader (Local-Only)
// ============================================================================

#[repr(C)]
struct LocalSourceReader {
    vtable: *const *const (),
    refs: AtomicU32,
    source_path: PathBuf,
    source_bytes: u64,
    stream_selected: Mutex<bool>,
}

unsafe extern "win64" fn rdr_qi(
    this: *mut LocalSourceReader,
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
        let (Some(obj), Some(req)) = (unsafe { checked_ref(this) }, unsafe { checked_ref(iid) })
        else {
            return E_INVALIDARG;
        };
        if *req == IID_IUNKNOWN || *req == IID_IMF_SOURCE_READER {
            obj.refs.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(this.cast()) };
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "win64" fn rdr_add_ref(this: *mut LocalSourceReader) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        unsafe { checked_ref(this) }.map_or(0, |o| o.refs.fetch_add(1, Ordering::Relaxed) + 1)
    })
}

unsafe extern "win64" fn rdr_release(this: *mut LocalSourceReader) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Heap-allocated via `Box::into_raw` in `create_source_reader_from_source`.
            drop(unsafe { Box::from_raw(this) });
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn rdr_get_stream_selection(
    this: *mut LocalSourceReader,
    stream_idx: u32,
    out_selected: *mut i32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if stream_idx > 1 && stream_idx < 0xFFFF_FFF0 {
            return MF_E_INVALIDSTREAMNUMBER;
        }
        let sel = i32::from(*obj.stream_selected.lock());
        // SAFETY: `checked_write` validates non-null and alignment.
        if unsafe { checked_write(out_selected, sel) } {
            S_OK
        } else {
            E_POINTER
        }
    })
}

unsafe extern "win64" fn rdr_set_stream_selection(
    this: *mut LocalSourceReader,
    _stream_idx: u32,
    selected: i32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        *obj.stream_selected.lock() = selected != 0;
        S_OK
    })
}

unsafe extern "win64" fn rdr_get_media_type(
    _this: *mut LocalSourceReader,
    _stream_idx: u32,
    out_mt: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || attributes::create_attributes_obj(true, out_mt))
}

unsafe extern "win64" fn rdr_get_native_media_type(
    _this: *mut LocalSourceReader,
    _stream_idx: u32,
    type_idx: u32,
    out_mt: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if type_idx > 0 {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(out_mt, ptr::null_mut()) };
            return MF_E_INVALIDSTREAMNUMBER;
        }
        attributes::create_attributes_obj(true, out_mt)
    })
}

unsafe extern "win64" fn rdr_set_current_media_type(
    _this: *mut LocalSourceReader,
    _stream_idx: u32,
    _reserved: *mut u32,
    _media_type: *mut c_void,
) -> HResult {
    S_OK
}

unsafe extern "win64" fn rdr_set_position(
    _this: *mut LocalSourceReader,
    _time_format: *const Guid,
    _var_pos: *const c_void,
) -> HResult {
    S_OK
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn rdr_read_sample(
    this: *mut LocalSourceReader,
    _stream_idx: u32,
    _control_flags: u32,
    out_actual_stream: *mut u32,
    out_stream_flags: *mut u32,
    out_timestamp: *mut i64,
    out_sample: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let _ = (&obj.source_path, obj.source_bytes);
        // SAFETY: `checked_write` validates non-null and alignment for every optional out-ptr.
        unsafe {
            checked_write(out_actual_stream, 0u32);
            checked_write(out_stream_flags, MF_SOURCE_READERF_ENDOFSTREAM);
            checked_write(out_timestamp, 0i64);
            checked_write(out_sample, ptr::null_mut());
        }
        S_OK
    })
}

unsafe extern "win64" fn rdr_flush(_: *mut LocalSourceReader, _stream_idx: u32) -> HResult {
    S_OK
}

unsafe extern "win64" fn rdr_not_impl(_: *mut LocalSourceReader) -> HResult {
    E_NOTIMPL
}

static SOURCE_READER_VTABLE: MfVtable<13> = MfVtable([
    rdr_qi as *const (),                     // 0: QueryInterface
    rdr_add_ref as *const (),                // 1: AddRef
    rdr_release as *const (),                // 2: Release
    rdr_get_stream_selection as *const (),   // 3: GetStreamSelection
    rdr_set_stream_selection as *const (),   // 4: SetStreamSelection
    rdr_get_native_media_type as *const (),  // 5: GetNativeMediaType
    rdr_get_media_type as *const (),         // 6: GetCurrentMediaType
    rdr_set_current_media_type as *const (), // 7: SetCurrentMediaType
    rdr_set_position as *const (),           // 8: SetCurrentPosition
    rdr_read_sample as *const (),            // 9: ReadSample
    rdr_flush as *const (),                  // 10: Flush
    rdr_not_impl as *const (),               // 11: GetServiceForStream
    rdr_not_impl as *const (),               // 12: GetPresentationAttribute
]);

// ============================================================================
// Public Entrypoints (called by `win32_ntuser_mf`)
// ============================================================================

/// Creates a local `IMFAttributes` COM object (`extern "win64"` backing `MFCreateAttributes`).
pub(crate) fn create_attributes(pp_mf_attributes: *mut *mut c_void) -> HResult {
    attributes::create_attributes_obj(false, pp_mf_attributes)
}

/// Creates a local `IMFMediaType` COM object (`extern "win64"` backing `MFCreateMediaType`).
pub(crate) fn create_media_type(pp_mf_type: *mut *mut c_void) -> HResult {
    attributes::create_attributes_obj(true, pp_mf_type)
}

/// Creates a local-only `IMFSourceResolver` COM object (`extern "win64"` backing
/// `MFCreateSourceResolver`).
pub(crate) fn create_source_resolver(pp_source_resolver: *mut *mut c_void) -> HResult {
    if pp_source_resolver.is_null() || !pp_source_resolver.is_aligned() {
        return E_POINTER;
    }
    let obj = Box::new(LocalSourceResolver {
        vtable: SOURCE_RESOLVER_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
    });
    // SAFETY: Validated non-null and aligned above.
    unsafe { pp_source_resolver.write(Box::into_raw(obj).cast()) };
    S_OK
}

/// Creates a local `IMFSourceReader` from a live [`LocalMediaSource`] created by our resolver.
pub(crate) fn create_source_reader_from_source(
    p_media_source: *mut c_void,
    _p_attributes: *mut c_void,
    pp_source_reader: *mut *mut c_void,
) -> HResult {
    if pp_source_reader.is_null() || !pp_source_reader.is_aligned() {
        return E_POINTER;
    }
    // SAFETY: Validated non-null and aligned above.
    unsafe { pp_source_reader.write(ptr::null_mut()) };
    if p_media_source.is_null() {
        return E_INVALIDARG;
    }
    let (source_path, source_bytes) = {
        let live = LIVE_SOURCES.lock();
        if !live.contains(&(p_media_source as usize)) {
            return E_INVALIDARG;
        }
        let src_ptr = p_media_source.cast::<LocalMediaSource>();
        // SAFETY: Verified live `LocalMediaSource` while holding `LIVE_SOURCES`, preventing
        // concurrent `src_release` deallocation during field clone.
        let Some(src) = (unsafe { checked_ref(src_ptr) }) else {
            return E_INVALIDARG;
        };
        (src.path.clone(), src.byte_len)
    };
    let reader = Box::new(LocalSourceReader {
        vtable: SOURCE_READER_VTABLE.0.as_ptr(),
        refs: AtomicU32::new(1),
        source_path,
        source_bytes,
        stream_selected: Mutex::new(true),
    });
    // SAFETY: Validated non-null and aligned above.
    unsafe { pp_source_reader.write(Box::into_raw(reader).cast()) };
    S_OK
}

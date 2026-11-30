//! Offline `XPackageImpl`, `XPersistentLocalStorageImpl`, `XDisplayImpl`, `XSystemImpl`,
//! `XSystemAnalyticsInfo`, `XGameImpl`, `XGameRuntimeFeatureImpl`, `XGameInviteImpl`, and
//! `XGameEventImpl` COM runtime classes served via [`crate::xgameruntime_api::QueryApiImpl`]
//! (`extern "win64"`).

use std::ffi::c_void;
use std::ptr;

use vk_d3d12x::{E_FAIL, E_INVALIDARG, Guid, HResult, S_OK};

use crate::abi::{checked_write, hle_ffi_guard, read_ascii_z};
use crate::xgameruntime::{E_ABORT, XAsyncBlock, XSystemAnalyticsInfo, XSystemGetAnalyticsInfo};
use crate::xgameruntime_api::threading::{
    finish_async, finish_async_bytes, get_async_typed_result, xasync_get_result,
};
use crate::xgameruntime_api::{
    RuntimeBinding, RuntimeObject, RuntimeVtable, missing_slot, next_token, put_c_string, put_out,
    runtime_add_ref, runtime_query_interface, runtime_release,
};

type This = *const RuntimeObject;

// ============================================================================
// GUIDs
// ============================================================================

pub const CLSID_XPACKAGE: Guid = Guid::new(0xaf40_6016, 0xe850, 0x4aa8, [0xa8, 0x8d, 0x2f, 0x3d, 0xcb, 0x9d, 0xac, 0x7e]);
pub const IID_XPACKAGE_1: Guid = Guid::new(0x3720_de07, 0xe8e4, 0x44a3, [0xad, 0x32, 0xb3, 0x59, 0xe8, 0xad, 0xbe, 0x55]);
pub const IID_XPACKAGE_2: Guid = Guid::new(0xf92d_8712, 0x2b27, 0x4d8a, [0xbf, 0x01, 0x11, 0xa6, 0xf8, 0xe3, 0xeb, 0x42]);
pub const IID_XPACKAGE_3: Guid = Guid::new(0xe2a4_734b, 0x2f4a, 0x456d, [0xaa, 0x8f, 0xd0, 0x65, 0xe0, 0x4f, 0xb2, 0x09]);
pub const IID_XPACKAGE_2026: Guid = Guid::new(0x0b9d_556e, 0xab70, 0x43f4, [0xba, 0xa0, 0x99, 0x99, 0xac, 0x4c, 0xb0, 0x40]);

pub const CLSID_XPLS: Guid = Guid::new(0xf4fa_f4d4, 0x2d04, 0x4fce, [0xb3, 0xe0, 0x47, 0x4a, 0x71, 0x3a, 0x3e, 0x84]);
pub const IID_XPLS_2: Guid = Guid::new(0xd294_11df, 0x0794, 0x4553, [0x8b, 0x27, 0x95, 0xfc, 0x02, 0xd0, 0xf7, 0x5d]);
pub const IID_XPLS_2026: Guid = Guid::new(0x41a4_e10c, 0x5a7e, 0x41d9, [0x8c, 0x37, 0x37, 0xbd, 0xe6, 0x2a, 0x07, 0xd6]);

pub const CLSID_XDISPLAY: Guid = Guid::new(0x03f0_fe74, 0xfdd9, 0x4e5c, [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5]);
pub const IID_XDISPLAY_HDR: Guid = Guid::new(0x35f0_7670, 0x706e, 0x4bfb, [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3]);

pub const CLSID_XSYSTEM: Guid = Guid::new(0xe349_bd1a, 0xfc20, 0x4e40, [0xb9, 0x9c, 0x41, 0x78, 0xcc, 0x6b, 0x40, 0x9f]);
pub const IID_XSYSTEM_1: Guid = Guid::new(0x6fd7_1f09, 0x7513, 0x49f0, [0x89, 0xbc, 0xbf, 0xaf, 0x5d, 0xf6, 0xf8, 0x52]);
pub const IID_XSYSTEM_2: Guid = Guid::new(0x67ce_4bfc, 0xb1d1, 0x4ac7, [0xbc, 0x3a, 0xcb, 0x92, 0x19, 0xa9, 0x7a, 0x85]);
pub const IID_XSYSTEM_3: Guid = Guid::new(0xdadc_2895, 0x34b0, 0x4ef5, [0xa8, 0x3e, 0x45, 0x11, 0x4d, 0x62, 0x9b, 0x80]);
pub const IID_XSYSTEM_2026: Guid = Guid::new(0x1861_cf2e, 0xe18b, 0x4834, [0xa9, 0xf5, 0xb4, 0xa4, 0xe6, 0xef, 0xb4, 0xcf]);
pub const CLSID_XSYSTEM_ANALYTICS: Guid = Guid::new(0xb884_675d, 0xb738, 0x4a9c, [0x81, 0x5d, 0x9a, 0x9a, 0x1e, 0x0c, 0x6c, 0x9b]);

pub const CLSID_XGAME: Guid = Guid::new(0x973a_344e, 0x24bf, 0x4d0f, [0x84, 0x57, 0x56, 0xc5, 0x34, 0x89, 0x2b, 0x29]);
pub const IID_XGAME_1: Guid = Guid::new(0x5084_9859, 0x0ad8, 0x4f81, [0x80, 0xe4, 0x5b, 0xc7, 0x86, 0x26, 0xf8, 0x52]);
pub const IID_XGAME_2: Guid = Guid::new(0x2549_f142, 0x6419, 0x4a06, [0x97, 0xb5, 0x93, 0x1a, 0xab, 0x7c, 0x2f, 0x34]);
pub const CLSID_XGAME_FEATURES: Guid = Guid::new(0x8836_fe87, 0xedb9, 0x4fe3, [0x8d, 0xad, 0x05, 0xf0, 0xd2, 0xcd, 0x5b, 0x40]);
pub const CLSID_XGAME_INVITE: Guid = Guid::new(0x0651_aae2, 0x4012, 0x4077, [0xbf, 0x84, 0x8b, 0x90, 0x97, 0x09, 0x0e, 0x2c]);
pub const CLSID_XGAME_EVENT: Guid = Guid::new(0xbbfb_dcc7, 0xbfe7, 0x409b, [0xa5, 0xca, 0xed, 0xf0, 0x54, 0x96, 0x0b, 0x4d]);

// ============================================================================
// XPackageImpl (Offline Full Installation)
// ============================================================================

/// `E_GAMEPACKAGE_NO_PACKAGE_IDENTIFIER` (`0x8924_5208`).
pub const E_GAMEPACKAGE_NO_PACKAGE: HResult = 0x8924_5208u32 as i32;
const OFFLINE_PACKAGE_ID: &str = "00000000";
const OFFLINE_PACKAGE_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const PKG_MONITOR_HANDLE: usize = 0x5850_0001;

static ID_PKG_INSTALL: u8 = 0;
static ID_PKG_MOUNT: u8 = 0;

/// `XPackageInstallationProgress` (26+ bytes, `#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XPackageInstallationProgress {
    pub total_bytes: u64,
    pub installed_bytes: u64,
    pub launch_bytes: u64,
    pub launchable: u8,
    pub completed: u8,
}

fn is_our_package(id: *const u8) -> bool {
    // SAFETY: Bounded NUL-terminated ASCII read.
    unsafe { read_ascii_z(id, 128) }.is_some_and(|s| s == OFFLINE_PACKAGE_ID)
}

unsafe extern "win64" fn pkg_current_id(_: This, size: usize, buf: *mut u8) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        put_c_string(OFFLINE_PACKAGE_ID, size, buf, ptr::null_mut())
    })
}

unsafe extern "win64" fn pkg_is_packaged(_: This) -> u8 {
    1
}

unsafe extern "win64" fn pkg_create_monitor(
    _: This,
    id: *const u8,
    _sel_count: u32,
    _sels: *const c_void,
    _interval_ms: u32,
    _queue: usize,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        if !is_our_package(id) {
            return E_GAMEPACKAGE_NO_PACKAGE;
        }
        put_out(out, PKG_MONITOR_HANDLE)
    })
}

unsafe extern "win64" fn pkg_close_monitor(_: This, _handle: usize) {}

unsafe extern "win64" fn pkg_get_progress(
    _: This,
    _handle: usize,
    out: *mut XPackageInstallationProgress,
) {
    hle_ffi_guard((), || {
        let _ = put_out(
            out,
            XPackageInstallationProgress {
                total_bytes: OFFLINE_PACKAGE_BYTES,
                installed_bytes: OFFLINE_PACKAGE_BYTES,
                launch_bytes: OFFLINE_PACKAGE_BYTES,
                launchable: 1,
                completed: 1,
            },
        );
    });
}

unsafe extern "win64" fn pkg_register_progress(
    _: This,
    _monitor: usize,
    _ctx: *mut c_void,
    _cb: *const c_void,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out_token, next_token()))
}

unsafe extern "win64" fn pkg_unregister_progress(
    _: This,
    _monitor: usize,
    _token: u64,
    _wait: u8,
) -> u8 {
    1
}

unsafe extern "win64" fn pkg_find_availability(
    _: This,
    id: *const u8,
    _sel_count: u32,
    _sels: *const c_void,
    out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        if !is_our_package(id) {
            return E_GAMEPACKAGE_NO_PACKAGE;
        }
        put_out(out, 0) // Ready
    })
}

unsafe extern "win64" fn pkg_change_order(
    _: This,
    id: *const u8,
    _count: u32,
    _sels: *const c_void,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        if is_our_package(id) {
            S_OK
        } else {
            E_GAMEPACKAGE_NO_PACKAGE
        }
    })
}

unsafe extern "win64" fn pkg_install_chunks_async(
    _: This,
    id: *const u8,
    _count: u32,
    _sels: *const c_void,
    _interval_ms: u32,
    _suppress: u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        let res = if is_our_package(id) {
            Ok(PKG_MONITOR_HANDLE.to_le_bytes().to_vec())
        } else {
            Err(E_GAMEPACKAGE_NO_PACKAGE)
        };
        finish_async_bytes(block, (&raw const ID_PKG_INSTALL).cast(), res)
    })
}

unsafe extern "win64" fn pkg_install_chunks_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        get_async_typed_result(block, (&raw const ID_PKG_INSTALL).cast(), out)
    })
}

unsafe extern "win64" fn pkg_estimate_download(
    _: This,
    id: *const u8,
    _count: u32,
    _sels: *const c_void,
    bytes: *mut u64,
    confirm: *mut u8,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        if !is_our_package(id) {
            return E_GAMEPACKAGE_NO_PACKAGE;
        }
        if !confirm.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(confirm, 0u8) };
        }
        put_out(bytes, 0u64)
    })
}

unsafe extern "win64" fn pkg_uninstall_chunks(
    _: This,
    id: *const u8,
    _count: u32,
    _sels: *const c_void,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        if is_our_package(id) {
            S_OK
        } else {
            E_GAMEPACKAGE_NO_PACKAGE
        }
    })
}

unsafe extern "win64" fn pkg_mount_path_size(_: This, _mount: usize, out: *mut usize) -> HResult {
    hle_ffi_guard(E_INVALIDARG, || put_out(out, 4usize))
}

unsafe extern "win64" fn pkg_mount_path(
    _: This,
    _mount: usize,
    size: usize,
    buf: *mut u8,
) -> HResult {
    hle_ffi_guard(E_INVALIDARG, || {
        put_c_string("G:\\", size, buf, ptr::null_mut())
    })
}

unsafe extern "win64" fn pkg_close_mount(_: This, _mount: usize) {}

unsafe extern "win64" fn pkg_uninstall_package(_: This, _id: *const u8) -> u8 {
    0
}

unsafe extern "win64" fn pkg_mount_async(
    _: This,
    _id: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        finish_async(block, (&raw const ID_PKG_MOUNT).cast(), E_GAMEPACKAGE_NO_PACKAGE)
    })
}

unsafe extern "win64" fn pkg_mount_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEPACKAGE_NO_PACKAGE, || {
        get_async_typed_result(block, (&raw const ID_PKG_MOUNT).cast(), out)
    })
}

unsafe extern "win64" fn pkg_enumerate(
    _: This,
    _kind: u32,
    _scope: u32,
    _ctx: *mut c_void,
    _cb: *const c_void,
) -> HResult {
    S_OK
}

static PACKAGE_VTABLE: RuntimeVtable<40> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    pkg_current_id as *const (),             // 3 (0x18)
    pkg_is_packaged as *const (),            // 4 (0x20)
    pkg_create_monitor as *const (),         // 5 (0x28)
    pkg_close_monitor as *const (),          // 6 (0x30)
    pkg_get_progress as *const (),           // 7 (0x38)
    missing_slot::<8> as *const (),          // 8 (0x40)
    pkg_register_progress as *const (),      // 9 (0x48)
    pkg_unregister_progress as *const (),    // 10 (0x50)
    missing_slot::<11> as *const (),         // 11 (0x58)
    pkg_find_availability as *const (),      // 12 (0x60)
    missing_slot::<13> as *const (),         // 13 (0x68)
    pkg_change_order as *const (),           // 14 (0x70)
    missing_slot::<15> as *const (),         // 15 (0x78)
    pkg_install_chunks_async as *const (),   // 16 (0x80)
    pkg_install_chunks_result as *const (),  // 17 (0x88)
    pkg_estimate_download as *const (),      // 18 (0x90)
    pkg_uninstall_chunks as *const (),       // 19 (0x98)
    missing_slot::<20> as *const (),         // 20 (0xa0)
    missing_slot::<21> as *const (),         // 21 (0xa8)
    missing_slot::<22> as *const (),         // 22 (0xb0)
    missing_slot::<23> as *const (),         // 23 (0xb8)
    pkg_mount_path_size as *const (),        // 24 (0xc0)
    pkg_mount_path as *const (),             // 25 (0xc8)
    pkg_close_mount as *const (),            // 26 (0xd0)
    missing_slot::<27> as *const (),         // 27 (0xd8)
    pkg_enumerate as *const (),              // 28 (0xe0) older enumerate
    missing_slot::<29> as *const (),         // 29 (0xe8)
    missing_slot::<30> as *const (),         // 30 (0xf0)
    missing_slot::<31> as *const (),         // 31 (0xf8)
    missing_slot::<32> as *const (),         // 32 (0x100)
    missing_slot::<33> as *const (),         // 33 (0x108)
    pkg_uninstall_package as *const (),      // 34 (0x110)
    missing_slot::<35> as *const (),         // 35 (0x118)
    missing_slot::<36> as *const (),         // 36 (0x120)
    pkg_mount_async as *const (),            // 37 (0x128)
    pkg_mount_result as *const (),           // 38 (0x130)
    pkg_enumerate as *const (),              // 39 (0x138)
]);

const PACKAGE_IIDS: &[Guid] = &[
    IID_XPACKAGE_1,
    IID_XPACKAGE_2,
    IID_XPACKAGE_3,
    IID_XPACKAGE_2026,
];

pub static PACKAGE_OBJECT: RuntimeObject =
    RuntimeObject::new("package", CLSID_XPACKAGE, PACKAGE_IIDS, &PACKAGE_VTABLE);

// ============================================================================
// XPersistentLocalStorageImpl (Writable T:\ backed by overlay root)
// ============================================================================

const PLS_DRIVE_ROOT: &str = "T:\\";
const PLS_QUOTA_BYTES: u64 = 4 * 1024 * 1024 * 1024;
static ID_PLS_PROMPT: u8 = 0;

/// `XPersistentLocalStorageSpaceInfo` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XPersistentLocalStorageSpaceInfo {
    pub available_free_bytes: u64,
    pub total_free_bytes: u64,
    pub used_bytes: u64,
    pub total_bytes: u64,
}

unsafe extern "win64" fn pls_path_size(_: This, out: *mut usize) -> HResult {
    hle_ffi_guard(E_FAIL, || put_out(out, PLS_DRIVE_ROOT.len() + 1))
}

unsafe extern "win64" fn pls_path(
    _: This,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || put_c_string(PLS_DRIVE_ROOT, size, buffer, used))
}

unsafe extern "win64" fn pls_space_info(
    _: This,
    out: *mut XPersistentLocalStorageSpaceInfo,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        put_out(
            out,
            XPersistentLocalStorageSpaceInfo {
                available_free_bytes: PLS_QUOTA_BYTES,
                total_free_bytes: PLS_QUOTA_BYTES,
                used_bytes: 0,
                total_bytes: PLS_QUOTA_BYTES,
            },
        )
    })
}

unsafe extern "win64" fn pls_prompt_async(
    _: This,
    requested_bytes: u64,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let hr = if requested_bytes <= PLS_QUOTA_BYTES {
            S_OK
        } else {
            E_ABORT
        };
        finish_async(block, (&raw const ID_PLS_PROMPT).cast(), hr)
    })
}

unsafe extern "win64" fn pls_prompt_result(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        xasync_get_result(
            block,
            (&raw const ID_PLS_PROMPT).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

static PLS_VTABLE: RuntimeVtable<8> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    pls_path_size as *const (),     // 3 (0x18)
    pls_path as *const (),          // 4 (0x20)
    pls_space_info as *const (),    // 5 (0x28)
    pls_prompt_async as *const (),  // 6 (0x30)
    pls_prompt_result as *const (), // 7 (0x38)
]);

const PLS_IIDS: &[Guid] = &[IID_XPLS_2, IID_XPLS_2026];

pub static PLS_OBJECT: RuntimeObject =
    RuntimeObject::new("persistent_local_storage", CLSID_XPLS, PLS_IIDS, &PLS_VTABLE);

// ============================================================================
// XDisplayImpl (SDR presentation: HDR Disabled = 2)
// ============================================================================

/// `XDisplayHdrModeInfo` (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XDisplayHdrModeInfo {
    pub min_tone_map_luminance: f32,
    pub max_tone_map_luminance: f32,
    pub max_full_frame_tone_map_luminance: f32,
}

/// Returns `XDisplayHdrModeResult::Disabled` (`2`) for SDR output.
unsafe extern "win64" fn display_try_enable_hdr(
    _: This,
    _preference: u32,
    info: *mut XDisplayHdrModeInfo,
) -> u32 {
    hle_ffi_guard(2, || {
        if !info.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe {
                checked_write(
                    info,
                    XDisplayHdrModeInfo {
                        min_tone_map_luminance: 0.0,
                        max_tone_map_luminance: 100.0,
                        max_full_frame_tone_map_luminance: 100.0,
                    },
                )
            };
        }
        2 // XDisplayHdrModeResult::Disabled
    })
}

static DISPLAY_VTABLE: RuntimeVtable<5> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    missing_slot::<3> as *const (),
    display_try_enable_hdr as *const (), // 4 (0x20)
]);

const DISPLAY_IIDS: &[Guid] = &[IID_XDISPLAY_HDR];

pub static DISPLAY_OBJECT: RuntimeObject =
    RuntimeObject::new("display", CLSID_XDISPLAY, DISPLAY_IIDS, &DISPLAY_VTABLE);

// ============================================================================
// XSystemImpl & XSystemAnalyticsInfo
// ============================================================================

const OFFLINE_CONSOLE_ID: &str = "00000000000000000000000000000000000001";
const OFFLINE_SANDBOX_ID: &str = "RETAIL";
const OFFLINE_DEVICE_ID: &str = "VkljdG9yeSBvZmZsaW5lIGRldmljZSBpZGVudGl0eSE=";

unsafe extern "win64" fn sys_console_id(
    _: This,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || put_c_string(OFFLINE_CONSOLE_ID, size, buf, used))
}

unsafe extern "win64" fn sys_sandbox_id(
    _: This,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || put_c_string(OFFLINE_SANDBOX_ID, size, buf, used))
}

unsafe extern "win64" fn sys_device_id(
    _: This,
    size: usize,
    buf: *mut u8,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || put_c_string(OFFLINE_DEVICE_ID, size, buf, used))
}

/// Win64 struct-return `(this, out) -> *mut XSystemAnalyticsInfo`.
unsafe extern "win64" fn sys_analytics_info(
    _: This,
    out: *mut XSystemAnalyticsInfo,
) -> *mut XSystemAnalyticsInfo {
    hle_ffi_guard(out, || {
        // SAFETY: Delegates to `XSystemGetAnalyticsInfo` which checks alignment and non-null.
        unsafe { XSystemGetAnalyticsInfo(out) };
        out
    })
}

static SYSTEM_VTABLE: RuntimeVtable<6> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    sys_console_id as *const (), // 3 (0x18)
    sys_sandbox_id as *const (), // 4 (0x20)
    sys_device_id as *const (),  // 5 (0x28)
]);

static ANALYTICS_VTABLE: RuntimeVtable<4> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    sys_analytics_info as *const (), // 3 (0x18)
]);

const SYSTEM_IIDS: &[Guid] = &[IID_XSYSTEM_1, IID_XSYSTEM_2, IID_XSYSTEM_3, IID_XSYSTEM_2026];

pub static SYSTEM_OBJECT: RuntimeObject =
    RuntimeObject::new("system", CLSID_XSYSTEM, SYSTEM_IIDS, &SYSTEM_VTABLE);
pub static ANALYTICS_OBJECT: RuntimeObject = RuntimeObject::new(
    "analytics",
    CLSID_XSYSTEM_ANALYTICS,
    &[],
    &ANALYTICS_VTABLE,
);

// ============================================================================
// XGameImpl, XGameRuntimeFeatureImpl, XGameInviteImpl, XGameEventImpl
// ============================================================================

/// Locally served offline runtime features (excludes online/cloud streaming).
const OFFLINE_AVAILABLE_FEATURES: &[u32] = &[
    0,  // XAccessibility
    1,  // XAppCapture
    2,  // XAsync
    3,  // XAsyncProvider
    4,  // XDisplay
    5,  // XGame
    6,  // XGameInvite
    7,  // XGameSave
    8,  // XGameUi
    9,  // XLauncher
    10, // XNetworking (offline)
    11, // XPackage
    12, // XPersistentLocalStorage
    13, // XSpeechSynthesizer
    14, // XStore (offline)
    15, // XSystem
    16, // XTaskQueue
    17, // XThread
    18, // XUser
    19, // XError
    20, // XGameEvent
];

unsafe extern "win64" fn game_get_title_id(_: This, out: *mut u32) -> HResult {
    hle_ffi_guard(E_FAIL, || put_out(out, 0u32))
}

unsafe extern "win64" fn game_launch_new_game(
    _: This,
    _exe: *const u8,
    _args: *const u8,
    _user: usize,
) {
}

unsafe extern "win64" fn game_is_feature_available(_: This, feature: u32) -> u8 {
    u8::from(OFFLINE_AVAILABLE_FEATURES.contains(&feature))
}

unsafe extern "win64" fn invite_register(
    _: This,
    _queue: usize,
    _ctx: *mut c_void,
    _cb: *const c_void,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out_token, next_token()))
}

unsafe extern "win64" fn invite_unregister(_: This, _token: u64, _wait: u8) -> u8 {
    1
}

unsafe extern "win64" fn event_write(
    _: This,
    _user: usize,
    _scid: *const u8,
    _session: *const u8,
    _name: *const u8,
    _dims: *const u8,
    _meas: *const u8,
) -> HResult {
    S_OK
}

static GAME_VTABLE: RuntimeVtable<5> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    game_get_title_id as *const (),    // 3 (0x18)
    game_launch_new_game as *const (), // 4 (0x20)
]);

static FEATURES_VTABLE: RuntimeVtable<4> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    game_is_feature_available as *const (), // 3 (0x18)
]);

static INVITE_VTABLE: RuntimeVtable<5> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    invite_register as *const (),   // 3 (0x18)
    invite_unregister as *const (), // 4 (0x20)
]);

static EVENT_VTABLE: RuntimeVtable<4> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    event_write as *const (), // 3 (0x18)
]);

const GAME_IIDS: &[Guid] = &[IID_XGAME_1, IID_XGAME_2];

pub static GAME_OBJECT: RuntimeObject =
    RuntimeObject::new("game", CLSID_XGAME, GAME_IIDS, &GAME_VTABLE);
pub static FEATURES_OBJECT: RuntimeObject = RuntimeObject::new(
    "game_features",
    CLSID_XGAME_FEATURES,
    &[],
    &FEATURES_VTABLE,
);
pub static INVITE_OBJECT: RuntimeObject =
    RuntimeObject::new("game_invite", CLSID_XGAME_INVITE, &[], &INVITE_VTABLE);
pub static EVENT_OBJECT: RuntimeObject =
    RuntimeObject::new("game_event", CLSID_XGAME_EVENT, &[], &EVENT_VTABLE);

pub const BINDINGS: &[RuntimeBinding] = &[
    (CLSID_XPACKAGE, CLSID_XPACKAGE, &PACKAGE_OBJECT),
    (CLSID_XPACKAGE, IID_XPACKAGE_1, &PACKAGE_OBJECT),
    (CLSID_XPACKAGE, IID_XPACKAGE_2, &PACKAGE_OBJECT),
    (CLSID_XPACKAGE, IID_XPACKAGE_3, &PACKAGE_OBJECT),
    (CLSID_XPACKAGE, IID_XPACKAGE_2026, &PACKAGE_OBJECT),
    (CLSID_XPLS, CLSID_XPLS, &PLS_OBJECT),
    (CLSID_XPLS, IID_XPLS_2, &PLS_OBJECT),
    (CLSID_XPLS, IID_XPLS_2026, &PLS_OBJECT),
    (CLSID_XDISPLAY, CLSID_XDISPLAY, &DISPLAY_OBJECT),
    (CLSID_XDISPLAY, IID_XDISPLAY_HDR, &DISPLAY_OBJECT),
    (CLSID_XSYSTEM, CLSID_XSYSTEM, &SYSTEM_OBJECT),
    (CLSID_XSYSTEM, IID_XSYSTEM_1, &SYSTEM_OBJECT),
    (CLSID_XSYSTEM, IID_XSYSTEM_2, &SYSTEM_OBJECT),
    (CLSID_XSYSTEM, IID_XSYSTEM_3, &SYSTEM_OBJECT),
    (CLSID_XSYSTEM, IID_XSYSTEM_2026, &SYSTEM_OBJECT),
    (
        CLSID_XSYSTEM_ANALYTICS,
        CLSID_XSYSTEM_ANALYTICS,
        &ANALYTICS_OBJECT,
    ),
    (CLSID_XGAME, CLSID_XGAME, &GAME_OBJECT),
    (CLSID_XGAME, IID_XGAME_1, &GAME_OBJECT),
    (CLSID_XGAME, IID_XGAME_2, &GAME_OBJECT),
    (CLSID_XGAME_FEATURES, CLSID_XGAME_FEATURES, &FEATURES_OBJECT),
    (CLSID_XGAME_INVITE, CLSID_XGAME_INVITE, &INVITE_OBJECT),
    (CLSID_XGAME_EVENT, CLSID_XGAME_EVENT, &EVENT_OBJECT),
];

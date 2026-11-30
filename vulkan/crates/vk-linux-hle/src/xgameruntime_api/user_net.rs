//! Offline `XNetworkingImpl`, `XUserImpl`, and `XUserDeviceAssociationImpl` COM runtime classes
//! served via [`crate::xgameruntime_api::QueryApiImpl`] (`extern "win64"`).
//!
//! Strictly offline: zero Xbox Live or remote network communication.

use std::ffi::c_void;
use std::ptr;

use vk_d3d12x::{Guid, HResult, S_OK};

use crate::abi::{checked_write, hle_ffi_guard};
use crate::xgameruntime::{
    OFFLINE_LOCAL_USER_HANDLE, OFFLINE_LOCAL_USER_ID, XAsyncBlock, XUSER_GAMERTAG_MODERN_SUFFIX,
};
use crate::xgameruntime_api::threading::{
    finish_async, finish_async_bytes, get_async_typed_result, xasync_get_result,
    xasync_get_result_size,
};
use crate::xgameruntime_api::{
    RuntimeBinding, RuntimeObject, RuntimeVtable, missing_slot, next_token, put_c_string, put_out,
    runtime_add_ref, runtime_query_interface, runtime_release,
};

// ============================================================================
// GUIDs
// ============================================================================

/// `XNetworkingImpl` class GUID (`37e56907-2f10-41e8-b72f-36edb185331a`).
pub const CLSID_XNETWORKING: Guid = Guid::new(
    0x37e5_6907,
    0x2f10,
    0x41e8,
    [0xb7, 0x2f, 0x36, 0xed, 0xb1, 0x85, 0x33, 0x1a],
);
/// `IXNetworkingImpl2` interface GUID (`bf2346b2-39af-4658-b5ea-44713c7e83b3`).
pub const IID_XNETWORKING_2: Guid = Guid::new(
    0xbf23_46b2,
    0x39af,
    0x4658,
    [0xb5, 0xea, 0x44, 0x71, 0x3c, 0x7e, 0x83, 0xb3],
);

/// `XUserImpl` class GUID (`01acd177-91f9-4763-a38e-ccbb55ce32e0`).
pub const CLSID_XUSER: Guid = Guid::new(
    0x01ac_d177,
    0x91f9,
    0x4763,
    [0xa3, 0x8e, 0xcc, 0xbb, 0x55, 0xce, 0x32, 0xe0],
);
pub const IID_XUSER_MAIN: Guid = Guid::new(
    0xeb9b_f948,
    0x18dc,
    0x4d82,
    [0xbb, 0xcc, 0x40, 0xe0, 0xa8, 0x09, 0xc4, 0xc0],
);
pub const IID_XUSER_V2: Guid = Guid::new(
    0x1bf2_f8c5,
    0xd507,
    0x4e52,
    [0xbb, 0x05, 0xf7, 0x26, 0xd0, 0xe7, 0x11, 0x61],
);
pub const IID_XUSER_V3: Guid = Guid::new(
    0x0794_15e3,
    0x6727,
    0x437f,
    [0x8e, 0x9d, 0x8f, 0x8f, 0x9b, 0x24, 0x39, 0xf7],
);
pub const IID_XUSER_V4: Guid = Guid::new(
    0x26f3_c674,
    0xa2fe,
    0x44fa,
    [0xb6, 0xc4, 0xa3, 0x23, 0xbc, 0x94, 0xff, 0x53],
);
pub const IID_XUSER_V5: Guid = Guid::new(
    0x5131_d685,
    0x4394,
    0x4ee6,
    [0x8c, 0x18, 0xbf, 0xb5, 0xd4, 0xae, 0xf1, 0xff],
);
/// `IXUserGamertag` interface GUID (`cef4fac0-7676-4a94-a119-4c43f9eb5b74`).
pub const IID_XUSER_GAMERTAG: Guid = Guid::new(
    0xcef4_fac0,
    0x7676,
    0x4a94,
    [0xa1, 0x19, 0x4c, 0x43, 0xf9, 0xeb, 0x5b, 0x74],
);

/// `XUserDeviceAssociationImpl` class GUID (`7d824997-10dc-45ab-86b7-2737767c0bf1`).
pub const CLSID_XUSER_DEVICE: Guid = Guid::new(
    0x7d82_4997,
    0x10dc,
    0x45ab,
    [0x86, 0xb7, 0x27, 0x37, 0x76, 0x7c, 0x0b, 0xf1],
);
pub const IID_XUSER_DEVICE: Guid = Guid::new(
    0x0cc6_a956,
    0xe7e1,
    0x4fdf,
    [0x93, 0x41, 0x9d, 0x5d, 0xa6, 0x49, 0xeb, 0xc8],
);

// ============================================================================
// XNetworkingImpl (Offline: initialized, ConnectivityLevel = None(1))
// ============================================================================

/// `HRESULT_FROM_WIN32(ERROR_NETWORK_UNREACHABLE)` (`0x8007_04CF`).
pub const HRESULT_NETWORK_UNREACHABLE: HResult = 0x8007_04CFu32 as i32;
const DEFAULT_UDP_PORT: u16 = 3074;

/// `XNetworkingConnectivityHint` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XNetworkingConnectivityHint {
    pub connectivity_level: u32,
    pub connectivity_cost: u32,
    pub iana_interface_type: u32,
    pub network_initialized: u8,
    pub approaching_data_limit: u8,
    pub over_data_limit: u8,
    pub roaming: u8,
}

const OFFLINE_CONNECTIVITY_HINT: XNetworkingConnectivityHint = XNetworkingConnectivityHint {
    connectivity_level: 1, // None
    connectivity_cost: 0,  // Unknown
    iana_interface_type: 0,
    network_initialized: 1,
    approaching_data_limit: 0,
    over_data_limit: 0,
    roaming: 0,
};

type This = *const RuntimeObject;

static ID_UDP_PORT: u8 = 0;
static ID_SEC_INFO: u8 = 0;

unsafe extern "win64" fn net_udp_port(_: This, out: *mut u16) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || put_out(out, DEFAULT_UDP_PORT))
}

unsafe extern "win64" fn net_udp_port_async(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || {
        finish_async_bytes(
            block,
            (&raw const ID_UDP_PORT).cast(),
            Ok(DEFAULT_UDP_PORT.to_le_bytes().to_vec()),
        )
    })
}

unsafe extern "win64" fn net_udp_port_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut u16,
) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || {
        get_async_typed_result(block, (&raw const ID_UDP_PORT).cast(), out)
    })
}

unsafe extern "win64" fn net_security_info_async(
    _: This,
    _url: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || {
        finish_async(block, (&raw const ID_SEC_INFO).cast(), HRESULT_NETWORK_UNREACHABLE)
    })
}

unsafe extern "win64" fn net_security_info_utf16_async(
    _: This,
    _url: *const u16,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || {
        finish_async(block, (&raw const ID_SEC_INFO).cast(), HRESULT_NETWORK_UNREACHABLE)
    })
}

unsafe extern "win64" fn net_security_info_size(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || xasync_get_result_size(block, out))
}

unsafe extern "win64" fn net_security_info_result(
    _: This,
    block: *mut XAsyncBlock,
    size: usize,
    used: *mut usize,
    buffer: *mut u8,
    _info: *mut *const c_void,
) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || {
        xasync_get_result(block, (&raw const ID_SEC_INFO).cast(), size, buffer.cast(), used)
    })
}

unsafe extern "win64" fn net_verify_certificate(
    _: This,
    _req: *mut c_void,
    _info: *const c_void,
) -> HResult {
    HRESULT_NETWORK_UNREACHABLE
}

unsafe extern "win64" fn net_connectivity_hint(
    _: This,
    out: *mut XNetworkingConnectivityHint,
) -> HResult {
    hle_ffi_guard(HRESULT_NETWORK_UNREACHABLE, || {
        put_out(out, OFFLINE_CONNECTIVITY_HINT)
    })
}

unsafe extern "win64" fn register_noop(
    _: This,
    _queue: usize,
    _ctx: *mut c_void,
    _cb: *const c_void,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out_token, next_token()))
}

unsafe extern "win64" fn unregister_noop(_: This, _token: u64, _wait: u8) -> u8 {
    1
}

static NETWORKING_VTABLE: RuntimeVtable<18> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    net_udp_port as *const (),                   // 3 (0x18)
    net_udp_port_async as *const (),             // 4 (0x20)
    net_udp_port_result as *const (),            // 5 (0x28)
    register_noop as *const (),                  // 6 (0x30) port changed
    unregister_noop as *const (),                // 7 (0x38)
    net_security_info_async as *const (),        // 8 (0x40)
    net_security_info_size as *const (),         // 9 (0x48)
    net_security_info_result as *const (),       // 10 (0x50)
    net_security_info_utf16_async as *const (),  // 11 (0x58)
    net_security_info_size as *const (),         // 12 (0x60)
    net_security_info_result as *const (),       // 13 (0x68)
    net_verify_certificate as *const (),         // 14 (0x70)
    net_connectivity_hint as *const (),          // 15 (0x78)
    register_noop as *const (),                  // 16 (0x80) connectivity changed
    unregister_noop as *const (),                // 17 (0x88)
]);

const NETWORKING_IIDS: &[Guid] = &[IID_XNETWORKING_2];

pub static NETWORKING_OBJECT: RuntimeObject = RuntimeObject::new(
    "networking",
    CLSID_XNETWORKING,
    NETWORKING_IIDS,
    &NETWORKING_VTABLE,
);

// ============================================================================
// XUserImpl & XUserDeviceAssociationImpl (Offline Single Local User)
// ============================================================================

/// `E_GAMEUSER_USER_NOT_FOUND` (`0x8924_5104`).
pub const E_GAMEUSER_USER_NOT_FOUND: HResult = 0x8924_5104u32 as i32;
/// `E_GAMEUSER_FAILED_TO_GET_TOKEN` (`0x8924_5111`).
pub const E_GAMEUSER_FAILED_TO_GET_TOKEN: HResult = 0x8924_5111u32 as i32;

/// Deterministic offline XUID for the single local user.
pub const OFFLINE_XUID: u64 = 0x0009_0000_0000_0001;
const OFFLINE_GAMERTAG: &str = "Player";

static ID_USER_ADD: u8 = 0;
static ID_USER_RESOLVE_PRIV: u8 = 0;
static ID_USER_TOKEN: u8 = 0;

unsafe extern "win64" fn user_duplicate(_: This, _handle: usize, out: *mut usize) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        put_out(out, OFFLINE_LOCAL_USER_HANDLE)
    })
}

unsafe extern "win64" fn user_close(_: This, _handle: usize) {}

unsafe extern "win64" fn user_compare(_: This, a: usize, b: usize) -> i32 {
    i32::from(a != b)
}

unsafe extern "win64" fn user_get_max_users(_: This, out: *mut u32) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out, 1))
}

unsafe extern "win64" fn user_add_async(
    _: This,
    _options: u32,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        finish_async_bytes(
            block,
            (&raw const ID_USER_ADD).cast(),
            Ok(OFFLINE_LOCAL_USER_HANDLE.to_le_bytes().to_vec()),
        )
    })
}

unsafe extern "win64" fn user_add_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        get_async_typed_result(block, (&raw const ID_USER_ADD).cast(), out)
    })
}

unsafe extern "win64" fn user_get_local_id(_: This, _h: usize, out: *mut u64) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        put_out(out, OFFLINE_LOCAL_USER_ID)
    })
}

unsafe extern "win64" fn user_find_by_local_id(_: This, id: u64, out: *mut usize) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        if id == OFFLINE_LOCAL_USER_ID {
            put_out(out, OFFLINE_LOCAL_USER_HANDLE)
        } else {
            E_GAMEUSER_USER_NOT_FOUND
        }
    })
}

unsafe extern "win64" fn user_get_id(_: This, _h: usize, out: *mut u64) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || put_out(out, OFFLINE_XUID))
}

unsafe extern "win64" fn user_find_by_id(_: This, id: u64, out: *mut usize) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        if id == OFFLINE_XUID {
            put_out(out, OFFLINE_LOCAL_USER_HANDLE)
        } else {
            E_GAMEUSER_USER_NOT_FOUND
        }
    })
}

unsafe extern "win64" fn user_get_is_guest(_: This, _h: usize, out: *mut u8) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out, 0))
}

/// `XUserState::SignedIn = 0`.
unsafe extern "win64" fn user_get_state(_: This, _h: usize, out: *mut u32) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out, 0))
}

unsafe extern "win64" fn user_get_gamertag(
    _: This,
    _h: usize,
    component: u32,
    size: usize,
    buffer: *mut u8,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        let text = if component == XUSER_GAMERTAG_MODERN_SUFFIX {
            ""
        } else {
            OFFLINE_GAMERTAG
        };
        put_c_string(text, size, buffer, used)
    })
}

/// `XUserAgeGroup::Adult = 3`.
unsafe extern "win64" fn user_get_age_group(_: This, _h: usize, out: *mut u32) -> HResult {
    hle_ffi_guard(S_OK, || put_out(out, 3))
}

/// Offline privilege policy: deny online multiplayer/communications cleanly (`PurchaseRequired`),
/// allow local/offline gameplay privileges.
unsafe extern "win64" fn user_check_privilege(
    _: This,
    _h: usize,
    _options: u32,
    privilege: u32,
    has: *mut u8,
    reason: *mut u32,
) -> HResult {
    // Online-only GDK privileges (multiplayer=254, sessions=189, crossplay=185, communications=252,
    // cloud-gaming=208, social=220).
    let is_online = matches!(privilege, 185 | 189 | 208 | 220 | 252 | 254);
    hle_ffi_guard(S_OK, || {
        if !reason.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(reason, if is_online { 1 } else { 0 }) };
        }
        put_out(has, u8::from(!is_online))
    })
}

unsafe extern "win64" fn user_resolve_privilege_async(
    _: This,
    _h: usize,
    _options: u32,
    _privilege: u32,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(S_OK, || {
        finish_async(block, (&raw const ID_USER_RESOLVE_PRIV).cast(), S_OK)
    })
}

unsafe extern "win64" fn user_resolve_privilege_result(
    _: This,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(S_OK, || {
        xasync_get_result(
            block,
            (&raw const ID_USER_RESOLVE_PRIV).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "win64" fn user_token_async(
    _: This,
    _h: usize,
    _options: u32,
    _method: *const u8,
    _url: *const u8,
    _header_count: usize,
    _headers: *const c_void,
    _body_size: usize,
    _body: *const c_void,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_FAILED_TO_GET_TOKEN, || {
        finish_async(
            block,
            (&raw const ID_USER_TOKEN).cast(),
            E_GAMEUSER_FAILED_TO_GET_TOKEN,
        )
    })
}

unsafe extern "win64" fn user_token_size(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_FAILED_TO_GET_TOKEN, || {
        xasync_get_result_size(block, out)
    })
}

unsafe extern "win64" fn user_token_result(
    _: This,
    block: *mut XAsyncBlock,
    size: usize,
    buffer: *mut c_void,
    _data: *mut *const c_void,
    used: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_FAILED_TO_GET_TOKEN, || {
        xasync_get_result(block, (&raw const ID_USER_TOKEN).cast(), size, buffer, used)
    })
}

unsafe extern "win64" fn user_find_for_device(
    _: This,
    _device: *const c_void,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_GAMEUSER_USER_NOT_FOUND, || {
        put_out(out, OFFLINE_LOCAL_USER_HANDLE)
    })
}

static USER_VTABLE: RuntimeVtable<35> = RuntimeVtable([
    runtime_query_interface as *const (),        // 0: QueryInterface
    runtime_add_ref as *const (),                // 1: AddRef
    runtime_release as *const (),                // 2: Release
    user_duplicate as *const (),                 // 3 (0x18)
    user_close as *const (),                     // 4 (0x20)
    user_compare as *const (),                   // 5 (0x28)
    user_get_max_users as *const (),             // 6 (0x30)
    user_add_async as *const (),                 // 7 (0x38)
    user_add_result as *const (),                // 8 (0x40)
    user_get_local_id as *const (),              // 9 (0x48)
    user_find_by_local_id as *const (),          // 10 (0x50)
    user_get_id as *const (),                    // 11 (0x58)
    user_find_by_id as *const (),                // 12 (0x60)
    user_get_is_guest as *const (),              // 13 (0x68)
    user_get_state as *const (),                 // 14 (0x70)
    user_get_gamertag as *const (),              // 15 (0x78)
    missing_slot::<16> as *const (),             // 16 (0x80) gamer picture async
    missing_slot::<17> as *const (),             // 17 (0x88) gamer picture size
    missing_slot::<18> as *const (),             // 18 (0x90) gamer picture result
    user_get_age_group as *const (),             // 19 (0x98)
    user_check_privilege as *const (),           // 20 (0xa0)
    user_resolve_privilege_async as *const (),   // 21 (0xa8)
    user_resolve_privilege_result as *const (),  // 22 (0xb0)
    user_token_async as *const (),               // 23 (0xb8)
    user_token_size as *const (),                // 24 (0xc0)
    user_token_result as *const (),              // 25 (0xc8)
    missing_slot::<26> as *const (),             // 26 (0xd0) token UTF-16 async
    missing_slot::<27> as *const (),             // 27 (0xd8) token UTF-16 size
    missing_slot::<28> as *const (),             // 28 (0xe0) token UTF-16 result
    missing_slot::<29> as *const (),             // 29 (0xe8) resolve issue async
    missing_slot::<30> as *const (),             // 30 (0xf0) resolve issue result
    missing_slot::<31> as *const (),             // 31 (0xf8) resolve issue UTF-16 async
    missing_slot::<32> as *const (),             // 32 (0x100) resolve issue UTF-16 result
    register_noop as *const (),                  // 33 (0x108) change event
    unregister_noop as *const (),                // 34 (0x110)
]);

static USER_GAMERTAG_VTABLE: RuntimeVtable<4> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    user_get_gamertag as *const (), // 3 (0x18)
]);

static USER_DEVICE_VTABLE: RuntimeVtable<6> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    user_find_for_device as *const (), // 3 (0x18)
    register_noop as *const (),        // 4 (0x20) device association changed
    unregister_noop as *const (),      // 5 (0x28)
]);

const USER_IIDS: &[Guid] = &[
    IID_XUSER_MAIN,
    IID_XUSER_V2,
    IID_XUSER_V3,
    IID_XUSER_V4,
    IID_XUSER_V5,
];
const USER_GAMERTAG_IIDS: &[Guid] = &[IID_XUSER_GAMERTAG];
const USER_DEVICE_IIDS: &[Guid] = &[IID_XUSER_DEVICE];

pub static USER_OBJECT: RuntimeObject =
    RuntimeObject::new("user", CLSID_XUSER, USER_IIDS, &USER_VTABLE);
pub static USER_GAMERTAG_OBJECT: RuntimeObject = RuntimeObject::new(
    "user_gamertag",
    IID_XUSER_GAMERTAG,
    USER_GAMERTAG_IIDS,
    &USER_GAMERTAG_VTABLE,
);
pub static USER_DEVICE_OBJECT: RuntimeObject = RuntimeObject::new(
    "user_device",
    CLSID_XUSER_DEVICE,
    USER_DEVICE_IIDS,
    &USER_DEVICE_VTABLE,
);

pub const BINDINGS: &[RuntimeBinding] = &[
    (CLSID_XNETWORKING, CLSID_XNETWORKING, &NETWORKING_OBJECT),
    (CLSID_XNETWORKING, IID_XNETWORKING_2, &NETWORKING_OBJECT),
    (CLSID_XUSER, CLSID_XUSER, &USER_OBJECT),
    (CLSID_XUSER, IID_XUSER_MAIN, &USER_OBJECT),
    (CLSID_XUSER, IID_XUSER_V2, &USER_OBJECT),
    (CLSID_XUSER, IID_XUSER_V3, &USER_OBJECT),
    (CLSID_XUSER, IID_XUSER_V4, &USER_OBJECT),
    (CLSID_XUSER, IID_XUSER_V5, &USER_OBJECT),
    (CLSID_XUSER, IID_XUSER_GAMERTAG, &USER_GAMERTAG_OBJECT),
    (CLSID_XUSER_DEVICE, CLSID_XUSER_DEVICE, &USER_DEVICE_OBJECT),
    (CLSID_XUSER_DEVICE, IID_XUSER_DEVICE, &USER_DEVICE_OBJECT),
];

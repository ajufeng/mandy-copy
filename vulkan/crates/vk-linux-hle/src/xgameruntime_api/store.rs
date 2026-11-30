//! Offline `XStoreImpl` (`0dd112ac-7c24-448c-b92b-3960fb5bd30c`) COM runtime class served via
//! [`crate::xgameruntime_api::QueryApiImpl`] (`extern "win64"`).
//!
//! Strictly offline: base game is reported licensed (`is_active = true, is_trial = false`),
//! associated/entitled add-on queries return empty sets, and purchase/network UIs fail cleanly
//! with [`E_GAMESTORE_NETWORK_ERROR`].

use std::ffi::c_void;
use std::ptr;

use vk_d3d12x::{E_FAIL, E_INVALIDARG, E_POINTER, Guid, HResult, S_OK};

use crate::abi::{hle_ffi_guard, read_ascii_z};
use crate::xgameruntime::XAsyncBlock;
use crate::xgameruntime_api::threading::{
    finish_async, finish_async_bytes, get_async_typed_result, xasync_get_result,
};
use crate::xgameruntime_api::xasync::xasync_get_status;
use crate::xgameruntime_api::{
    RuntimeObject, RuntimeVtable, missing_slot, next_token, put_out,
    runtime_add_ref, runtime_query_interface, runtime_release,
};

type This = *const RuntimeObject;

// ============================================================================
// GUIDs
// ============================================================================

/// `XStoreImpl` class / `IXStoreImpl` GUID (`0dd112ac-7c24-448c-b92b-3960fb5bd30c`).
pub const CLSID_XSTORE: Guid = Guid::new(
    0x0dd1_12ac,
    0x7c24,
    0x448c,
    [0xb9, 0x2b, 0x39, 0x60, 0xfb, 0x5b, 0xd3, 0x0c],
);
pub const IID_XSTORE_2: Guid = Guid::new(
    0x60b0_9f4e,
    0x1b85,
    0x45b1,
    [0x82, 0x6c, 0x16, 0x91, 0x18, 0xe2, 0x30, 0xe1],
);
pub const IID_XSTORE_3: Guid = Guid::new(
    0x2d42_fea5,
    0xe71d,
    0x4b76,
    [0x97, 0xcd, 0xc5, 0x0a, 0xfb, 0xb3, 0xae, 0x5d],
);
pub const IID_XSTORE_4: Guid = Guid::new(
    0xde3d_bdd4,
    0x0b37,
    0x4bdb,
    [0xa1, 0x0e, 0xac, 0xf3, 0xa3, 0x54, 0xd0, 0x6a],
);
pub const IID_XSTORE_5: Guid = Guid::new(
    0x5c48_dedf,
    0x0b67,
    0x4492,
    [0xa4, 0xb5, 0x68, 0x29, 0xb8, 0xe7, 0x96, 0xe1],
);
pub const IID_XSTORE_6: Guid = Guid::new(
    0xb09d_803c,
    0x2414,
    0x4a05,
    [0x82, 0xc6, 0x66, 0xdf, 0xdc, 0x9e, 0x9a, 0x44],
);

// ============================================================================
// XStoreImpl (Offline Licensed Base Game)
// ============================================================================

/// `E_GAMESTORE_NETWORK_ERROR` (`0x8924_5301`).
pub const E_GAMESTORE_NETWORK_ERROR: HResult = 0x8924_5301u32 as i32;
/// `E_ILLEGAL_METHOD_CALL` (`0x8000_000E`).
const E_ILLEGAL_METHOD_CALL: HResult = 0x8000_000Eu32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_NOT_FOUND)` (`0x8007_0490`).
const HRESULT_ERROR_NOT_FOUND: HResult = 0x8007_0490u32 as i32;

const STORE_CONTEXT_HANDLE: usize = 0x5853_0001;
const STORE_EMPTY_QUERY_HANDLE: usize = 0x5853_0002;
const STORE_VALID_LICENSE_HANDLE: usize = 0x5853_0003;
const STORE_INVALID_LICENSE_HANDLE: usize = 0x5853_0004;
const OFFLINE_PACKAGE_ID: &str = "00000000";

static ID_STORE_OFFLINE: u8 = 0;
static ID_STORE_QUERY: u8 = 0;
static ID_STORE_LICENSE: u8 = 0;
static ID_STORE_GAME_LICENSE: u8 = 0;
static ID_STORE_ADDONS: u8 = 0;
static ID_STORE_UPDATES: u8 = 0;
static ID_STORE_CAN_ACQUIRE: u8 = 0;

/// `XStoreGameLicense` (104 bytes, Win64 `#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XStoreGameLicense {
    pub sku_store_id: [u8; 18],
    pub is_active: u8,
    pub is_trial_owned_by_this_user: u8,
    pub is_disc_license: u8,
    pub is_trial: u8,
    pub trial_seconds_remaining: u32,
    pub trial_unique_id: [u8; 64],
    pub expiration: i64,
}

/// `XStoreCanAcquireLicenseResult` (12 bytes, Win64 `#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XStoreCanAcquireLicenseResult {
    pub licensable_sku: [u8; 8],
    pub status: u32,
}

const _: () = assert!(std::mem::size_of::<XStoreGameLicense>() == 104);
const _: () = assert!(std::mem::size_of::<XStoreCanAcquireLicenseResult>() == 12);

fn default_offline_game_license() -> XStoreGameLicense {
    let mut sku = [0u8; 18];
    let text = b"000000000000/0010";
    sku[..text.len()].copy_from_slice(text);
    XStoreGameLicense {
        sku_store_id: sku,
        is_active: 1,
        is_trial_owned_by_this_user: 0,
        is_disc_license: 0,
        is_trial: 0,
        trial_seconds_remaining: 0,
        trial_unique_id: [0u8; 64],
        expiration: 0,
    }
}

fn finish_store_offline(block: *mut XAsyncBlock) -> HResult {
    finish_async(
        block,
        (&raw const ID_STORE_OFFLINE).cast(),
        E_GAMESTORE_NETWORK_ERROR,
    )
}

fn finish_empty_query(block: *mut XAsyncBlock) -> HResult {
    finish_async_bytes(
        block,
        (&raw const ID_STORE_QUERY).cast(),
        Ok(STORE_EMPTY_QUERY_HANDLE.to_le_bytes().to_vec()),
    )
}

unsafe extern "win64" fn store_create_context(_: This, _user: usize, out: *mut usize) -> HResult {
    hle_ffi_guard(E_FAIL, || put_out(out, STORE_CONTEXT_HANDLE))
}

unsafe extern "win64" fn store_close_handle(_: This, _handle: usize) {}

unsafe extern "win64" fn store_query_associated_async(
    _: This,
    _ctx: usize,
    _kinds: u32,
    _max_items: u32,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_empty_query(block))
}

unsafe extern "win64" fn store_query_products_async(
    _: This,
    _ctx: usize,
    _kinds: u32,
    _ids: *const *const u8,
    _ids_count: usize,
    _filters: *const *const u8,
    _filters_count: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_empty_query(block))
}

unsafe extern "win64" fn store_query_entitled_async(
    _: This,
    _ctx: usize,
    _kinds: u32,
    _max_items: u32,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_empty_query(block))
}

unsafe extern "win64" fn store_query_current_game_async(
    _: This,
    _ctx: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_empty_query(block))
}

unsafe extern "win64" fn store_query_for_package_async(
    _: This,
    _ctx: usize,
    _kinds: u32,
    _pkg_id: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_empty_query(block))
}

unsafe extern "win64" fn store_query_associated_for_id_async(
    _: This,
    _ctx: usize,
    _store_id: *const u8,
    _kinds: u32,
    _max_items: u32,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_empty_query(block))
}

unsafe extern "win64" fn store_query_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        get_async_typed_result(block, (&raw const ID_STORE_QUERY).cast(), out)
    })
}

unsafe extern "win64" fn store_enumerate_products(
    _: This,
    _query: usize,
    _ctx: *mut c_void,
    _cb: *const c_void,
) -> HResult {
    S_OK
}

unsafe extern "win64" fn store_has_more_pages(_: This, _query: usize) -> u8 {
    0
}

unsafe extern "win64" fn store_next_page_async(
    _: This,
    _query: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(
            block,
            (&raw const ID_STORE_QUERY).cast(),
            E_ILLEGAL_METHOD_CALL,
        )
    })
}

unsafe extern "win64" fn store_acquire_package_async(
    _: This,
    _ctx: usize,
    pkg_id: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Bounded NUL-terminated ASCII read.
        let owned = unsafe { read_ascii_z(pkg_id, 128) }.is_some_and(|p| p == OFFLINE_PACKAGE_ID);
        let handle = if owned {
            STORE_VALID_LICENSE_HANDLE
        } else {
            STORE_INVALID_LICENSE_HANDLE
        };
        finish_async_bytes(
            block,
            (&raw const ID_STORE_LICENSE).cast(),
            Ok(handle.to_le_bytes().to_vec()),
        )
    })
}

unsafe extern "win64" fn store_acquire_durables_async(
    _: This,
    _ctx: usize,
    _store_id: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async_bytes(
            block,
            (&raw const ID_STORE_LICENSE).cast(),
            Ok(STORE_INVALID_LICENSE_HANDLE.to_le_bytes().to_vec()),
        )
    })
}

unsafe extern "win64" fn store_license_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut usize,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        get_async_typed_result(block, (&raw const ID_STORE_LICENSE).cast(), out)
    })
}

unsafe extern "win64" fn store_is_license_valid(_: This, license: usize) -> u8 {
    u8::from(license == STORE_VALID_LICENSE_HANDLE)
}

unsafe extern "win64" fn store_can_acquire_async(
    _: This,
    _ctx: usize,
    _id: *const u8,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let res = XStoreCanAcquireLicenseResult {
            licensable_sku: [0u8; 8],
            status: 0, // NotLicensableToUser
        };
        let mut bytes = [0u8; std::mem::size_of::<XStoreCanAcquireLicenseResult>()];
        let sku_off = std::mem::offset_of!(XStoreCanAcquireLicenseResult, licensable_sku);
        let status_off = std::mem::offset_of!(XStoreCanAcquireLicenseResult, status);
        bytes[sku_off..sku_off + 8].copy_from_slice(&res.licensable_sku);
        bytes[status_off..status_off + 4].copy_from_slice(&res.status.to_le_bytes());
        finish_async_bytes(
            block,
            (&raw const ID_STORE_CAN_ACQUIRE).cast(),
            Ok(bytes.to_vec()),
        )
    })
}

unsafe extern "win64" fn store_can_acquire_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut XStoreCanAcquireLicenseResult,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        get_async_typed_result(block, (&raw const ID_STORE_CAN_ACQUIRE).cast(), out)
    })
}

unsafe extern "win64" fn store_game_license_async(
    _: This,
    _ctx: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        let lic = default_offline_game_license();
        let mut bytes = [0u8; std::mem::size_of::<XStoreGameLicense>()];
        let sku_off = std::mem::offset_of!(XStoreGameLicense, sku_store_id);
        bytes[sku_off..sku_off + lic.sku_store_id.len()].copy_from_slice(&lic.sku_store_id);
        bytes[std::mem::offset_of!(XStoreGameLicense, is_active)] = lic.is_active;
        bytes[std::mem::offset_of!(XStoreGameLicense, is_trial_owned_by_this_user)] =
            lic.is_trial_owned_by_this_user;
        bytes[std::mem::offset_of!(XStoreGameLicense, is_disc_license)] = lic.is_disc_license;
        bytes[std::mem::offset_of!(XStoreGameLicense, is_trial)] = lic.is_trial;
        let sec_off = std::mem::offset_of!(XStoreGameLicense, trial_seconds_remaining);
        bytes[sec_off..sec_off + 4].copy_from_slice(&lic.trial_seconds_remaining.to_le_bytes());
        let uid_off = std::mem::offset_of!(XStoreGameLicense, trial_unique_id);
        bytes[uid_off..uid_off + lic.trial_unique_id.len()].copy_from_slice(&lic.trial_unique_id);
        let exp_off = std::mem::offset_of!(XStoreGameLicense, expiration);
        bytes[exp_off..exp_off + 8].copy_from_slice(&lic.expiration.to_le_bytes());
        finish_async_bytes(
            block,
            (&raw const ID_STORE_GAME_LICENSE).cast(),
            Ok(bytes.to_vec()),
        )
    })
}

unsafe extern "win64" fn store_game_license_result(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut XStoreGameLicense,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        get_async_typed_result(block, (&raw const ID_STORE_GAME_LICENSE).cast(), out)
    })
}

unsafe extern "win64" fn store_addons_async(
    _: This,
    _ctx: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_STORE_ADDONS).cast(), S_OK)
    })
}

unsafe extern "win64" fn store_addons_count(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        let hr = xasync_get_result(
            block,
            (&raw const ID_STORE_ADDONS).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        );
        if hr >= 0 {
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(0) };
        }
        hr
    })
}

unsafe extern "win64" fn store_addons_result(
    _: This,
    block: *mut XAsyncBlock,
    count: u32,
    _buf: *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if count != 0 {
            return E_INVALIDARG;
        }
        xasync_get_result(
            block,
            (&raw const ID_STORE_ADDONS).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn store_updates_async(
    _: This,
    _ctx: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_STORE_UPDATES).cast(), S_OK)
    })
}

unsafe extern "win64" fn store_package_updates_async(
    _: This,
    _ctx: usize,
    _ids: *const *const u8,
    _count: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        finish_async(block, (&raw const ID_STORE_UPDATES).cast(), S_OK)
    })
}

unsafe extern "win64" fn store_updates_count(
    _: This,
    block: *mut XAsyncBlock,
    out: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if out.is_null() || !out.is_aligned() {
            return E_POINTER;
        }
        let hr = xasync_get_result(
            block,
            (&raw const ID_STORE_UPDATES).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        );
        if hr >= 0 {
            // SAFETY: Validated non-null and aligned above.
            unsafe { out.write(0) };
        }
        hr
    })
}

unsafe extern "win64" fn store_updates_result(
    _: This,
    block: *mut XAsyncBlock,
    count: u32,
    _buf: *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if count != 0 {
            return E_INVALIDARG;
        }
        xasync_get_result(
            block,
            (&raw const ID_STORE_UPDATES).cast(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
        )
    })
}

unsafe extern "win64" fn store_offline_2(_: This, _a1: usize, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_store_offline(block))
}

unsafe extern "win64" fn store_offline_3(
    _: This,
    _a1: usize,
    _a2: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_store_offline(block))
}

unsafe extern "win64" fn store_offline_4(
    _: This,
    _a1: usize,
    _a2: usize,
    _a3: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_store_offline(block))
}

unsafe extern "win64" fn store_offline_5(
    _: This,
    _a1: usize,
    _a2: usize,
    _a3: usize,
    _a4: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_store_offline(block))
}

unsafe extern "win64" fn store_offline_6(
    _: This,
    _a1: usize,
    _a2: usize,
    _a3: usize,
    _a4: usize,
    _a5: usize,
    block: *mut XAsyncBlock,
) -> HResult {
    hle_ffi_guard(E_FAIL, || finish_store_offline(block))
}

unsafe extern "win64" fn store_offline_status(_: This, block: *mut XAsyncBlock) -> HResult {
    hle_ffi_guard(E_GAMESTORE_NETWORK_ERROR, || xasync_get_status(block, false))
}

unsafe extern "win64" fn store_offline_status_1(
    _: This,
    block: *mut XAsyncBlock,
    _a1: usize,
) -> HResult {
    hle_ffi_guard(E_GAMESTORE_NETWORK_ERROR, || xasync_get_status(block, false))
}

unsafe extern "win64" fn store_offline_status_2(
    _: This,
    block: *mut XAsyncBlock,
    _a1: usize,
    _a2: usize,
) -> HResult {
    hle_ffi_guard(E_GAMESTORE_NETWORK_ERROR, || xasync_get_status(block, false))
}

unsafe extern "win64" fn store_query_package_id(
    _: This,
    store_id: *const u8,
    size: usize,
    out: *mut u8,
) -> HResult {
    hle_ffi_guard(E_INVALIDARG, || {
        if store_id.is_null() || out.is_null() {
            return E_INVALIDARG;
        }
        if size > 0 {
            // SAFETY: `out` is non-null and `size > 0`.
            unsafe { out.write(0) };
        }
        HRESULT_ERROR_NOT_FOUND
    })
}

unsafe extern "win64" fn store_register(
    _: This,
    handle: usize,
    _queue: usize,
    _ctx: *mut c_void,
    cb: *const c_void,
    out_token: *mut u64,
) -> HResult {
    hle_ffi_guard(E_INVALIDARG, || {
        if handle == 0 || cb.is_null() {
            return E_INVALIDARG;
        }
        put_out(out_token, next_token())
    })
}

unsafe extern "win64" fn store_unregister(_: This, _handle: usize, _token: u64, _wait: u8) -> u8 {
    1
}

static STORE_VTABLE: RuntimeVtable<84> = RuntimeVtable([
    runtime_query_interface as *const (),
    runtime_add_ref as *const (),
    runtime_release as *const (),
    store_create_context as *const (),              // 3: XStoreCreateContext
    store_close_handle as *const (),                // 4: XStoreCloseContextHandle
    store_query_associated_async as *const (),      // 5: XStoreQueryAssociatedProductsAsync
    store_query_result as *const (),                // 6: XStoreQueryAssociatedProductsResult
    store_query_products_async as *const (),        // 7: XStoreQueryProductsAsync
    store_query_result as *const (),                // 8: XStoreQueryProductsResult
    store_query_entitled_async as *const (),        // 9: XStoreQueryEntitledProductsAsync
    store_query_result as *const (),                // 10: XStoreQueryEntitledProductsResult
    store_query_current_game_async as *const (),    // 11: XStoreQueryProductForCurrentGameAsync
    store_query_result as *const (),                // 12: XStoreQueryProductForCurrentGameResult
    store_query_for_package_async as *const (),     // 13: XStoreQueryProductForPackageAsync
    store_query_result as *const (),                // 14: XStoreQueryProductForPackageResult
    store_enumerate_products as *const (),          // 15: XStoreEnumerateProductsQuery
    store_has_more_pages as *const (),              // 16: XStoreProductsQueryHasMorePages
    store_next_page_async as *const (),             // 17: XStoreProductsQueryNextPageAsync
    store_query_result as *const (),                // 18: XStoreProductsQueryNextPageResult
    store_close_handle as *const (),                // 19: XStoreCloseProductsQueryHandle
    store_acquire_package_async as *const (),       // 20: XStoreAcquireLicenseForPackageAsync
    store_license_result as *const (),              // 21: XStoreAcquireLicenseForPackageResult
    store_is_license_valid as *const (),            // 22: XStoreIsLicenseValid
    store_close_handle as *const (),                // 23: XStoreCloseLicenseHandle
    store_can_acquire_async as *const (),           // 24: XStoreCanAcquireLicenseForStoreIdAsync
    store_can_acquire_result as *const (),          // 25: XStoreCanAcquireLicenseForStoreIdResult
    store_can_acquire_async as *const (),           // 26: XStoreCanAcquireLicenseForPackageAsync
    store_can_acquire_result as *const (),          // 27: XStoreCanAcquireLicenseForPackageResult
    store_game_license_async as *const (),          // 28: XStoreQueryGameLicenseAsync
    store_game_license_result as *const (),         // 29: XStoreQueryGameLicenseResult
    store_addons_async as *const (),                // 30: XStoreQueryAddOnLicensesAsync
    store_addons_count as *const (),                // 31: XStoreQueryAddOnLicensesResultCount
    store_addons_result as *const (),               // 32: XStoreQueryAddOnLicensesResult
    store_offline_3 as *const (),                   // 33: XStoreQueryConsumableBalanceRemainingAsync
    store_offline_status_1 as *const (),            // 34: XStoreQueryConsumableBalanceRemainingResult
    store_offline_5 as *const (),                   // 35: XStoreReportConsumableFulfillmentAsync
    store_offline_status_1 as *const (),            // 36: XStoreReportConsumableFulfillmentResult
    store_offline_4 as *const (),                   // 37: XStoreGetUserCollectionsIdAsync
    store_offline_status_1 as *const (),            // 38: XStoreGetUserCollectionsIdResultSize
    store_offline_status_2 as *const (),            // 39: XStoreGetUserCollectionsIdResult
    store_offline_4 as *const (),                   // 40: XStoreGetUserPurchaseIdAsync
    store_offline_status_1 as *const (),            // 41: XStoreGetUserPurchaseIdResultSize
    store_offline_status_2 as *const (),            // 42: XStoreGetUserPurchaseIdResult
    store_offline_5 as *const (),                   // 43: XStoreQueryLicenseTokenAsync
    store_offline_status_1 as *const (),            // 44: XStoreQueryLicenseTokenResultSize
    store_offline_status_2 as *const (),            // 45: XStoreQueryLicenseTokenResult
    missing_slot::<46> as *const (),                // 46
    missing_slot::<47> as *const (),                // 47
    missing_slot::<48> as *const (),                // 48
    store_offline_5 as *const (),                   // 49: XStoreShowPurchaseUIAsync
    store_offline_status as *const (),              // 50: XStoreShowPurchaseUIResult
    store_offline_2 as *const (),                   // 51: XStoreShowRateAndReviewUIAsync
    store_offline_status as *const (),              // 52: XStoreShowRateAndReviewUIResult
    store_offline_6 as *const (),                   // 53: XStoreShowRedeemTokenUIAsync
    store_offline_status as *const (),              // 54: XStoreShowRedeemTokenUIResult
    store_updates_async as *const (),               // 55: XStoreQueryGameAndDlcPackageUpdatesAsync
    store_updates_count as *const (),               // 56: XStoreQueryGameAndDlcPackageUpdatesResultCount
    store_updates_result as *const (),              // 57: XStoreQueryGameAndDlcPackageUpdatesResult
    store_offline_4 as *const (),                   // 58: XStoreDownloadPackageUpdatesAsync
    store_offline_status as *const (),              // 59: XStoreDownloadPackageUpdatesResult
    store_offline_4 as *const (),                   // 60: XStoreDownloadAndInstallPackageUpdatesAsync
    store_offline_status as *const (),              // 61: XStoreDownloadAndInstallPackageUpdatesResult
    store_offline_4 as *const (),                   // 62: XStoreDownloadAndInstallPackagesAsync
    store_offline_status_1 as *const (),            // 63: XStoreDownloadAndInstallPackagesResultCount
    store_offline_status_2 as *const (),            // 64: XStoreDownloadAndInstallPackagesResult
    store_query_package_id as *const (),            // 65: XStoreQueryPackageIdentifier
    store_register as *const (),                    // 66: XStoreRegisterGameLicenseChanged
    store_unregister as *const (),                  // 67: XStoreUnregisterGameLicenseChanged
    store_register as *const (),                    // 68: XStoreRegisterPackageLicenseLost
    store_unregister as *const (),                  // 69: XStoreUnregisterPackageLicenseLost
    missing_slot::<70> as *const (),                // 70
    store_acquire_durables_async as *const (),      // 71: XStoreAcquireLicenseForDurablesAsync
    store_license_result as *const (),              // 72: XStoreAcquireLicenseForDurablesResult
    store_offline_4 as *const (),                   // 73: XStoreShowAssociatedProductsUIAsync
    store_offline_status as *const (),              // 74: XStoreShowAssociatedProductsUIResult
    store_offline_3 as *const (),                   // 75: XStoreShowProductPageUIAsync
    store_offline_status as *const (),              // 76: XStoreShowProductPageUIResult
    store_query_associated_for_id_async as *const (), // 77: XStoreQueryAssociatedProductsForStoreIdAsync
    store_query_result as *const (),                // 78: XStoreQueryAssociatedProductsForStoreIdResult
    store_package_updates_async as *const (),       // 79: XStoreQueryPackageUpdatesAsync
    store_updates_count as *const (),               // 80: XStoreQueryPackageUpdatesResultCount
    store_updates_result as *const (),              // 81: XStoreQueryPackageUpdatesResult
    store_offline_5 as *const (),                   // 82: XStoreShowGiftingUIAsync
    store_offline_status as *const (),              // 83: XStoreShowGiftingUIResult
]);

const STORE_IIDS: &[Guid] = &[
    IID_XSTORE_2,
    IID_XSTORE_3,
    IID_XSTORE_4,
    IID_XSTORE_5,
    IID_XSTORE_6,
];

pub static STORE_OBJECT: RuntimeObject =
    RuntimeObject::new("store", CLSID_XSTORE, STORE_IIDS, &STORE_VTABLE);

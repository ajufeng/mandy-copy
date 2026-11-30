//! Native Linux x86-64 **`extern "win64"`** COM, ADVAPI32 (ETW + Registry), Crypt32, and
//! BCrypt algorithm-provider shims (100% clean-room & offline).

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::ptr;

use crate::abi::{
    ERROR_FILE_NOT_FOUND, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, STATUS_INVALID_PARAMETER,
    STATUS_SUCCESS, TRUE, checked_mut, checked_ref, checked_slice_mut, checked_write,
    hle_ffi_guard, read_utf16_z,
};
use crate::host_state::with_active_host;
use crate::win32_encoding::BCryptGenRandom;
use crate::win32_heap::{DEFAULT_PROCESS_HEAP_HANDLE, HeapFree};

const S_OK: i32 = 0;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

/// Windows `GUID` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Win32Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

const _: () = {
    assert!(std::mem::size_of::<Win32Guid>() == 16);
};

// ---- COM (`ole32` / `combase` / `api-ms-win-core-com-*`) -------------------

/// `combase!CoInitializeEx` (`extern "win64"`).
pub extern "win64" fn CoInitializeEx(_pv_reserved: *mut c_void, _dw_co_init: u32) -> i32 {
    S_OK
}

/// `combase!CoUninitialize` (`extern "win64"`).
pub extern "win64" fn CoUninitialize() {}

/// `combase!CoTaskMemFree` (`extern "win64"`).
///
/// # Safety
/// `pv` must be null or allocated on the default process heap.
pub unsafe extern "win64" fn CoTaskMemFree(pv: *mut c_void) {
    if !pv.is_null() {
        // SAFETY: Delegates to `HeapFree` on the default process heap.
        let _ = unsafe { HeapFree(DEFAULT_PROCESS_HEAP_HANDLE, 0, pv) };
    }
}

/// `combase!CoCreateGuid` (`extern "win64"`): generates a cryptographically random RFC 4122 v4 GUID.
///
/// # Safety
/// `pguid` must point to a valid aligned writable [`Win32Guid`].
pub unsafe extern "win64" fn CoCreateGuid(pguid: *mut Win32Guid) -> i32 {
    hle_ffi_guard(E_INVALIDARG, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(out) = (unsafe { checked_mut(pguid) }) else {
            return E_INVALIDARG;
        };
        let mut raw = [0u8; 16];
        // SAFETY: Local 16-byte buffer passed to `BCryptGenRandom`.
        let _ = unsafe { BCryptGenRandom(ptr::null_mut(), raw.as_mut_ptr(), 16, 0) };
        let data1 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        let data2 = u16::from_le_bytes([raw[4], raw[5]]);
        let data3 = (u16::from_le_bytes([raw[6], raw[7]]) & 0x0FFF) | 0x4000;
        let mut data4 = [raw[8], raw[9], raw[10], raw[11], raw[12], raw[13], raw[14], raw[15]];
        data4[0] = (data4[0] & 0x3F) | 0x80;
        *out = Win32Guid {
            data1,
            data2,
            data3,
            data4,
        };
        S_OK
    })
}

/// `combase!StringFromGUID2` (`extern "win64"`): formats `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}`.
///
/// # Safety
/// `rguid` must be aligned readable; `lpsz` aligned writable for `cch_max` UTF-16 units.
pub unsafe extern "win64" fn StringFromGUID2(
    rguid: *const Win32Guid,
    lpsz: *mut u16,
    cch_max: i32,
) -> i32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(g) = (unsafe { checked_ref(rguid) }) else {
            return 0;
        };
        if cch_max < 39 {
            return 0;
        }
        // SAFETY: Validated non-null, aligned, and `cch_max >= 39`.
        let Some(dst) = (unsafe { checked_slice_mut(lpsz, cch_max as usize) }) else {
            return 0;
        };
        let s = format!(
            "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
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
        );
        let units: Vec<u16> = s.encode_utf16().collect();
        dst[..units.len()].copy_from_slice(&units);
        dst[units.len()] = 0;
        (units.len() + 1) as i32
    })
}

/// `combase!CoCreateInstance` (`extern "win64"`): instantiates supported local COM classes
/// (WASAPI `CLSID_MMDeviceEnumerator` -> PipeWire audio sink) or returns `REGDB_E_CLASSNOTREG`.
///
/// # Safety
/// `rclsid`, `riid`, and `ppv`, if non-null, must be aligned readable/writable COM pointers.
pub unsafe extern "win64" fn CoCreateInstance(
    rclsid: *const Win32Guid,
    _p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const Win32Guid,
    ppv: *mut *mut c_void,
) -> i32 {
    hle_ffi_guard(REGDB_E_CLASSNOTREG, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(ppv, ptr::null_mut()) };
        if let Some(hr) = crate::wasapi_bridge::try_co_create_wasapi(rclsid, riid, ppv) {
            return hr;
        }
        REGDB_E_CLASSNOTREG
    })
}

/// `combase!PropVariantClear` (`extern "win64"`): zeroes 24-byte `PROPVARIANT`.
///
/// # Safety
/// `pvar`, if non-null, must be writable for 24 bytes.
pub unsafe extern "win64" fn PropVariantClear(pvar: *mut c_void) -> i32 {
    hle_ffi_guard(E_INVALIDARG, || {
        if pvar.is_null() {
            return S_OK;
        }
        // SAFETY: Validated non-null; `PROPVARIANT` on x64 is 24 bytes.
        let Some(bytes) = (unsafe { checked_slice_mut(pvar.cast::<u8>(), 24) }) else {
            return E_INVALIDARG;
        };
        bytes.fill(0);
        S_OK
    })
}

// ---- ADVAPI32: ETW & Registry ----------------------------------------------

/// `advapi32!EventRegister` (`extern "win64"`): offline ETW no-op returning `ERROR_SUCCESS`.
///
/// # Safety
/// `reg_handle` must be aligned writable.
pub unsafe extern "win64" fn EventRegister(
    _provider_id: *const Win32Guid,
    _enable_callback: *const c_void,
    _callback_context: *mut c_void,
    reg_handle: *mut u64,
) -> u32 {
    // SAFETY: `checked_write` validates non-null and alignment.
    if !unsafe { checked_write(reg_handle, 0xE700_0001u64) } {
        return ERROR_INVALID_PARAMETER;
    }
    ERROR_SUCCESS
}

/// `advapi32!EventSetInformation` (`extern "win64"`).
pub extern "win64" fn EventSetInformation(
    _reg_handle: u64,
    _info_class: u32,
    _info: *const c_void,
    _info_len: u32,
) -> u32 {
    ERROR_SUCCESS
}

/// `advapi32!EventUnregister` (`extern "win64"`).
pub extern "win64" fn EventUnregister(_reg_handle: u64) -> u32 {
    ERROR_SUCCESS
}

/// `advapi32!EventWriteTransfer` (`extern "win64"`).
pub extern "win64" fn EventWriteTransfer(
    _reg_handle: u64,
    _event_desc: *const c_void,
    _activity_id: *const Win32Guid,
    _related_activity_id: *const Win32Guid,
    _user_data_count: u32,
    _user_data: *const c_void,
) -> u32 {
    ERROR_SUCCESS
}

const HKEY_LOCAL_MACHINE: usize = 0xFFFF_FFFF_8000_0002;
const OEM_REG_KEY_HANDLE: usize = 0x5245_4701;
const OEM_REG_SUBKEY: &str = r"Software\Microsoft\Windows NT\CurrentVersion\OEM";
const OEM_CONSOLE_MODE_VALUE: &str = "ConsoleMode";
const REG_DWORD: u32 = 4;
const ERROR_MORE_DATA_WIN32: i32 = 234;

/// `advapi32!RegOpenKeyExW` (`extern "win64"`): serves offline Xbox OEM `ConsoleMode` registry
/// key (`HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM`), returning
/// `ERROR_FILE_NOT_FOUND` for all other keys.
///
/// # Safety
/// `lp_sub_key` may be null or a NUL-terminated UTF-16LE string; `phk_result`, if non-null,
/// must be aligned writable.
pub unsafe extern "win64" fn RegOpenKeyExW(
    h_key: usize,
    lp_sub_key: *const u16,
    _ul_options: u32,
    _sam_desired: u32,
    phk_result: *mut usize,
) -> i32 {
    hle_ffi_guard(ERROR_FILE_NOT_FOUND as i32, || {
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(phk_result, 0usize) };
        if h_key == HKEY_LOCAL_MACHINE
            && !lp_sub_key.is_null()
            // SAFETY: Bounded NUL-terminated UTF-16LE read.
            && let Some(sub) = unsafe { crate::abi::read_utf16_z(lp_sub_key, 260) }
            && sub.eq_ignore_ascii_case(OEM_REG_SUBKEY)
            && !phk_result.is_null()
        {
            // SAFETY: `checked_write` validates alignment.
            if unsafe { checked_write(phk_result, OEM_REG_KEY_HANDLE) } {
                return ERROR_SUCCESS as i32;
            }
            return crate::abi::ERROR_INVALID_PARAMETER as i32;
        }
        ERROR_FILE_NOT_FOUND as i32
    })
}

/// `advapi32!RegOpenKeyW` (`extern "win64"`).
///
/// # Safety
/// `lp_sub_key` may be null or NUL-terminated UTF-16LE; `phk_result`, if non-null, must be aligned.
pub unsafe extern "win64" fn RegOpenKeyW(
    h_key: usize,
    lp_sub_key: *const u16,
    phk_result: *mut usize,
) -> i32 {
    // SAFETY: Delegates directly to `RegOpenKeyExW`.
    unsafe { RegOpenKeyExW(h_key, lp_sub_key, 0, 0, phk_result) }
}

/// `advapi32!RegQueryValueExW` (`extern "win64"`): returns Xbox `ConsoleMode` (`0x64` Series X /
/// `0x60` Series S) on the offline OEM key handle, `ERROR_FILE_NOT_FOUND` otherwise.
///
/// # Safety
/// Pointer parameters may be null or valid guest buffers obeying Win32 `RegQueryValueExW`.
pub unsafe extern "win64" fn RegQueryValueExW(
    h_key: usize,
    lp_value_name: *const u16,
    _lp_reserved: *mut u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32 {
    hle_ffi_guard(ERROR_FILE_NOT_FOUND as i32, || {
        if h_key != OEM_REG_KEY_HANDLE || lp_value_name.is_null() {
            return ERROR_FILE_NOT_FOUND as i32;
        }
        // SAFETY: Bounded NUL-terminated UTF-16LE read.
        let Some(name) = (unsafe { crate::abi::read_utf16_z(lp_value_name, 128) }) else {
            return ERROR_FILE_NOT_FOUND as i32;
        };
        if !name.eq_ignore_ascii_case(OEM_CONSOLE_MODE_VALUE) {
            return ERROR_FILE_NOT_FOUND as i32;
        }
        if !lp_data.is_null() && lpcb_data.is_null() {
            return crate::abi::ERROR_INVALID_PARAMETER as i32;
        }
        if !lp_type.is_null() {
            // SAFETY: `checked_write` validates alignment.
            let _ = unsafe { checked_write(lp_type, REG_DWORD) };
        }
        if lpcb_data.is_null() {
            return ERROR_SUCCESS as i32;
        }
        // SAFETY: `checked_mut` validates non-null and alignment.
        let Some(cb_ref) = (unsafe { crate::abi::checked_mut(lpcb_data) }) else {
            return crate::abi::ERROR_INVALID_PARAMETER as i32;
        };
        let room = *cb_ref;
        *cb_ref = 4;
        if lp_data.is_null() {
            return ERROR_SUCCESS as i32;
        }
        if room < 4 {
            return ERROR_MORE_DATA_WIN32;
        }
        let mode: u32 = with_active_host(0x64, |host| match host.console_device_type() {
            crate::abi::ConsoleDeviceType::XboxSeriesS => 0x60,
            crate::abi::ConsoleDeviceType::XboxSeriesX => 0x64,
        });
        // SAFETY: `lp_data` is non-null and caller provided `room >= 4` writable bytes.
        unsafe { lp_data.cast::<u32>().write_unaligned(mode) };
        ERROR_SUCCESS as i32
    })
}

/// `advapi32!RegCloseKey` (`extern "win64"`).
pub extern "win64" fn RegCloseKey(_h_key: usize) -> i32 {
    ERROR_SUCCESS as i32
}

// ---- Crypt32 & BCrypt (100% Offline) ---------------------------------------

/// `crypt32!CertOpenSystemStoreW` (`extern "win64"`): strictly offline stub returning null.
pub extern "win64" fn CertOpenSystemStoreW(
    _h_prov: usize,
    _sz_subsystem_protocol: *const u16,
) -> *mut c_void {
    with_active_host((), |h| h.set_last_error(ERROR_FILE_NOT_FOUND));
    ptr::null_mut()
}

/// `crypt32!CertFindChainInStore` (`extern "win64"`): strictly offline stub returning null.
pub extern "win64" fn CertFindChainInStore(
    _h_cert_store: *mut c_void,
    _dw_cert_encoding_type: u32,
    _dw_find_flags: u32,
    _dw_find_type: u32,
    _pv_find_para: *const c_void,
    _p_prev_chain_context: *const c_void,
) -> *const c_void {
    with_active_host((), |h| h.set_last_error(ERROR_FILE_NOT_FOUND));
    ptr::null()
}

/// `crypt32!CertFreeCertificateChain` (`extern "win64"`).
pub extern "win64" fn CertFreeCertificateChain(_p_chain_context: *const c_void) {}

/// `crypt32!CertCloseStore` (`extern "win64"`).
pub extern "win64" fn CertCloseStore(_h_cert_store: *mut c_void, _dw_flags: u32) -> i32 {
    TRUE
}

/// `bcrypt!BCryptOpenAlgorithmProvider` (`extern "win64"`): allocates tracked pseudo-handle
/// matching [`crate::win32_encoding::BCryptGenRandom`].
///
/// # Safety
/// `ph_algorithm` must be aligned writable; `psz_alg_id` NUL-terminated UTF-16LE.
pub unsafe extern "win64" fn BCryptOpenAlgorithmProvider(
    ph_algorithm: *mut *mut c_void,
    psz_alg_id: *const u16,
    _psz_implementation: *const u16,
    _dw_flags: u32,
) -> i32 {
    hle_ffi_guard(STATUS_INVALID_PARAMETER, || {
        if ph_algorithm.is_null() || !ph_algorithm.is_aligned() {
            return STATUS_INVALID_PARAMETER;
        }
        // SAFETY: Bounded UTF-16LE read.
        let Some(alg) = (unsafe { read_utf16_z(psz_alg_id, 128) }) else {
            return STATUS_INVALID_PARAMETER;
        };
        let handle = with_active_host(0x0070_0000usize, |host| {
            host.ext.lock().alloc_bcrypt_handle(alg)
        });
        // SAFETY: Validated non-null and aligned above.
        unsafe { checked_write(ph_algorithm, handle as *mut c_void) };
        STATUS_SUCCESS
    })
}

/// `bcrypt!BCryptCloseAlgorithmProvider` (`extern "win64"`).
pub extern "win64" fn BCryptCloseAlgorithmProvider(
    h_algorithm: *mut c_void,
    _dw_flags: u32,
) -> i32 {
    hle_ffi_guard(STATUS_INVALID_PARAMETER, || {
        with_active_host(STATUS_SUCCESS, |host| {
            host.ext.lock().bcrypt_algs.remove(&(h_algorithm as usize));
            STATUS_SUCCESS
        })
    })
}

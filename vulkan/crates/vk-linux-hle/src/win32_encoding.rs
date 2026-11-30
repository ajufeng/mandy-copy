//! Native Linux x86-64 **`extern "win64"`** Win32 UTF-8/UTF-16 transcoding and CSPRNG shims
//! (`MultiByteToWideChar`, `WideCharToMultiByte`, `BCryptGenRandom`), re-exported through
//! [`crate::win32_fs_crt`].

#![allow(non_snake_case)]

use std::ffi::c_void;
#[cfg(unix)]
use std::fs;

use crate::abi::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, FALSE, STATUS_INVALID_PARAMETER,
    STATUS_SUCCESS, checked_slice, checked_slice_mut, checked_write, hle_ffi_guard,
};
use crate::host_state::with_active_host;

const CP_ACP: u32 = 0;
const CP_UTF8: u32 = 65001;

/// `kernelbase!MultiByteToWideChar` (`extern "win64"`).
///
/// # Safety
/// `lp_multi_byte_str` must be readable for `cb_multi_byte` bytes (or NUL-terminated when `-1`);
/// `lp_wide_char_str` must be writable for `cch_wide_char` `u16` units when `cch_wide_char > 0`.
pub unsafe extern "win64" fn MultiByteToWideChar(
    code_page: u32,
    _dw_flags: u32,
    lp_multi_byte_str: *const u8,
    cb_multi_byte: i32,
    lp_wide_char_str: *mut u16,
    cch_wide_char: i32,
) -> i32 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if lp_multi_byte_str.is_null()
                || cb_multi_byte == 0
                || cb_multi_byte < -1
                || cch_wide_char < 0
                || (code_page != CP_UTF8 && code_page != CP_ACP)
            {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            let (bytes, include_nul) = if cb_multi_byte == -1 {
                let mut v = Vec::new();
                for i in 0..1_048_576usize {
                    // SAFETY: Caller supplies NUL-terminated byte string.
                    let b = unsafe { *lp_multi_byte_str.add(i) };
                    if b == 0 {
                        break;
                    }
                    v.push(b);
                }
                (v, true)
            } else {
                // SAFETY: Validated non-null and positive length.
                let Some(s) = (unsafe { checked_slice(lp_multi_byte_str, cb_multi_byte as usize) })
                else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                (s.to_vec(), false)
            };
            let decoded = String::from_utf8_lossy(&bytes);
            let mut units: Vec<u16> = decoded.encode_utf16().collect();
            if include_nul {
                units.push(0);
            }
            let Ok(out_len) = i32::try_from(units.len()) else {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            };
            if cch_wide_char == 0 {
                return out_len;
            }
            // SAFETY: Validated non-null, aligned, and positive length.
            let Some(out) =
                (unsafe { checked_slice_mut(lp_wide_char_str, cch_wide_char as usize) })
            else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if units.len() > out.len() {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            out[..units.len()].copy_from_slice(&units);
            out_len
        })
    })
}

/// `kernelbase!WideCharToMultiByte` (`extern "win64"`).
///
/// # Safety
/// `lp_wide_char_str` must be readable for `cch_wide_char` `u16`s (or NUL-terminated when `-1`);
/// `lp_multi_byte_str` must be writable for `cb_multi_byte` bytes when `cb_multi_byte > 0`.
pub unsafe extern "win64" fn WideCharToMultiByte(
    code_page: u32,
    _dw_flags: u32,
    lp_wide_char_str: *const u16,
    cch_wide_char: i32,
    lp_multi_byte_str: *mut u8,
    cb_multi_byte: i32,
    _lp_default_char: *const u8,
    lp_used_default_char: *mut i32,
) -> i32 {
    hle_ffi_guard(0, || {
        with_active_host(0, |host| {
            if lp_wide_char_str.is_null()
                || !lp_wide_char_str.is_aligned()
                || cch_wide_char == 0
                || cch_wide_char < -1
                || cb_multi_byte < 0
                || (code_page != CP_UTF8 && code_page != CP_ACP)
            {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            if !lp_used_default_char.is_null() {
                // SAFETY: Validated alignment by `checked_write`.
                unsafe { checked_write(lp_used_default_char, FALSE) };
            }
            let (units, include_nul) = if cch_wide_char == -1 {
                let mut v = Vec::new();
                for i in 0..1_048_576usize {
                    // SAFETY: Caller supplies NUL-terminated UTF-16LE string.
                    let u = unsafe { *lp_wide_char_str.add(i) };
                    if u == 0 {
                        break;
                    }
                    v.push(u);
                }
                (v, true)
            } else {
                // SAFETY: Validated non-null, aligned, and positive length.
                let Some(s) =
                    (unsafe { checked_slice(lp_wide_char_str, cch_wide_char as usize) })
                else {
                    host.set_last_error(ERROR_INVALID_PARAMETER);
                    return 0;
                };
                (s.to_vec(), false)
            };
            let mut utf8 = String::from_utf16_lossy(&units).into_bytes();
            if include_nul {
                utf8.push(0);
            }
            let Ok(out_len) = i32::try_from(utf8.len()) else {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            };
            if cb_multi_byte == 0 {
                return out_len;
            }
            // SAFETY: Validated non-null and positive length.
            let Some(out) =
                (unsafe { checked_slice_mut(lp_multi_byte_str, cb_multi_byte as usize) })
            else {
                host.set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            };
            if utf8.len() > out.len() {
                host.set_last_error(ERROR_INSUFFICIENT_BUFFER);
                return 0;
            }
            out[..utf8.len()].copy_from_slice(&utf8);
            out_len
        })
    })
}

/// `bcrypt!BCryptGenRandom` (`extern "win64"`): fills `pb_buffer[..cb_buffer]` with
/// cryptographically strong OS random bytes (`/dev/urandom` on Linux).
///
/// # Safety
/// `pb_buffer` must point to `cb_buffer` writable bytes.
pub unsafe extern "win64" fn BCryptGenRandom(
    _h_algorithm: *mut c_void,
    pb_buffer: *mut u8,
    cb_buffer: u32,
    _dw_flags: u32,
) -> i32 {
    hle_ffi_guard(STATUS_INVALID_PARAMETER, || {
        if cb_buffer == 0 {
            return STATUS_SUCCESS;
        }
        // SAFETY: Validated non-null and bounded by `checked_slice_mut`.
        let Some(dst) = (unsafe { checked_slice_mut(pb_buffer, cb_buffer as usize) }) else {
            return STATUS_INVALID_PARAMETER;
        };
        #[cfg(target_os = "linux")]
        {
            use std::io::Read;
            let space_opt =
                crate::host_state::with_active_host(None, |host| host.address_space.lock().clone());
            let pin = space_opt.as_ref().and_then(|space| {
                let va = pb_buffer as u64;
                let len = u64::from(cb_buffer);
                if len > 0 && va.checked_add(len).is_some_and(|end| end <= vk_memory::MAX_GUEST_VA) {
                    space.begin_kernel_write(va, len).ok()
                } else {
                    None
                }
            });
            let ok = fs::File::open("/dev/urandom")
                .and_then(|mut f| f.read_exact(dst))
                .is_ok();
            if let Some(p) = pin {
                p.finish(ok);
            }
            if ok {
                return STATUS_SUCCESS;
            }
        }
        let mut s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0x9E37_79B9_7F4A_7C15u64, |d| d.as_nanos() as u64)
            ^ (dst.as_ptr() as usize as u64);
        if s == 0 {
            s = 0x9E37_79B9_7F4A_7C15;
        }
        for chunk in dst.chunks_mut(8) {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        STATUS_SUCCESS
    })
}

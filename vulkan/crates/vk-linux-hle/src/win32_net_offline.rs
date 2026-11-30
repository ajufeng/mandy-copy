//! Strictly offline **`extern "win64"`** `WS2_32.dll` (all 23+ ordinals & named exports)
//! and `WINHTTP.dll` (all 16 exports including real offline `WinHttpCrackUrl`) shims.
//!
//! **ZERO real sockets, ZERO DNS lookups, ZERO online network traffic.**

#![allow(non_snake_case)]

use std::cell::{Cell, UnsafeCell};
use std::ffi::c_void;
use std::ptr;

use crate::abi::{
    ERROR_INSUFFICIENT_BUFFER, ERROR_INVALID_PARAMETER, ERROR_NOT_SUPPORTED, FALSE, TRUE,
    checked_mut, checked_slice, checked_slice_mut, checked_write, hle_ffi_guard, read_ascii_z,
};
use crate::host_state::with_active_host;

/// `WSAENETUNREACH` (`10051`): strictly offline stub error.
pub const WSAENETUNREACH: i32 = 10051;
/// `WSAHOST_NOT_FOUND` (`11001`).
pub const WSAHOST_NOT_FOUND: i32 = 11001;
/// `INVALID_SOCKET` (`usize::MAX`).
pub const INVALID_SOCKET: usize = usize::MAX;
/// `SOCKET_ERROR` (`-1`).
pub const SOCKET_ERROR: i32 = -1;
/// `INADDR_NONE` (`0xFFFF_FFFF`).
pub const INADDR_NONE: u32 = u32::MAX;

thread_local! {
    static WSA_LAST_ERROR: Cell<i32> = const { Cell::new(0) };
    static INET_NTOA_BUF: UnsafeCell<[u8; 32]> = const { UnsafeCell::new([0u8; 32]) };
}

/// Windows x64 `WSADATA` (408 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct WsaData {
    pub w_version: u16,
    pub w_high_version: u16,
    pub i_max_sockets: u16,
    pub i_max_udp_dg: u16,
    pub lp_vendor_info: *mut u8,
    pub sz_description: [u8; 257],
    pub sz_system_status: [u8; 129],
}

const _: () = {
    assert!(std::mem::size_of::<WsaData>() == 408);
};

/// `ws2_32!WSAStartup` (`#115`, `extern "win64"`): succeeds offline and populates `WSADATA` when
/// `lp_wsa_data` is non-null and aligned.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "win64" fn WSAStartup(w_version_requested: u16, lp_wsa_data: *mut c_void) -> i32 {
    hle_ffi_guard(0, || {
        WSA_LAST_ERROR.set(0);
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        if let Some(data) = unsafe { checked_mut(lp_wsa_data.cast::<WsaData>()) } {
            data.w_version = w_version_requested;
            data.w_high_version = 0x0202;
            data.i_max_sockets = 0;
            data.i_max_udp_dg = 0;
            data.lp_vendor_info = ptr::null_mut();
            data.sz_description = [0u8; 257];
            let desc = b"WinSock 2.0 (Offline)";
            data.sz_description[..desc.len()].copy_from_slice(desc);
            data.sz_system_status = [0u8; 129];
            let status = b"Offline";
            data.sz_system_status[..status.len()].copy_from_slice(status);
        }
        0
    })
}

/// `ws2_32!WSACleanup` (`#116`, `extern "win64"`).
pub extern "win64" fn WSACleanup() -> i32 {
    0
}

/// `ws2_32!WSAGetLastError` (`#111`, `extern "win64"`).
pub extern "win64" fn WSAGetLastError() -> i32 {
    WSA_LAST_ERROR.get()
}

/// `ws2_32!WSASetLastError` (`#112`, `extern "win64"`).
pub extern "win64" fn WSASetLastError(err: i32) {
    WSA_LAST_ERROR.set(err);
}

/// `ws2_32!socket` (`#23`, `extern "win64"`): fails cleanly offline with `WSAENETUNREACH`.
pub extern "win64" fn ws2_socket(_af: i32, _ty: i32, _proto: i32) -> usize {
    WSA_LAST_ERROR.set(WSAENETUNREACH);
    INVALID_SOCKET
}

/// `ws2_32!accept` (`#1`, `extern "win64"`): fails cleanly offline with `WSAENETUNREACH`.
pub extern "win64" fn ws2_accept(_s: usize, _addr: *mut c_void, _addrlen: *mut i32) -> usize {
    WSA_LAST_ERROR.set(WSAENETUNREACH);
    INVALID_SOCKET
}

/// `ws2_32!bind` / `connect` / `getsockname` / `getsockopt` / `ioctlsocket` / `listen` / `recv` /
/// `recvfrom` / `select` / `send` / `sendto` / `setsockopt` / `shutdown` (`extern "win64"`).
pub extern "win64" fn ws2_socket_error() -> i32 {
    WSA_LAST_ERROR.set(WSAENETUNREACH);
    SOCKET_ERROR
}

/// `ws2_32!closesocket` (`#3`, `extern "win64"`).
pub extern "win64" fn ws2_closesocket(_s: usize) -> i32 {
    0
}

/// `ws2_32!__WSAFDIsSet` (`#151`, `extern "win64"`): always `0` offline.
pub extern "win64" fn ws2_fd_is_set(_fd: usize, _set: *const c_void) -> i32 {
    0
}

/// `ws2_32!htons` (`#9`, `extern "win64"`).
pub extern "win64" fn ws2_htons(v: u16) -> u16 {
    v.to_be()
}
/// `ws2_32!htonl` (`#8`, `extern "win64"`).
pub extern "win64" fn ws2_htonl(v: u32) -> u32 {
    v.to_be()
}
/// `ws2_32!ntohs` (`#15`, `extern "win64"`).
pub extern "win64" fn ws2_ntohs(v: u16) -> u16 {
    u16::from_be(v)
}
/// `ws2_32!ntohl` (`#14`, `extern "win64"`).
pub extern "win64" fn ws2_ntohl(v: u32) -> u32 {
    u32::from_be(v)
}

/// `ws2_32!inet_addr` (`#11`, `extern "win64"`): offline IPv4 dotted-quad parser.
///
/// # Safety
/// `cp` must be null or a valid NUL-terminated ASCII IPv4 string.
pub unsafe extern "win64" fn ws2_inet_addr(cp: *const u8) -> u32 {
    hle_ffi_guard(INADDR_NONE, || {
        // SAFETY: Bounded C string read.
        let Some(s) = (unsafe { read_ascii_z(cp, 64) }) else {
            return INADDR_NONE;
        };
        let parts: Vec<&str> = s.split('.').collect();
        if parts.len() != 4 {
            return INADDR_NONE;
        }
        let mut octets = [0u8; 4];
        for (i, part) in parts.iter().enumerate() {
            let Ok(v) = part.parse::<u8>() else {
                return INADDR_NONE;
            };
            octets[i] = v;
        }
        u32::from_ne_bytes(octets)
    })
}

/// `ws2_32!inet_ntoa` (`#12`, `extern "win64"`): offline IPv4 formatter.
pub extern "win64" fn ws2_inet_ntoa(in_addr: u32) -> *const u8 {
    let b = in_addr.to_ne_bytes();
    let text = format!("{}.{}.{}.{}", b[0], b[1], b[2], b[3]);
    INET_NTOA_BUF.with(|cell| {
        // SAFETY: Thread-local static formatting buffer per Winsock `inet_ntoa` contract.
        let buf = unsafe { &mut *cell.get() };
        buf.fill(0);
        let bytes = text.as_bytes();
        let len = bytes.len().min(buf.len() - 1);
        buf[..len].copy_from_slice(&bytes[..len]);
        buf.as_ptr()
    })
}

/// `ws2_32!gethostbyname` (`#52`, `extern "win64"`): offline fail (`WSAHOST_NOT_FOUND`).
pub extern "win64" fn ws2_gethostbyname(_name: *const u8) -> *mut c_void {
    WSA_LAST_ERROR.set(WSAHOST_NOT_FOUND);
    ptr::null_mut()
}

/// `ws2_32!gethostname` (`#57`, `extern "win64"`): returns deterministic offline hostname.
///
/// # Safety
/// `name` must be writable for `namelen` bytes.
pub unsafe extern "win64" fn ws2_gethostname(name: *mut u8, namelen: i32) -> i32 {
    hle_ffi_guard(SOCKET_ERROR, || {
        if namelen <= 0 {
            WSA_LAST_ERROR.set(10014); // WSAEFAULT
            return SOCKET_ERROR;
        }
        // SAFETY: Validated non-null and positive length.
        let Some(dst) = (unsafe { checked_slice_mut(name, namelen as usize) }) else {
            WSA_LAST_ERROR.set(10014);
            return SOCKET_ERROR;
        };
        let host = b"xbox-offline";
        if host.len() >= dst.len() {
            WSA_LAST_ERROR.set(10014);
            return SOCKET_ERROR;
        }
        dst[..host.len()].copy_from_slice(host);
        dst[host.len()] = 0;
        0
    })
}

/// `ws2_32!getaddrinfo` (`extern "win64"`): fails offline with `WSAHOST_NOT_FOUND`.
///
/// # Safety
/// `res`, if non-null, must point to writable aligned storage for a pointer.
pub unsafe extern "win64" fn ws2_getaddrinfo(
    _node: *const u8,
    _service: *const u8,
    _hints: *const c_void,
    res: *mut *mut c_void,
) -> i32 {
    // SAFETY: `checked_write` validates non-null and alignment.
    unsafe { checked_write(res, ptr::null_mut()) };
    WSA_LAST_ERROR.set(WSAHOST_NOT_FOUND);
    WSAHOST_NOT_FOUND
}

/// `ws2_32!freeaddrinfo` (`extern "win64"`).
pub extern "win64" fn ws2_freeaddrinfo(_res: *mut c_void) {}

/// Resolves standard `WS2_32.dll` export ordinals (including all 23 required retail ordinals).
pub(crate) fn resolve_ws2_32_ordinal(ordinal: u16) -> Option<usize> {
    let addr = match ordinal {
        1 => ws2_accept as *const () as usize,
        2 => ws2_socket_error as *const () as usize, // bind
        3 => ws2_closesocket as *const () as usize,
        4 => ws2_socket_error as *const () as usize, // connect
        6 => ws2_socket_error as *const () as usize, // getsockname
        7 => ws2_socket_error as *const () as usize, // getsockopt
        8 => ws2_htonl as *const () as usize,
        9 => ws2_htons as *const () as usize,
        10 => ws2_socket_error as *const () as usize, // ioctlsocket
        11 => ws2_inet_addr as *const () as usize,
        12 => ws2_inet_ntoa as *const () as usize,
        13 => ws2_socket_error as *const () as usize, // listen
        14 => ws2_ntohl as *const () as usize,
        15 => ws2_ntohs as *const () as usize,
        16 => ws2_socket_error as *const () as usize, // recv
        17 => ws2_socket_error as *const () as usize, // recvfrom
        18 => ws2_socket_error as *const () as usize, // select
        19 => ws2_socket_error as *const () as usize, // send
        20 => ws2_socket_error as *const () as usize, // sendto
        21 => ws2_socket_error as *const () as usize, // setsockopt
        22 => ws2_socket_error as *const () as usize, // shutdown
        23 => ws2_socket as *const () as usize,
        52 => ws2_gethostbyname as *const () as usize,
        57 => ws2_gethostname as *const () as usize,
        111 => WSAGetLastError as *const () as usize,
        112 => WSASetLastError as *const () as usize,
        115 => WSAStartup as *const () as usize,
        116 => WSACleanup as *const () as usize,
        151 => ws2_fd_is_set as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

// ---- Strictly Offline `WINHTTP.dll` Shims ----------------------------------

/// Windows x64 `URL_COMPONENTSW` (104 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UrlComponentsW {
    pub dw_struct_size: u32,
    pub _pad0: u32,
    pub lpsz_scheme: *mut u16,
    pub dw_scheme_length: u32,
    pub n_scheme: i32,
    pub lpsz_host_name: *mut u16,
    pub dw_host_name_length: u32,
    pub n_port: u16,
    pub _pad1: u16,
    pub lpsz_user_name: *mut u16,
    pub dw_user_name_length: u32,
    pub _pad2: u32,
    pub lpsz_password: *mut u16,
    pub dw_password_length: u32,
    pub _pad3: u32,
    pub lpsz_url_path: *mut u16,
    pub dw_url_path_length: u32,
    pub _pad4: u32,
    pub lpsz_extra_info: *mut u16,
    pub dw_extra_info_length: u32,
    pub _pad5: u32,
}

const _: () = {
    assert!(std::mem::size_of::<UrlComponentsW>() == 104);
};

unsafe fn fill_url_part(
    src_base: *const u16,
    start: usize,
    len: usize,
    dst_ptr: &mut *mut u16,
    dst_len: &mut u32,
) -> bool {
    if (*dst_ptr).is_null() {
        if *dst_len != 0 {
            // SAFETY: Caller requested zero-copy pointer into `src_base[start..start+len]`.
            *dst_ptr = unsafe { src_base.add(start) }.cast_mut();
            *dst_len = len as u32;
        }
        return true;
    }
    let cap = *dst_len as usize;
    if cap == 0 {
        return true;
    }
    if len >= cap {
        *dst_len = (len + 1) as u32;
        return false;
    }
    // SAFETY: Caller supplied writable buffer of `cap > len` UTF-16 units.
    let Some(out) = (unsafe { checked_slice_mut(*dst_ptr, cap) }) else {
        return false;
    };
    // SAFETY: `src_base[start..start+len]` lies within validated input URL slice.
    let src = unsafe { std::slice::from_raw_parts(src_base.add(start), len) };
    out[..len].copy_from_slice(src);
    out[len] = 0;
    *dst_len = len as u32;
    true
}

/// `winhttp!WinHttpCrackUrl` (`extern "win64"`): real offline UTF-16 URL parser.
///
/// # Safety
/// `pwsz_url` must be aligned readable; `lp_url_components` must be aligned writable [`UrlComponentsW`].
pub unsafe extern "win64" fn WinHttpCrackUrl(
    pwsz_url: *const u16,
    dw_url_length: u32,
    _dw_flags: u32,
    lp_url_components: *mut UrlComponentsW,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(comp) = (unsafe { checked_mut(lp_url_components) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        if pwsz_url.is_null() || !pwsz_url.is_aligned() {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        }
        let url_len = if dw_url_length == 0 {
            // SAFETY: NUL-terminated UTF-16LE URL when `dw_url_length == 0`.
            unsafe { crate::win32_crt::crt_wcslen(pwsz_url) }
        } else {
            dw_url_length as usize
        };
        // SAFETY: Validated non-null, aligned, and bounded.
        let Some(units) = (unsafe { checked_slice(pwsz_url, url_len) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        // Locate "://"
        let mut sep = None;
        for i in 0..units.len().saturating_sub(2) {
            if units[i] == u16::from(b':')
                && units[i + 1] == u16::from(b'/')
                && units[i + 2] == u16::from(b'/')
            {
                sep = Some(i);
                break;
            }
        }
        let Some(scheme_end) = sep else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return FALSE;
        };
        let scheme_str = String::from_utf16_lossy(&units[..scheme_end]).to_ascii_lowercase();
        let (n_scheme, default_port) = match scheme_str.as_str() {
            "http" => (1, 80u16),
            "https" => (2, 443u16),
            _ => (0, 0u16),
        };
        comp.n_scheme = n_scheme;

        let auth_start = scheme_end + 3;
        let path_start = units[auth_start..]
            .iter()
            .position(|&c| c == u16::from(b'/') || c == u16::from(b'?') || c == u16::from(b'#'))
            .map_or(units.len(), |p| auth_start + p);
        let authority = &units[auth_start..path_start];
        let (host_rel_start, host_rel_end, port) =
            if let Some(colon) = authority.iter().rposition(|&c| c == u16::from(b':')) {
                let port_str = String::from_utf16_lossy(&authority[colon + 1..]);
                match port_str.parse::<u16>() {
                    Ok(p) => (0, colon, p),
                    Err(_) => (0, authority.len(), default_port),
                }
            } else {
                (0, authority.len(), default_port)
            };
        comp.n_port = port;

        let extra_start = units[path_start..]
            .iter()
            .position(|&c| c == u16::from(b'?') || c == u16::from(b'#'))
            .map_or(units.len(), |p| path_start + p);

        // SAFETY: All offsets lie strictly inside `units[..url_len]`.
        let ok = unsafe {
            let mut all_ok = true;
            all_ok &= fill_url_part(
                pwsz_url,
                0,
                scheme_end,
                &mut comp.lpsz_scheme,
                &mut comp.dw_scheme_length,
            );
            all_ok &= fill_url_part(
                pwsz_url,
                auth_start + host_rel_start,
                host_rel_end - host_rel_start,
                &mut comp.lpsz_host_name,
                &mut comp.dw_host_name_length,
            );
            all_ok &= fill_url_part(
                pwsz_url,
                0,
                0,
                &mut comp.lpsz_user_name,
                &mut comp.dw_user_name_length,
            );
            all_ok &= fill_url_part(
                pwsz_url,
                0,
                0,
                &mut comp.lpsz_password,
                &mut comp.dw_password_length,
            );
            all_ok &= fill_url_part(
                pwsz_url,
                path_start,
                extra_start - path_start,
                &mut comp.lpsz_url_path,
                &mut comp.dw_url_path_length,
            );
            all_ok &= fill_url_part(
                pwsz_url,
                extra_start,
                units.len() - extra_start,
                &mut comp.lpsz_extra_info,
                &mut comp.dw_extra_info_length,
            );
            all_ok
        };
        if !ok {
            with_active_host((), |h| h.set_last_error(ERROR_INSUFFICIENT_BUFFER));
            return FALSE;
        }
        TRUE
    })
}

/// `winhttp!WinHttpOpen` / `WinHttpConnect` / `WinHttpOpenRequest` (`extern "win64"`): offline null.
pub extern "win64" fn winhttp_open_offline() -> *mut c_void {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    ptr::null_mut()
}

/// `winhttp!WinHttpSendRequest` / `WinHttpReceiveResponse` / `WinHttpQueryHeaders` /
/// `WinHttpReadData` / `WinHttpWriteData` / `WinHttpQueryDataAvailable` /
/// `WinHttpAddRequestHeaders` / `WinHttpQueryOption` / `WinHttpSetOption` / `WinHttpSetTimeouts`.
pub extern "win64" fn winhttp_fail_offline() -> i32 {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    FALSE
}

/// `winhttp!WinHttpSetStatusCallback` (`extern "win64"`): returns `WINHTTP_INVALID_STATUS_CALLBACK` (`-1`).
pub extern "win64" fn WinHttpSetStatusCallback(
    _h_internet: *mut c_void,
    _lpfn_callback: *const c_void,
    _dw_flags: u32,
    _dw_reserved: usize,
) -> *const c_void {
    with_active_host((), |h| h.set_last_error(ERROR_NOT_SUPPORTED));
    usize::MAX as *const c_void
}

/// `winhttp!WinHttpCloseHandle` (`extern "win64"`).
pub extern "win64" fn winhttp_close_handle(_h: *mut c_void) -> i32 {
    TRUE
}

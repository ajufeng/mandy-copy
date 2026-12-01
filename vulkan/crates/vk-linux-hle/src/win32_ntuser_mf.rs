//! Native Linux x86-64 **`extern "win64"`** NTUser window/message-loop shims
//! (`ext-ms-win-rtcore-ntuser-*` / `user32`, ANSI `*A` + Wide `*W` + fit-to-screen clamping)
//! and offline Media Foundation (`MFPlat.DLL`, `MFReadWrite.dll`) shims.

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::abi::{
    ERROR_INVALID_PARAMETER, FALSE, TRUE, hle_ffi_guard, read_ascii_z, read_utf16_z,
};
use crate::host_state::with_active_host;
use crate::threads::enter_host_frame;
use crate::win32_ext_state::{NtUserWindow, Win32Msg};

const WM_DESTROY: u32 = 0x0002;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const PM_REMOVE: u32 = 0x0001;
const WS_CHILD: u32 = 0x4000_0000;
const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
const SWP_NOSIZE: u32 = 0x0001;
const SWP_NOMOVE: u32 = 0x0002;
const SWP_SHOWWINDOW: u32 = 0x0040;
const SWP_HIDEWINDOW: u32 = 0x0080;
const ERROR_INVALID_WINDOW_HANDLE: u32 = 1400;

/// Windows x64 `RECT` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Win32Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[inline]
fn set_ntuser_last_error(code: u32) {
    with_active_host((), |h| h.set_last_error(code));
    vk_os_pal::set_native_last_error(code);
}

const S_OK: i32 = 0;
const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
pub(crate) const MF_E_UNSUPPORTED_BYTESTREAM_TYPE: i32 = 0xC00D_36C4u32 as i32;

/// Windows x64 `WNDCLASSEXA` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WndClassExA {
    pub cb_size: u32,
    pub style: u32,
    pub lpfn_wnd_proc: *const c_void,
    pub cb_cls_extra: i32,
    pub cb_wnd_extra: i32,
    pub h_instance: usize,
    pub h_icon: usize,
    pub h_cursor: usize,
    pub hbr_background: usize,
    pub lpsz_menu_name: *const u8,
    pub lpsz_class_name: *const u8,
    pub h_icon_sm: usize,
}

/// Windows x64 `WNDCLASSEXW` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct WndClassExW {
    pub cb_size: u32,
    pub style: u32,
    pub lpfn_wnd_proc: *const c_void,
    pub cb_cls_extra: i32,
    pub cb_wnd_extra: i32,
    pub h_instance: usize,
    pub h_icon: usize,
    pub h_cursor: usize,
    pub hbr_background: usize,
    pub lpsz_menu_name: *const u16,
    pub lpsz_class_name: *const u16,
    pub h_icon_sm: usize,
}

const _: () = {
    assert!(std::mem::size_of::<WndClassExA>() == 80);
    assert!(std::mem::size_of::<WndClassExW>() == 80);
    assert!(std::mem::size_of::<Win32Msg>() == 48);
    assert!(std::mem::size_of::<Win32Rect>() == 16);
};

// ---- Fit-to-Screen Helpers -------------------------------------------------

fn parse_window_limit(value: &str) -> Option<(i32, i32)> {
    let (w_str, h_str) = value.trim().split_once(['x', 'X'])?;
    let w: i32 = w_str.trim().parse().ok()?;
    let h: i32 = h_str.trim().parse().ok()?;
    (w > 0 && h > 0).then_some((w, h))
}

fn env_window_limit() -> Option<(i32, i32)> {
    std::env::var("LEONIDA_WINDOW_MAX")
        .ok()
        .and_then(|v| parse_window_limit(&v))
}

/// Proportionally scales down oversized top-level `(x, y, width, height)` to fit within
/// `(max_w, max_h)` and centers it, leaving smaller sizes or `CW_USEDEFAULT` (`<= 0`) untouched.
pub fn fit_window_to_extent(
    hwnd_parent: usize,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    display_extent: Option<(i32, i32)>,
) -> (i32, i32, i32, i32) {
    if hwnd_parent != 0 || width <= 0 || height <= 0 {
        return (x, y, width, height);
    }
    let env_limit = env_window_limit();
    let effective = match (display_extent, env_limit) {
        (Some((dw, dh)), Some((ew, eh))) => Some((dw.min(ew), dh.min(eh))),
        (Some(d), None) => Some(d),
        (None, Some(e)) => Some(e),
        (None, None) => None,
    };
    let Some((max_w, max_h)) = effective else {
        return (x, y, width, height);
    };
    if max_w <= 0 || max_h <= 0 || (width <= max_w && height <= max_h) {
        return (x, y, width, height);
    }
    let scale = f64::min(
        f64::from(max_w) / f64::from(width),
        f64::from(max_h) / f64::from(height),
    );
    let fitted_w = ((f64::from(width) * scale) as i32).clamp(1, max_w);
    let fitted_h = ((f64::from(height) * scale) as i32).clamp(1, max_h);
    let left = (max_w - fitted_w) / 2;
    let top = (max_h - fitted_h) / 2;
    (left, top, fitted_w, fitted_h)
}

fn register_class_inner(class_name: String, wnd_proc: usize) -> u16 {
    with_active_host(0xC000u16, |host| {
        let mut ext = host.ext.lock();
        let lower = class_name.to_ascii_lowercase();
        ext.ntuser_classes.insert(lower.clone(), wnd_proc);
        ext.alloc_atom(lower)
    })
}

#[allow(clippy::too_many_arguments)]
fn create_window_inner(
    dw_ex_style: u32,
    dw_style: u32,
    raw_class: usize,
    class_name: String,
    title: String,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    hwnd_parent: usize,
    default_proc: usize,
) -> usize {
    with_active_host(0, |host| {
        let mut ext = host.ext.lock();
        let resolved_name = if raw_class > 0 && raw_class < 0x10000 {
            ext.ntuser_atoms
                .get(&(raw_class as u16))
                .cloned()
                .unwrap_or_default()
        } else {
            class_name
        };
        let wnd_proc = ext
            .ntuser_classes
            .get(&resolved_name)
            .copied()
            .unwrap_or(default_proc);
        let skip_fit = (dw_style & WS_CHILD) != 0 || (dw_ex_style & WS_EX_TOOLWINDOW) != 0;
        let (fx, fy, raw_w, raw_h) = if skip_fit {
            (x, y, width, height)
        } else {
            fit_window_to_extent(hwnd_parent, x, y, width, height, ext.ntuser_display_extent)
        };
        let (default_w, default_h) = ext.ntuser_display_extent.unwrap_or((1280, 720));
        let fw = if raw_w > 0 { raw_w } else { default_w };
        let fh = if raw_h > 0 { raw_h } else { default_h };
        let hwnd = ext.alloc_hwnd();
        ext.ntuser_windows.insert(
            hwnd,
            NtUserWindow {
                wnd_proc,
                title,
                x: fx,
                y: fy,
                width: fw,
                height: fh,
                visible: false,
                closed: false,
                queue: VecDeque::new(),
            },
        );
        hwnd
    })
}

fn peek_message_inner(
    out: &mut Win32Msg,
    hwnd: usize,
    msg_filter_min: u32,
    msg_filter_max: u32,
    remove: bool,
) -> bool {
    let matches_filter = |m: u32| -> bool {
        (msg_filter_min == 0 && msg_filter_max == 0)
            || (m >= msg_filter_min && m <= msg_filter_max)
    };
    with_active_host(false, |host| {
        let mut ext = host.ext.lock();
        let target_keys: Vec<usize> = if hwnd != 0 {
            vec![hwnd]
        } else {
            ext.ntuser_windows.keys().copied().collect()
        };
        for key in target_keys {
            if let Some(win) = ext.ntuser_windows.get_mut(&key) {
                if let Some(pos) = win.queue.iter().position(|m| matches_filter(m.message)) {
                    let msg = if remove {
                        win.queue.remove(pos).expect("index validated")
                    } else {
                        win.queue[pos]
                    };
                    *out = msg;
                    return true;
                }
                if win.closed && matches_filter(WM_QUIT) {
                    if remove {
                        win.closed = false;
                    }
                    *out = Win32Msg {
                        hwnd: key,
                        message: WM_QUIT,
                        _pad0: 0,
                        wparam: 0,
                        lparam: 0,
                        time: 0,
                        pt_x: 0,
                        pt_y: 0,
                        _pad1: 0,
                    };
                    return true;
                }
            }
        }
        false
    })
}

fn dispatch_to_wnd_proc(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    let proc_addr = with_active_host(0usize, |host| {
        host.ext
            .lock()
            .ntuser_windows
            .get(&hwnd)
            .map_or(0, |w| w.wnd_proc)
    });
    if proc_addr == 0 {
        return 0;
    }
    let _frame = enter_host_frame();
    // SAFETY: Window class registered `WNDPROC` (`extern "win64" fn(usize, u32, usize, isize) -> isize`).
    let f: unsafe extern "win64" fn(usize, u32, usize, isize) -> isize =
        unsafe { std::mem::transmute(proc_addr) };
    // SAFETY: Invoking window procedure outside host locks under `HostFrameGuard`.
    unsafe { f(hwnd, msg, wparam, lparam) }
}

fn post_message_inner(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> i32 {
    with_active_host(FALSE, |host| {
        let mut ext = host.ext.lock();
        let target = if hwnd != 0 {
            Some(hwnd)
        } else {
            ext.ntuser_windows.keys().next().copied()
        };
        if let Some(key) = target
            && let Some(win) = ext.ntuser_windows.get_mut(&key)
        {
            win.queue.push_back(Win32Msg {
                hwnd: key,
                message: msg,
                _pad0: 0,
                wparam,
                lparam,
                time: 0,
                pt_x: 0,
                pt_y: 0,
                _pad1: 0,
            });
            return TRUE;
        }
        drop(ext);
        host.set_last_error(ERROR_INVALID_WINDOW_HANDLE);
        vk_os_pal::set_native_last_error(ERROR_INVALID_WINDOW_HANDLE);
        FALSE
    })
}

// ---- NTUser / `user32` / `ext-ms-win-rtcore-ntuser-*` ----------------------

/// `user32!RegisterClassExA` (`extern "win64"`).
///
/// # Safety
/// `lpwcx` must be null or point to a readable [`WndClassExA`].
pub unsafe extern "win64" fn RegisterClassExA(lpwcx: *const WndClassExA) -> u16 {
    hle_ffi_guard(0, || {
        if lpwcx.is_null() {
            set_ntuser_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lpwcx` is non-null; `read_unaligned` prevents UB on unaligned guest pointers.
        let wc = unsafe { ptr::read_unaligned(lpwcx) };
        let raw_name = wc.lpsz_class_name as usize;
        let class_name = if raw_name >= 0x10000 {
            // SAFETY: Non-atom pointer (`>= 0x10000`) read with bounded C string scan.
            unsafe { read_ascii_z(wc.lpsz_class_name, 256) }
                .unwrap_or_else(|| String::from("LeonidaWindow"))
        } else if raw_name != 0 {
            format!("atom:{raw_name:#x}")
        } else {
            String::from("LeonidaWindow")
        };
        register_class_inner(class_name, wc.lpfn_wnd_proc as usize)
    })
}

/// `user32!RegisterClassExW` (`extern "win64"`).
///
/// # Safety
/// `lpwcx` must be null or point to a readable [`WndClassExW`].
pub unsafe extern "win64" fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16 {
    hle_ffi_guard(0, || {
        if lpwcx.is_null() {
            set_ntuser_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        // SAFETY: `lpwcx` is non-null; `read_unaligned` prevents UB on unaligned guest pointers.
        let wc = unsafe { ptr::read_unaligned(lpwcx) };
        let raw_name = wc.lpsz_class_name as usize;
        let class_name = if raw_name >= 0x10000 {
            // SAFETY: Non-atom pointer (`>= 0x10000`) read with bounded unaligned-safe UTF-16LE scan.
            unsafe { read_utf16_z(wc.lpsz_class_name, 256) }
                .unwrap_or_else(|| String::from("LeonidaWindow"))
        } else if raw_name != 0 {
            format!("atom:{raw_name:#x}")
        } else {
            String::from("LeonidaWindow")
        };
        register_class_inner(class_name, wc.lpfn_wnd_proc as usize)
    })
}

/// `user32!CreateWindowExA` (`extern "win64"`): creates a synthetic HWND bridged to Wayland host.
///
/// # Safety
/// `lp_class_name` and `lp_window_name` may be null, a registered class atom (`< 0x10000`), or
/// valid NUL-terminated C strings.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn CreateWindowExA(
    dw_ex_style: u32,
    lp_class_name: *const u8,
    lp_window_name: *const u8,
    dw_style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    hwnd_parent: usize,
    _h_menu: usize,
    _h_instance: usize,
    _lp_param: *mut c_void,
) -> usize {
    hle_ffi_guard(0, || {
        let raw_class = lp_class_name as usize;
        let class_name = if raw_class >= 0x10000 {
            // SAFETY: Non-atom pointer (`>= 0x10000`) read with bounded C string scan.
            unsafe { read_ascii_z(lp_class_name, 256) }
                .unwrap_or_default()
                .to_ascii_lowercase()
        } else {
            String::new()
        };
        // SAFETY: Bounded C string read.
        let title = unsafe { read_ascii_z(lp_window_name, 256) }.unwrap_or_default();
        create_window_inner(
            dw_ex_style,
            dw_style,
            raw_class,
            class_name,
            title,
            x,
            y,
            width,
            height,
            hwnd_parent,
            DefWindowProcA as *const () as usize,
        )
    })
}

/// `user32!CreateWindowExW` (`extern "win64"`): wide-char window creation with fit-to-screen
/// downscale clamping when a 4K window exceeds the configured display extent.
///
/// # Safety
/// `lp_class_name` and `lp_window_name` may be null, a registered class atom (`< 0x10000`), or
/// valid NUL-terminated UTF-16LE strings.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn CreateWindowExW(
    dw_ex_style: u32,
    lp_class_name: *const u16,
    lp_window_name: *const u16,
    dw_style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    hwnd_parent: usize,
    _h_menu: usize,
    _h_instance: usize,
    _lp_param: *mut c_void,
) -> usize {
    hle_ffi_guard(0, || {
        let raw_class = lp_class_name as usize;
        let class_name = if raw_class >= 0x10000 {
            // SAFETY: Non-atom pointer (`>= 0x10000`) read with bounded UTF-16LE scan.
            unsafe { read_utf16_z(lp_class_name, 256) }
                .unwrap_or_default()
                .to_ascii_lowercase()
        } else {
            String::new()
        };
        // SAFETY: Bounded UTF-16LE string read.
        let title = unsafe { read_utf16_z(lp_window_name, 256) }.unwrap_or_default();
        create_window_inner(
            dw_ex_style,
            dw_style,
            raw_class,
            class_name,
            title,
            x,
            y,
            width,
            height,
            hwnd_parent,
            DefWindowProcW as *const () as usize,
        )
    })
}

/// `user32!ShowWindow` (`extern "win64"`).
pub extern "win64" fn ShowWindow(hwnd: usize, n_cmd_show: i32) -> i32 {
    hle_ffi_guard(FALSE, || {
        with_active_host(FALSE, |host| {
            let mut ext = host.ext.lock();
            let Some(win) = ext.ntuser_windows.get_mut(&hwnd) else {
                return FALSE;
            };
            let was_visible = win.visible;
            win.visible = n_cmd_show != 0;
            i32::from(was_visible)
        })
    })
}

/// `user32!PeekMessageA` (`extern "win64"`): drains queued messages or synthesizes `WM_QUIT` on
/// window close, returning `FALSE` (`0`) when the queue is empty.
///
/// # Safety
/// `lp_msg` must be null or point to a writable [`Win32Msg`].
pub unsafe extern "win64" fn PeekMessageA(
    lp_msg: *mut Win32Msg,
    hwnd: usize,
    msg_filter_min: u32,
    msg_filter_max: u32,
    w_remove_msg: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        if lp_msg.is_null() {
            set_ntuser_last_error(ERROR_INVALID_PARAMETER);
            return FALSE;
        }
        let mut msg = Win32Msg {
            hwnd: 0,
            message: 0,
            _pad0: 0,
            wparam: 0,
            lparam: 0,
            time: 0,
            pt_x: 0,
            pt_y: 0,
            _pad1: 0,
        };
        if peek_message_inner(
            &mut msg,
            hwnd,
            msg_filter_min,
            msg_filter_max,
            (w_remove_msg & PM_REMOVE) != 0,
        ) {
            // SAFETY: `lp_msg` is non-null; `write_unaligned` avoids alignment UB.
            unsafe { ptr::write_unaligned(lp_msg, msg) };
            TRUE
        } else {
            FALSE
        }
    })
}

/// `user32!PeekMessageW` (`extern "win64"`).
///
/// # Safety
/// `lp_msg` must be null or point to a writable [`Win32Msg`].
pub unsafe extern "win64" fn PeekMessageW(
    lp_msg: *mut Win32Msg,
    hwnd: usize,
    msg_filter_min: u32,
    msg_filter_max: u32,
    w_remove_msg: u32,
) -> i32 {
    // SAFETY: `Win32Msg` has identical Win64 binary layout for ANSI and Wide message queues.
    unsafe { PeekMessageA(lp_msg, hwnd, msg_filter_min, msg_filter_max, w_remove_msg) }
}

/// `user32!GetMessageW` (`extern "win64"`): dequeues the next matching message (`1` for normal
/// messages, `0` for `WM_QUIT` or empty non-blocking queue, `-1` on invalid `lp_msg`).
///
/// # Safety
/// `lp_msg` must be null or point to a writable [`Win32Msg`].
pub unsafe extern "win64" fn GetMessageW(
    lp_msg: *mut Win32Msg,
    hwnd: usize,
    msg_filter_min: u32,
    msg_filter_max: u32,
) -> i32 {
    hle_ffi_guard(-1, || {
        if lp_msg.is_null() {
            set_ntuser_last_error(ERROR_INVALID_PARAMETER);
            return -1;
        }
        let mut msg = Win32Msg {
            hwnd,
            message: WM_QUIT,
            _pad0: 0,
            wparam: 0,
            lparam: 0,
            time: 0,
            pt_x: 0,
            pt_y: 0,
            _pad1: 0,
        };
        let ret = if peek_message_inner(&mut msg, hwnd, msg_filter_min, msg_filter_max, true) {
            i32::from(msg.message != WM_QUIT)
        } else {
            0
        };
        // SAFETY: `lp_msg` is non-null; `write_unaligned` avoids alignment UB.
        unsafe { ptr::write_unaligned(lp_msg, msg) };
        ret
    })
}

/// `user32!TranslateMessage` (`extern "win64"`).
pub extern "win64" fn TranslateMessage(_lp_msg: *const Win32Msg) -> i32 {
    FALSE
}

/// `user32!DispatchMessageA` (`extern "win64"`).
///
/// # Safety
/// `lp_msg` must be null or point to a readable [`Win32Msg`].
pub unsafe extern "win64" fn DispatchMessageA(lp_msg: *const Win32Msg) -> isize {
    hle_ffi_guard(0, || {
        if lp_msg.is_null() {
            return 0;
        }
        // SAFETY: `lp_msg` is non-null; `read_unaligned` avoids alignment UB.
        let msg = unsafe { ptr::read_unaligned(lp_msg) };
        dispatch_to_wnd_proc(msg.hwnd, msg.message, msg.wparam, msg.lparam)
    })
}

/// `user32!DispatchMessageW` (`extern "win64"`).
///
/// # Safety
/// `lp_msg` must be null or point to a readable [`Win32Msg`] (read unaligned).
pub unsafe extern "win64" fn DispatchMessageW(lp_msg: *const Win32Msg) -> isize {
    // SAFETY: `Win32Msg` has identical Win64 binary layout for ANSI and Wide message loops.
    unsafe { DispatchMessageA(lp_msg) }
}

/// `user32!DefWindowProcA` (`extern "win64"`).
pub extern "win64" fn DefWindowProcA(
    hwnd: usize,
    msg: u32,
    _wparam: usize,
    _lparam: isize,
) -> isize {
    hle_ffi_guard(0, || {
        if msg == WM_CLOSE || msg == WM_DESTROY {
            with_active_host((), |host| {
                if let Some(win) = host.ext.lock().ntuser_windows.get_mut(&hwnd) {
                    win.closed = true;
                }
            });
        }
        0
    })
}

/// `user32!DefWindowProcW` (`extern "win64"`).
pub extern "win64" fn DefWindowProcW(
    hwnd: usize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    DefWindowProcA(hwnd, msg, wparam, lparam)
}

/// `user32!SendMessageW` (`extern "win64"`): synchronously invokes `hwnd`'s window procedure.
pub extern "win64" fn SendMessageW(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> isize {
    hle_ffi_guard(0, || dispatch_to_wnd_proc(hwnd, msg, wparam, lparam))
}

/// `user32!PostMessageW` (`extern "win64"`): posts a message onto `hwnd`'s queue.
pub extern "win64" fn PostMessageW(hwnd: usize, msg: u32, wparam: usize, lparam: isize) -> i32 {
    hle_ffi_guard(FALSE, || post_message_inner(hwnd, msg, wparam, lparam))
}

/// `user32!DestroyWindow` (`extern "win64"`): removes a synthetic NTUser window cleanly.
pub extern "win64" fn DestroyWindow(hwnd: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        let removed = with_active_host(false, |host| {
            host.ext.lock().ntuser_windows.remove(&hwnd).is_some()
        });
        if removed {
            TRUE
        } else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            FALSE
        }
    })
}

/// `user32!UpdateWindow` (`extern "win64"`): succeeds for a live synthetic NTUser window.
pub extern "win64" fn UpdateWindow(hwnd: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        let exists = with_active_host(false, |host| {
            host.ext.lock().ntuser_windows.contains_key(&hwnd)
        });
        if exists {
            TRUE
        } else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            FALSE
        }
    })
}

/// `user32!IsWindow` (`extern "win64"`).
pub extern "win64" fn IsWindow(hwnd: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        let exists = with_active_host(false, |host| {
            host.ext.lock().ntuser_windows.contains_key(&hwnd)
        });
        i32::from(exists)
    })
}

/// `user32!IsWindowVisible` (`extern "win64"`).
pub extern "win64" fn IsWindowVisible(hwnd: usize) -> i32 {
    hle_ffi_guard(FALSE, || {
        let visible = with_active_host(false, |host| {
            host.ext
                .lock()
                .ntuser_windows
                .get(&hwnd)
                .is_some_and(|w| w.visible)
        });
        i32::from(visible)
    })
}

/// `user32!GetClientRect` (`extern "win64"`): writes `[0, 0, width, height]` for `hwnd`.
///
/// # Safety
/// `lp_rect` must be null or point to 16 writable bytes for [`Win32Rect`].
pub unsafe extern "win64" fn GetClientRect(hwnd: usize, lp_rect: *mut Win32Rect) -> i32 {
    hle_ffi_guard(FALSE, || {
        if lp_rect.is_null() {
            set_ntuser_last_error(ERROR_INVALID_PARAMETER);
            return FALSE;
        }
        let dims = with_active_host(None, |host| {
            let ext = host.ext.lock();
            ext.ntuser_windows.get(&hwnd).map(|w| {
                let (dw, dh) = ext.ntuser_display_extent.unwrap_or((1280, 720));
                (
                    if w.width > 0 { w.width } else { dw },
                    if w.height > 0 { w.height } else { dh },
                )
            })
        });
        let Some((w, h)) = dims else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return FALSE;
        };
        let rect = Win32Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
        // SAFETY: `lp_rect` is non-null; `write_unaligned` avoids alignment UB on guest structs.
        unsafe { ptr::write_unaligned(lp_rect, rect) };
        TRUE
    })
}

/// `user32!GetWindowRect` (`extern "win64"`): writes `[x, y, x + width, y + height]` for `hwnd`.
///
/// # Safety
/// `lp_rect` must be null or point to 16 writable bytes for [`Win32Rect`].
pub unsafe extern "win64" fn GetWindowRect(hwnd: usize, lp_rect: *mut Win32Rect) -> i32 {
    hle_ffi_guard(FALSE, || {
        if lp_rect.is_null() {
            set_ntuser_last_error(ERROR_INVALID_PARAMETER);
            return FALSE;
        }
        let geom = with_active_host(None, |host| {
            let ext = host.ext.lock();
            ext.ntuser_windows.get(&hwnd).map(|w| {
                let (dw, dh) = ext.ntuser_display_extent.unwrap_or((1280, 720));
                let width = if w.width > 0 { w.width } else { dw };
                let height = if w.height > 0 { w.height } else { dh };
                (w.x, w.y, width, height)
            })
        });
        let Some((x, y, w, h)) = geom else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            return FALSE;
        };
        let rect = Win32Rect {
            left: x,
            top: y,
            right: x.saturating_add(w),
            bottom: y.saturating_add(h),
        };
        // SAFETY: `lp_rect` is non-null; `write_unaligned` avoids alignment UB on guest structs.
        unsafe { ptr::write_unaligned(lp_rect, rect) };
        TRUE
    })
}

/// `user32!SetWindowPos` (`extern "win64"`): updates synthetic window geometry/visibility without
/// creating or mutating any native OS window.
pub extern "win64" fn SetWindowPos(
    hwnd: usize,
    _hwnd_insert_after: usize,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    u_flags: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        let updated = with_active_host(false, |host| {
            let mut ext = host.ext.lock();
            let display_extent = ext.ntuser_display_extent;
            let Some(win) = ext.ntuser_windows.get_mut(&hwnd) else {
                return false;
            };
            let nx = if (u_flags & SWP_NOMOVE) == 0 { x } else { win.x };
            let ny = if (u_flags & SWP_NOMOVE) == 0 { y } else { win.y };
            let nw = if (u_flags & SWP_NOSIZE) == 0 && cx > 0 {
                cx
            } else {
                win.width
            };
            let nh = if (u_flags & SWP_NOSIZE) == 0 && cy > 0 {
                cy
            } else {
                win.height
            };
            let (fx, fy, fw, fh) = fit_window_to_extent(0, nx, ny, nw, nh, display_extent);
            if (u_flags & SWP_NOMOVE) == 0 {
                win.x = fx;
                win.y = fy;
            }
            if (u_flags & SWP_NOSIZE) == 0 && cx > 0 && cy > 0 {
                win.width = fw;
                win.height = fh;
            }
            if (u_flags & SWP_SHOWWINDOW) != 0 {
                win.visible = true;
            } else if (u_flags & SWP_HIDEWINDOW) != 0 {
                win.visible = false;
            }
            true
        });
        if updated {
            TRUE
        } else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            FALSE
        }
    })
}

/// `user32!MoveWindow` (`extern "win64"`).
pub extern "win64" fn MoveWindow(
    hwnd: usize,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _repaint: i32,
) -> i32 {
    SetWindowPos(hwnd, 0, x, y, width, height, 0)
}

/// `user32!SetWindowTextA` (`extern "win64"`).
///
/// # Safety
/// `lp_string` must be null or a valid NUL-terminated ASCII string.
pub unsafe extern "win64" fn SetWindowTextA(hwnd: usize, lp_string: *const u8) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Bounded NUL-terminated byte string read.
        let title = unsafe { read_ascii_z(lp_string, 256) }.unwrap_or_default();
        let updated = with_active_host(false, |host| {
            if let Some(win) = host.ext.lock().ntuser_windows.get_mut(&hwnd) {
                win.title = title;
                true
            } else {
                false
            }
        });
        if updated {
            TRUE
        } else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            FALSE
        }
    })
}

/// `user32!SetWindowTextW` (`extern "win64"`).
///
/// # Safety
/// `lp_string` must be null or a valid NUL-terminated UTF-16LE string.
pub unsafe extern "win64" fn SetWindowTextW(hwnd: usize, lp_string: *const u16) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Bounded NUL-terminated UTF-16LE string read.
        let title = unsafe { read_utf16_z(lp_string, 256) }.unwrap_or_default();
        let updated = with_active_host(false, |host| {
            if let Some(win) = host.ext.lock().ntuser_windows.get_mut(&hwnd) {
                win.title = title;
                true
            } else {
                false
            }
        });
        if updated {
            TRUE
        } else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            FALSE
        }
    })
}

fn primary_ntuser_hwnd() -> usize {
    with_active_host(0, |host| {
        let ext = host.ext.lock();
        ext.ntuser_windows
            .keys()
            .copied()
            .min()
            .unwrap_or(0)
    })
}

/// `user32!GetForegroundWindow` (`extern "win64"`).
pub extern "win64" fn GetForegroundWindow() -> usize {
    hle_ffi_guard(0, primary_ntuser_hwnd)
}

/// `user32!GetActiveWindow` (`extern "win64"`).
pub extern "win64" fn GetActiveWindow() -> usize {
    hle_ffi_guard(0, primary_ntuser_hwnd)
}

/// `user32!GetFocus` (`extern "win64"`).
pub extern "win64" fn GetFocus() -> usize {
    hle_ffi_guard(0, primary_ntuser_hwnd)
}

/// `user32!SetFocus` (`extern "win64"`).
pub extern "win64" fn SetFocus(hwnd: usize) -> usize {
    hle_ffi_guard(0, || {
        let prev = primary_ntuser_hwnd();
        let valid = hwnd == 0
            || with_active_host(false, |host| {
                host.ext.lock().ntuser_windows.contains_key(&hwnd)
            });
        if valid {
            prev
        } else {
            set_ntuser_last_error(ERROR_INVALID_WINDOW_HANDLE);
            0
        }
    })
}

/// Host helper to enqueue a synthetic message (e.g., from Wayland close/input events) onto an HWND.
pub fn enqueue_ntuser_message(hwnd: usize, msg: Win32Msg) -> bool {
    with_active_host(false, |host| {
        if let Some(win) = host.ext.lock().ntuser_windows.get_mut(&hwnd) {
            win.queue.push_back(msg);
            true
        } else {
            false
        }
    })
}

/// Host helper to inspect an NTUser window's recorded title.
pub fn ntuser_window_title(hwnd: usize) -> Option<String> {
    with_active_host(None, |host| {
        host.ext.lock().ntuser_windows.get(&hwnd).map(|w| w.title.clone())
    })
}

/// Host helper to inspect an NTUser window's fitted `(x, y, width, height)` geometry.
pub fn ntuser_window_rect(hwnd: usize) -> Option<(i32, i32, i32, i32)> {
    with_active_host(None, |host| {
        host.ext
            .lock()
            .ntuser_windows
            .get(&hwnd)
            .map(|w| (w.x, w.y, w.width, w.height))
    })
}

// ---- Media Foundation (`MFPlat.DLL`, `MFReadWrite.dll`, offline) -----------

/// `MFPlat!MFStartup` (`extern "win64"`).
pub extern "win64" fn MFStartup(_version: u32, _dw_flags: u32) -> i32 {
    S_OK
}

/// `MFPlat!MFShutdown` (`extern "win64"`).
pub extern "win64" fn MFShutdown() -> i32 {
    S_OK
}

/// `MFPlat!MFGetSystemTime` (`extern "win64"`): returns 100-nanosecond system ticks.
pub extern "win64" fn MFGetSystemTime() -> i64 {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let ticks = (dur.as_secs() as i64)
        .saturating_mul(10_000_000)
        .saturating_add(i64::from(dur.subsec_nanos() / 100));
    ticks.max(1)
}

/// `MFPlat!MFCreateAttributes` (`extern "win64"`): creates a local-only `IMFAttributes` COM object.
///
/// # Safety
/// `pp_mf_attributes`, if non-null, must be aligned writable.
pub unsafe extern "win64" fn MFCreateAttributes(
    pp_mf_attributes: *mut *mut c_void,
    _c_initial_size: u32,
) -> i32 {
    hle_ffi_guard(E_NOTIMPL, || crate::mf_local::create_attributes(pp_mf_attributes))
}

/// `MFPlat!MFCreateMediaType` (`extern "win64"`): creates a local-only `IMFMediaType` COM object.
///
/// # Safety
/// `pp_mf_type`, if non-null, must be aligned writable.
pub unsafe extern "win64" fn MFCreateMediaType(pp_mf_type: *mut *mut c_void) -> i32 {
    hle_ffi_guard(E_NOTIMPL, || crate::mf_local::create_media_type(pp_mf_type))
}

/// `MFPlat!MFCreateSourceResolver` (`extern "win64"`): creates a local-only `IMFSourceResolver`
/// COM object that blocks network/UNC schemes and jails local paths through `SandboxedVfs`.
///
/// # Safety
/// `pp_source_resolver`, if non-null, must be aligned writable.
pub unsafe extern "win64" fn MFCreateSourceResolver(pp_source_resolver: *mut *mut c_void) -> i32 {
    hle_ffi_guard(MF_E_UNSUPPORTED_BYTESTREAM_TYPE, || {
        crate::mf_local::create_source_resolver(pp_source_resolver)
    })
}

/// `MFReadWrite!MFCreateSourceReaderFromMediaSource` (`extern "win64"`): creates a local-only
/// `IMFSourceReader` from a local `IMFMediaSource`.
///
/// # Safety
/// `pp_source_reader`, if non-null, must be aligned writable; `p_media_source` must be a valid
/// `IMFMediaSource` returned by our local source resolver.
pub unsafe extern "win64" fn MFCreateSourceReaderFromMediaSource(
    p_media_source: *mut c_void,
    p_attributes: *mut c_void,
    pp_source_reader: *mut *mut c_void,
) -> i32 {
    hle_ffi_guard(MF_E_UNSUPPORTED_BYTESTREAM_TYPE, || {
        crate::mf_local::create_source_reader_from_source(
            p_media_source,
            p_attributes,
            pp_source_reader,
        )
    })
}

//! Native Linux x86-64 **`extern "win64"`** NTUser window/message-loop shims
//! (`ext-ms-win-rtcore-ntuser-*` / `user32`) and offline Media Foundation (`MFPlat.DLL`,
//! `MFReadWrite.dll`) shims.

#![allow(non_snake_case)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::abi::{
    ERROR_INVALID_PARAMETER, FALSE, TRUE, checked_mut, checked_ref, hle_ffi_guard,
    read_ascii_z,
};
use crate::host_state::with_active_host;
use crate::threads::enter_host_frame;
use crate::win32_ext_state::{NtUserWindow, Win32Msg};

const WM_DESTROY: u32 = 0x0002;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const PM_REMOVE: u32 = 0x0001;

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

const _: () = {
    assert!(std::mem::size_of::<WndClassExA>() == 80);
    assert!(std::mem::size_of::<Win32Msg>() == 48);
};

// ---- NTUser / `user32` / `ext-ms-win-rtcore-ntuser-*` ----------------------

/// `user32!RegisterClassExA` (`extern "win64"`).
///
/// # Safety
/// `lpwcx` must point to a valid aligned readable [`WndClassExA`].
pub unsafe extern "win64" fn RegisterClassExA(lpwcx: *const WndClassExA) -> u16 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(wc) = (unsafe { checked_ref(lpwcx) }) else {
            with_active_host((), |h| h.set_last_error(ERROR_INVALID_PARAMETER));
            return 0;
        };
        // SAFETY: Bounded C string read for class name.
        let class_name = unsafe { read_ascii_z(wc.lpsz_class_name, 256) }
            .unwrap_or_else(|| String::from("LeonidaWindow"));
        let wnd_proc = wc.lpfn_wnd_proc as usize;
        with_active_host(0xC000u16, |host| {
            let mut ext = host.ext.lock();
            let lower = class_name.to_ascii_lowercase();
            ext.ntuser_classes.insert(lower.clone(), wnd_proc);
            ext.alloc_atom(lower)
        })
    })
}

/// `user32!CreateWindowExA` (`extern "win64"`): creates a synthetic HWND bridged to Wayland host.
///
/// # Safety
/// `lp_class_name` and `lp_window_name` may be null, a registered class atom (`< 0x10000`), or
/// valid NUL-terminated C strings.
#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn CreateWindowExA(
    _dw_ex_style: u32,
    lp_class_name: *const u8,
    lp_window_name: *const u8,
    _dw_style: u32,
    _x: i32,
    _y: i32,
    _width: i32,
    _height: i32,
    _hwnd_parent: usize,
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
                .unwrap_or(DefWindowProcA as *const () as usize);
            let hwnd = ext.alloc_hwnd();
            ext.ntuser_windows.insert(
                hwnd,
                NtUserWindow {
                    wnd_proc,
                    title,
                    visible: false,
                    closed: false,
                    queue: VecDeque::new(),
                },
            );
            hwnd
        })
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
/// `lp_msg` must point to a valid aligned writable [`Win32Msg`].
pub unsafe extern "win64" fn PeekMessageA(
    lp_msg: *mut Win32Msg,
    hwnd: usize,
    msg_filter_min: u32,
    msg_filter_max: u32,
    w_remove_msg: u32,
) -> i32 {
    hle_ffi_guard(FALSE, || {
        // SAFETY: Validated non-null and aligned by `checked_mut`.
        let Some(out) = (unsafe { checked_mut(lp_msg) }) else {
            return FALSE;
        };
        let remove = (w_remove_msg & PM_REMOVE) != 0;
        let matches_filter = |m: u32| -> bool {
            (msg_filter_min == 0 && msg_filter_max == 0)
                || (m >= msg_filter_min && m <= msg_filter_max)
        };
        with_active_host(FALSE, |host| {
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
                        return TRUE;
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
                        return TRUE;
                    }
                }
            }
            FALSE
        })
    })
}

/// `user32!TranslateMessage` (`extern "win64"`).
pub extern "win64" fn TranslateMessage(_lp_msg: *const Win32Msg) -> i32 {
    FALSE
}

/// `user32!DispatchMessageA` (`extern "win64"`).
///
/// # Safety
/// `lp_msg` must point to a valid aligned readable [`Win32Msg`].
pub unsafe extern "win64" fn DispatchMessageA(lp_msg: *const Win32Msg) -> isize {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned by `checked_ref`.
        let Some(&msg) = (unsafe { checked_ref(lp_msg) }) else {
            return 0;
        };
        let proc_addr = with_active_host(0usize, |host| {
            host.ext
                .lock()
                .ntuser_windows
                .get(&msg.hwnd)
                .map_or(0, |w| w.wnd_proc)
        });
        if proc_addr == 0 {
            return 0;
        }
        let _frame = enter_host_frame();
        // SAFETY: Window class registered `WNDPROC` (`extern "win64" fn(usize, u32, usize, isize) -> isize`).
        let f: unsafe extern "win64" fn(usize, u32, usize, isize) -> isize =
            unsafe { std::mem::transmute(proc_addr) };
        // SAFETY: Invoking window procedure outside host locks.
        unsafe { f(msg.hwnd, msg.message, msg.wparam, msg.lparam) }
    })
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

//! Native Windows Win32 window host (`Win32WindowHost`) implementing [`WindowHost`].
//!
//! Features:
//! - Per-Monitor-V2 DPI awareness (dynamically resolved from `user32.dll` with safe fallback).
//! - Dedicated Win32 message-loop owner thread so `CreateWindowExW`, `GetMessageW`, `WndProc`,
//!   `SetWindowTextW`, `ClipCursor`, and `DestroyWindow` always execute on the HWND's creating
//!   thread (zero Win32 thread-affinity bugs and zero `SendMessageW` deadlocks).
//! - Reference-counted [`Win32WindowKeepalive`] token so presentation layers (`vk-present::Win32SurfaceHost`)
//!   can guarantee the `HWND` outlives every `VkSurfaceKHR`.
//! - Foreground-only RawInput (`WM_INPUT`) for unaccelerated mouse deltas, buttons, and keyboard
//!   scancodes, plus `WM_MOUSEWHEEL` / `WM_MOUSEHWHEEL`, `WM_SIZE` (including `0x0` minimize),
//!   `WM_SETFOCUS`/`WM_KILLFOCUS`/`WM_ACTIVATE`, `WM_CLOSE`, `WM_SETCURSOR`, and display idle
//!   inhibit (`SetThreadExecutionState`).
//! - Clean automatic fallback to [`HeadlessWindowHost`] when `headless = true` or when a display
//!   station is unavailable.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Once, OnceLock, mpsc};
use std::thread::{self, JoinHandle};

use parking_lot::Mutex;
use windows_sys::Win32::Foundation::{GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows_sys::Win32::System::Power::{
    ES_CONTINUOUS, ES_DISPLAY_REQUIRED, ES_SYSTEM_REQUIRED, SetThreadExecutionState,
};
use windows_sys::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER,
    RAWKEYBOARD, RAWMOUSE, RID_INPUT, RIM_TYPEKEYBOARD, RIM_TYPEMOUSE, RegisterRawInputDevices,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    AdjustWindowRectEx, CS_HREDRAW, CS_OWNDC, CS_VREDRAW, CW_USEDEFAULT, ClipCursor,
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GWLP_USERDATA, GetClientRect,
    GetMessageW, GetWindowLongPtrW, HTCLIENT, IDC_ARROW, LoadCursorW, MSG, PostMessageW,
    PostQuitMessage, RegisterClassExW, SIZE_MINIMIZED, SW_SHOW, SetCursor, SetWindowLongPtrW,
    SetWindowTextW, ShowCursor, ShowWindow, TranslateMessage, WA_INACTIVE, WM_ACTIVATE, WM_APP,
    WM_CLOSE, WM_DESTROY, WM_INPUT, WM_KILLFOCUS, WM_MOUSEHWHEEL, WM_MOUSEWHEEL, WM_NCDESTROY,
    WM_SETCURSOR, WM_SETFOCUS, WM_SIZE, WNDCLASSEXW, WS_OVERLAPPEDWINDOW,
};

use crate::error::PalError;
use crate::host_io::{
    DisplaySurfaceKind, HdrMetadata, HeadlessWindowHost, WindowEvent, WindowExtent, WindowHost,
};

/// Custom internal window messages posted to the HWND owner thread.
const WM_LEONIDA_SHUTDOWN: u32 = WM_APP + 1;
const WM_LEONIDA_SET_TITLE: u32 = WM_APP + 2;
const WM_LEONIDA_SET_REL_PTR: u32 = WM_APP + 3;
const WM_LEONIDA_SET_IDLE: u32 = WM_APP + 4;

/// Win32 raw mouse button transition flags (`winuser.h`).
const RI_MOUSE_LEFT_BUTTON_DOWN: u16 = 0x0001;
const RI_MOUSE_LEFT_BUTTON_UP: u16 = 0x0002;
const RI_MOUSE_RIGHT_BUTTON_DOWN: u16 = 0x0004;
const RI_MOUSE_RIGHT_BUTTON_UP: u16 = 0x0008;
const RI_MOUSE_MIDDLE_BUTTON_DOWN: u16 = 0x0010;
const RI_MOUSE_MIDDLE_BUTTON_UP: u16 = 0x0020;

/// Win32 raw keyboard break/prefix flags (`winuser.h`).
const RI_KEY_BREAK: u16 = 0x0001;
const RI_KEY_E0: u16 = 0x0002;
const RI_KEY_E1: u16 = 0x0004;

/// Standard Windows scroll wheel delta per detent (`WHEEL_DELTA`).
const WHEEL_DELTA_F32: f32 = 120.0;

/// USB HID Generic Desktop usage page / mouse / keyboard usage IDs.
const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
const HID_USAGE_GENERIC_MOUSE: u16 = 0x02;
const HID_USAGE_GENERIC_KEYBOARD: u16 = 0x06;

/// UTF-16 NUL-terminated Win32 window class name (`"LeonidaVkWindowClass"`).
const WINDOW_CLASS_W: &[u16] = &[
    b'L' as u16,
    b'e' as u16,
    b'o' as u16,
    b'n' as u16,
    b'i' as u16,
    b'd' as u16,
    b'a' as u16,
    b'V' as u16,
    b'k' as u16,
    b'W' as u16,
    b'i' as u16,
    b'n' as u16,
    b'd' as u16,
    b'o' as u16,
    b'w' as u16,
    b'C' as u16,
    b'l' as u16,
    b'a' as u16,
    b's' as u16,
    b's' as u16,
    0,
];

/// Callback invoked from `WndProc` when the window client extent changes (`0x0` when minimized).
pub type ResizeCallback = Arc<dyn Fn(WindowExtent) + Send + Sync>;
/// Callback invoked from `WndProc` when window focus changes.
pub type FocusCallback = Arc<dyn Fn(bool) + Send + Sync>;

/// Configuration for opening a [`Win32WindowHost`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Win32WindowConfig {
    /// Initial window title applied via `CreateWindowExW` / `SetWindowTextW`.
    pub title: String,
    /// Initial client width in physical pixels.
    pub width: u32,
    /// Initial client height in physical pixels.
    pub height: u32,
    /// When `true`, skips creating an OS `HWND` and operates in headless mode.
    pub headless: bool,
}

impl Default for Win32WindowConfig {
    fn default() -> Self {
        Self {
            title: String::from("Leonida"),
            width: 1280,
            height: 720,
            headless: false,
        }
    }
}

#[inline]
const fn pack_extent(ext: WindowExtent) -> u64 {
    ((ext.width as u64) << 32) | (ext.height as u64)
}

#[inline]
const fn unpack_extent(packed: u64) -> WindowExtent {
    WindowExtent {
        width: (packed >> 32) as u32,
        height: (packed & 0xFFFF_FFFF) as u32,
    }
}

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Best-effort per-monitor-v2 DPI awareness initialization (safe no-op if unavailable on older
/// Windows or Wine builds).
fn ensure_dpi_awareness() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        const USER32_W: &[u16] = &[
            b'u' as u16,
            b's' as u16,
            b'e' as u16,
            b'r' as u16,
            b'3' as u16,
            b'2' as u16,
            b'.' as u16,
            b'd' as u16,
            b'l' as u16,
            b'l' as u16,
            0,
        ];
        type SetDpiAwarenessCtxFn = unsafe extern "system" fn(*mut c_void) -> i32;
        // `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` = `(DPI_AWARENESS_CONTEXT)-4`.
        let per_monitor_v2 = (-4isize) as *mut c_void;
        // SAFETY: `USER32_W` is a valid NUL-terminated UTF-16 string and `user32.dll` is linked.
        let module = unsafe { GetModuleHandleW(USER32_W.as_ptr()) };
        if module.is_null() {
            return;
        }
        // SAFETY: `SetProcessDpiAwarenessContext` matches the documented Win32 signature.
        unsafe {
            if let Some(proc_fn) =
                GetProcAddress(module, c"SetProcessDpiAwarenessContext".as_ptr().cast::<u8>())
            {
                let set_ctx: SetDpiAwarenessCtxFn = core::mem::transmute(proc_fn);
                let _ = set_ctx(per_monitor_v2);
            }
        }
    });
}

fn adjust_window_rect_dpi(rect: &mut RECT, style: u32, ex_style: u32) {
    const USER32_W: &[u16] = &[
        b'u' as u16,
        b's' as u16,
        b'e' as u16,
        b'r' as u16,
        b'3' as u16,
        b'2' as u16,
        b'.' as u16,
        b'd' as u16,
        b'l' as u16,
        b'l' as u16,
        0,
    ];
    type GetDpiForSystemFn = unsafe extern "system" fn() -> u32;
    type AdjustWindowRectExForDpiFn =
        unsafe extern "system" fn(*mut RECT, u32, i32, u32, u32) -> i32;

    // SAFETY: `user32.dll` is loaded and symbols are queried dynamically with fallback.
    let used_dpi_api = unsafe {
        let module = GetModuleHandleW(USER32_W.as_ptr());
        if module.is_null() {
            false
        } else if let (Some(get_dpi_p), Some(adj_dpi_p)) = (
            GetProcAddress(module, c"GetDpiForSystem".as_ptr().cast::<u8>()),
            GetProcAddress(module, c"AdjustWindowRectExForDpi".as_ptr().cast::<u8>()),
        ) {
            let get_dpi: GetDpiForSystemFn = core::mem::transmute(get_dpi_p);
            let adj_dpi: AdjustWindowRectExForDpiFn = core::mem::transmute(adj_dpi_p);
            let dpi = get_dpi().max(96);
            adj_dpi(rect, style, 0, ex_style, dpi) != 0
        } else {
            false
        }
    };
    if !used_dpi_api {
        // SAFETY: `rect` is a valid mutable `RECT` pointer.
        unsafe {
            let _ = AdjustWindowRectEx(rect, style, 0, ex_style);
        }
    }
}

fn ensure_window_class(hinstance: HINSTANCE) -> Result<(), PalError> {
    static REGISTERED: OnceLock<Result<(), i32>> = OnceLock::new();
    let res = REGISTERED.get_or_init(|| {
        // SAFETY: `IDC_ARROW` is a standard system cursor identifier.
        let cursor = unsafe { LoadCursorW(ptr::null_mut(), IDC_ARROW) };
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW | CS_OWNDC,
            lpfnWndProc: Some(leonida_wnd_proc),
            cbClsExtra: 0,
            cbWndExtra: 0,
            hInstance: hinstance,
            hIcon: ptr::null_mut(),
            hCursor: cursor,
            hbrBackground: ptr::null_mut(),
            lpszMenuName: ptr::null(),
            lpszClassName: WINDOW_CLASS_W.as_ptr(),
            hIconSm: ptr::null_mut(),
        };
        // SAFETY: `wc` is fully initialized with a static UTF-16 class name and valid `WndProc`.
        let atom = unsafe { RegisterClassExW(&wc) };
        if atom == 0 {
            // SAFETY: `GetLastError` is safe immediately after a failed Win32 API call.
            let code = unsafe { GetLastError() };
            // `ERROR_CLASS_ALREADY_EXISTS` (1410) is benign.
            if code != 1410 {
                return Err(code as i32);
            }
        }
        Ok(())
    });
    res.map_err(|code| PalError::from_os_code("RegisterClassExW", code))
}

struct Win32WindowShared {
    extent_packed: AtomicU64,
    focused: AtomicBool,
    close_requested: AtomicBool,
    destroyed: AtomicBool,
    relative_pointer: AtomicBool,
    cursor_clipped: AtomicBool,
    cursor_hidden: AtomicBool,
    idle_inhibited: AtomicBool,
    events: Mutex<Vec<WindowEvent>>,
    pending_title: Mutex<Option<String>>,
    on_resize: Mutex<Option<ResizeCallback>>,
    on_focus: Mutex<Option<FocusCallback>>,
}

impl Win32WindowShared {
    fn new(initial_extent: WindowExtent) -> Self {
        Self {
            extent_packed: AtomicU64::new(pack_extent(initial_extent)),
            focused: AtomicBool::new(true),
            close_requested: AtomicBool::new(false),
            destroyed: AtomicBool::new(false),
            relative_pointer: AtomicBool::new(false),
            cursor_clipped: AtomicBool::new(false),
            cursor_hidden: AtomicBool::new(false),
            idle_inhibited: AtomicBool::new(false),
            events: Mutex::new(Vec::new()),
            pending_title: Mutex::new(None),
            on_resize: Mutex::new(None),
            on_focus: Mutex::new(None),
        }
    }

    fn push_event(&self, ev: WindowEvent) {
        self.events.lock().push(ev);
    }
}

/// Thread-safe RAII keepalive token owning a live Win32 `HWND` and its message-loop thread.
///
/// Presentation surface wrappers (`vk-present::Win32SurfaceHost`) can hold a cloned
/// `Arc<Win32WindowKeepalive>` so dropping [`Win32WindowHost`] early never destroys the `HWND`
/// while a `VkSurfaceKHR` still references it.
pub struct Win32WindowKeepalive {
    hinstance_raw: usize,
    hwnd_raw: usize,
    shared: Arc<Win32WindowShared>,
    owner_thread: Mutex<Option<JoinHandle<()>>>,
}

// SAFETY: `Win32WindowKeepalive` only stores opaque OS handle integers and thread-safe
// atomics/mutexes; actual `DestroyWindow` runs exclusively on `owner_thread`.
unsafe impl Send for Win32WindowKeepalive {}
// SAFETY: All interior state is synchronized by atomics/mutexes.
unsafe impl Sync for Win32WindowKeepalive {}

impl Win32WindowKeepalive {
    /// Returns the raw `HINSTANCE` handle as `*mut c_void`.
    #[inline]
    pub const fn hinstance(&self) -> *mut c_void {
        self.hinstance_raw as *mut c_void
    }

    /// Returns the raw `HWND` handle as `*mut c_void`.
    #[inline]
    pub const fn hwnd(&self) -> *mut c_void {
        self.hwnd_raw as *mut c_void
    }

    /// Returns the latest client extent tracked by `WM_SIZE`.
    #[inline]
    pub fn extent(&self) -> WindowExtent {
        unpack_extent(self.shared.extent_packed.load(Ordering::Acquire))
    }

    /// Returns whether the window currently has focus.
    #[inline]
    pub fn is_focused(&self) -> bool {
        self.shared.focused.load(Ordering::Acquire)
    }

    fn post_if_alive(&self, msg: u32) {
        let hwnd = self.hwnd_raw as HWND;
        if !hwnd.is_null() && !self.shared.destroyed.load(Ordering::Acquire) {
            // SAFETY: `self.shared.destroyed` has not been set by `WM_NCDESTROY`, so `hwnd` has
            // not been returned to the OS handle table, and async `PostMessageW` never blocks.
            unsafe {
                let _ = PostMessageW(hwnd, msg, 0, 0);
            }
        }
    }
}

impl Drop for Win32WindowKeepalive {
    fn drop(&mut self) {
        self.post_if_alive(WM_LEONIDA_SHUTDOWN);
        if let Some(handle) = self.owner_thread.lock().take()
            && handle.thread().id() != thread::current().id()
        {
            let _ = handle.join();
        }
    }
}

fn apply_pointer_lock_on_owner_thread(hwnd: HWND, shared: &Win32WindowShared, locked: bool) {
    if locked && shared.focused.load(Ordering::Acquire) {
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        // SAFETY: `hwnd` is a live window owned by the calling thread.
        let ok = unsafe { GetClientRect(hwnd, &mut rect) };
        if ok != 0 {
            let mut tl = POINT {
                x: rect.left,
                y: rect.top,
            };
            let mut br = POINT {
                x: rect.right,
                y: rect.bottom,
            };
            // SAFETY: Valid `HWND` and `POINT` pointers on the window owner thread.
            let clipped = unsafe {
                let _ = ClientToScreen(hwnd, &mut tl);
                let _ = ClientToScreen(hwnd, &mut br);
                let clip = RECT {
                    left: tl.x,
                    top: tl.y,
                    right: br.x,
                    bottom: br.y,
                };
                ClipCursor(&clip) != 0
            };
            if clipped {
                shared.cursor_clipped.store(true, Ordering::Release);
            }
        }
        if !shared.cursor_hidden.swap(true, Ordering::AcqRel) {
            // SAFETY: Balanced `ShowCursor(0)` / `ShowCursor(1)` tracked via `cursor_hidden`.
            unsafe {
                let _ = ShowCursor(0);
                let _ = SetCursor(ptr::null_mut());
            }
        }
    } else {
        if shared.cursor_clipped.swap(false, Ordering::AcqRel) {
            // SAFETY: Passing null to `ClipCursor` releases only confinement acquired by this window.
            unsafe {
                let _ = ClipCursor(ptr::null());
            }
        }
        if shared.cursor_hidden.swap(false, Ordering::AcqRel) {
            // SAFETY: Restores the cursor visibility counter balanced with `ShowCursor(0)`.
            unsafe {
                let _ = ShowCursor(1);
                let arrow = LoadCursorW(ptr::null_mut(), IDC_ARROW);
                let _ = SetCursor(arrow);
            }
        }
    }
}

fn handle_raw_input(lparam: LPARAM, shared: &Win32WindowShared) {
    let mut size: u32 = 0;
    let header_size = size_of::<RAWINPUTHEADER>() as u32;
    let hraw = lparam as HRAWINPUT;
    // SAFETY: Querying required byte size for `GetRawInputData` with `pData = null`.
    let rc = unsafe { GetRawInputData(hraw, RID_INPUT, ptr::null_mut(), &mut size, header_size) };
    if rc == u32::MAX || size == 0 || (size as usize) > size_of::<RAWINPUT>() * 4 {
        return;
    }

    let mut storage = [0u64; 32]; // 256 bytes, 8-byte aligned (far larger than `RAWINPUT`).
    if (size as usize) > size_of_val(&storage) {
        return;
    }
    let mut copied = size;
    // SAFETY: `storage` is 8-byte aligned and at least `size` bytes long.
    let read_bytes = unsafe {
        GetRawInputData(
            hraw,
            RID_INPUT,
            storage.as_mut_ptr().cast::<c_void>(),
            &mut copied,
            header_size,
        )
    };
    if read_bytes == u32::MAX || (read_bytes as usize) < size_of::<RAWINPUTHEADER>() {
        return;
    }

    // SAFETY: `storage` holds a valid `RAWINPUT` written by `GetRawInputData` with 8-byte alignment.
    let raw = unsafe { &*(storage.as_ptr().cast::<RAWINPUT>()) };
    match raw.header.dwType {
        RIM_TYPEMOUSE => {
            if (read_bytes as usize) < size_of::<RAWINPUTHEADER>() + size_of::<RAWMOUSE>() {
                return;
            }
            // SAFETY: `dwType == RIM_TYPEMOUSE` and `read_bytes` covers `RAWINPUTHEADER + RAWMOUSE`.
            let mouse = unsafe { raw.data.mouse };
            if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0 && (mouse.lLastX != 0 || mouse.lLastY != 0)
            {
                shared.push_event(WindowEvent::PointerMotion {
                    dx: mouse.lLastX as f32,
                    dy: mouse.lLastY as f32,
                });
            }
            // SAFETY: `Anonymous.Anonymous` holds `(usButtonFlags, usButtonData)`.
            let btn_flags = unsafe { mouse.Anonymous.Anonymous.usButtonFlags };
            let transitions = [
                (RI_MOUSE_LEFT_BUTTON_DOWN, 0u8, true),
                (RI_MOUSE_LEFT_BUTTON_UP, 0u8, false),
                (RI_MOUSE_RIGHT_BUTTON_DOWN, 1u8, true),
                (RI_MOUSE_RIGHT_BUTTON_UP, 1u8, false),
                (RI_MOUSE_MIDDLE_BUTTON_DOWN, 2u8, true),
                (RI_MOUSE_MIDDLE_BUTTON_UP, 2u8, false),
            ];
            for (flag, button, pressed) in transitions {
                if (btn_flags & flag) != 0 {
                    shared.push_event(WindowEvent::PointerButton { button, pressed });
                }
            }
        }
        RIM_TYPEKEYBOARD => {
            if (read_bytes as usize) < size_of::<RAWINPUTHEADER>() + size_of::<RAWKEYBOARD>() {
                return;
            }
            // SAFETY: `dwType == RIM_TYPEKEYBOARD` and `read_bytes` covers `RAWINPUTHEADER + RAWKEYBOARD`.
            let kb = unsafe { raw.data.keyboard };
            if let Some(scancode) = raw_keyboard_to_evdev_scancode(kb.MakeCode, kb.Flags, kb.VKey) {
                let pressed = (kb.Flags & RI_KEY_BREAK) == 0;
                shared.push_event(WindowEvent::Key { scancode, pressed });
            }
        }
        _ => {}
    }
}

unsafe extern "system" fn leonida_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: `GetWindowLongPtrW(GWLP_USERDATA)` retrieves the `Win32WindowShared` pointer
    // installed by the owning window thread while the window is alive.
    let user_ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *const Win32WindowShared;
    if user_ptr.is_null() {
        // SAFETY: Standard Win32 default message processing before `GWLP_USERDATA` is attached
        // or after `WM_NCDESTROY`.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    // SAFETY: `user_ptr` points to the `Arc<Win32WindowShared>` kept alive on the window owner
    // thread's stack until after `DestroyWindow` returns and `WM_NCDESTROY` clears `GWLP_USERDATA`.
    let shared = unsafe { &*user_ptr };

    match msg {
        WM_SIZE => {
            let ext = if wparam as u32 == SIZE_MINIMIZED {
                WindowExtent {
                    width: 0,
                    height: 0,
                }
            } else {
                WindowExtent {
                    width: (lparam as usize & 0xFFFF) as u32,
                    height: ((lparam as usize >> 16) & 0xFFFF) as u32,
                }
            };
            shared.extent_packed.store(pack_extent(ext), Ordering::Release);
            shared.push_event(WindowEvent::Resized(ext));
            if let Some(cb) = shared.on_resize.lock().as_ref().cloned() {
                cb(ext);
            }
            0
        }
        WM_SETFOCUS => {
            if !shared.focused.swap(true, Ordering::AcqRel) {
                shared.push_event(WindowEvent::FocusChanged(true));
                if let Some(cb) = shared.on_focus.lock().as_ref().cloned() {
                    cb(true);
                }
            }
            if shared.relative_pointer.load(Ordering::Acquire) {
                apply_pointer_lock_on_owner_thread(hwnd, shared, true);
            }
            0
        }
        WM_KILLFOCUS => {
            apply_pointer_lock_on_owner_thread(hwnd, shared, false);
            if shared.focused.swap(false, Ordering::AcqRel) {
                shared.push_event(WindowEvent::FocusChanged(false));
                if let Some(cb) = shared.on_focus.lock().as_ref().cloned() {
                    cb(false);
                }
            }
            0
        }
        WM_ACTIVATE => {
            let active = (wparam as u32 & 0xFFFF) != WA_INACTIVE;
            let prev = shared.focused.swap(active, Ordering::AcqRel);
            if !active {
                apply_pointer_lock_on_owner_thread(hwnd, shared, false);
            } else if shared.relative_pointer.load(Ordering::Acquire) {
                apply_pointer_lock_on_owner_thread(hwnd, shared, true);
            }
            if prev != active {
                shared.push_event(WindowEvent::FocusChanged(active));
                if let Some(cb) = shared.on_focus.lock().as_ref().cloned() {
                    cb(active);
                }
            }
            // SAFETY: Delegate standard activation visuals to `DefWindowProcW`.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_CLOSE => {
            shared.close_requested.store(true, Ordering::Release);
            shared.push_event(WindowEvent::CloseRequested);
            // Return 0 without calling `DestroyWindow`/`ExitProcess` so GPU/audio teardown runs
            // cleanly in deterministic order.
            0
        }
        WM_INPUT => {
            handle_raw_input(lparam, shared);
            // SAFETY: Win32 requires calling `DefWindowProcW` for foreground `WM_INPUT` (`RIM_INPUT`)
            // so the OS frees the `HRAWINPUT` kernel object.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) as u16) as i16;
            shared.push_event(WindowEvent::MouseWheel {
                dx: 0.0,
                dy: f32::from(delta) / WHEEL_DELTA_F32,
            });
            0
        }
        WM_MOUSEHWHEEL => {
            let delta = ((wparam >> 16) as u16) as i16;
            shared.push_event(WindowEvent::MouseWheel {
                dx: f32::from(delta) / WHEEL_DELTA_F32,
                dy: 0.0,
            });
            0
        }
        WM_SETCURSOR => {
            let hit = (lparam as u32) & 0xFFFF;
            if hit == HTCLIENT {
                if shared.relative_pointer.load(Ordering::Acquire)
                    && shared.focused.load(Ordering::Acquire)
                {
                    // SAFETY: Hiding cursor inside client area while relative pointer is locked.
                    unsafe {
                        let _ = SetCursor(ptr::null_mut());
                    }
                    return 1;
                }
                // SAFETY: Restoring default arrow cursor inside client area.
                unsafe {
                    let arrow = LoadCursorW(ptr::null_mut(), IDC_ARROW);
                    let _ = SetCursor(arrow);
                }
                return 1;
            }
            // SAFETY: Non-client cursor regions handled by default window procedure.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_LEONIDA_SET_TITLE => {
            if let Some(title) = shared.pending_title.lock().take() {
                let wide = to_wide_null(&title);
                // SAFETY: `hwnd` is live on its creating thread and `wide` is NUL-terminated.
                unsafe {
                    let _ = SetWindowTextW(hwnd, wide.as_ptr());
                }
            }
            0
        }
        WM_LEONIDA_SET_REL_PTR => {
            let locked = shared.relative_pointer.load(Ordering::Acquire);
            apply_pointer_lock_on_owner_thread(hwnd, shared, locked);
            0
        }
        WM_LEONIDA_SET_IDLE => {
            let inhibit = shared.idle_inhibited.load(Ordering::Acquire);
            let flags = if inhibit {
                ES_CONTINUOUS | ES_DISPLAY_REQUIRED | ES_SYSTEM_REQUIRED
            } else {
                ES_CONTINUOUS
            };
            // SAFETY: `SetThreadExecutionState` is safe to invoke on the window owner thread.
            unsafe {
                let _ = SetThreadExecutionState(flags);
            }
            0
        }
        WM_LEONIDA_SHUTDOWN => {
            apply_pointer_lock_on_owner_thread(hwnd, shared, false);
            if shared.idle_inhibited.swap(false, Ordering::AcqRel) {
                // SAFETY: Reset execution state before window destruction.
                unsafe {
                    let _ = SetThreadExecutionState(ES_CONTINUOUS);
                }
            }
            // SAFETY: `DestroyWindow` runs on the exact thread that created `hwnd`.
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
            0
        }
        WM_DESTROY => {
            // SAFETY: Ends the owner thread's `GetMessageW` loop cleanly.
            unsafe {
                PostQuitMessage(0);
            }
            0
        }
        WM_NCDESTROY => {
            // SAFETY: Clear `GWLP_USERDATA` before marking `destroyed` and returning `hwnd` to the
            // OS handle table, ensuring no subsequent callback or `PostMessageW` touches `hwnd`.
            let res = unsafe {
                let _ = SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            };
            shared.destroyed.store(true, Ordering::Release);
            res
        }
        _ => {
            // SAFETY: Standard Win32 default message processing.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
    }
}

fn spawn_live_win32_window(
    cfg: &Win32WindowConfig,
    shared: Arc<Win32WindowShared>,
) -> Result<Arc<Win32WindowKeepalive>, PalError> {
    ensure_dpi_awareness();
    let title = cfg.title.clone();
    let width = cfg.width.max(1);
    let height = cfg.height.max(1);

    let (tx, rx) = mpsc::sync_channel::<Result<(usize, usize, WindowExtent), PalError>>(1);
    let shared_for_thread = Arc::clone(&shared);

    let handle = thread::Builder::new()
        .name("leonida-win32-wnd".to_string())
        .spawn(move || {
            // SAFETY: `GetModuleHandleW(null)` returns the current executable's `HINSTANCE`.
            let hinstance = unsafe { GetModuleHandleW(ptr::null()) };
            if let Err(err) = ensure_window_class(hinstance) {
                let _ = tx.send(Err(err));
                return;
            }

            let style = WS_OVERLAPPEDWINDOW;
            let ex_style = 0u32;
            let mut rect = RECT {
                left: 0,
                top: 0,
                right: width.min(i32::MAX as u32) as i32,
                bottom: height.min(i32::MAX as u32) as i32,
            };
            adjust_window_rect_dpi(&mut rect, style, ex_style);
            let win_w = (rect.right - rect.left).max(1);
            let win_h = (rect.bottom - rect.top).max(1);
            let title_w = to_wide_null(&title);

            // SAFETY: Class was registered above, `title_w` is NUL-terminated UTF-16, and all
            // handles/pointers are valid for `CreateWindowExW`.
            let hwnd = unsafe {
                CreateWindowExW(
                    ex_style,
                    WINDOW_CLASS_W.as_ptr(),
                    title_w.as_ptr(),
                    style,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    win_w,
                    win_h,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    hinstance,
                    ptr::null(),
                )
            };
            if hwnd.is_null() {
                // SAFETY: `GetLastError` is safe immediately after a failed `CreateWindowExW`.
                let code = unsafe { GetLastError() };
                let _ = tx.send(Err(PalError::from_os_code("CreateWindowExW", code as i32)));
                return;
            }

            // Attach `shared_for_thread` pointer before showing window or processing messages.
            // SAFETY: `shared_for_thread` remains alive on this stack frame until after
            // `DestroyWindow` clears `GWLP_USERDATA` in `WM_NCDESTROY`.
            unsafe {
                let _ = SetWindowLongPtrW(
                    hwnd,
                    GWLP_USERDATA,
                    Arc::as_ptr(&shared_for_thread) as isize,
                );
            }

            // Register foreground-only RawInput devices for mouse and keyboard (no `RIDEV_INPUTSINK`).
            let devices = [
                RAWINPUTDEVICE {
                    usUsagePage: HID_USAGE_PAGE_GENERIC,
                    usUsage: HID_USAGE_GENERIC_MOUSE,
                    dwFlags: 0,
                    hwndTarget: hwnd,
                },
                RAWINPUTDEVICE {
                    usUsagePage: HID_USAGE_PAGE_GENERIC,
                    usUsage: HID_USAGE_GENERIC_KEYBOARD,
                    dwFlags: 0,
                    hwndTarget: hwnd,
                },
            ];
            // SAFETY: `devices` is a valid contiguous array of 2 `RAWINPUTDEVICE` structs.
            unsafe {
                let _ = RegisterRawInputDevices(
                    devices.as_ptr(),
                    devices.len() as u32,
                    size_of::<RAWINPUTDEVICE>() as u32,
                );
            }

            // SAFETY: `hwnd` is live on its creating thread.
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOW);
            }

            let mut client = RECT {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            // SAFETY: `hwnd` is live and `client` is a valid writable `RECT`.
            let actual_ext = if unsafe { GetClientRect(hwnd, &mut client) } != 0 {
                WindowExtent {
                    width: (client.right - client.left).max(0) as u32,
                    height: (client.bottom - client.top).max(0) as u32,
                }
            } else {
                WindowExtent { width, height }
            };
            shared_for_thread
                .extent_packed
                .store(pack_extent(actual_ext), Ordering::Release);

            let _ = tx.send(Ok((hinstance as usize, hwnd as usize, actual_ext)));

            // Pump Win32 message loop until `WM_QUIT` posted by `WM_DESTROY`.
            let mut msg = MSG::default();
            loop {
                // SAFETY: `msg` is a valid writable `MSG` on the window's creating thread.
                let status = unsafe { GetMessageW(&mut msg, ptr::null_mut(), 0, 0) };
                if status <= 0 {
                    break;
                }
                // SAFETY: Dispatches the message returned by `GetMessageW`.
                unsafe {
                    let _ = TranslateMessage(&msg);
                    let _ = DispatchMessageW(&msg);
                }
            }

            // If the loop exited via an external `PostQuitMessage` before `WM_NCDESTROY` destroyed
            // `hwnd`, tear down pointer lock, idle inhibit, and `hwnd` cleanly on its owning thread.
            // Never touch `hwnd` once `destroyed` is set, as Windows may have recycled the handle.
            if !shared_for_thread.destroyed.load(Ordering::Acquire) {
                apply_pointer_lock_on_owner_thread(hwnd, &shared_for_thread, false);
                if shared_for_thread.idle_inhibited.swap(false, Ordering::AcqRel) {
                    // SAFETY: Reset execution state before window destruction on the owner thread.
                    unsafe {
                        let _ = SetThreadExecutionState(ES_CONTINUOUS);
                    }
                }
                // SAFETY: `hwnd` has not yet reached `WM_NCDESTROY` and is owned by this thread;
                // `DestroyWindow` synchronously runs `WM_NCDESTROY` and clears `GWLP_USERDATA`.
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
            }
            drop(shared_for_thread);
        })
        .map_err(|e| PalError::from_io("spawn(leonida-win32-wnd)", e))?;

    match rx.recv() {
        Ok(Ok((hinstance_raw, hwnd_raw, _extent))) => Ok(Arc::new(Win32WindowKeepalive {
            hinstance_raw,
            hwnd_raw,
            shared,
            owner_thread: Mutex::new(Some(handle)),
        })),
        Ok(Err(err)) => {
            let _ = handle.join();
            Err(err)
        }
        Err(_) => {
            let _ = handle.join();
            Err(PalError::Unsupported {
                feature: "Win32WindowHost",
                reason: "Win32 window owner thread terminated before creating HWND".to_string(),
            })
        }
    }
}

/// Native Windows Win32 window host implementing [`WindowHost`], with clean fallback to
/// [`HeadlessWindowHost`] when `headless = true` or no interactive desktop is available.
pub struct Win32WindowHost {
    live: Option<Arc<Win32WindowKeepalive>>,
    headless_fallback: HeadlessWindowHost,
    synthetic_events: Vec<WindowEvent>,
    synthetic_close_requested: bool,
}

impl Win32WindowHost {
    /// Opens a live Win32 window when `cfg.headless == false` (falling back cleanly to headless
    /// mode if Win32 window creation fails in a non-interactive environment).
    pub fn open(cfg: Win32WindowConfig) -> Self {
        let width = cfg.width.max(1);
        let height = cfg.height.max(1);
        let mut headless_fallback = HeadlessWindowHost::new(width, height);
        headless_fallback.set_title(&cfg.title);

        if cfg.headless {
            return Self {
                live: None,
                headless_fallback,
                synthetic_events: Vec::new(),
                synthetic_close_requested: false,
            };
        }

        let shared = Arc::new(Win32WindowShared::new(WindowExtent { width, height }));
        match spawn_live_win32_window(&cfg, shared) {
            Ok(keepalive) => Self {
                live: Some(keepalive),
                headless_fallback,
                synthetic_events: Vec::new(),
                synthetic_close_requested: false,
            },
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "Win32WindowHost falling back to headless mode"
                );
                Self {
                    live: None,
                    headless_fallback,
                    synthetic_events: Vec::new(),
                    synthetic_close_requested: false,
                }
            }
        }
    }

    /// Creates a headless [`Win32WindowHost`] without touching Win32 windowing APIs.
    pub fn new_headless(width: u32, height: u32) -> Self {
        Self::open(Win32WindowConfig {
            title: String::from("Leonida"),
            width,
            height,
            headless: true,
        })
    }

    /// Returns `true` if running in headless fallback mode (no live `HWND`).
    #[inline]
    pub fn is_headless(&self) -> bool {
        self.live.is_none()
    }

    /// Returns a cloned [`Arc<Win32WindowKeepalive>`] if backed by a live `HWND`.
    #[inline]
    pub fn keepalive(&self) -> Option<Arc<Win32WindowKeepalive>> {
        self.live.as_ref().map(Arc::clone)
    }

    /// Returns `(hinstance, hwnd)` if backed by a live Win32 window.
    #[inline]
    pub fn raw_win32_handles(&self) -> Option<(*mut c_void, *mut c_void)> {
        self.live
            .as_ref()
            .map(|k| (k.hinstance(), k.hwnd()))
    }

    /// Installs optional resize and focus callbacks invoked directly from `WndProc` (used by
    /// `vk-present::Win32SurfaceHost` to track `WM_SIZE` and `WM_SETFOCUS`/`WM_KILLFOCUS`).
    pub fn set_surface_callbacks(
        &self,
        on_resize: Option<ResizeCallback>,
        on_focus: Option<FocusCallback>,
    ) {
        if let Some(ref live) = self.live {
            *live.shared.on_resize.lock() = on_resize;
            *live.shared.on_focus.lock() = on_focus;
        }
    }

    /// Returns `true` if a `WM_CLOSE` or synthetic `WindowEvent::CloseRequested` was observed.
    #[inline]
    pub fn close_requested(&self) -> bool {
        if let Some(ref live) = self.live {
            live.shared.close_requested.load(Ordering::Acquire) || self.synthetic_close_requested
        } else {
            self.synthetic_close_requested
        }
    }

    /// Enqueues a synthetic [`WindowEvent`] for deterministic headless / unit testing.
    pub fn push_synthetic_event(&mut self, ev: WindowEvent) {
        if matches!(ev, WindowEvent::CloseRequested) {
            self.synthetic_close_requested = true;
        }
        if let Some(ref live) = self.live {
            if let WindowEvent::Resized(ext) = ev {
                live.shared
                    .extent_packed
                    .store(pack_extent(ext), Ordering::Release);
            }
            live.shared.push_event(ev);
        } else {
            self.synthetic_events.push(ev);
        }
    }
}

impl WindowHost for Win32WindowHost {
    fn surface_kind(&self) -> DisplaySurfaceKind {
        match self.live {
            Some(ref live) => DisplaySurfaceKind::Win32 {
                hinstance: live.hinstance(),
                hwnd: live.hwnd(),
            },
            None => DisplaySurfaceKind::Headless,
        }
    }

    fn extent(&self) -> WindowExtent {
        match self.live {
            Some(ref live) => live.extent(),
            None => self.headless_fallback.extent(),
        }
    }

    fn poll_events(&mut self, out: &mut Vec<WindowEvent>) {
        if let Some(ref live) = self.live {
            let mut q = live.shared.events.lock();
            out.append(&mut q);
        }
        if !self.synthetic_events.is_empty() {
            out.append(&mut self.synthetic_events);
        }
    }

    fn set_title(&mut self, title: &str) {
        self.headless_fallback.set_title(title);
        if let Some(ref live) = self.live {
            *live.shared.pending_title.lock() = Some(title.to_owned());
            live.post_if_alive(WM_LEONIDA_SET_TITLE);
        }
    }

    fn configure_hdr(
        &mut self,
        enabled: bool,
        metadata: Option<HdrMetadata>,
    ) -> Result<(), PalError> {
        // HDR10 swapchain color space is negotiated via `VK_EXT_swapchain_colorspace` in `vk-present`.
        self.headless_fallback.configure_hdr(enabled, metadata)
    }

    fn set_tearing(&mut self, allow_tearing: bool) -> Result<(), PalError> {
        // Immediate tearing presentation is controlled via `VK_PRESENT_MODE_IMMEDIATE_KHR`.
        self.headless_fallback.set_tearing(allow_tearing)
    }

    fn set_relative_pointer(&mut self, locked: bool) -> Result<(), PalError> {
        self.headless_fallback.set_relative_pointer(locked)?;
        if let Some(ref live) = self.live {
            live.shared.relative_pointer.store(locked, Ordering::Release);
            live.post_if_alive(WM_LEONIDA_SET_REL_PTR);
        }
        Ok(())
    }

    fn set_idle_inhibit(&mut self, inhibit: bool) -> Result<(), PalError> {
        self.headless_fallback.set_idle_inhibit(inhibit)?;
        if let Some(ref live) = self.live {
            live.shared.idle_inhibited.store(inhibit, Ordering::Release);
            live.post_if_alive(WM_LEONIDA_SET_IDLE);
        }
        Ok(())
    }
}

/// Translates a Win32 `WM_INPUT` [`RAWKEYBOARD`] `(make_code, flags, vkey)` triple into a
/// canonical Linux `evdev` keycode matching `WindowEvent::Key { scancode, pressed }` across both
/// Wayland and Win32 hosts.
///
/// Returns `None` for synthetic PS/2 shift-prefix sequences (`VKey == 0xFF` or `E0 0x2A`).
pub const fn raw_keyboard_to_evdev_scancode(
    make_code: u16,
    flags: u16,
    vkey: u16,
) -> Option<u32> {
    // Discard synthetic PS/2 fake-shift overrun packets (`0xFF` / `E0 2A` / `E0 36`).
    if vkey == 0xFF {
        return None;
    }
    let is_e0 = (flags & RI_KEY_E0) != 0;
    let is_e1 = (flags & RI_KEY_E1) != 0;
    let code = make_code & 0x7F;

    if is_e0 {
        return match code {
            0x1C => Some(96),  // KEY_KPENTER
            0x1D => Some(97),  // KEY_RIGHTCTRL
            0x2A | 0x36 => None, // PS/2 fake shift around nav/PrintScreen
            0x35 => Some(98),  // KEY_KPSLASH
            0x37 => Some(99),  // KEY_SYSRQ (PrintScreen)
            0x38 => Some(100), // KEY_RIGHTALT
            0x47 => Some(102), // KEY_HOME
            0x48 => Some(103), // KEY_UP
            0x49 => Some(104), // KEY_PAGEUP
            0x4B => Some(105), // KEY_LEFT
            0x4D => Some(106), // KEY_RIGHT
            0x4F => Some(107), // KEY_END
            0x50 => Some(108), // KEY_DOWN
            0x51 => Some(109), // KEY_PAGEDOWN
            0x52 => Some(110), // KEY_INSERT
            0x53 => Some(111), // KEY_DELETE
            0x5B => Some(125), // KEY_LEFTMETA
            0x5C => Some(126), // KEY_RIGHTMETA
            0x5D => Some(127), // KEY_COMPOSE (Apps)
            _ => vkey_to_evdev_fallback(vkey),
        };
    }

    if is_e1 {
        return Some(119); // KEY_PAUSE
    }

    // Dedicated navigation `VKey`s (covers Wine/RDP virtual keyboards or NumLock-off keypad arrows
    // where `RI_KEY_E0` may be omitted while `VKey` is still `VK_UP`/`VK_DOWN`/`VK_LEFT`/`VK_RIGHT`).
    match vkey {
        0x21 => return Some(104), // VK_PRIOR -> KEY_PAGEUP
        0x22 => return Some(109), // VK_NEXT -> KEY_PAGEDOWN
        0x23 => return Some(107), // VK_END -> KEY_END
        0x24 => return Some(102), // VK_HOME -> KEY_HOME
        0x25 => return Some(105), // VK_LEFT -> KEY_LEFT
        0x26 => return Some(103), // VK_UP -> KEY_UP
        0x27 => return Some(106), // VK_RIGHT -> KEY_RIGHT
        0x28 => return Some(108), // VK_DOWN -> KEY_DOWN
        0x2D => return Some(110), // VK_INSERT -> KEY_INSERT
        0x2E => return Some(111), // VK_DELETE -> KEY_DELETE
        _ => {}
    }

    if code != 0 {
        // Non-extended IBM PC Set 1 make codes `0x01..=0x58` match Linux `evdev` 1:1.
        Some(code as u32)
    } else {
        vkey_to_evdev_fallback(vkey)
    }
}

const fn vkey_to_evdev_fallback(vkey: u16) -> Option<u32> {
    match vkey {
        0x08 => Some(14),  // VK_BACK
        0x09 => Some(15),  // VK_TAB
        0x0D => Some(28),  // VK_RETURN
        0x10 => Some(42),  // VK_SHIFT
        0x11 => Some(29),  // VK_CONTROL
        0x12 => Some(56),  // VK_MENU (Alt)
        0x1B => Some(1),   // VK_ESCAPE
        0x20 => Some(57),  // VK_SPACE
        0x21 => Some(104), // VK_PRIOR
        0x22 => Some(109), // VK_NEXT
        0x23 => Some(107), // VK_END
        0x24 => Some(102), // VK_HOME
        0x25 => Some(105), // VK_LEFT
        0x26 => Some(103), // VK_UP
        0x27 => Some(106), // VK_RIGHT
        0x28 => Some(108), // VK_DOWN
        0x2D => Some(110), // VK_INSERT
        0x2E => Some(111), // VK_DELETE
        0x30 => Some(11),  // '0'
        0x31 => Some(2),   // '1'
        0x32 => Some(3),   // '2'
        0x33 => Some(4),   // '3'
        0x34 => Some(5),   // '4'
        0x35 => Some(6),   // '5'
        0x36 => Some(7),   // '6'
        0x37 => Some(8),   // '7'
        0x38 => Some(9),   // '8'
        0x39 => Some(10),  // '9'
        0x41 => Some(30),  // 'A'
        0x42 => Some(48),  // 'B'
        0x43 => Some(46),  // 'C'
        0x44 => Some(32),  // 'D'
        0x45 => Some(18),  // 'E'
        0x46 => Some(33),  // 'F'
        0x47 => Some(34),  // 'G'
        0x48 => Some(35),  // 'H'
        0x49 => Some(23),  // 'I'
        0x4A => Some(36),  // 'J'
        0x4B => Some(37),  // 'K'
        0x4C => Some(38),  // 'L'
        0x4D => Some(50),  // 'M'
        0x4E => Some(49),  // 'N'
        0x4F => Some(24),  // 'O'
        0x50 => Some(25),  // 'P'
        0x51 => Some(16),  // 'Q'
        0x52 => Some(19),  // 'R'
        0x53 => Some(31),  // 'S'
        0x54 => Some(20),  // 'T'
        0x55 => Some(22),  // 'U'
        0x56 => Some(47),  // 'V'
        0x57 => Some(17),  // 'W'
        0x58 => Some(45),  // 'X'
        0x59 => Some(21),  // 'Y'
        0x5A => Some(44),  // 'Z'
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_keyboard_maps_e0_arrows_nav_and_vkey_fallback_to_evdev() {
        // Extended E0 hardware scancodes (standard Windows & Wine RawInput).
        assert_eq!(raw_keyboard_to_evdev_scancode(0x48, RI_KEY_E0, 0x26), Some(103)); // KEY_UP
        assert_eq!(raw_keyboard_to_evdev_scancode(0x50, RI_KEY_E0, 0x28), Some(108)); // KEY_DOWN
        assert_eq!(raw_keyboard_to_evdev_scancode(0x4B, RI_KEY_E0, 0x25), Some(105)); // KEY_LEFT
        assert_eq!(raw_keyboard_to_evdev_scancode(0x4D, RI_KEY_E0, 0x27), Some(106)); // KEY_RIGHT
        assert_eq!(raw_keyboard_to_evdev_scancode(0x47, RI_KEY_E0, 0x24), Some(102)); // KEY_HOME
        assert_eq!(raw_keyboard_to_evdev_scancode(0x49, RI_KEY_E0, 0x21), Some(104)); // KEY_PAGEUP
        assert_eq!(raw_keyboard_to_evdev_scancode(0x4F, RI_KEY_E0, 0x23), Some(107)); // KEY_END
        assert_eq!(raw_keyboard_to_evdev_scancode(0x51, RI_KEY_E0, 0x22), Some(109)); // KEY_PAGEDOWN
        assert_eq!(raw_keyboard_to_evdev_scancode(0x52, RI_KEY_E0, 0x2D), Some(110)); // KEY_INSERT
        assert_eq!(raw_keyboard_to_evdev_scancode(0x53, RI_KEY_E0, 0x2E), Some(111)); // KEY_DELETE
        assert_eq!(raw_keyboard_to_evdev_scancode(0x1C, RI_KEY_E0, 0x0D), Some(96));  // KEY_KPENTER
        assert_eq!(raw_keyboard_to_evdev_scancode(0x1D, RI_KEY_E0, 0x11), Some(97));  // KEY_RIGHTCTRL
        assert_eq!(raw_keyboard_to_evdev_scancode(0x38, RI_KEY_E0, 0x12), Some(100)); // KEY_RIGHTALT

        // Wine / virtual keyboard without `RI_KEY_E0` or with `MakeCode == 0` must still map via `VKey`.
        assert_eq!(raw_keyboard_to_evdev_scancode(0x48, 0, 0x26), Some(103));
        assert_eq!(raw_keyboard_to_evdev_scancode(0, 0, 0x28), Some(108));
        assert_eq!(raw_keyboard_to_evdev_scancode(0, 0, 0x25), Some(105));
        assert_eq!(raw_keyboard_to_evdev_scancode(0, 0, 0x27), Some(106));

        // Non-extended keys stay 1:1 with Linux evdev (`Esc=1`, `Enter=28`, `W=17`).
        assert_eq!(raw_keyboard_to_evdev_scancode(0x01, 0, 0x1B), Some(1));
        assert_eq!(raw_keyboard_to_evdev_scancode(0x1C, 0, 0x0D), Some(28));
        assert_eq!(raw_keyboard_to_evdev_scancode(0x11, 0, 0x57), Some(17));

        // Synthetic PS/2 fake-shift packets must be discarded.
        assert_eq!(raw_keyboard_to_evdev_scancode(0x2A, RI_KEY_E0, 0x10), None);
        assert_eq!(raw_keyboard_to_evdev_scancode(0x00, 0, 0xFF), None);
    }
}

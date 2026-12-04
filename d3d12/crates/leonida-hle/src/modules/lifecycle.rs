//! The title's life cycle. A console title is never told it is closing:
//! quitting it or launching a new game first constrains it (its
//! constrained-change routines run), then suspends it (its suspend routines
//! run, and it has a second to save) and then ends the process. Closing the
//! title's window does the same here; a new launch then starts `leonida`
//! again, which waits for this process to be gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::WindowsAndMessaging::{self as wm, HMENU};
use windows_sys::core::{PCSTR, PCWSTR, w};

use crate::{HleModule, hle_export};

/// A suspend routine (`quiesced`) or a constrained-change routine
/// (`constrained`): both take a flag and the title's context.
type Routine = extern "system" fn(flag: u8, context: *mut c_void);

/// Registration id, routine and context.
type Registration = (usize, Routine, usize);

/// Each suspend routine.
static ROUTINES: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

/// Each constrained-change routine.
static CONSTRAINED: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<Registration>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

fn constrained() -> MutexGuard<'static, Vec<Registration>> {
    CONSTRAINED.lock().unwrap_or_else(|e| e.into_inner())
}

/// How long the console lets suspend routines run before it ends the title.
const SUSPEND_DEADLINE: Duration = Duration::from_secs(1);

/// `LEONIDA_SUSPEND_DEADLINE_MS=n`: the time the suspend routines get before the title is ended anyway (default
/// 1000, kept between 100 and 60000). A title still starting up can take longer than a second to answer a
/// suspend; a longer time shows whether it ever does, as the log line "did not finish suspending in time" does not.
fn suspend_deadline() -> Duration {
    parse_deadline(std::env::var("LEONIDA_SUSPEND_DEADLINE_MS").ok().as_deref())
}

fn parse_deadline(value: Option<&str>) -> Duration {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(SUSPEND_DEADLINE, |ms| Duration::from_millis(ms.clamp(100, 60_000)))
}

const ERROR_INVALID_PARAMETER: u32 = 87;

/// Adds `routine` to `list` and writes its registration id.
fn register(
    mut list: MutexGuard<'static, Vec<Registration>>,
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    list.push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

pub extern "system" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(routines(), routine, context, registration)
}

pub extern "system" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// The host's own version never calls the routine (a desktop app is never
/// constrained), so a title waiting for it would never suspend.
pub extern "system" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(constrained(), routine, context, registration)
}

pub extern "system" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    constrained().retain(|&(id, ..)| id != registration);
}

/// The window procedure a title window had before ours.
const TITLE_PROC: PCWSTR = w!("leonida.wndproc");

pub extern "system" fn CreateWindowExW(
    ex_style: u32,
    class: PCWSTR,
    name: PCWSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExW(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    borderless_at_start(hwnd, parent, style);
    hwnd
}

/// See [`CreateWindowExW`].
pub extern "system" fn CreateWindowExA(
    ex_style: u32,
    class: PCSTR,
    name: PCSTR,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: HWND,
    menu: HMENU,
    instance: HINSTANCE,
    param: *const c_void,
) -> HWND {
    let (x, y, width, height) = fit(parent, x, y, width, height);
    // SAFETY: the title's own arguments, forwarded (the size fitted).
    let hwnd = unsafe {
        wm::CreateWindowExA(
            ex_style, class, name, style, x, y, width, height, parent, menu, instance, param,
        )
    };
    hook(hwnd);
    borderless_at_start(hwnd, parent, style);
    hwnd
}

/// A console title sizes its window to its render target (
/// the title: 3840x2160 on a Series X), which can exceed the host's screen.
/// A top-level window larger than the work area is shrunk to fit, keeping
/// its proportions, and centred; what it shows is scaled to it (the swap
/// chain stretches). `LEONIDA_WINDOW_MAX=WIDTHxHEIGHT` applies a smaller
/// limit without changing the title's render targets.
fn fit(parent: HWND, x: i32, y: i32, width: i32, height: i32) -> (i32, i32, i32, i32) {
    // Leonida: `LEONIDA_ASPECT` gives a top-level window another shape at the height the title asks for (an
    // ultrawide monitor); what is shown in it is the presenter's business (`leonida_gpu::aspect`).
    let asked = (width, height);
    let (width, height) = match leonida_gpu::aspect::asked() {
        Some(aspect) if parent.is_null() => leonida_gpu::aspect::widened(width, height, aspect),
        _ => asked,
    };
    let shaped = (width, height) != asked;
    let mut area = RECT::default();
    // SAFETY: `area` receives the primary monitor's work area.
    let known =
        unsafe { wm::SystemParametersInfoW(wm::SPI_GETWORKAREA, 0, (&raw mut area).cast(), 0) };
    let limit = window_limit();
    let fitted = fit_with_limit(&area, width, height, limit);
    if !parent.is_null() || known == 0 || fitted == (width, height) {
        if shaped {
            tracing::info!(?asked, to = ?(width, height), "title window given the shape LEONIDA_ASPECT asks for");
        }
        return (x, y, width, height);
    }
    tracing::info!(?asked, width, height, to = ?fitted, ?limit, "title window fitted to the screen");
    let (w, h) = fitted;
    let left = area.left + (area.right - area.left - w) / 2;
    let top = area.top + (area.bottom - area.top - h) / 2;
    (left, top, w, h)
}

fn parse_window_limit(value: &str) -> Option<(i32, i32)> {
    let (width, height) = value.trim().split_once(['x', 'X'])?;
    let (width, height) = (width.trim().parse().ok()?, height.trim().parse().ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

fn window_limit() -> Option<(i32, i32)> {
    static LIMIT: std::sync::OnceLock<Option<(i32, i32)>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let value = std::env::var_os("LEONIDA_WINDOW_MAX")?;
        let parsed = value.to_str().and_then(parse_window_limit);
        if parsed.is_none() {
            tracing::warn!(
                ?value,
                "ignoring invalid LEONIDA_WINDOW_MAX; expected positive WIDTHxHEIGHT"
            );
        }
        parsed
    })
}

fn fit_with_limit(
    area: &RECT,
    width: i32,
    height: i32,
    limit: Option<(i32, i32)>,
) -> (i32, i32) {
    let Some((max_width, max_height)) = limit else {
        return fit_into(area, width, height);
    };
    let bounded = RECT {
        left: 0,
        top: 0,
        right: (area.right - area.left).min(max_width),
        bottom: (area.bottom - area.top).min(max_height),
    };
    fit_into(&bounded, width, height)
}

/// `width` x `height` scaled down to fit `area`, or unchanged if it fits
/// (or is `CW_USEDEFAULT`).
fn fit_into(area: &RECT, width: i32, height: i32) -> (i32, i32) {
    let (aw, ah) = (area.right - area.left, area.bottom - area.top);
    if width <= 0 || height <= 0 || aw <= 0 || ah <= 0 || (width <= aw && height <= ah) {
        return (width, height);
    }
    let scale = f64::min(
        f64::from(aw) / f64::from(width),
        f64::from(ah) / f64::from(height),
    );
    (
        (f64::from(width) * scale) as i32,
        (f64::from(height) * scale) as i32,
    )
}

/// Puts our procedure in front of the title's.
fn hook(hwnd: HWND) {
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window this thread just created. The title's procedure is
    // stored before ours can run.
    unsafe {
        let title = wm::GetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC);
        wm::SetPropW(hwnd, TITLE_PROC, title as *mut c_void);
        wm::SetWindowLongPtrW(hwnd, wm::GWLP_WNDPROC, window_proc as *const () as isize);
    }
}

/// Leonida: a title window as it was before it went borderless (its styles and place on the screen), to be put back.
struct Windowed {
    hwnd: usize,
    style: u32,
    ex_style: u32,
    rect: RECT,
}

/// Each window that is borderless now, with what to put back: its own, so two windows do not share one place.
static WINDOWED: Mutex<Vec<Windowed>> = Mutex::new(Vec::new());

/// Whether `hwnd` is borderless now.
fn is_borderless(hwnd: HWND) -> bool {
    WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|w| w.hwnd == hwnd as usize)
}

/// A child window, which lives inside another and never goes borderless over the monitor.
fn is_child(hwnd: HWND) -> bool {
    // SAFETY: a plain query of a window of this process.
    unsafe { wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32 & wm::WS_CHILD != 0 }
}

/// The styles a borderless window drops: the caption, the frame and its buttons, and the edges.
const FRAMED: u32 = wm::WS_CAPTION | wm::WS_THICKFRAME | wm::WS_SYSMENU | wm::WS_MINIMIZEBOX | wm::WS_MAXIMIZEBOX;
const EDGES: u32 = wm::WS_EX_CLIENTEDGE | wm::WS_EX_WINDOWEDGE | wm::WS_EX_DLGMODALFRAME | wm::WS_EX_STATICEDGE;

/// `LEONIDA_FULLSCREEN=1` (the launcher's `-Fullscreen`, or the F1 menu): the title's window starts borderless.
fn fullscreen_asked() -> bool {
    std::env::var_os("LEONIDA_FULLSCREEN").is_some_and(|v| v == "1")
}

/// A top-level window the title made, borderless from the start when [`fullscreen_asked`].
fn borderless_at_start(hwnd: HWND, parent: HWND, style: u32) {
    if hwnd.is_null() || !parent.is_null() || style & wm::WS_CHILD != 0 || !fullscreen_asked() {
        return;
    }
    set_borderless(hwnd, true);
}

/// The whole of the monitor `hwnd` is on (most of it), in screen coordinates.
fn monitor_of(hwnd: HWND) -> Option<RECT> {
    use windows_sys::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
    // SAFETY: plain queries; `info` has its size set.
    unsafe {
        let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut info = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        (!monitor.is_null() && GetMonitorInfoW(monitor, &mut info) != 0).then_some(info.rcMonitor)
    }
}

/// Leonida: `hwnd` without its frame over the whole of its monitor (`on`), or back as it was. The swap chain is not
/// made again: its picture is scaled to the window as before (`LEONIDA_PRESENT_SCALE`). Whether it changed.
fn set_borderless(hwnd: HWND, on: bool) -> bool {
    let mut windowed = WINDOWED.lock().unwrap_or_else(|e| e.into_inner());
    let at = windowed.iter().position(|w| w.hwnd == hwnd as usize);
    if on == at.is_some() || (on && is_child(hwnd)) {
        return false;
    }
    // SAFETY: a window of this process; styles and places are read and set as Windows documents.
    unsafe {
        if on {
            let Some(screen) = monitor_of(hwnd) else { return false };
            let mut rect = RECT::default();
            wm::GetWindowRect(hwnd, &mut rect);
            let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            let ex_style = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
            windowed.push(Windowed { hwnd: hwnd as usize, style, ex_style, rect });
            wm::SetWindowLongW(hwnd, wm::GWL_STYLE, ((style & !FRAMED) | wm::WS_POPUP) as i32);
            wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, (ex_style & !EDGES) as i32);
            wm::SetWindowPos(
                hwnd,
                wm::HWND_TOP,
                screen.left,
                screen.top,
                screen.right - screen.left,
                screen.bottom - screen.top,
                wm::SWP_FRAMECHANGED | wm::SWP_NOOWNERZORDER,
            );
            tracing::info!(screen = ?(screen.left, screen.top, screen.right - screen.left, screen.bottom - screen.top), "the title's window is borderless over its monitor (Alt+Enter: back)");
        } else {
            let Some(w) = at.map(|at| windowed.swap_remove(at)) else { return false };
            // Only the frame and the edges come back: the rest is as the window is now. A window made borderless
            // as it was made had not been shown yet, and its whole old style would hide it again.
            let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            let ex_style = wm::GetWindowLongW(hwnd, wm::GWL_EXSTYLE) as u32;
            let changed = FRAMED | wm::WS_POPUP;
            wm::SetWindowLongW(hwnd, wm::GWL_STYLE, ((style & !changed) | (w.style & changed)) as i32);
            wm::SetWindowLongW(hwnd, wm::GWL_EXSTYLE, ((ex_style & !EDGES) | (w.ex_style & EDGES)) as i32);
            wm::SetWindowPos(
                hwnd,
                std::ptr::null_mut(),
                w.rect.left,
                w.rect.top,
                w.rect.right - w.rect.left,
                w.rect.bottom - w.rect.top,
                wm::SWP_FRAMECHANGED | wm::SWP_NOZORDER | wm::SWP_NOOWNERZORDER,
            );
            tracing::info!("the title's window is a window again (Alt+Enter: borderless)");
        }
    }
    true
}

/// Alt+Enter: `Some(true)` when pressed, `Some(false)` for the repeats of a held key (the key's previous state,
/// bit 30, is down).
fn alt_enter(message: u32, wparam: WPARAM, lparam: LPARAM) -> Option<bool> {
    const VK_RETURN: usize = 0x0D;
    (message == wm::WM_SYSKEYDOWN && wparam == VK_RETURN && lparam & (1 << 29) != 0).then_some(lparam & (1 << 30) == 0)
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // Leonida: Alt+Enter switches between the window and borderless fullscreen. DXGI's own Alt+Enter (an exclusive
    // fullscreen, which the presenter turns off with DXGI_MWA_NO_ALT_ENTER) left the picture frozen. Neither the
    // key, its repeats while it is held, nor its character (a beep) reaches the title. A child window is left as it
    // was, keys and all.
    if let Some(pressed) = alt_enter(message, wparam, lparam).filter(|_| !is_child(hwnd)) {
        if pressed {
            set_borderless(hwnd, !is_borderless(hwnd));
        }
        return 0;
    }
    if message == wm::WM_SYSCHAR && wparam == 0x0D && !is_child(hwnd) {
        return 0;
    }
    // A user close (close button, Alt+F4, window or taskbar menu); a
    // console title never sees one, nor a WM_CLOSE from it.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_CLOSE as usize {
        end_title("window closed", Box::new(|| {}));
        return 0;
    }
    // Alt or F10 puts a window into menu mode: the system runs a modal menu
    // loop on the thread that owns the window, which is the title's. The
    // title then stops (no frames, no input) until a key ends the loop, and
    // nothing shows it, since the window has no menu bar;
    // the title aborts itself about half a minute later. A console has no window
    // menu. The mouse still opens it from the title bar.
    if message == wm::WM_SYSCOMMAND && wparam & 0xFFF0 == wm::SC_KEYMENU as usize {
        return 0;
    }
    // Leonida: mouse look holds the mouse (gameinput): no cursor over the picture.
    if message == wm::WM_SETCURSOR
        && (lparam & 0xFFFF) as u32 == wm::HTCLIENT
        && leonida_gpu::MOUSE_CAPTURED.load(Ordering::Relaxed)
    {
        // SAFETY: a null cursor hides it while it is over this window.
        unsafe { wm::SetCursor(std::ptr::null_mut()) };
        return 1;
    }
    // SAFETY: the procedure `hook` stored, called the way the system would.
    unsafe {
        let title = wm::GetPropW(hwnd, TITLE_PROC);
        if message == wm::WM_NCDESTROY {
            wm::RemovePropW(hwnd, TITLE_PROC);
            // Leonida: a later window may get the same handle.
            WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.hwnd != hwnd as usize);
        }
        let title = std::mem::transmute::<*mut c_void, wm::WNDPROC>(title);
        wm::CallWindowProcW(title, hwnd, message, wparam, lparam)
    }
}

/// Suspends the title as the console does when it ends it, runs `then`
/// (once), then ends the process. Returns at once; later calls do nothing.
pub(crate) fn end_title(why: &'static str, then: Box<dyn FnOnce() + Send>) {
    static ENDING: AtomicBool = AtomicBool::new(false);
    if ENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let constrain = constrained().clone();
    let suspend = routines().clone();
    tracing::info!(
        constrained = constrain.len(),
        routines = suspend.len(),
        "{why}: suspending the title"
    );
    // Whoever comes first (the routines or the deadline) runs `then`; the
    // other waits for it, so the process never ends halfway through.
    let then = std::sync::Arc::new(Mutex::new(Some(then)));
    let finish = move |how: &str| {
        let mut then = then.lock().unwrap_or_else(|e| e.into_inner());
        tracing::info!("{how}; ending the title");
        if let Some(then) = then.take() {
            then();
        }
        end();
    };
    let late = finish.clone();
    let deadline = suspend_deadline();
    // Not on the calling thread: titles hand the suspend to their window
    // thread and wait for it inside the routine.
    std::thread::spawn(move || {
        constrain_then_suspend(&constrain, &suspend);
        finish("title suspended");
    });
    std::thread::spawn(move || {
        std::thread::sleep(deadline);
        late("title did not finish suspending in time");
    });
}

/// Runs the constrained-change routines (constrained), then the suspend
/// routines (quiesced), as the console does when it suspends a title.
/// Grand Theft Auto VI's suspend routine waits for a state that only its
/// constrained routine brings about; called alone it never returns.
fn constrain_then_suspend(constrain: &[Registration], suspend: &[Registration]) {
    for &(_, routine, context) in constrain.iter().chain(suspend) {
        routine(1, context as *mut c_void);
    }
}

/// Set in the environment of a relaunched `leonida`: an inherited handle
/// of the process it replaces.
const RELAUNCHED_FROM: &str = "LEONIDA_RELAUNCHED_FROM";

/// Starts `leonida` again with `args` (after the title has suspended); the
/// new process waits until this one has ended.
pub(crate) fn relaunch(args: Vec<std::ffi::OsString>) {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    let mut me: HANDLE = std::ptr::null_mut();
    // SAFETY: an inheritable duplicate of our own process handle.
    let duplicated = unsafe {
        DuplicateHandle(
            GetCurrentProcess(),
            GetCurrentProcess(),
            GetCurrentProcess(),
            &mut me,
            0,
            1,
            DUPLICATE_SAME_ACCESS,
        )
    } != 0;
    let spawned = std::env::current_exe().and_then(|exe| {
        let mut command = std::process::Command::new(exe);
        command.args(&args);
        if duplicated {
            command.env(RELAUNCHED_FROM, (me as usize).to_string());
        }
        command.spawn()
    });
    match spawned {
        Ok(child) => tracing::info!(pid = child.id(), ?args, "relaunched"),
        Err(e) => tracing::warn!(%e, "relaunch failed; the title just ends"),
    }
}

/// In a relaunched `leonida`: waits (30 s at most) for the process it
/// replaces to be gone, so the two never share the title's files.
pub fn wait_for_previous() {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;
    let Some(handle) = std::env::var(RELAUNCHED_FROM)
        .ok()
        .and_then(|h| h.parse::<usize>().ok())
    else {
        return;
    };
    // SAFETY: removing our own variable before any other thread reads it.
    unsafe { std::env::remove_var(RELAUNCHED_FROM) };
    let handle = handle as HANDLE;
    // SAFETY: the inherited process handle the previous process gave us.
    unsafe {
        WaitForSingleObject(handle, 30_000);
        CloseHandle(handle);
    }
}

fn end() {
    // Compiled host pipelines kept for the next run.
    #[cfg(windows)]
    leonida_gpu::pipeline::save_pipeline_cache();
    // The pipelines the title created since the book was last written.
    #[cfg(windows)]
    leonida_gpu::pipeline::known::flush_on_exit();
    // SAFETY: ends this process, as the console ends a suspended title.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "lifecycle",
        dlls: &[
            "api-ms-win-core-psm-appnotify-*",
            "ext-ms-win-rtcore-ntuser-window-*",
        ],
        exports: vec![
            hle_export!(RegisterAppStateChangeNotification),
            hle_export!(UnregisterAppStateChangeNotification),
            hle_export!(RegisterAppConstrainedChangeNotification),
            hle_export!(UnregisterAppConstrainedChangeNotification),
            hle_export!(CreateWindowExW),
            hle_export!(CreateWindowExA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "system" fn noop(_: u8, _: *mut c_void) {}

    #[test]
    fn the_suspend_deadline_is_one_second_unless_asked_and_kept_in_bounds() {
        assert_eq!(parse_deadline(None), Duration::from_secs(1));
        assert_eq!(parse_deadline(Some("soon")), Duration::from_secs(1));
        assert_eq!(parse_deadline(Some(" 5000 ")), Duration::from_secs(5));
        assert_eq!(parse_deadline(Some("0")), Duration::from_millis(100));
        assert_eq!(parse_deadline(Some("999999")), Duration::from_secs(60));
    }

    #[test]
    fn registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppStateChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        UnregisterAppStateChangeNotification(a);
        let left: Vec<_> = routines().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    #[test]
    fn constrained_registrations_come_and_go() {
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut a),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(Some(noop), std::ptr::null_mut(), &mut b),
            0
        );
        assert_eq!(
            RegisterAppConstrainedChangeNotification(None, std::ptr::null_mut(), &mut a),
            ERROR_INVALID_PARAMETER
        );
        UnregisterAppConstrainedChangeNotification(a);
        let left: Vec<_> = constrained().iter().map(|r| r.0).collect();
        assert_eq!(left, [b]);
    }

    /// What `recording_routine` saw: (context, flag) per call, in order.
    static CALLS: Mutex<Vec<(usize, u8)>> = Mutex::new(Vec::new());

    extern "system" fn recording_routine(flag: u8, context: *mut c_void) {
        CALLS.lock().unwrap().push((context as usize, flag));
    }

    #[test]
    fn constrained_routines_run_before_suspend_routines() {
        let r: Routine = recording_routine;
        constrain_then_suspend(&[(1, r, 10), (2, r, 11)], &[(3, r, 20), (4, r, 21)]);
        assert_eq!(*CALLS.lock().unwrap(), [(10, 1), (11, 1), (20, 1), (21, 1)]);
    }

    #[test]
    fn oversized_windows_shrink_to_the_screen() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_into(&area, 3840, 2160), (1848, 1040));
        assert_eq!(fit_into(&area, 1280, 720), (1280, 720));
        assert_eq!(
            fit_into(&area, wm::CW_USEDEFAULT, 0),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_fits_4k_into_1080p() {
        let area = RECT {
            left: 100,
            top: 50,
            right: 2660,
            bottom: 1490,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((1920, 1080))), (1920, 1080));
        assert_eq!(fit_with_limit(&area, 640, 480, Some((1920, 1080))), (640, 480));
        assert_eq!(fit_with_limit(&area, 3840, 2160, None), (2560, 1440));
    }

    #[test]
    fn configured_window_limit_still_respects_the_work_area() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1040,
        };
        assert_eq!(fit_with_limit(&area, 3840, 2160, Some((2560, 1440))), (1848, 1040));
        assert_eq!(
            fit_with_limit(&area, wm::CW_USEDEFAULT, 0, Some((1920, 1080))),
            (wm::CW_USEDEFAULT, 0)
        );
    }

    #[test]
    fn configured_window_limit_preserves_non_widescreen_proportions() {
        let area = RECT {
            left: 0,
            top: 0,
            right: 2560,
            bottom: 1440,
        };
        assert_eq!(fit_with_limit(&area, 1600, 1200, Some((1920, 1080))), (1440, 1080));
    }

    #[test]
    fn window_limit_requires_two_positive_dimensions() {
        assert_eq!(parse_window_limit("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_window_limit(" 1920 X 1080 "), Some((1920, 1080)));
        for bad in [
            "",
            "1920",
            "0x1080",
            "1920x0",
            "-1x1080",
            "1920x-1",
            "1920x1080x2",
            "2147483648x1080",
        ] {
            assert_eq!(parse_window_limit(bad), None, "{bad}");
        }
    }

    #[test]
    fn hooked_windows_still_reach_the_title_procedure() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("before"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let mut text = [0u16; 16];
        // SAFETY: our window; the buffer holds 16 characters.
        unsafe {
            wm::SetWindowTextW(hwnd, w!("after"));
            let n = wm::GetWindowTextW(hwnd, text.as_mut_ptr(), 16);
            assert_eq!(String::from_utf16_lossy(&text[..n as usize]), "after");
            assert!(!wm::GetPropW(hwnd, TITLE_PROC).is_null());
            wm::DestroyWindow(hwnd);
        }
    }

    thread_local! {
        /// The system commands `recording` received, low four bits cleared.
        static COMMANDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Stands in for a title's procedure: notes system commands and acts
    /// on none of them (no menu loop, no minimising).
    extern "system" fn recording(
        hwnd: HWND,
        message: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if message == wm::WM_SYSCOMMAND {
            COMMANDS.with(|c| c.borrow_mut().push(wparam & 0xFFF0));
            return 0;
        }
        // SAFETY: the system's default procedure, called as the system would.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    #[test]
    fn the_keyboard_menu_never_reaches_the_title() {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("menu"),
            0,
            0,
            0,
            10,
            10,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is
        // handled before SendMessageW returns. `recording` stands in for the
        // title's procedure and the original is put back before the window
        // is destroyed.
        unsafe {
            let title = wm::GetPropW(hwnd, TITLE_PROC);
            wm::SetPropW(hwnd, TITLE_PROC, recording as *const () as *mut c_void);
            let command = |c: u32, key: u8| {
                wm::SendMessageW(hwnd, wm::WM_SYSCOMMAND, c as usize, LPARAM::from(key))
            };
            command(wm::SC_KEYMENU, 0); // Alt or F10
            command(wm::SC_KEYMENU, b' '); // Alt+Space
            command(wm::SC_KEYMENU | 1, 0); // the low bits are the system's
            command(wm::SC_MINIMIZE, 0);
            wm::SetPropW(hwnd, TITLE_PROC, title);
            wm::DestroyWindow(hwnd);
        }
        let seen = COMMANDS.with(|c| c.borrow().clone());
        assert_eq!(seen, [wm::SC_MINIMIZE as usize]);
    }

    /// The borderless tests share [`WINDOWED`] and the monitor: one at a time.
    static BORDERLESS: Mutex<()> = Mutex::new(());

    /// Alt+Enter takes a framed window borderless over its monitor and back to its frame and place; a held key's
    /// repeats and a plain Enter do not switch it.
    #[test]
    fn alt_enter_switches_borderless_and_back() {
        let _one = BORDERLESS.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("borderless"),
            wm::WS_OVERLAPPEDWINDOW,
            20,
            30,
            320,
            200,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        let alt_down = 1 << 29;
        let held = alt_down | 1 << 30;
        // SAFETY: our window, owned by this thread, so each message is handled before SendMessageW returns.
        unsafe {
            let style = || wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            let rect = || {
                let mut r = RECT::default();
                wm::GetWindowRect(hwnd, &mut r);
                (r.left, r.top, r.right, r.bottom)
            };
            let before = rect();
            assert_ne!(style() & wm::WS_CAPTION, 0);
            let send = |message: u32, key: usize, lparam: isize| wm::SendMessageW(hwnd, message, key, lparam);
            send(wm::WM_KEYDOWN, 0x0D, 0);
            assert_ne!(style() & wm::WS_CAPTION, 0, "Enter alone");
            send(wm::WM_SYSKEYDOWN, 0x0D, alt_down);
            assert_eq!(style() & (wm::WS_CAPTION | wm::WS_THICKFRAME), 0);
            assert_ne!(style() & wm::WS_POPUP, 0);
            let screen = monitor_of(hwnd).unwrap();
            assert_eq!(rect(), (screen.left, screen.top, screen.right, screen.bottom));
            send(wm::WM_SYSKEYDOWN, 0x0D, held);
            assert_ne!(style() & wm::WS_POPUP, 0, "a repeat of the held key");
            send(wm::WM_SYSKEYDOWN, 0x0D, alt_down);
            assert_ne!(style() & wm::WS_CAPTION, 0);
            assert_eq!(style() & wm::WS_POPUP, 0);
            assert_eq!(rect(), before);
            wm::DestroyWindow(hwnd);
        }
    }

    /// A window made borderless before it was first shown (`LEONIDA_FULLSCREEN=1`) stays shown when Alt+Enter
    /// gives it its frame back.
    #[test]
    fn borderless_from_the_start_stays_shown_when_framed_again() {
        let _one = BORDERLESS.lock().unwrap_or_else(|e| e.into_inner());
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("borderless from the start"),
            wm::WS_OVERLAPPEDWINDOW,
            20,
            30,
            320,
            200,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        // SAFETY: our window, owned by this thread, so each message is handled before SendMessageW returns.
        unsafe {
            assert!(set_borderless(hwnd, true));
            wm::ShowWindow(hwnd, wm::SW_SHOWNOACTIVATE);
            assert_ne!(wm::IsWindowVisible(hwnd), 0);
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            let style = wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32;
            assert_ne!(style & wm::WS_CAPTION, 0);
            assert_ne!(wm::IsWindowVisible(hwnd), 0, "hidden again by the style it had before it was shown");
            wm::DestroyWindow(hwnd);
        }
    }

    /// A framed window of the class STATIC at `(x, y)`, made through the hooked `CreateWindowExW`.
    fn framed(x: i32, y: i32) -> HWND {
        let null = std::ptr::null_mut();
        let hwnd = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("borderless"),
            wm::WS_OVERLAPPEDWINDOW,
            x,
            y,
            320,
            200,
            null,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!hwnd.is_null());
        hwnd
    }

    fn rect_of(hwnd: HWND) -> (i32, i32, i32, i32) {
        let mut r = RECT::default();
        // SAFETY: a plain query of our window.
        unsafe { wm::GetWindowRect(hwnd, &mut r) };
        (r.left, r.top, r.right, r.bottom)
    }

    /// Two windows switched in the order A, B, B, A each come back to their own frame and place.
    #[test]
    fn two_windows_keep_their_own_places() {
        let _one = BORDERLESS.lock().unwrap_or_else(|e| e.into_inner());
        let (a, b) = (framed(30, 40), framed(90, 120));
        let (was_a, was_b) = (rect_of(a), rect_of(b));
        assert_ne!(was_a, was_b);
        // SAFETY: our windows, owned by this thread, so each message is handled before SendMessageW returns.
        unsafe {
            for hwnd in [a, b, b, a] {
                wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            }
            for (hwnd, was) in [(a, was_a), (b, was_b)] {
                assert_eq!(rect_of(hwnd), was);
                assert_ne!(wm::GetWindowLongW(hwnd, wm::GWL_STYLE) as u32 & wm::WS_CAPTION, 0);
                assert!(!is_borderless(hwnd));
            }
            wm::DestroyWindow(a);
            wm::DestroyWindow(b);
        }
    }

    /// Alt+Enter leaves a child window as it was: its place, its style and the key itself, which goes on to it.
    #[test]
    fn a_child_window_is_left_alone() {
        let _one = BORDERLESS.lock().unwrap_or_else(|e| e.into_inner());
        let parent = framed(30, 40);
        let null = std::ptr::null_mut();
        let child = CreateWindowExW(
            0,
            w!("STATIC"),
            w!("child"),
            wm::WS_CHILD | wm::WS_BORDER,
            20,
            30,
            160,
            100,
            parent,
            null,
            null,
            std::ptr::null(),
        );
        assert!(!child.is_null());
        // SAFETY: our windows, owned by this thread, so each message is handled before SendMessageW returns.
        unsafe {
            let (rect, style) = (rect_of(child), wm::GetWindowLongW(child, wm::GWL_STYLE));
            wm::SendMessageW(child, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            assert_eq!(rect_of(child), rect);
            assert_eq!(wm::GetWindowLongW(child, wm::GWL_STYLE), style);
            assert!(!is_borderless(child));
            assert!(!set_borderless(child, true));
            wm::DestroyWindow(parent);
        }
    }

    /// How many WM_SYSKEYDOWN messages reached [`counting`].
    static SYSKEYS: AtomicUsize = AtomicUsize::new(0);

    /// A title procedure that counts the WM_SYSKEYDOWN messages it is given.
    extern "system" fn counting(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if message == wm::WM_SYSKEYDOWN {
            SYSKEYS.fetch_add(1, Ordering::SeqCst);
        }
        // SAFETY: the default procedure, for a window of this thread.
        unsafe { wm::DefWindowProcW(hwnd, message, wparam, lparam) }
    }

    /// Neither Alt+Enter nor the repeats of the held key reach the title's own procedure.
    #[test]
    fn a_held_alt_enter_does_not_reach_the_title() {
        let _one = BORDERLESS.lock().unwrap_or_else(|e| e.into_inner());
        let hwnd = framed(30, 40);
        // SAFETY: our window, owned by this thread; the title's procedure `hook` stored is swapped for `counting`.
        unsafe {
            wm::SetPropW(hwnd, TITLE_PROC, counting as *const () as *mut c_void);
            SYSKEYS.store(0, Ordering::SeqCst);
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29);
            for _ in 0..3 {
                wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x0D, 1 << 29 | 1 << 30);
            }
            assert_eq!(SYSKEYS.load(Ordering::SeqCst), 0);
            assert!(is_borderless(hwnd), "the repeats do not switch it back");
            wm::SendMessageW(hwnd, wm::WM_SYSKEYDOWN, 0x41, 1 << 29);
            assert_eq!(SYSKEYS.load(Ordering::SeqCst), 1, "another Alt key still goes on");
            wm::DestroyWindow(hwnd);
            assert!(!is_borderless(hwnd), "forgotten with the window");
        }
    }
}

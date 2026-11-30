//! The figures at each look of the panel's thread, and what it keeps between
//! looks to tell what is still at work: an upscale call or a stage of the
//! ray-tracing structure builder seen within [`text::HOLD`] still counts, so
//! that one quiet half second (a load, a pause, a long frame) does not flip
//! a row.

use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

use super::text::{self, Cost, Facts, Fg};
use super::{Mode, Size, state};

/// A count and when it last grew.
#[derive(Default)]
pub(super) struct Seen {
    count: u64,
    grew: Option<Instant>,
}

impl Seen {
    /// The count is `count` at `now`: how long since it last grew (never: `None`).
    pub(super) fn since(&mut self, count: u64, now: Instant) -> Option<Duration> {
        if count != self.count {
            (self.count, self.grew) = (count, Some(now));
        }
        self.grew.map(|t| now - t)
    }
}

/// What the panel's thread keeps between looks.
#[derive(Default)]
pub(super) struct Watch {
    upscales: Seen,
    built: Seen,
}

impl Watch {
    pub(super) fn new() -> Watch {
        Watch::default()
    }

    /// The figures now, for `mode` drawn with `dots`, the panel costing `cost`.
    pub(super) fn facts(&mut self, mode: Mode, cost: Cost, dots: (u32, u32)) -> Facts {
        let now = Instant::now();
        let (calls, how, render) = state::last_upscale();
        let scaler = text::scaler(text::recent(self.upscales.since(calls, now)), how);
        let (picture, _, _, window) = state::shown();
        Facts {
            mode,
            fps_tenths: super::super::METER_FPS_TENTHS.load(Relaxed),
            fg: fg_of(
                crate::fg::active(),
                crate::fsr::live_swap_chain(),
                crate::fg::shown_per_frame(),
            ),
            ray_tracing: text::recent(self.built.since(state::built(), now)),
            scaler,
            render: text::render_step(scaler, render, render_scale(), picture),
            output: picture,
            window: client(window),
            cost,
            dots,
        }
    }
}

/// Frame generation with Streamline's swap chain having the presents or not,
/// FidelityFX's (FSR 3) or not, and `shown` frames shown per frame rendered
/// (`crate::fg::shown_per_frame`, which the `FPS:` line multiplies by too).
pub(super) fn fg_of(streamline: bool, fsr: bool, shown: u32) -> Fg {
    Fg {
        presenting: streamline || fsr,
        shown,
    }
}

/// The render scale asked for, as the loader reads it (read once: it is applied
/// at the start).
fn render_scale() -> Option<f32> {
    static SCALE: OnceLock<Option<f32>> = OnceLock::new();
    *SCALE.get_or_init(|| text::scale_of(std::env::var("LEONIDA_RENDER_SCALE").ok().as_deref()))
}

/// The window's client area in pixels ((0, 0) for none or a minimised one).
///
/// The process is not aware of the screen's scale: `GetClientRect` asked on
/// one of its threads gives a size brought to 96 dots an inch (at 150%, two
/// thirds of the pixels). Asked with this thread per-monitor aware for the
/// call alone (`SetThreadDpiAwarenessContext`: this thread's own, put back
/// right after), it gives the window's pixels; the process's awareness, the
/// title's, is never changed. (Windows 10 has the call from 1607 on; the
/// layer needs 2004 or later, for shader model 6.6 through the Agility SDK.)
/// Where it is refused: the size as the thread is.
fn client(window: usize) -> Size {
    if window == 0 {
        return (0, 0);
    }
    pixels(per_monitor_aware(|| client_rect(window)), || {
        client_rect(window)
    })
}

/// The size asked per-monitor aware when it was (and the window had one),
/// else the one asked as the thread is.
fn pixels(aware: Option<Size>, plain: impl FnOnce() -> Size) -> Size {
    aware.filter(|s| *s != (0, 0)).unwrap_or_else(plain)
}

/// `f` with this thread per-monitor aware, its awareness put back after
/// (none: it could not be made so).
fn per_monitor_aware<T>(f: impl FnOnce() -> T) -> Option<T> {
    use windows::Win32::UI::HiDpi::{
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext,
    };
    // SAFETY: a context the system defines; this thread's own awareness.
    let before =
        unsafe { SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
    if before.0.is_null() {
        return None;
    }
    let out = f();
    // SAFETY: the context it had.
    unsafe { SetThreadDpiAwarenessContext(before) };
    Some(out)
}

/// `GetClientRect` as this thread is.
fn client_rect(window: usize) -> Size {
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    let mut rect = RECT::default();
    // SAFETY: a plain query with room for the answer; a window gone fails.
    match unsafe { GetClientRect(HWND(window as *mut _), &mut rect) } {
        Ok(()) => (
            (rect.right - rect.left).max(0) as u32,
            (rect.bottom - rect.top).max(0) as u32,
        ),
        Err(_) => (0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count that grew within the hold still counts; quiet for the hold, gone.
    #[test]
    fn a_count_that_grew_lately_still_holds() {
        let start = Instant::now();
        let mut seen = Seen::default();
        assert_eq!(seen.since(0, start), None, "never grew");
        assert_eq!(seen.since(3, start), Some(Duration::ZERO));
        let later = start + Duration::from_secs(1);
        assert!(text::recent(seen.since(3, later)));
        assert!(!text::recent(seen.since(3, start + text::HOLD)));
        assert_eq!(seen.since(4, start + text::HOLD), Some(Duration::ZERO));
    }

    /// The size asked per-monitor aware is the window's; none, or nothing
    /// there: the size as the thread is.
    #[test]
    fn the_windows_size_is_in_pixels_or_as_the_thread_is() {
        assert_eq!(pixels(Some((1920, 1080)), || (1280, 720)), (1920, 1080));
        assert_eq!(pixels(None, || (1280, 720)), (1280, 720));
        assert_eq!(pixels(Some((0, 0)), || (1280, 720)), (1280, 720));
        assert_eq!(client(0), (0, 0));
    }

    /// The frames shown a frame are `crate::fg::shown_per_frame`'s, as the
    /// `FPS:` line's; a generator's swap chain is presenting with Streamline's
    /// or FidelityFX's (FSR 3) alone.
    #[test]
    fn frame_generation_is_streamlines_or_fsr_3s() {
        let fsr = fg_of(false, true, 2);
        assert_eq!((fsr.presenting, fsr.shown), (true, 2));
        assert!(fg_of(false, true, 1).presenting, "FSR 3's swap chain, idle");
        assert!(fg_of(true, false, 1).presenting);
        assert!(!fg_of(false, false, 1).presenting);
    }
}

//! LOCAL (11/26): DLSS Frame Generation through NVIDIA Streamline (manual hooking).
//!
//! `LEONIDA_FRAME_GEN=2|3|4` (frames shown per rendered one; unset or 1: off) with the SDK's
//! signed DLLs in `LEONIDA_STREAMLINE_DIR` (sl.interposer, sl.common, sl.dlss_g, sl.reflex,
//! sl.pcl, nvngx_dlssg). NVIDIA's licence: for own use only, never pushed.
//!
//! - [`start`] (from the presenter, before its swap chain): `slInit`, `slSetD3DDevice`, Reflex
//!   low latency, and the factory upgraded to Streamline's proxy, so that the swap chain made
//!   from it is the proxy that generates frames at `Present`.
//! - [`tag`] (from the DLSS upscale, `crate::dlss::record`, or [`tag_plain`] from a stretched one):
//!   the frame's constants and its depth and motion vectors (handed over at the present,
//!   `eValidUntilPresent`). Both come from the title's FidelityFX dispatch, so frames are generated
//!   where the title upscales through it: Series S, and Series X with `LEONIDA_FSR_UPSCALER=1`
//!   (leonida-loader's `hooks.rs`). The title's own temporal upscaler hands nothing over: with it
//!   no frame is tagged and none is generated.
//! - [`present_start`] / [`present_end`] around the proxy's `Present`.
//! - [`before_target_draw`] (from `crate::draw`; `LEONIDA_FG_HUDLESS`, on, `0` off): the picture without the
//!   interface. On Series X the title presents one plane with its interface drawn into it; just before the draw
//!   that lays the interface on, the plane is copied into a texture of ours, and the present after the list's
//!   submission tags that copy `kBufferTypeHUDLessColor`, so that the interface no longer ghosts and smears in
//!   the generated frames ("The picture without the interface" below). Ported from trustno1-coder/VIctory-NVIDIA
//!   (GPL-3.0-or-later; its `streamline.rs`: `INTERFACE_COMPOSITE`, `before_target_draw`, `hudless_for`).
//! - With `LEONIDA_FG_MARKERS=1`, Reflex's frames at the title's own events ([`frame_begins`],
//!   [`title_submits`], [`title_presents`]): its sleep where the title begins a frame, not after
//!   our present on the submitting thread (see "Reflex frames" below).
//!
//! The title gives no camera matrices: they are made from a 60 degree field of view, the
//! upscale's near/far and the render size, the camera standing still (its motion is in the
//! motion vectors). Frame indices are the presents so far (with `LEONIDA_FG_MARKERS=1`: the
//! Reflex frame the title's present took): the upscale of a frame is recorded before its present.

use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::IDXGIFactory2;
use windows::core::Interface;

use crate::streamline as sl;

/// Frames to generate per rendered frame (1 = 2x .. 5 = 6x), 0: off, as `LEONIDA_FRAME_GEN`
/// says now (the F1 menu changes it while running).
fn wanted_now() -> u32 {
    // Leonida: by turns, for what generation costs a rendered frame (`LEONIDA_AB=<s>,LEONIDA_FG_TURNS`, diagnostics
    // builds): off in the phases the switch is off, as the F1 menu turns it off (its resources kept). Only here: the
    // start ([`wanted`]) goes by the setting alone, or a first phase with the switch off would leave Streamline unstarted
    // for the whole run (run d236).
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("LEONIDA_FG_TURNS") == Some(false) {
        return 0;
    }
    asked_now()
}

/// What `LEONIDA_FRAME_GEN` asks for now (1 = 2x .. 5 = 6x, 0: off).
fn asked_now() -> u32 {
    std::env::var("LEONIDA_FRAME_GEN").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(0, |n| n.clamp(1, 6) - 1)
}

/// [`asked_now`] at the start: whether Streamline is started at all (its proxy swap chain is
/// made once; with it, the amount and off/on change while running).
pub(crate) fn wanted() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        let n = asked_now();
        // Not together with the ray-tracing structure builder: each runs at about 15 frames a
        // second alone and the two at 0.1 (11/26 r_rtE/F/G: from the moment Streamline has its
        // first constants in the world, recording takes seconds a frame; Reflex off and no
        // generated frames change nothing). `LEONIDA_FG_WITH_RT=1` starts it anyway.
        let rt = std::env::var_os("LEONIDA_BVH_BUILDER").is_some_and(|v| v == "1");
        let forced = std::env::var_os("LEONIDA_FG_WITH_RT").is_some_and(|v| v == "1");
        if n > 0 && rt && !forced {
            tracing::warn!("frame generation: not started with ray tracing on (together they run at 0.1 frames a second); LEONIDA_FG_WITH_RT=1 starts it anyway");
            return 0;
        }
        n
    })
}

/// `LEONIDA_FG_LIMIT_FPS=<n>`: Reflex holds the frames **shown** to n a second (its frame
/// limit, `frameLimitUs`), so that they come evenly; unset or 0: no limit, as before. With
/// generation on, the limit counts the made frames too: n = 28 holds rendered frames to 14 a
/// second, 71.4 ms apart (measured: 15 gave rendered frames 133.3 ms apart, 14 gave 142.9).
///
/// Frame generation puts one made frame between two rendered ones, halfway in time. Without
/// a limit nothing paces the title: a frame that overruns its tick ends the frame wait at
/// once, and here (Series X, 1080 lines, RTX 4060 Ti) rendered frames came 60-90 ms apart,
/// so the frames shown were uneven too (the owner: "very non smooth"). A limit a little
/// under the usual rate makes most rendered frames come at the same interval; only frames
/// slower than it still come late. After the pacing notes of Leandroazc/Azc-Low-End
/// (`streamline/reflex.rs`, GPL-3.0), whose projects all left the limit at 0.
fn limit_us() -> u32 {
    let value = std::env::var("LEONIDA_FG_LIMIT_FPS").ok();
    let fps = value.as_deref().and_then(|v| v.trim().parse::<f64>().ok());
    if let Some(v) = value.as_deref()
        && fps.is_none()
        && !v.trim().is_empty()
        && !v.trim().eq_ignore_ascii_case("auto")
    {
        tracing::warn!(value = v, "frame generation: LEONIDA_FG_LIMIT_FPS is neither a number nor auto; no frame limit");
    }
    limit_us_for(fps.unwrap_or(0.0))
}

/// [`limit_us`] for `fps` rendered frames a second (0 or less, or not a number: no limit).
fn limit_us_for(fps: f64) -> u32 {
    if fps.is_finite() && fps > 0.0 { (1_000_000.0 / fps.clamp(1.0, 1000.0)).round() as u32 } else { 0 }
}

#[cfg(test)]
mod limit_tests {
    use super::limit_us_for;

    #[test]
    fn a_frame_limit_is_microseconds_per_rendered_frame() {
        assert_eq!(limit_us_for(0.0), 0);
        assert_eq!(limit_us_for(-3.0), 0);
        assert_eq!(limit_us_for(f64::NAN), 0);
        assert_eq!(limit_us_for(15.0), 66_667);
        assert_eq!(limit_us_for(14.0), 71_429);
        assert_eq!(limit_us_for(0.5), 1_000_000);
    }
}

/// Whether the limit follows the rate this machine renders at ([`Follow`]): by default whenever frames are
/// generated (`LEONIDA_FG_LIMIT_FPS` unset or `auto`), however generation was turned on (the launcher, `-FrameGen`,
/// the F1 menu); a number fixes the frames shown a second instead, and `0` is no limit, as before. The fixed 28 of
/// the launcher (2026-11-28) was measured where the title rendered 14 to 15 frames a second (Series X, 1080 lines,
/// RTX 4060 Ti); where it renders 25 (Series S, RTX 4070 Laptop) it held the rendered frames to 14, below what the
/// card made without generation.
fn limit_follows() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LEONIDA_FG_LIMIT_FPS") {
        Ok(v) => v.trim().is_empty() || v.trim().eq_ignore_ascii_case("auto"),
        Err(_) => true,
    })
}

/// The followed limit's rules ([`Follow::next`]): the frames are held a little under their usual rate (their
/// median interval over a window times `HEADROOM`), as the fixed limit was, so that most come at the same
/// interval. While they all come at the limit the machine may be able to go faster, which the frames alone
/// cannot tell: after `PROBE_AFTER` such windows in a row the limit is tried `PROBE` faster; if the frames then
/// come later than it, it goes back to the rate they came at and is not tried faster for `BACKOFF` windows.
/// Changes under `KEEP` are left out, so that the pacing does not move for noise.
mod follow_rules {
    pub(super) const HEADROOM: f64 = 1.06;
    pub(super) const AT_LIMIT: f64 = 1.03;
    /// The first faster try: 5 % shorter. Each try that held doubles the next one, up to `PROBE_MOST`, and it
    /// comes one window later instead of `PROBE_AFTER`: a limit left low by a load's dip climbs back in seconds
    /// (from 10 to 26 rendered frames a second in 8 windows) instead of more than a minute (RTX 5070, #3062).
    pub(super) const PROBE_STEP: f64 = 0.05;
    pub(super) const PROBE_MOST: f64 = 0.4;
    /// Larger tries only while the limit is this much slower than the fastest rate the frames settled at
    /// before (`Follow::best`): near it they stay at `PROBE_STEP`. Without this, in a steady scene each round of
    /// tries overshot by up to 40 % and the limit swung between about 15 and 28 rendered frames a second every
    /// ~20 s (RTX 4070 Laptop, 2026-12-02).
    pub(super) const FAR_FROM_BEST: f64 = 1.15;
    /// `best` leaves out windows that settle this near the fastest bound (menus and loading screens render at
    /// the 60 fps clamp), and rises by `BEST_RISE` of the way to a slower settle each time, so that one fast
    /// stretch does not keep the large tries on for the rest of the session (Kal0s-design's review of #3062).
    pub(super) const BEST_FLOOR: f64 = 1.2;
    pub(super) const BEST_RISE: f64 = 0.125;
    pub(super) const PROBE_AFTER: u32 = 3;
    pub(super) const BACKOFF: u32 = 10;
    pub(super) const KEEP: f64 = 0.03;
    /// Rendered frames no faster than 60 a second, no slower than 10.
    pub(super) const FASTEST_US: u32 = 16_667;
    pub(super) const SLOWEST_US: u32 = 100_000;
    /// A window: this long, and at least `WINDOW_FRAMES` rendered frames.
    pub(super) const WINDOW: std::time::Duration = std::time::Duration::from_secs(2);
    pub(super) const WINDOW_FRAMES: usize = 20;
}

/// The followed limit ([`limit_follows`]), in microseconds between rendered frames (0: none yet), and what
/// its rules keep from one window to the next. Only the presenter changes it (under [`State`]'s lock).
#[derive(Default)]
struct Follow {
    limit: u32,
    /// Windows in a row whose frames came at the limit.
    at_limit: u32,
    /// Windows left before the limit is tried faster again.
    hold: u32,
    /// The last change tried the limit faster.
    probed: bool,
    /// Faster tries in a row that held: the next one is `PROBE_STEP` doubled that many times.
    climb: u32,
    /// The shortest interval the limit settled at so far (0: none yet).
    best: u32,
    /// Frames shown per rendered one when the limit was last given to Reflex.
    sent_shown: u32,
    last: Option<std::time::Instant>,
    from: Option<std::time::Instant>,
    gaps: Vec<u32>,
}

impl Follow {
    /// A rendered frame presented at `now`: at the end of a window, the limit for the next one when it changes.
    fn present(&mut self, now: std::time::Instant) -> Option<u32> {
        use follow_rules::*;
        if let Some(last) = self.last.replace(now) {
            self.gaps.push(now.duration_since(last).as_micros().min(u128::from(u32::MAX)) as u32);
        }
        let from = *self.from.get_or_insert(now);
        if now.duration_since(from) < WINDOW || self.gaps.len() < WINDOW_FRAMES {
            return None;
        }
        self.from = Some(now);
        let mut gaps = std::mem::take(&mut self.gaps);
        gaps.sort_unstable();
        let median = gaps[gaps.len() / 2];
        let before = self.limit;
        self.next(median);
        (self.limit != before).then_some(self.limit)
    }

    /// The rules, for a window whose rendered frames came `median` microseconds apart.
    fn next(&mut self, median: u32) {
        use follow_rules::*;
        let clamp = |us: f64| (us.round() as u32).clamp(FASTEST_US, SLOWEST_US);
        let settle = clamp(f64::from(median) * HEADROOM);
        let far = self.best != 0 && f64::from(self.limit) > f64::from(self.best) * FAR_FROM_BEST;
        let mut new = self.limit;
        if self.limit == 0 {
            new = settle;
            (self.at_limit, self.probed) = (0, false);
        } else if f64::from(median) <= f64::from(self.limit) * AT_LIMIT {
            // The frames kept up with the limit (a faster try that held stays, and the next one is larger and
            // sooner).
            let held = self.probed;
            if held && far {
                self.climb += 1;
            } else if !far {
                self.climb = 0;
            }
            self.probed = false;
            self.at_limit += 1;
            self.hold = self.hold.saturating_sub(1);
            let after = if held && far { 1 } else { PROBE_AFTER };
            if self.at_limit >= after && self.hold == 0 {
                let step = (PROBE_STEP * f64::from(1u32 << self.climb.min(8))).min(PROBE_MOST);
                new = clamp(f64::from(self.limit) * (1.0 - step));
                (self.at_limit, self.probed) = (0, true);
            }
        } else {
            // Slower than the limit: back to the rate they came at; a faster try that failed waits.
            if self.probed {
                self.hold = BACKOFF;
            }
            new = settle;
            (self.at_limit, self.probed, self.climb) = (0, false, 0);
        }
        if new == settle && f64::from(settle) > f64::from(FASTEST_US) * BEST_FLOOR {
            if self.best == 0 || settle < self.best {
                self.best = settle;
            } else {
                self.best += ((f64::from(settle - self.best)) * BEST_RISE).round() as u32;
            }
        }
        let moved = (f64::from(new) - f64::from(self.limit)).abs();
        if self.limit == 0 || moved > f64::from(self.limit) * KEEP {
            self.limit = new;
        }
    }
}

#[cfg(test)]
mod follow_tests {
    use super::{follow_rules::*, Follow};

    #[test]
    fn the_first_window_holds_frames_a_little_under_their_rate() {
        let mut f = Follow::default();
        f.next(40_000);
        assert_eq!(f.limit, 42_400);
    }

    #[test]
    fn frames_at_the_limit_try_faster_and_keep_it_when_they_keep_up() {
        let mut f = Follow::default();
        f.next(40_000);
        for _ in 0..PROBE_AFTER - 1 {
            f.next(42_400);
            assert_eq!(f.limit, 42_400);
        }
        f.next(42_400);
        assert_eq!(f.limit, 40_280);
        // It held, near the best rate the frames settled at: the next try is again 5 %, after PROBE_AFTER windows.
        for _ in 0..PROBE_AFTER - 1 {
            f.next(40_280);
            assert_eq!(f.limit, 40_280);
        }
        f.next(40_280);
        assert_eq!(f.limit, 38_266);
    }

    #[test]
    fn menu_windows_near_the_clamp_do_not_set_the_best_and_it_rises_back() {
        let mut f = Follow::default();
        // Menus at about 58 fps: settles near the clamp are left out of `best`.
        f.next(17_000);
        assert_eq!(f.best, 0);
        // The world at 38 ms: the first settle there sets it.
        f.next(38_000);
        assert_eq!(f.best, 40_280);
        // A heavier stretch later: `best` rises an eighth of the way each settle, not at once.
        let mut g = Follow { limit: 40_280, best: 30_000, ..Follow::default() };
        g.next(50_000);
        assert_eq!(g.limit, 53_000);
        assert_eq!(g.best, 30_000 + 2_875);
    }

    #[test]
    fn a_limit_left_low_by_a_load_climbs_back_in_a_few_windows() {
        // A load's dip left the limit at the slowest; the frames had settled at 40 ms before it, and the machine
        // now renders 38 ms apart.
        let mut f = Follow { limit: SLOWEST_US, best: 40_000, ..Follow::default() };
        let mut windows = 0;
        while f.limit > 45_000 && windows < 40 {
            // Frames come at the limit while it is slower than the machine, else at 38 ms.
            let median = f.limit.max(38_000);
            f.next(median);
            windows += 1;
        }
        assert!(windows <= 10, "{windows} windows to climb back");
        // Back near the best rate: no more large tries, the limit stays a little under the machine's rate.
        f.next(38_000);
        f.next(38_000);
        assert_eq!(f.limit, 41_040);
        assert!(!f.probed);
    }

    #[test]
    fn a_faster_try_that_fails_goes_back_and_waits() {
        let mut f = Follow::default();
        f.next(40_000);
        for _ in 0..PROBE_AFTER {
            f.next(42_400);
        }
        assert_eq!(f.limit, 40_280);
        // The machine cannot: frames come 42 ms apart, later than the tried limit.
        f.next(42_000);
        assert_eq!(f.limit, 44_520);
        assert_eq!(f.hold, BACKOFF);
        for _ in 0..BACKOFF - 1 {
            f.next(44_520);
            assert_eq!(f.limit, 44_520);
        }
    }

    #[test]
    fn small_moves_are_left_out_and_the_bounds_hold() {
        let mut f = Follow::default();
        f.next(40_000);
        f.next(43_000);
        assert_eq!(f.limit, 42_400, "within 3 % of the limit: frames at it, kept");
        let mut fast = Follow::default();
        fast.next(5_000);
        assert_eq!(fast.limit, FASTEST_US);
        let mut slow = Follow::default();
        slow.next(500_000);
        assert_eq!(slow.limit, SLOWEST_US);
    }

    #[test]
    fn a_window_needs_its_time_and_its_frames() {
        let mut f = Follow::default();
        let t0 = std::time::Instant::now();
        let ms = std::time::Duration::from_millis;
        assert_eq!(f.present(t0), None);
        // 19 frames over 2.5 s: not yet (too few frames).
        for i in 1..20 {
            assert_eq!(f.present(t0 + ms(i * 130)), None);
        }
        // The 20th gap closes the window: 130 ms apart, held at 137.8 ms.
        assert_eq!(f.present(t0 + ms(20 * 130)), Some(100_000), "slower than 10 a second: the bound");
    }
}

/// `LEONIDA_FG_REFLEX=0`: Reflex left off and its sleep not taken (to tell its cost from the rest).
fn reflex_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_FG_REFLEX").is_none_or(|v| v != "0"))
}

/// Streamline, and what only the presenter reads and changes (behind its own lock): the title's
/// threads call Streamline (`Sl` is `Sync`) for their markers without waiting for the presenter.
struct Fg {
    sl: sl::Sl,
    state: Mutex<State>,
}

struct State {
    /// Frames to generate as last given to DLSS-G (0: turned off); none before the first present.
    set: Option<u32>,
    /// The most frames this card generates per rendered one, as DLSS-G says; 0: not asked yet.
    most: u32,
    told: u32,
    /// The followed frame limit (`LEONIDA_FG_LIMIT_FPS=auto`).
    follow: Follow,
    /// Whether a mapped present has already resolved live host copies for both depth and motion vectors.
    had_inputs: bool,
}

static STATE: OnceLock<Option<Fg>> = OnceLock::new();
/// Presents so far (the host's): the index of the frame being made without `LEONIDA_FG_MARKERS`.
static FRAME: AtomicU32 = AtomicU32::new(1);
/// A frame was tagged since the last present.
static TAGGED: AtomicBool = AtomicBool::new(false);

const VIEWPORT: sl::ViewportHandle = sl::ViewportHandle::new(0);

fn state() -> Option<&'static Fg> {
    STATE.get().and_then(|s| s.as_ref())
}

/// `LEONIDA_FG_MARKERS=1`: Reflex's sleep and markers at the title's events ("Reflex frames"
/// below); unset or `0`: all markers at the host's present and the sleep after it, as before.
/// Off by default: with it Reflex's simulation starts come exactly 71.4 ms apart (median and p90,
/// its limit at 28 shown a second), but the frames handed over to be shown came no more evenly
/// than without (Series X, 1080 lines, RTX 4060 Ti, 2026-11-28, the change from one host present
/// interval to the next: 11.5 ms against 13.5 with that limit, 10.1 against 11.1 without one, and
/// with `crate::smooth` holding presents 7.8 against 7.6 and 7.2 against 7.7; a phase's figure
/// varies by about 1-3 ms): our submitting thread's uneven work still reaches the screen.
fn markers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_FG_MARKERS").is_some_and(|v| v == "1"))
}

// ---- Reflex frames ------------------------------------------------------------------------------
//
// Reflex paces the thread that sleeps in `slReflexSleep`, and measures a frame from its
// SimulationStart to its PresentEnd. Before `LEONIDA_FG_MARKERS` every marker was sent at the
// host's present and the sleep taken after it, on our submitting thread: Reflex paced that thread,
// not the title, and its frame limit (`LEONIDA_FG_LIMIT_FPS`) held our presents back while the
// title went on at its own uneven pace. With it, a Reflex frame follows the title:
// - [`frame_begins`], the title's frame-start wait (`crate::frame::wait`, after our tick): a new
//   Reflex frame, its sleep (on the title's thread, under no lock of ours), then SimulationStart.
//   The title polls that wait and begins two or three frames per shown one in cutscenes, so a
//   wait opens a frame only once the open one has had its first submission; others do nothing.
// - [`title_submits`], the title's first submission to a direct queue after that: SimulationEnd
//   and RenderSubmitStart (found atomically: the title submits from several threads).
// - [`title_presents`], the title's present: the newest frame that has submitted is the one it
//   shows; the present's number is kept with that frame's index for the presenter.
// - [`present_start`] / [`present_end`] on the presenting thread, later: RenderSubmitEnd, the
//   constants and tags, PresentStart, and PresentEnd, all with that index, so that everything
//   of one frame shares one token.
// Tokens are made and read one at a time ([`MARK`]): the guide (2.10) calls
// `slGetNewFrameToken` not thread safe and a token made on one thread could be made over by
// another's before it is read. The sleep's token is made under the lock and the lock let go
// before the sleep. After Leandroazc/Azc-Low-End (`streamline/reflex.rs` `Frames`,
// `streamline.rs` `frame_begins` / `title_submits` / `title_presents` / `reflex_sleep`, GPL-3.0),
// without its readings of the pad: here the frame-start wait alone opens frames.

/// The token lock: token creation and the calls that read a token (markers, constants, tags).
/// Never held across Reflex's sleep or the proxy's `Present`.
static MARK: Mutex<()> = Mutex::new(());
/// The newest Reflex frame opened (0: none yet).
static OPEN: AtomicU32 = AtomicU32::new(0);
/// The newest Reflex frame whose sleep has returned (its simulation started).
static STARTED: AtomicU32 = AtomicU32::new(0);
/// The newest Reflex frame that had its first submission.
static SUBMITTED: AtomicU32 = AtomicU32::new(0);
/// The Reflex frame the title's last present took.
static PRESENTED: AtomicU32 = AtomicU32::new(0);
/// Per title present (its number modulo the length): the number's low 32 bits above the Reflex
/// frame's index, for the presenter, which presents a few frames behind the title.
static BY_PRESENT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// A sleep took longer than [`SLEEP_TOO_LONG_US`]: none is asked for again this run.
static SLEEP_OFF: AtomicBool = AtomicBool::new(false);
/// The thread of the last frame-start wait that opened a Reflex frame, the last first submission,
/// the last title present and the last host present (for the counters' line).
static THREADS: [AtomicU32; 4] = [const { AtomicU32::new(0) }; 4];
const T_OPENER: usize = 0;
const T_SUBMIT: usize = 1;
const T_PRESENT: usize = 2;
const T_HOST: usize = 3;

/// A sleep longer than this is warned of (microseconds).
const SLEEP_LONG_US: u64 = 250_000;
/// After a sleep longer than this no further sleep is asked for (the markers go on).
const SLEEP_TOO_LONG_US: u64 = 2_000_000;

/// What the title's present shows, from the newest frames opened, started, submitted and
/// presented (see [`title_presents`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Takes {
    /// The newest frame that has submitted (and was not presented).
    Submitted(u32),
    /// A frame begun with no submission yet: its simulation ends and its submissions begin here.
    Unsubmitted(u32),
    /// Nothing begun since the last present: a frame of its own, all of its markers here.
    Made(u32),
    /// A frame still in its sleep and none other: the last present's frame again.
    Repeated(u32),
}

/// The next frame index after `index` (indices count from 1).
fn after(index: u32) -> u32 {
    index.wrapping_add(1).max(1)
}

/// Whether a frame-start wait opens a new Reflex frame: none is open yet, or the open one has
/// had its first submission.
fn opens(open: u32, submitted: u32) -> bool {
    open == 0 || submitted == open
}

fn takes(open: u32, started: u32, submitted: u32, last: u32) -> Takes {
    if submitted != 0 && submitted != last {
        Takes::Submitted(submitted)
    } else if open != 0 && open != last && started == open {
        Takes::Unsubmitted(open)
    } else if open == started {
        Takes::Made(after(open))
    } else {
        Takes::Repeated(last)
    }
}

#[cfg(test)]
mod reflex_frame_tests {
    use super::{Takes, opens, takes};

    #[test]
    fn reflex_frames_follow_the_titles_events() {
        // The first wait opens a frame; polls before its first submission open none.
        assert!(opens(0, 0));
        assert!(!opens(1, 0));
        assert!(opens(1, 1));
        // Frame 3 submitted, 2 was presented: the present shows 3, though 4 is begun (in its sleep).
        assert_eq!(takes(4, 3, 3, 2), Takes::Submitted(3));
        // Frame 4 begun and started, not submitted, 3 presented: the present takes 4.
        assert_eq!(takes(4, 4, 3, 3), Takes::Unsubmitted(4));
        // Everything presented: a frame of its own.
        assert_eq!(takes(4, 4, 4, 4), Takes::Made(5));
        assert_eq!(takes(0, 0, 0, 0), Takes::Made(1));
        // Only a frame in its sleep: the last one again.
        assert_eq!(takes(5, 4, 4, 4), Takes::Repeated(4));
    }
}

/// The counters of the Reflex frames' line ([`log_counts`]), taken at each line.
#[derive(Clone, Copy)]
enum N {
    Waits,
    Opened,
    Polls,
    Sleeps,
    SleptUs,
    SleptMaxUs,
    Direct,
    First,
    InSleep,
    Presents,
    BySubmission,
    Unsubmitted,
    Made,
    Repeated,
    Unmapped,
    FirstOnOpener,
    PresentOnOpener,
    OpenerChanged,
    TokenSame,
    TokenBehind,
    TokenOther,
    XSame,
    XBehind,
    XOther,
    MarkWaitMaxUs,
}
const COUNTERS: usize = N::MarkWaitMaxUs as usize + 1;
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

fn add(n: N, v: u64) {
    COUNTS[n as usize].fetch_add(v, Ordering::Relaxed);
}

fn most(n: N, v: u64) {
    COUNTS[n as usize].fetch_max(v, Ordering::Relaxed);
}

/// [`MARK`], with the longest wait for it counted.
fn mark() -> MutexGuard<'static, ()> {
    let asked = Instant::now();
    let held = MARK.lock().unwrap_or_else(|e| e.into_inner());
    most(N::MarkWaitMaxUs, asked.elapsed().as_micros() as u64);
    held
}

fn markers(fg: &Fg, index: u32, which: &[sl::PCLMarker]) {
    if let Ok(token) = fg.sl.new_frame_token(Some(index)) {
        for &marker in which {
            let _ = fg.sl.pcl_set_marker(marker, token);
        }
    }
}

/// The title's frame-start wait made a token (`crate::frame::wait`, after our own tick's sleep,
/// on the title's thread): a new Reflex frame if the open one has had its first submission, with
/// Reflex's sleep (`LEONIDA_FG_MARKERS=1`) and its SimulationStart.
pub(crate) fn frame_begins() {
    let Some(fg) = state() else { return };
    let marking = markers_on();
    let thread = crate::host::thread_id();
    add(N::Waits, 1);
    let (index, sleep) = {
        let _held = mark();
        let open = OPEN.load(Ordering::Relaxed);
        if !opens(open, SUBMITTED.load(Ordering::Relaxed)) {
            add(N::Polls, 1);
            return;
        }
        let index = after(open);
        OPEN.store(index, Ordering::Relaxed);
        add(N::Opened, 1);
        if THREADS[T_OPENER].swap(thread, Ordering::Relaxed) != thread && open != 0 {
            add(N::OpenerChanged, 1);
        }
        // (The sleep's token is made here, under the lock, and read by the sleep after it.)
        let sleep = (marking && reflex_on() && !SLEEP_OFF.load(Ordering::Relaxed))
            .then(|| fg.sl.new_frame_token(Some(index)).ok())
            .flatten();
        (index, sleep)
    };
    if let Some(token) = sleep {
        let began = Instant::now();
        let _ = fg.sl.reflex_sleep(token);
        let took = began.elapsed().as_micros() as u64;
        add(N::Sleeps, 1);
        add(N::SleptUs, took);
        most(N::SleptMaxUs, took);
        if took > SLEEP_TOO_LONG_US {
            SLEEP_OFF.store(true, Ordering::Relaxed);
            tracing::warn!(ms = took / 1000, index, "frame generation: Reflex slept the title's frame start for over 2 s; no further sleep this run (its markers go on)");
        } else if took > SLEEP_LONG_US {
            static TOLD: AtomicU32 = AtomicU32::new(0);
            if TOLD.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(ms = took / 1000, index, "frame generation: Reflex slept the title's frame start for over 250 ms");
            }
        }
    }
    let _held = mark();
    STARTED.store(index, Ordering::Relaxed);
    if marking {
        markers(fg, index, &[sl::PCLMarker::eSimulationStart]);
    }
}

/// The title submits to a direct queue (`crate::queue` `execute`, before the lists go anywhere):
/// the open frame's first submission ends its simulation and begins its submissions. A
/// submission while the open frame is in its sleep is the frame before's and does nothing.
pub(crate) fn title_submits() {
    let Some(fg) = state() else { return };
    add(N::Direct, 1);
    let open = OPEN.load(Ordering::Relaxed);
    if open == 0 || SUBMITTED.load(Ordering::Relaxed) == open {
        return;
    }
    if STARTED.load(Ordering::Relaxed) != open {
        add(N::InSleep, 1);
        return;
    }
    let _held = mark();
    let open = OPEN.load(Ordering::Relaxed);
    if SUBMITTED.load(Ordering::Relaxed) == open || STARTED.load(Ordering::Relaxed) != open {
        return;
    }
    SUBMITTED.store(open, Ordering::Relaxed);
    add(N::First, 1);
    let thread = crate::host::thread_id();
    THREADS[T_SUBMIT].store(thread, Ordering::Relaxed);
    if thread == THREADS[T_OPENER].load(Ordering::Relaxed) {
        add(N::FirstOnOpener, 1);
    }
    if markers_on() {
        markers(fg, open, &[sl::PCLMarker::eSimulationEnd, sl::PCLMarker::eRenderSubmitStart]);
    }
}

/// For the counters: the frame token a console submission (`ExecuteCommandListsX`) carries,
/// against the last one our frame-start wait handed out.
pub(crate) fn title_submits_token(token: u64) {
    if state().is_none() {
        return;
    }
    let ours = crate::frame::current();
    add(if token == ours { N::XSame } else if token.wrapping_add(1) == ours { N::XBehind } else { N::XOther }, 1);
}

/// The title's present number `present` (`crate::queue` `present`, on the title's thread),
/// whose first plane carries the title's frame token `token`: the Reflex frame it shows
/// ([`takes`]), kept for the presenter ([`reflex_index`]).
pub(crate) fn title_presents(present: u64, token: u64) {
    let Some(fg) = state() else { return };
    let ours = crate::frame::current();
    add(if token == ours { N::TokenSame } else if token.wrapping_add(1) == ours { N::TokenBehind } else { N::TokenOther }, 1);
    let marking = markers_on();
    let thread = crate::host::thread_id();
    let index = {
        let _held = mark();
        THREADS[T_PRESENT].store(thread, Ordering::Relaxed);
        if thread == THREADS[T_OPENER].load(Ordering::Relaxed) {
            add(N::PresentOnOpener, 1);
        }
        let open = OPEN.load(Ordering::Relaxed);
        let started = STARTED.load(Ordering::Relaxed);
        let submitted = SUBMITTED.load(Ordering::Relaxed);
        let last = PRESENTED.load(Ordering::Relaxed);
        let index = match takes(open, started, submitted, last) {
            Takes::Submitted(index) => {
                add(N::BySubmission, 1);
                index
            }
            Takes::Unsubmitted(index) => {
                add(N::Unsubmitted, 1);
                SUBMITTED.store(index, Ordering::Relaxed);
                if marking {
                    markers(fg, index, &[sl::PCLMarker::eSimulationEnd, sl::PCLMarker::eRenderSubmitStart]);
                }
                index
            }
            Takes::Made(index) => {
                add(N::Made, 1);
                OPEN.store(index, Ordering::Relaxed);
                STARTED.store(index, Ordering::Relaxed);
                SUBMITTED.store(index, Ordering::Relaxed);
                if marking {
                    markers(
                        fg,
                        index,
                        &[sl::PCLMarker::eSimulationStart, sl::PCLMarker::eSimulationEnd, sl::PCLMarker::eRenderSubmitStart],
                    );
                }
                index
            }
            Takes::Repeated(index) => {
                add(N::Repeated, 1);
                index
            }
        };
        PRESENTED.store(index, Ordering::Relaxed);
        index
    };
    BY_PRESENT[(present % BY_PRESENT.len() as u64) as usize].store((present & 0xffff_ffff) << 32 | u64::from(index), Ordering::Release);
    add(N::Presents, 1);
    if present.is_multiple_of(300) {
        log_counts(present);
    }
}

/// The Reflex frame the title's present number `frame` took ([`title_presents`]); none if it is
/// not known (a present before Streamline started, or long gone).
fn reflex_index(frame: u64) -> Option<u32> {
    let kept = BY_PRESENT[(frame % BY_PRESENT.len() as u64) as usize].load(Ordering::Acquire);
    let index = kept as u32;
    (kept >> 32 == frame & 0xffff_ffff && index != 0).then_some(index)
}

/// Every 300 title presents: what the Reflex frames' counters saw since the last line.
fn log_counts(present: u64) {
    let take = |n: N| COUNTS[n as usize].swap(0, Ordering::Relaxed);
    let presents = take(N::Presents).max(1);
    let waits = take(N::Waits);
    let opened = take(N::Opened);
    let sleeps = take(N::Sleeps);
    let slept = take(N::SleptUs);
    let thread = |t: usize| THREADS[t].load(Ordering::Relaxed);
    tracing::info!(
        present,
        markers = markers_on(),
        waits_per_present = format_args!("{:.2}", waits as f64 / presents as f64),
        opened_per_present = format_args!("{:.2}", opened as f64 / presents as f64),
        polls = take(N::Polls),
        sleeps,
        slept_mean_ms = format_args!("{:.1}", slept as f64 / sleeps.max(1) as f64 / 1000.0),
        slept_max_ms = format_args!("{:.1}", take(N::SleptMaxUs) as f64 / 1000.0),
        direct = take(N::Direct),
        first = take(N::First),
        in_sleep = take(N::InSleep),
        by_submission = take(N::BySubmission),
        unsubmitted = take(N::Unsubmitted),
        made = take(N::Made),
        repeated = take(N::Repeated),
        unmapped = take(N::Unmapped),
        first_on_opener = take(N::FirstOnOpener),
        present_on_opener = take(N::PresentOnOpener),
        opener_changed = take(N::OpenerChanged),
        token_same = take(N::TokenSame),
        token_behind = take(N::TokenBehind),
        token_other = take(N::TokenOther),
        x_same = take(N::XSame),
        x_behind = take(N::XBehind),
        x_other = take(N::XOther),
        mark_wait_max_us = take(N::MarkWaitMaxUs),
        opener = thread(T_OPENER),
        submitter = thread(T_SUBMIT),
        title_presenter = thread(T_PRESENT),
        host_presenter = thread(T_HOST),
        "frame generation: Reflex frames since the last line (per title present; first: first direct submissions of a frame; in_sleep: direct submissions while a frame slept; the title's present took by_submission/unsubmitted/made/repeated; token_*: its present's frame token against our last, x_*: its ExecuteCommandListsX tokens; threads by id)"
    );
}

/// Every 300 host presents: what Reflex's latency report says of its last frames (its times are
/// microseconds): the gaps between simulation starts, and from a simulation's start to its
/// present's end and to the end of its rendering.
fn log_reflex_report(fg: &Fg) {
    let Ok(st) = fg.sl.reflex_get_state() else { return };
    if !st.latencyReportAvailable {
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            tracing::info!("frame generation: Reflex gives no latency report here");
        }
        return;
    }
    let mut reports: Vec<&sl::ReflexReport> = st.frameReport.iter().filter(|r| r.frameID != 0 && r.simStartTime != 0).collect();
    reports.sort_by_key(|r| r.frameID);
    let ms = |mut v: Vec<u64>, at: f64| {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_unstable();
        v[((v.len() - 1) as f64 * at).round() as usize] as f64 / 1000.0
    };
    let gaps: Vec<u64> = reports.windows(2).map(|w| w[1].simStartTime.saturating_sub(w[0].simStartTime)).collect();
    let to_present: Vec<u64> =
        reports.iter().filter(|r| r.presentEndTime > r.simStartTime).map(|r| r.presentEndTime - r.simStartTime).collect();
    let to_gpu: Vec<u64> =
        reports.iter().filter(|r| r.gpuRenderEndTime > r.simStartTime).map(|r| r.gpuRenderEndTime - r.simStartTime).collect();
    let gpu: Vec<u64> = reports.iter().filter(|r| r.gpuFrameTimeUs != 0).map(|r| u64::from(r.gpuFrameTimeUs)).collect();
    tracing::info!(
        frames = reports.len(),
        first = reports.first().map_or(0, |r| r.frameID),
        last = reports.last().map_or(0, |r| r.frameID),
        start_gap_median_ms = format_args!("{:.1}", ms(gaps.clone(), 0.5)),
        start_gap_p90_ms = format_args!("{:.1}", ms(gaps, 0.9)),
        sim_to_present_median_ms = format_args!("{:.1}", ms(to_present.clone(), 0.5)),
        sim_to_present_p90_ms = format_args!("{:.1}", ms(to_present, 0.9)),
        sim_to_gpu_end_median_ms = format_args!("{:.1}", ms(to_gpu, 0.5)),
        gpu_frame_median_ms = format_args!("{:.1}", ms(gpu, 0.5)),
        "frame generation: Reflex's latency report over its last frames"
    );
}

fn init(device: &ID3D12Device) -> anyhow::Result<Fg> {
    let dir = std::env::var_os("LEONIDA_STREAMLINE_DIR")
        .ok_or_else(|| anyhow::anyhow!("LEONIDA_STREAMLINE_DIR is not set"))?;
    // SAFETY: NVIDIA's signed interposer from the SDK folder the launcher names.
    let mut s = unsafe { sl::Sl::load(std::path::Path::new(&dir)) }?;
    let features = sl::FG_FEATURES;
    static ENGINE: OnceLock<(CString, CString)> = OnceLock::new();
    let (version, project) = ENGINE.get_or_init(|| {
        (CString::new("1.0").unwrap_or_default(), CString::new("5e2f9a3c-1b7d-4c8e-9a6f-0d3b2c1e4f57").unwrap_or_default())
    });
    let logs: Vec<u16> = std::env::temp_dir().join("leonida-sl").as_os_str().encode_wide_z();
    let _ = std::fs::create_dir_all(std::env::temp_dir().join("leonida-sl"));
    // Streamline starts NGX for the process, and NGX looks for every feature in the folders it
    // was started with: with the plugins' folder alone, DLSS started afterwards
    // (`crate::dlss`, from its own folder) is "feature not found" (0xBAD00004; probe of
    // 2026-11-27, `dlss::tests`). So the folder of nvngx_dlss.dll is named here as well.
    let folders: Vec<Vec<u16>> = [Some(dir.clone()), std::env::var_os("LEONIDA_DLSS_DIR")]
        .into_iter()
        .flatten()
        .map(|d| d.as_os_str().encode_wide_z())
        .collect();
    let folder_pointers: Vec<*const u16> = folders.iter().map(|f| f.as_ptr()).collect();
    let pref = sl::Preferences {
        logLevel: sl::LogLevel::eDefault,
        pathsToPlugins: folder_pointers.as_ptr(),
        numPathsToPlugins: folder_pointers.len() as u32,
        pathToLogsAndData: logs.as_ptr(),
        logMessageCallback: Some(sl::log_to_tracing),
        flags: sl::PreferenceFlags::MANUAL_HOOKING_FRAME_TAGS,
        featuresToLoad: features.as_ptr(),
        numFeaturesToLoad: features.len() as u32,
        engine: sl::EngineType::eCustom,
        engineVersion: version.as_ptr(),
        projectId: project.as_ptr(),
        renderAPI: sl::RenderAPI::eD3D12,
        ..Default::default()
    };
    // SAFETY: every pointer in `pref` lives through the call (SL copies them); the log
    // callback is a static function.
    unsafe { s.init(&pref) }.ok().map_err(|e| anyhow::anyhow!("slInit: {e}"))?;
    // SAFETY: the host's live native device.
    unsafe { s.set_d3d_device(device.as_raw()) }.ok().map_err(|e| anyhow::anyhow!("slSetD3DDevice: {e}"))?;
    // SAFETY: a plain query of a live device.
    let luid = unsafe { device.GetAdapterLuid() };
    let mut bytes = [0u8; 8];
    bytes[..4].copy_from_slice(&luid.LowPart.to_le_bytes());
    bytes[4..].copy_from_slice(&luid.HighPart.to_le_bytes());
    let supported = s.is_feature_supported(sl::kFeatureDLSS_G, Some(&bytes));
    if !supported.is_ok() {
        anyhow::bail!("DLSS-G is not supported here: {supported}");
    }
    s.resolve_feature_functions()?;
    let limit = limit_us();
    let reflex = sl::ReflexOptions {
        mode: if reflex_on() { sl::ReflexMode::eLowLatency } else { sl::ReflexMode::eOff },
        frameLimitUs: if reflex_on() { limit } else { 0 },
        ..Default::default()
    };
    let r = s.reflex_set_options(&reflex);
    if !r.is_ok() {
        tracing::warn!(result = %r, "frame generation: Reflex not set");
    } else if limit != 0 && reflex_on() {
        tracing::info!(
            rendered_fps = 1_000_000.0 / f64::from(limit),
            "frame generation: Reflex paces the rendered frames to this rate (LEONIDA_FG_LIMIT_FPS)"
        );
    }
    if markers_on() {
        tracing::info!("frame generation: Reflex sleeps where the title begins a frame and marks its own events (LEONIDA_FG_MARKERS=0: at our present)");
    }
    if limit_follows() && reflex_on() {
        tracing::info!("frame generation: the frame limit follows the rate frames are rendered at (LEONIDA_FG_LIMIT_FPS unset or auto; a number fixes it)");
    }
    Ok(Fg { sl: s, state: Mutex::new(State { set: None, most: 0, told: 0, follow: Follow::default(), had_inputs: false }) })
}

trait WideZ {
    fn encode_wide_z(&self) -> Vec<u16>;
}
impl WideZ for std::ffi::OsStr {
    fn encode_wide_z(&self) -> Vec<u16> {
        use std::os::windows::ffi::OsStrExt;
        self.encode_wide().chain([0]).collect()
    }
}

/// For `dlss::tests`: starts Streamline as [`start`] does (and leaves it started).
#[cfg(all(test, feature = "dlss"))]
pub(crate) fn started_for_test(device: &ID3D12Device) -> bool {
    match init(device) {
        Ok(state) => {
            std::mem::forget(state);
            true
        }
        Err(e) => {
            println!("Streamline did not start: {e}");
            false
        }
    }
}

/// Before the presenter's swap chain is made: starts Streamline (once) and gives back the
/// factory to make it from, the proxy if frame generation is wanted and could start.
pub(crate) fn start(device: &ID3D12Device, factory: IDXGIFactory2) -> IDXGIFactory2 {
    if wanted() == 0 {
        return factory;
    }
    let state = STATE.get_or_init(|| match init(device) {
        Ok(s) => {
            tracing::info!(frames = wanted() + 1, "frame generation: Streamline started");
            Some(s)
        }
        Err(e) => {
            tracing::warn!(error = %e, "frame generation: Streamline did not start; presenting without it");
            None
        }
    });
    let Some(fg) = state else { return factory };
    let mut raw = factory.as_raw();
    // SAFETY: a live factory; the call puts a new proxy (with its own reference) in `raw` and
    // leaves ours to the native one.
    let r = unsafe { fg.sl.upgrade_interface(&mut raw) };
    if !r.is_ok() || raw.is_null() {
        tracing::warn!(result = %r, "frame generation: the factory was not upgraded");
        return factory;
    }
    // SAFETY: SL's proxy, an IDXGIFactory2 with one reference, now ours.
    unsafe { IDXGIFactory2::from_raw(raw) }
}

/// The native swap chain behind Streamline's proxy `proxy`, as the very pointer Streamline holds, if
/// frame generation started (`crate::shown` hooks its presents); `None` without Streamline or when
/// `proxy` is not one of its proxies.
#[cfg(feature = "diagnostics")]
pub(crate) fn native_swap_chain(proxy: &windows::Win32::Graphics::Dxgi::IDXGISwapChain3) -> Option<windows::Win32::Graphics::Dxgi::IDXGISwapChain> {
    let fg = STATE.get()?.as_ref()?;
    // SAFETY: a live swap chain; SL gives back an added reference to the native one, or fails.
    let raw = unsafe { fg.sl.get_native_interface(proxy.as_raw()) }.ok()?;
    if raw.is_null() {
        return None;
    }
    // SAFETY: SL's added reference (a swap chain of the IDXGISwapChain family), now ours.
    Some(unsafe { windows::Win32::Graphics::Dxgi::IDXGISwapChain::from_raw(raw) })
}

/// What the last DLSS upscale read: the frame's numbers and its depth and motion vectors (title
/// resources, whose host copies and states are looked up at the present).
#[derive(Clone, Copy)]
struct Latest {
    depth: usize,
    motion: usize,
    render: [u32; 2],
    jitter: [f32; 2],
    mv_pixels: [f32; 2],
    near: f32,
    far: f32,
    reset: bool,
    mv_jittered: bool,
}

static LATEST: Mutex<Option<Latest>> = Mutex::new(None);

/// With frame generation on: the numbers of the DLSS upscale just recorded ([`crate::dlss::record`]).
/// The upscale of a frame is recorded after its present has been asked for (the lists are recorded
/// at submission), so everything is handed to Streamline at the next present, whose index is the
/// one the constants and tags carry.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tag(
    render: [u32; 2],
    jitter: [f32; 2],
    mv_pixels: [f32; 2],
    near: f32,
    far: f32,
    reset: bool,
    mv_jittered: bool,
) {
    if !collecting() {
        return;
    }
    let mut latest = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    if latest.is_none() {
        tracing::info!(?render, ?jitter, ?mv_pixels, near, far, mv_jittered, "frame generation: the first upscale's numbers (its depth and motion vectors are tagged from now on)");
    }
    // The first upscale after the G-buffer's were taken: its own resources come with `note_titles`.
    let first = !UPSCALE_TAGS.swap(true, Ordering::Relaxed);
    let (depth, motion) = latest.as_ref().filter(|_| !first).map_or((0, 0), |l| (l.depth, l.motion));
    *latest = Some(Latest { depth, motion, render, jitter, mv_pixels, near, far, reset, mv_jittered });
    TAGGED.store(true, Ordering::Relaxed);
}

/// [`tag`] and [`note_titles`] for an upscale that was stretched, not made by DLSS (`crate::stretch`): the render
/// size is the title's, or the colour texture's (`colour`) when it gives none.
pub(crate) fn tag_plain(up: &crate::list::Upscale, colour: [u32; 2]) {
    let side = |asked: u32, held: u32| if asked == 0 { held } else { asked.min(held) };
    let scale = |s: f32| if s == 0.0 { 1.0 } else { s };
    tag(
        [side(up.render[0], colour[0]), side(up.render[1], colour[1])],
        up.jitter,
        [scale(up.motion_scale[0]), scale(up.motion_scale[1])],
        up.near,
        up.far,
        up.reset,
        up.mv_jittered,
    );
    note_titles(up.depth, up.motion);
}

/// The title's depth and motion vectors the DLSS upscale read (`crate::list::upscale_now`).
pub(crate) fn note_titles(depth: u64, motion: u64) {
    if !collecting() {
        return;
    }
    let mut latest = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = latest.as_mut() {
        (l.depth, l.motion) = (depth as usize, motion as usize);
    }
}

/// An upscale has handed its numbers over ([`tag`] from the upscale's side): the G-buffer's are then left alone.
static UPSCALE_TAGS: AtomicBool = AtomicBool::new(false);

/// Whether the G-buffer pass's depth and velocity targets are frame generation's inputs where no upscale
/// hands any over (`LEONIDA_FG_GBUFFER=0`: not, as before).
fn gbuffer_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_FG_GBUFFER").is_none_or(|v| v != "0"))
}

/// With frame generation on and the title upscaling by itself (Series X: its own upscaler's passes hand
/// nothing over, and its FidelityFX path made to run there lights nothing: the scene colour stays black, dump
/// of 2026-11-27): the depth and the velocity target of the pass that fills the G-buffer
/// (`crate::draw::State::set_targets` finds it: four or more targets, one of them two 16-bit floats, with a
/// depth target of the same size). They are what the FidelityFX upscale is given on that path (the probe of
/// the same run: depth 2560x1440 format 19, motion vectors 2560x1440 format 34, in pixels, depth from 10000
/// down to 0.15), so its numbers are used: no jitter is known here, and none is told.
///
/// Recorded with the host list that binds them (`list`) and handed over when that list is submitted
/// ([`gbuffer_submitted`]): lists are recorded as the title records them (the thin threads) while the
/// presents are served later in the line, so the pass recorded last can be the next frame's, whose
/// targets the card has not drawn yet when it runs the present being tagged.
pub(crate) fn gbuffer(list: &crate::host::HostList, depth: u64, motion: u64, size: [u32; 2]) {
    if !collecting() || !gbuffer_on() || UPSCALE_TAGS.load(Ordering::Relaxed) {
        return;
    }
    // (the list's last bind of such a pass stands for it)
    list.mark_gbuffer(depth, motion, size);
}

/// The depth and motion vectors last handed over, and how often they were other textures than the time
/// before (the title's own double buffering, if it has any).
static GBUFFER_LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
static GBUFFER_SWAPS: AtomicU64 = AtomicU64::new(0);

/// The largest G-buffer pass submitted since the last present (area, depth, motion vectors, size):
/// what the next present tags ([`gbuffer_at_present`]).
static GBUFFER_PENDING: Mutex<Option<(u64, u64, u64, [u32; 2])>> = Mutex::new(None);
/// Passes submitted that a larger one of their frame stood before.
static GBUFFER_PASSED_OVER: AtomicU64 = AtomicU64::new(0);

/// A host list that bound a G-buffer pass ([`gbuffer`]) is submitted (submissions and presents are
/// served in the title's order, on one thread). Of the passes submitted before a present,
/// the largest is the one it tags: the title also fills smaller targets of the same kind (a pass of four
/// or more targets, motion vectors among them, and a depth of their size: 960x960 at the test save, a
/// probe's), and taking whichever came last gave a generated frame that pass's depth and motion vectors
/// now and then (four times in four seconds standing, 2026-11-29: a one-frame picture of garbage).
pub(crate) fn gbuffer_submitted(depth: u64, motion: u64, size: [u32; 2]) {
    if !collecting() || !gbuffer_on() || UPSCALE_TAGS.load(Ordering::Relaxed) {
        return;
    }
    let area = u64::from(size[0]) * u64::from(size[1]);
    let mut pending = lock(&GBUFFER_PENDING);
    match *pending {
        // (The same pass bound again in another of the frame's lists: about six a frame at the test save.)
        Some((_, d, m, _)) if (d, m) == (depth, motion) => {}
        Some((largest, .., kept)) if largest >= area => {
            let n = GBUFFER_PASSED_OVER.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::info!(n, ?size, ?kept, "frame generation: another G-buffer pass of the frame, no larger than the one kept, passed over");
            }
        }
        Some((.., kept)) => {
            let n = GBUFFER_PASSED_OVER.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 4 || n.is_power_of_two() {
                tracing::info!(n, size = ?kept, larger = ?size, "frame generation: a smaller G-buffer pass of the same frame passed over");
            }
            *pending = Some((area, depth, motion, size));
        }
        None => *pending = Some((area, depth, motion, size)),
    }
}

/// At a present ([`present_start`]): the largest G-buffer pass submitted since the last present
/// ([`gbuffer_submitted`]) is the one it tags; none submitted, the last one stays.
fn gbuffer_at_present() {
    let Some((area, depth, motion, size)) = lock(&GBUFFER_PENDING).take() else { return };
    // A frame whose only such pass is far smaller than the last one tagged (under half its area: the
    // title's own dynamic resolution moves less, 1080 to 1440 lines being 0.56) keeps the last one.
    if let Some(l) = LATEST.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        && area * 2 < u64::from(l.render[0]) * u64::from(l.render[1])
    {
        let n = GBUFFER_PASSED_OVER.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            tracing::info!(n, ?size, kept = ?l.render, "frame generation: a frame's only G-buffer pass is far smaller than the last one; that one stays");
        }
        return;
    }
    {
        let mut last = lock(&GBUFFER_LAST);
        if *last != (0, 0) && *last != (depth, motion) {
            GBUFFER_RESET.store(true, Ordering::Relaxed);
            let n = GBUFFER_SWAPS.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 8 || n.is_power_of_two() {
                tracing::info!(
                    n,
                    depth = format_args!("{depth:#x}"),
                    motion = format_args!("{motion:#x}"),
                    ?size,
                    "frame generation: the G-buffer pass's depth or motion vectors are other textures than the frame before"
                );
            }
        }
        *last = (depth, motion);
    }
    let mut latest = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    if latest.is_none() {
        tracing::info!(
            ?size,
            depth = format_args!("{depth:#x}"),
            motion = format_args!("{motion:#x}"),
            "frame generation: depth and motion vectors are the G-buffer pass's from now on (LEONIDA_FG_GBUFFER=0: only an upscale's)"
        );
    }
    *latest = Some(Latest {
        depth: depth as usize,
        motion: motion as usize,
        render: size,
        jitter: [0.0; 2],
        mv_pixels: [1.0; 2],
        near: 10000.0,
        far: 0.15,
        reset: false,
        mv_jittered: false,
    });
    TAGGED.store(true, Ordering::Relaxed);
}

/// Where the title's picture is in the swap chain's buffer when bars go around it (`crate::aspect`): left, top,
/// width, height. None: it is the whole buffer.
static PICTURE: Mutex<Option<[u32; 4]>> = Mutex::new(None);
/// A box was given at some time: from then on every present says where the picture is, the whole buffer too.
static BOXED: AtomicBool = AtomicBool::new(false);

/// From the presenter, before [`present_start`]: where in the buffer about to be presented the picture is.
pub(crate) fn picture_box(place: Option<[u32; 4]>) {
    if place.is_none() && !BOXED.load(Ordering::Relaxed) {
        return;
    }
    BOXED.store(true, Ordering::Relaxed);
    *PICTURE.lock().unwrap_or_else(|e| e.into_inner()) = place;
}

fn constants(l: &Latest) -> sl::Constants {
    let (w, h) = (l.render[0].max(1) as f32, l.render[1].max(1) as f32);
    let inverted = l.near > l.far;
    let (n, f) = (l.near.min(l.far).max(1e-3), l.near.max(l.far).min(1e6).max(l.near.min(l.far) + 1.0));
    let fov = 60f32.to_radians();
    let ys = 1.0 / (fov / 2.0).tan();
    let xs = ys / (w / h);
    let (c, d) = if inverted { (n / (n - f), -n * f / (n - f)) } else { (f / (f - n), -n * f / (f - n)) };
    sl::Constants {
        cameraViewToClip: sl::float4x4::from_rows([[xs, 0.0, 0.0, 0.0], [0.0, ys, 0.0, 0.0], [0.0, 0.0, c, 1.0], [0.0, 0.0, d, 0.0]]),
        clipToCameraView: sl::float4x4::from_rows([
            [1.0 / xs, 0.0, 0.0, 0.0],
            [0.0, 1.0 / ys, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0 / d],
            [0.0, 0.0, 1.0, -c / d],
        ]),
        clipToPrevClip: sl::float4x4::identity(),
        prevClipToClip: sl::float4x4::identity(),
        jitterOffset: sl::float2::new(l.jitter[0], l.jitter[1]),
        mvecScale: sl::float2::new(l.mv_pixels[0] / w, l.mv_pixels[1] / h),
        cameraPinholeOffset: sl::float2::new(0.0, 0.0),
        cameraPos: sl::float3::new(0.0, 0.0, 0.0),
        cameraUp: sl::float3::new(0.0, 1.0, 0.0),
        cameraRight: sl::float3::new(1.0, 0.0, 0.0),
        cameraFwd: sl::float3::new(0.0, 0.0, 1.0),
        cameraNear: n,
        cameraFar: f,
        cameraFOV: fov,
        cameraAspectRatio: w / h,
        depthInverted: inverted.into(),
        cameraMotionIncluded: sl::Boolean::eTrue,
        motionVectors3D: sl::Boolean::eFalse,
        reset: l.reset.into(),
        motionVectorsJittered: l.mv_jittered.into(),
        ..Default::default()
    }
}

/// Resolves `latest`'s depth and motion-vector handles through `look`; returns `None` unless
/// both handles resolve to live host copies.
fn resolve_latest<T>(latest: Option<Latest>, mut look: impl FnMut(usize) -> Option<T>) -> Option<(Latest, T, T)> {
    let l = latest?;
    Some((l, look(l.depth)?, look(l.motion)?))
}

/// Whether DLSS-G's options should be refreshed on this present: on the first present, every 8th
/// present (for F1 menu or A/B changes), or immediately when the first present resolves both
/// depth and motion-vector host copies.
fn should_poll_options(set: Option<u32>, count: u32, has_inputs: bool, had_inputs: bool) -> bool {
    set.is_none() || count.is_multiple_of(8) || (has_inputs && !had_inputs)
}

/// Effective frames to ask DLSS-G to generate (`0`: `DLSSGMode::eOff`). Stays `0` until the first
/// mapped present resolves live host copies for both depth and motion vectors, so Streamline does
/// not warn `missing common constants` on menu/loading presents or fallback passes without host
/// copies, and `Follow` does not pace menus. On an unmapped marker present (`mapped == false`),
/// enabling is deferred (keeping `current` if already on, or `0` if off), while disabling
/// (`asked == 0`) still applies immediately.
fn effective_frames(asked: u32, most: u32, has_inputs: bool, mapped: bool, current: Option<u32>) -> u32 {
    if asked == 0 {
        return 0;
    }
    if !mapped {
        return current.unwrap_or(0);
    }
    if has_inputs { asked.min(most) } else { 0 }
}

/// Right before the proxy's `Present` of the title's present number `frame`: generation on
/// (once), and for a frame the upscale ran in, its constants and its depth and motion vectors
/// (valid until this present: the next frame's lists come after it on the queue), with the copy
/// of the picture without the interface ([`before_target_draw`]) of `presented`, the host texture
/// presented when it is one plane (`None`: two planes composed).
pub(crate) fn present_start(frame: u64, presented: Option<&ID3D12Resource>) {
    let Some(fg) = state() else { return };
    // The G-buffer pass of the frame this present shows (submitted before it).
    gbuffer_at_present();
    let mut s = fg.state.lock().unwrap_or_else(|e| e.into_inner());
    let count = FRAME.load(Ordering::Relaxed);
    // With `LEONIDA_FG_MARKERS=1`: the Reflex frame the title's present took, whose simulation
    // and submission markers were sent on the title's threads. Resolve before polling options so
    // an unmapped present never arms DLSS-G or `Follow`, while still allowing disable and pacing
    // cleanup below.
    let marking = markers_on();
    THREADS[T_HOST].store(crate::host::thread_id(), Ordering::Relaxed);
    let index = if marking { reflex_index(frame) } else { Some(count) };
    let mapped = index.is_some();
    let latest = *LATEST.lock().unwrap_or_else(|e| e.into_inner());
    // Said once: nothing has come from an upscale or G-buffer pass yet.
    if mapped && latest.is_none() && count == 600 {
        tracing::warn!(
            "frame generation: neither an upscale nor a G-buffer pass has handed over depth and motion vectors in 600 presents, and no frame is generated until one does (menus and loading screens have neither)"
        );
    }
    // Only a title resource that is still one, and only its copy as it is: the handles
    // are a frame old at a present with no new upscale, and the title may have let the
    // resource go since (with ray tracing on it makes and frees buffers all the time);
    // `host_copy` would make a copy of whatever lies there now.
    let found = if mapped {
        resolve_latest(latest, |title| {
            let this = title as crate::object::This;
            if this.is_null() || !crate::resource::is_resource(this) {
                return None;
            }
            let copy = crate::resource::made_copy(this)?;
            let state = crate::host::legal_state(&copy.texture, copy.state.load(Ordering::Relaxed));
            Some((copy, state))
        })
    } else {
        None
    };
    let has_inputs = s.had_inputs || found.is_some();
    // The amount, at the first present, when the first mapped present resolves both host copies,
    // and whenever the menu changed it (looked at twice a second or so): no restart, the proxy
    // swap chain stays.
    if should_poll_options(s.set, count, has_inputs, s.had_inputs) {
        s.had_inputs |= has_inputs;
        let asked = wanted_now();
        // No more than the card and driver generate (DLSS 4.5 gives up to 5 here: 6x).
        // Asked once here (each question restarts Streamline's count of presented frames).
        if s.most == 0 {
            s.most = match fg.sl.dlssg_get_state(&VIEWPORT, None) {
                Ok(st) if st.numFramesToGenerateMax > 0 => st.numFramesToGenerateMax,
                _ => 1,
            };
        }
        let want = effective_frames(asked, s.most, has_inputs, mapped, s.set);
        if s.set != Some(want) {
            if mapped && has_inputs && want != asked {
                tracing::warn!(asked = asked + 1, given = want + 1, "frame generation: more than this card generates; its most is used");
            }
            let options = sl::DLSSGOptions {
                mode: if want == 0 { sl::DLSSGMode::eOff } else { sl::DLSSGMode::eOn },
                numFramesToGenerate: want.max(1),
                flags: sl::DLSSGFlags::eRetainResourcesWhenOff,
                ..Default::default()
            };
            let r = fg.sl.dlssg_set_options(&VIEWPORT, &options);
            if want == 0 && asked > 0 {
                tracing::info!(
                    result = %r,
                    asked = asked + 1,
                    "frame generation: waiting for the first upscale or G-buffer pass before turning on"
                );
            } else {
                tracing::info!(result = %r, frames = want + 1, "frame generation: amount set (1 = off)");
            }
            s.set = Some(want);
            if want == 0 {
                SHOWN.store(1, Ordering::Relaxed);
                let _ = hudless_at_present(false, None);
            }
        }
    }
    // The followed limit: Reflex counts the frames shown, the rendered ones and the made ones.
    if limit_follows() && reflex_on() {
        let generating = s.set.unwrap_or(0);
        // The frames shown per rendered one as Streamline last said (1 while it does not generate, as with the
        // window unfocused), not as asked: a limit halved for frames that are not made would halve the rate.
        let shown = SHOWN.load(Ordering::Relaxed).max(1);
        let moved = if generating == 0 {
            // Turned off (the F1 menu): the last followed limit is taken off Reflex, once.
            if s.follow.limit != 0 {
                let off = sl::ReflexOptions { mode: sl::ReflexMode::eLowLatency, frameLimitUs: 0, ..Default::default() };
                let r = fg.sl.reflex_set_options(&off);
                tracing::info!(result = %r, "frame generation: off, the followed frame limit is taken off Reflex");
            }
            s.follow = Follow::default();
            None
        } else if mapped {
            s.follow.present(std::time::Instant::now())
        } else {
            None
        };
        // Given again when the frames shown per rendered one changed since (focus back, say).
        let again = (mapped && moved.is_none() && s.follow.limit != 0 && s.follow.sent_shown != shown).then_some(s.follow.limit);
        if let Some(rendered_us) = moved.or(again) {
            s.follow.sent_shown = shown;
            let reflex = sl::ReflexOptions {
                mode: sl::ReflexMode::eLowLatency,
                frameLimitUs: rendered_us / shown,
                ..Default::default()
            };
            let r = fg.sl.reflex_set_options(&reflex);
            tracing::info!(
                result = %r,
                rendered_fps = format_args!("{:.1}", 1_000_000.0 / f64::from(rendered_us)),
                shown_fps = format_args!("{:.1}", 1_000_000.0 * f64::from(shown) / f64::from(rendered_us)),
                "frame generation: the frame limit follows the rendered rate (LEONIDA_FG_LIMIT_FPS=auto)"
            );
        }
    }
    let Some(index) = index else {
        add(N::Unmapped, 1);
        TAGGED.swap(false, Ordering::Relaxed);
        LAST_FRESH.store(false, Ordering::Relaxed);
        return;
    };
    // The picture without the interface: looked for in the draws from now on while frames are
    // generated, and the copy that belongs to this present.
    let hudless = hudless_at_present(s.set.is_some_and(|want| want > 0), presented);
    // With `LEONIDA_FG_MARKERS=1`: its token is made and read under the token lock from here to
    // its PresentStart. Before: the present count, and every marker here.
    let _held = marking.then(mark);
    let Ok(token) = fg.sl.new_frame_token(Some(index)) else { return };
    let owed: &[sl::PCLMarker] = if marking {
        &[sl::PCLMarker::eRenderSubmitEnd]
    } else {
        &[
            sl::PCLMarker::eSimulationStart,
            sl::PCLMarker::eSimulationEnd,
            sl::PCLMarker::eRenderSubmitStart,
            sl::PCLMarker::eRenderSubmitEnd,
        ]
    };
    for &marker in owed {
        let _ = fg.sl.pcl_set_marker(marker, token);
    }
    // Every present carries the last upscale's numbers and buffers, a present with no new
    // upscale since the last one too (DLSS-G drops a frame that has none).
    let fresh = TAGGED.swap(false, Ordering::Relaxed);
    {
        // A present with nothing new from its frame (a menu, the map, a loading screen: no G-buffer pass or
        // upscale since the last present) carries the last frame's depth and motion vectors, which do not
        // join it to the picture before; nor do they the first fresh present after such ones, nor a pass
        // whose depth or motion vectors are other textures than the last one's. Each is told as a reset
        // (`LEONIDA_FG_RESET_STALE`, on; `0`: only the upscale's own), so that no frame is made between two
        // pictures the vectors do not join.
        let was_fresh = LAST_FRESH.swap(fresh, Ordering::Relaxed);
        let swapped = GBUFFER_RESET.swap(false, Ordering::Relaxed);
        let stale = reset_stale_on() && (!fresh || !was_fresh || swapped);
        if let Some((l, (depth, depth_state), (motion, motion_state))) = found {
            let mut c = constants(&l);
            if stale {
                c.reset = sl::Boolean::eTrue;
                let n = STALE_RESETS.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 4 || n.is_power_of_two() {
                    tracing::info!(n, index, fresh, was_fresh, swapped, "frame generation: a present told as a reset (no frame made before it)");
                }
            }
            let r = fg.sl.set_constants(&c, token, &VIEWPORT);
            let mut depth_res = sl::Resource::d3d12_tex2d(depth.texture.as_raw(), depth_state);
            let mut motion_res = sl::Resource::d3d12_tex2d(motion.texture.as_raw(), motion_state);
            let extent = Some(sl::Extent { top: 0, left: 0, width: l.render[0], height: l.render[1] });
            let mut tags = vec![
                sl::ResourceTag::new(&mut depth_res, sl::kBufferTypeDepth, sl::ResourceLifecycle::eValidUntilPresent, extent),
                sl::ResourceTag::new(&mut motion_res, sl::kBufferTypeMotionVectors, sl::ResourceLifecycle::eValidUntilPresent, extent),
            ];
            // With bars around the picture: the part of the back buffer the depth and motion vectors are of
            // (no resource, only the extent; all zero is the whole buffer again).
            if BOXED.load(Ordering::Relaxed) {
                let place = PICTURE.lock().unwrap_or_else(|e| e.into_inner()).map(|[left, top, width, height]| sl::Extent { top, left, width, height });
                tags.push(sl::ResourceTag::new(std::ptr::null_mut(), sl::kBufferTypeBackbuffer, sl::ResourceLifecycle::eValidUntilPresent, place));
            }
            // The picture without the interface where the title draws it into the one plane it
            // presents: our copy of that plane, the presented picture's size and format, always a
            // copy's destination. Without one (none was made for this present) an older one is not
            // left standing for this frame.
            const COPY_DEST: u32 = 0x400;
            let mut hudless_res = hudless.as_ref().map(|h| sl::Resource::d3d12_tex2d(h.texture.as_raw(), COPY_DEST));
            if let (Some(res), Some(h)) = (hudless_res.as_mut(), hudless.as_ref()) {
                let [width, height] = h.size;
                let whole = Some(sl::Extent { top: 0, left: 0, width, height });
                tags.push(sl::ResourceTag::new(res, sl::kBufferTypeHUDLessColor, sl::ResourceLifecycle::eValidUntilPresent, whole));
                hud(H::Tagged);
                if !HUD_EVER_TAGGED.swap(true, Ordering::Relaxed) {
                    tracing::info!(index, width, height, "frame generation: the picture without the interface is tagged (kBufferTypeHUDLessColor; first present)");
                }
            } else if hudless_wanted() {
                hud(H::Missing);
                if HUD_EVER_TAGGED.load(Ordering::Relaxed) {
                    tags.push(sl::ResourceTag::null(sl::kBufferTypeHUDLessColor));
                }
            }
            // SAFETY: live resources (their host copies are held through the call; our copy of the
            // picture without the interface by `hudless`), in the states they will be in at the
            // present; no list needed for eValidUntilPresent.
            let t = unsafe { fg.sl.set_tag_for_frame(token, &VIEWPORT, &tags, std::ptr::null_mut()) };
            if (!r.is_ok() || !t.is_ok()) && s.told < 5 {
                s.told += 1;
                tracing::warn!(constants = %r, tags = %t, index, "frame generation: constants or tags refused");
            }
            PRESENT_TAGGED.store(fresh, Ordering::Relaxed);
        }
    }
    let _ = fg.sl.pcl_set_marker(sl::PCLMarker::ePresentStart, token);
}

/// The present now ending had constants and tags.
static PRESENT_TAGGED: AtomicBool = AtomicBool::new(false);

/// Whether the last present had a fresh G-buffer pass or upscale ([`present_start`]'s resets).
static LAST_FRESH: AtomicBool = AtomicBool::new(true);
/// The G-buffer pass tagged changed textures ([`gbuffer_at_present`]): the next present is a reset.
static GBUFFER_RESET: AtomicBool = AtomicBool::new(false);
/// Presents told as resets because nothing joined them to the picture before ([`present_start`]).
static STALE_RESETS: AtomicU64 = AtomicU64::new(0);

/// `LEONIDA_FG_RESET_STALE` (on; `0` off): presents whose depth and motion vectors do not join them to
/// the picture before are told as resets ([`present_start`]).
fn reset_stale_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LEONIDA_FG_RESET_STALE").is_none_or(|v| v != "0"))
}

/// Right after the proxy's `Present` of the title's present number `frame`: its PresentEnd, the
/// next frame's index, Reflex's sleep (without `LEONIDA_FG_MARKERS=1`: with it the sleep is at
/// the title's frame start, [`frame_begins`]), and now and then what the generator says of itself.
pub(crate) fn present_end(frame: u64) {
    let Some(fg) = state() else { return };
    // (Only the presenter takes it: held as before, the sleep without the switch included.)
    let _state = fg.state.lock().unwrap_or_else(|e| e.into_inner());
    let index = FRAME.load(Ordering::Relaxed);
    let marking = markers_on();
    if marking {
        if let Some(reflex) = reflex_index(frame) {
            let _held = mark();
            markers(fg, reflex, &[sl::PCLMarker::ePresentEnd]);
        }
    } else if let Ok(token) = fg.sl.new_frame_token(Some(index)) {
        let _ = fg.sl.pcl_set_marker(sl::PCLMarker::ePresentEnd, token);
    }
    if index.is_multiple_of(300) && reflex_on() {
        log_reflex_report(fg);
    }
    if index.is_multiple_of(300) {
        log_hudless(index);
    }
    let tagged = PRESENT_TAGGED.swap(false, Ordering::Relaxed);
    // For the frame-rate texts: frames shown per rendered one, as Streamline says of the last
    // present (r_cgbj41: 1 over 30 presents with the window not focused, so not a running count;
    // DLSS-G generates nothing while the window is not focused).
    const POLL: u32 = 10;
    if index.is_multiple_of(POLL) {
        match fg.sl.dlssg_get_state(&VIEWPORT, None) {
            Ok(st) => {
                let per = if st.status.0 == 0 { st.numFramesActuallyPresented.clamp(1, 6) } else { 1 };
                SHOWN.store(per, Ordering::Relaxed);
                if index.is_multiple_of(600) || (index / POLL).is_power_of_two() {
                    tracing::info!(
                        index,
                        tagged,
                        status = st.status.0,
                        presented = st.numFramesActuallyPresented,
                        per,
                        max = st.numFramesToGenerateMax,
                        "frame generation: state (status 0 = working; 2 Reflex, 8 constants)"
                    );
                }
            }
            Err(e) => {
                SHOWN.store(1, Ordering::Relaxed);
                if index.is_multiple_of(600) {
                    tracing::warn!(error = %e, "frame generation: no state");
                }
            }
        }
    }
    let next = index + 1;
    FRAME.store(next, Ordering::Relaxed);
    // Reflex paces the next frame here (with `LEONIDA_FG_MARKERS=1`: at the title's frame start).
    if !marking
        && reflex_on()
        && let Ok(token) = fg.sl.new_frame_token(Some(next))
    {
        let _ = fg.sl.reflex_sleep(token);
    }
}
/// Frames shown per frame rendered (1 without generation working), as Streamline last said.
static SHOWN: AtomicU32 = AtomicU32::new(1);

/// For the frame-rate texts: frames shown per frame rendered; 1 when generation is off or failing.
pub(crate) fn shown_per_frame() -> u32 {
    if let Some(per) = crate::fsr::shown_per_frame() {
        return per;
    }
    if state().is_some() { SHOWN.load(Ordering::Relaxed).max(1) } else { 1 }
}

/// Whether Streamline is presenting (the presenter's swap chain is its proxy).
pub(crate) fn active() -> bool {
    state().is_some()
}

// ---- The picture without the interface ----------------------------------------------------------
//
// Frame generation makes its frames from the picture the swap chain shows, interface and all. Given
// the same picture without the interface as well (`kBufferTypeHUDLessColor`: the back buffer's size,
// format and post-processing, no interface), it tells the interface apart and keeps it out of what it
// moves, and the interface stops ghosting and smearing in the generated frames. On Series X the title
// presents one plane (here 2560x1440, DXGI format 28: "presents: one plane") and lays its interface
// onto it with one draw of its own, one triangle of [`INTERFACE_COMPOSITE`]. So:
// - [`present_start`]: the host textures the title presents are noted ([`PRESENTED_TEXTURES`]; it has
//   two, in turn), and whether frames are generated now ([`hudless_wanted`]).
// - [`before_target_draw`], from `crate::draw` before a draw into one of those textures alone (no
//   depth): if the draw is the interface composite, the texture as it is now is copied into one of two
//   textures of ours (they take turns, [`slot`]), in the draw's list, in front of the draw; one copy a
//   list, and the list is marked with the copy's number (`HostList::mark_hudless`).
// - [`hudless_submitted`], from `crate::host` when that list is submitted.
// - [`present_start`]: the first copy of the presented texture submitted since its last present is
//   tagged, valid until the present, in the state it is always in (a copy's destination).
// While frame generation is off nothing is looked at, copied or made: the draws ask one atomic. Ported
// from trustno1-coder/VIctory-NVIDIA (GPL-3.0-or-later): its `streamline.rs` `INTERFACE_COMPOSITE`,
// `before_target_draw`, `hudless_texture`, `hudless_submitted`, `hudless_for` and the bookkeeping
// `HUD_PENDING` / `HUD_SUBMITTED`; its `draw.rs` `before_shown_target`.

/// `LEONIDA_FG_HUDLESS` (on; `0` off): the picture without the interface is copied and tagged.
fn hudless_switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| switch_on(std::env::var_os("LEONIDA_FG_HUDLESS").as_deref()))
}

/// A switch that is on unless it says `0`.
fn switch_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v.to_str().is_none_or(|s| s.trim() != "0"))
}

/// Draws are looked at for the interface composite: Streamline started, frames are generated now and
/// [`hudless_switch`] is on. Set at each present ([`present_start`]).
static HUDLESS_ON: AtomicBool = AtomicBool::new(false);

/// Whether draws into a presented texture are looked at ([`before_target_draw`]): one load.
#[inline]
pub(crate) fn hudless_wanted() -> bool {
    HUDLESS_ON.load(Ordering::Relaxed)
}

/// The title's interface composite where the interface is no plane of the present (Series X): one
/// triangle, one instance, that blends the interface over the frame, the frame's last draw into the
/// texture it presents. Its vertex and pixel shaders (`crate::pipeline::Shader::hash`), bound from frame
/// 3 on in Leonida's 1440p runs; the fork names the same pipeline in its frame listings of 2026-11-26.
const INTERFACE_COMPOSITE: [&str; 2] = ["0602c2384acbb3b2", "a78d088fa55aa495"];

/// Whether a draw of a pipeline with shaders `hashes` is the interface composite: `triangle` (three
/// vertices, one instance) and every shader of [`INTERFACE_COMPOSITE`] among them.
fn is_interface_composite(triangle: bool, hashes: &[&str]) -> bool {
    triangle && INTERFACE_COMPOSITE.iter().all(|hash| hashes.contains(hash))
}

/// The host textures of the last presents, by address (the title presents two in turn): only draws
/// into one of them are looked at.
struct PresentedTextures {
    at: [AtomicUsize; 4],
    next: AtomicUsize,
}

impl PresentedTextures {
    const fn new() -> Self {
        Self { at: [const { AtomicUsize::new(0) }; 4], next: AtomicUsize::new(0) }
    }

    fn note(&self, texture: usize) {
        if texture != 0 && !self.has(texture) {
            let at = self.next.fetch_add(1, Ordering::Relaxed) % self.at.len();
            self.at[at].store(texture, Ordering::Relaxed);
        }
    }

    fn has(&self, texture: usize) -> bool {
        texture != 0 && self.at.iter().any(|t| t.load(Ordering::Relaxed) == texture)
    }
}

static PRESENTED_TEXTURES: PresentedTextures = PresentedTextures::new();

/// Which of our two textures copy `id` goes to: they take turns, so that the next frame's copy is not
/// made into the one a present still reads.
fn slot(id: u64) -> usize {
    (id % 2) as usize
}

/// A copy of a presented texture taken in front of the interface composite: its number, the host
/// texture copied (its address) and the copy.
struct Copied<T> {
    id: u64,
    target: usize,
    copy: T,
}

/// What a present finds of the copies of its texture ([`HudCopies::presented`]).
#[derive(Debug, PartialEq, Eq)]
enum Taken<T> {
    /// The first copy submitted since the texture's last present.
    Copy(T),
    /// There was one, but a copy submitted after it went into the same texture of ours.
    Overwritten,
    Nothing,
}

/// Pending copies this many numbers older than the newest are let go: their lists were not submitted.
const PENDING_KEPT: u64 = 16;
/// Submitted copies kept at most (copies of a texture that is not presented go first).
const SUBMITTED_KEPT: usize = 8;

/// The copies recorded into lists not submitted yet, and those submitted and not presented yet, in
/// submission order.
struct HudCopies<T> {
    pending: Vec<Copied<T>>,
    submitted: Vec<Copied<T>>,
}

impl<T> HudCopies<T> {
    const fn new() -> Self {
        Self { pending: Vec::new(), submitted: Vec::new() }
    }

    /// Copy `id` of host texture `target` was recorded into a list.
    fn recorded(&mut self, id: u64, target: usize, copy: T) {
        self.pending.retain(|c| id.saturating_sub(c.id) < PENDING_KEPT);
        self.pending.push(Copied { id, target, copy });
    }

    /// The list that recorded copy `id` was submitted.
    fn submitted(&mut self, id: u64) {
        let Some(at) = self.pending.iter().position(|c| c.id == id) else { return };
        let copied = self.pending.swap_remove(at);
        if self.submitted.len() >= SUBMITTED_KEPT {
            self.submitted.remove(0);
        }
        self.submitted.push(copied);
    }

    /// Host texture `target` is presented: the first copy of it submitted since its last present, unless
    /// a copy submitted after that one (of any texture: all of them run before the present) went into
    /// the same texture of ours. Every copy of `target` is let go.
    fn presented(&mut self, target: usize) -> Taken<T> {
        let taken = match self.submitted.iter().position(|c| c.target == target) {
            None => Taken::Nothing,
            Some(at) => {
                let into = slot(self.submitted[at].id);
                if self.submitted[at + 1..].iter().any(|c| slot(c.id) == into) {
                    Taken::Overwritten
                } else {
                    Taken::Copy(self.submitted.remove(at).copy)
                }
            }
        };
        self.submitted.retain(|c| c.target != target);
        taken
    }

    fn clear(&mut self) {
        self.pending.clear();
        self.submitted.clear();
    }
}

/// A copy of ours and its size.
struct Held {
    texture: ID3D12Resource,
    size: [u32; 2],
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Held {}

static COPIES: Mutex<HudCopies<Held>> = Mutex::new(HudCopies::new());
static HUD_NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// The two textures the copies go to, with the size and format they were made for, and the two
/// before them (another size or format): kept until the next change, as presents and lists not run
/// yet may still read them.
struct HudTextures {
    size: [u32; 2],
    format: i32,
    textures: [ID3D12Resource; 2],
    _before: Option<[ID3D12Resource; 2]>,
}

// SAFETY: as for `Held`.
unsafe impl Send for HudTextures {}

static HUD_TEXTURES: Mutex<Option<HudTextures>> = Mutex::new(None);

/// A tag of the picture without the interface was set at some present: from then on a present without
/// a copy removes it (a null tag), so that no older copy stands for its frame.
static HUD_EVER_TAGGED: AtomicBool = AtomicBool::new(false);

/// The counters of the line about the picture without the interface ([`log_hudless`]).
#[derive(Clone, Copy)]
enum H {
    /// Copies recorded in front of the interface composite.
    Copies,
    /// Presents tagged with one.
    Tagged,
    /// Presents with frame generation's tags that had none.
    Missing,
    /// Presents whose copy was overwritten by a later one before it ([`Taken::Overwritten`]).
    Overwritten,
    /// Interface composite draws into a presented texture.
    Composites,
    /// Of them, those after a copy in their list (one copy a list).
    Again,
    /// Draws of other pipelines into a presented texture.
    Others,
}
const HUD_COUNTERS: usize = H::Others as usize + 1;
static HUD: [AtomicU64; HUD_COUNTERS] = [const { AtomicU64::new(0) }; HUD_COUNTERS];

fn hud(h: H) {
    HUD[h as usize].fetch_add(1, Ordering::Relaxed);
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Before a draw of `pipeline` into title texture `target` alone (no depth), while frames are generated
/// ([`hudless_wanted`]): if `target`'s host texture is one the title presents and the draw is the
/// interface composite (`triangle`: one triangle, one instance), the texture as it is now, the frame
/// without its interface, is copied into a texture of ours, recorded into `list` in front of the draw.
/// The draw's own preparation makes the target a render target again. Other pipelines that draw into a
/// presented texture are named in the log once each: one that drew an interface before the composite
/// would leave it in the copy.
pub(crate) fn before_target_draw(
    list: &crate::host::HostList,
    target: crate::object::This,
    pipeline: &crate::pipeline::host::HostPipeline,
    triangle: bool,
) {
    let Some(texture) = crate::resource::host_resource(target) else { return };
    let shown = texture.as_raw() as usize;
    if !PRESENTED_TEXTURES.has(shown) {
        return;
    }
    let hashes: Vec<&str> = pipeline.stages.iter().map(|s| s.shader.hash.as_str()).collect();
    if !is_interface_composite(triangle, &hashes) {
        hud(H::Others);
        static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let key = std::ptr::from_ref(pipeline) as usize;
        let mut seen = lock(&SEEN);
        if !seen.contains(&key) && seen.len() < 24 {
            seen.push(key);
            tracing::info!(
                pipeline = %pipeline.name,
                state = %pipeline.state,
                triangle,
                after_the_copy_in_its_list = list.hudless() != 0,
                "frame generation: this pipeline draws into a texture the title presents (an interface drawn by it before the interface composite would be in the picture without the interface)"
            );
        }
        return;
    }
    hud(H::Composites);
    if list.hudless() != 0 {
        hud(H::Again);
        return;
    }
    let id = HUD_NEXT_ID.fetch_add(1, Ordering::Relaxed) + 1;
    let Some((copy, size)) = hudless_texture(texture, id) else { return };
    const COPY_SOURCE: u32 = 0x800;
    crate::list::ensure_state(list, target, COPY_SOURCE);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| "frame generation: the picture without the interface copied".into());
    // SAFETY: an open list; the source is a copy's source in it from here on, ours always a copy's
    // destination; the same size, one level, formats of one family (`hudless_texture`).
    unsafe { list.list.CopyResource(&copy, texture) };
    list.keep(&copy);
    lock(&COPIES).recorded(id, shown, Held { texture: copy, size });
    list.mark_hudless(id);
    hud(H::Copies);
    static TOLD: AtomicBool = AtomicBool::new(false);
    if !TOLD.swap(true, Ordering::Relaxed) {
        tracing::info!(
            ?size,
            pipeline = %pipeline.name,
            "frame generation: the picture without the interface is copied in front of the title's interface composite (first time)"
        );
    }
}

/// The texture of ours copy `id` goes to, made like `target` (in the swap chain's format of its family)
/// the first time and when its size or format changes, with its size; `None` if `target` is no plain 2D
/// texture of a format that is presented.
fn hudless_texture(target: &ID3D12Resource, id: u64) -> Option<(ID3D12Resource, [u32; 2])> {
    // SAFETY: a live texture.
    let desc = unsafe { target.GetDesc() };
    let plain = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1;
    let Some(format) = crate::host::swap_format(desc.Format).filter(|_| plain) else {
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                format = desc.Format.0,
                levels = desc.MipLevels,
                layers = desc.DepthOrArraySize,
                samples = desc.SampleDesc.Count,
                "frame generation: the presented texture cannot be copied for the picture without the interface; none is tagged"
            );
        }
        return None;
    };
    let size = [desc.Width as u32, desc.Height];
    let mut textures = lock(&HUD_TEXTURES);
    if textures.as_ref().is_none_or(|t| t.size != size || t.format != format.0) {
        let device = &crate::host::host()?.device;
        match (hud_texture(device, size, format), hud_texture(device, size, format)) {
            (Ok(a), Ok(b)) => {
                tracing::info!(
                    ?size,
                    format = format.0,
                    "frame generation: two textures made for the picture without the interface (LEONIDA_FG_HUDLESS=0: none)"
                );
                let before = textures.take().map(|t| t.textures);
                *textures = Some(HudTextures { size, format: format.0, textures: [a, b], _before: before });
            }
            (Err(e), _) | (_, Err(e)) => {
                static TOLD: AtomicBool = AtomicBool::new(false);
                if !TOLD.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %e, "frame generation: no texture for the picture without the interface; none is tagged");
                }
                return None;
            }
        }
    }
    textures.as_ref().map(|t| (t.textures[slot(id)].clone(), size))
}

/// A texture of `size` and `format` on the card, a copy's destination for good.
fn hud_texture(device: &ID3D12Device, size: [u32; 2], format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut made)? };
    let made = made.ok_or_else(windows::core::Error::empty)?;
    #[cfg(feature = "diagnostics")]
    crate::census::made(&made, "textures of the picture without the interface (frame generation)");
    Ok(made)
}

/// A host list that recorded copy `id` of the picture without the interface is submitted (in
/// submission order, before the present that follows it).
pub(crate) fn hudless_submitted(id: u64) {
    lock(&COPIES).submitted(id);
}

/// At each present, from [`present_start`] with `generating` (frames are generated now): whether draws
/// are looked at from now on, the texture presented noted (`presented`: the one plane, `None` when two
/// are composed), and the copy that belongs to this present, if any.
fn hudless_at_present(generating: bool, presented: Option<&ID3D12Resource>) -> Option<Held> {
    let on = generating && hudless_switch();
    let was = HUDLESS_ON.swap(on, Ordering::Relaxed);
    if on && !was {
        static TOLD: AtomicBool = AtomicBool::new(false);
        if !TOLD.swap(true, Ordering::Relaxed) {
            tracing::info!(
                "frame generation: the picture without the interface is copied where the title lays its interface on and tagged for the generated frames (LEONIDA_FG_HUDLESS=0: not)"
            );
        }
    }
    if !on {
        if was {
            // Generation went off: nothing older stands for a frame when it comes on again. (The
            // textures stay: a present before may still be read on the card.)
            lock(&COPIES).clear();
        }
        return None;
    }
    let texture = presented?.as_raw() as usize;
    PRESENTED_TEXTURES.note(texture);
    match lock(&COPIES).presented(texture) {
        Taken::Copy(held) => Some(held),
        Taken::Overwritten => {
            hud(H::Overwritten);
            None
        }
        Taken::Nothing => None,
    }
}

/// Every 300 presents while the picture without the interface is wanted: what was copied and tagged.
fn log_hudless(index: u32) {
    if !hudless_switch() {
        return;
    }
    let [copies, tagged, missing, overwritten, composites, again, others] = std::array::from_fn(|i| HUD[i].swap(0, Ordering::Relaxed));
    if !hudless_wanted() && copies + tagged + missing + composites + others == 0 {
        return;
    }
    tracing::info!(
        index,
        copies,
        tagged,
        missing,
        overwritten,
        composites,
        again,
        others,
        "frame generation, the picture without the interface since the last line: copies in front of the interface composite, presents tagged with one, presents with tags that had none, copies overwritten before their present; interface composite draws into a presented texture (again: after a copy in their list), draws of other pipelines into one"
    );
}

#[cfg(test)]
mod hudless_tests {
    use super::{HudCopies, INTERFACE_COMPOSITE, PresentedTextures, Taken, is_interface_composite, slot, switch_on};
    use std::ffi::OsStr;

    #[test]
    fn hudless_the_interface_composite_is_one_triangle_of_both_shaders() {
        let [vertex, pixel] = INTERFACE_COMPOSITE;
        assert!(is_interface_composite(true, &[vertex, pixel]));
        assert!(is_interface_composite(true, &[pixel, vertex]));
        // Not as three vertices and one instance (an indexed draw, instances, more vertices).
        assert!(!is_interface_composite(false, &[vertex, pixel]));
        // Not with one of the two shaders alone, nor with others.
        assert!(!is_interface_composite(true, &[vertex]));
        assert!(!is_interface_composite(true, &[pixel, "0123456789abcdef"]));
        assert!(!is_interface_composite(true, &[]));
    }

    #[test]
    fn hudless_switch_is_on_unless_zero() {
        assert!(switch_on(None));
        assert!(switch_on(Some(OsStr::new("1"))));
        assert!(switch_on(Some(OsStr::new(""))));
        assert!(!switch_on(Some(OsStr::new("0"))));
        assert!(!switch_on(Some(OsStr::new(" 0 "))));
    }

    #[test]
    fn hudless_presented_textures_are_the_last_four() {
        let presented = PresentedTextures::new();
        assert!(!presented.has(0));
        assert!(!presented.has(0xa000));
        // The title's two, in turn: noted once each.
        for _ in 0..3 {
            presented.note(0xa000);
            presented.note(0xb000);
        }
        assert!(presented.has(0xa000) && presented.has(0xb000));
        presented.note(0);
        assert!(!presented.has(0));
        // Four others (a resize): the first two are gone.
        for t in [0xc000, 0xd000, 0xe000, 0xf000] {
            presented.note(t);
        }
        assert!(!presented.has(0xa000) && !presented.has(0xb000));
        assert!(presented.has(0xc000) && presented.has(0xf000));
    }

    #[test]
    fn hudless_copies_take_turns() {
        assert_eq!(slot(1), 1);
        assert_eq!(slot(2), 0);
        assert_eq!(slot(3), 1);
        assert_ne!(slot(41), slot(42));
    }

    #[test]
    fn hudless_a_present_takes_the_first_copy_submitted_since_its_last() {
        let (a, b) = (0xa000, 0xb000);
        let mut copies = HudCopies::new();
        // Recorded, not submitted: nothing for the present.
        copies.recorded(1, a, "frame 1");
        assert_eq!(copies.presented(a), Taken::Nothing);
        // Its list submitted after that present: the next present of the texture takes it.
        copies.submitted(1);
        assert_eq!(copies.presented(b), Taken::Nothing);
        assert_eq!(copies.presented(a), Taken::Copy("frame 1"));
        assert_eq!(copies.presented(a), Taken::Nothing);
        // Lists submitted in another order than recorded; a number submitted twice or never recorded.
        copies.recorded(2, b, "frame 2");
        copies.recorded(3, a, "frame 3");
        copies.submitted(3);
        copies.submitted(2);
        copies.submitted(2);
        copies.submitted(99);
        assert_eq!(copies.presented(b), Taken::Copy("frame 2"));
        assert_eq!(copies.presented(a), Taken::Copy("frame 3"));
        // Two copies of one texture before its present (two lists with the composite): the first,
        // and the other is let go with it.
        copies.recorded(4, a, "first");
        copies.recorded(5, a, "second");
        copies.submitted(4);
        copies.submitted(5);
        assert_eq!(copies.presented(a), Taken::Copy("first"));
        assert_eq!(copies.presented(a), Taken::Nothing);
    }

    #[test]
    fn hudless_a_copy_made_over_before_its_present_is_not_tagged() {
        let a = 0xa000;
        let mut copies = HudCopies::new();
        // Three copies before the present: the third went into the first one's texture.
        for id in [6, 7, 8] {
            copies.recorded(id, a, id);
            copies.submitted(id);
        }
        assert_eq!(slot(6), slot(8));
        assert_eq!(copies.presented(a), Taken::Overwritten);
        assert_eq!(copies.presented(a), Taken::Nothing);
    }

    #[test]
    fn hudless_old_copies_are_let_go() {
        let (a, b) = (0xa000, 0xb000);
        let mut copies = HudCopies::new();
        // A list never submitted: its copy is let go 16 numbers later.
        copies.recorded(1, a, 1);
        copies.recorded(17, b, 17);
        copies.submitted(1);
        assert_eq!(copies.presented(a), Taken::Nothing);
        assert_eq!(copies.pending.len(), 1);
        // Copies of a texture never presented: no more than eight are kept.
        let mut copies = HudCopies::new();
        for id in 1..=20u64 {
            copies.recorded(id, b, id);
            copies.submitted(id);
        }
        assert_eq!(copies.submitted.len(), 8);
        assert!(copies.pending.is_empty());
        copies.clear();
        assert!(copies.submitted.is_empty());
    }
}

/// Leonida: whether upscales and the G-buffer pass hand their depth, motion vectors and numbers over: Streamline
/// presents ([`active`]), or FidelityFX's frame interpolation swap chain does (`crate::fsr`).
pub(crate) fn collecting() -> bool {
    state().is_some() || crate::fsr::live_swap_chain()
}

/// Leonida: what the last upscale (or G-buffer pass) handed over, for FSR 3 frame generation (`crate::fsr`): its
/// numbers, and the host copies of its depth and motion vectors with the states they are in at the present.
pub(crate) struct Inputs {
    pub(crate) render: [u32; 2],
    pub(crate) jitter: [f32; 2],
    pub(crate) mv_pixels: [f32; 2],
    pub(crate) near: f32,
    pub(crate) far: f32,
    pub(crate) reset: bool,
    pub(crate) depth: (ID3D12Resource, u32),
    pub(crate) motion: (ID3D12Resource, u32),
    /// An upscale ran since the last present.
    pub(crate) fresh: bool,
}

/// Leonida: at a present without Streamline ([`present_start`] takes them with it): [`Inputs`], if anything was
/// handed over and its title resources are still there.
pub(crate) fn inputs_for_present() -> Option<Inputs> {
    if state().is_some() {
        return None;
    }
    // The G-buffer pass of the frame this present shows (submitted before it), as in `present_start`.
    gbuffer_at_present();
    let fresh = TAGGED.swap(false, Ordering::Relaxed);
    let latest = LATEST.lock().unwrap_or_else(|e| e.into_inner());
    let l = latest.as_ref()?;
    // As in `present_start`: only a title resource that is still one, and its host copy as it is.
    let look = |title: usize| {
        let this = title as crate::object::This;
        if this.is_null() || !crate::resource::is_resource(this) {
            return None;
        }
        let copy = crate::resource::made_copy(this)?;
        let state = crate::host::legal_state(&copy.texture, copy.state.load(Ordering::Relaxed));
        Some((copy.texture.clone(), state))
    };
    Some(Inputs {
        render: l.render,
        jitter: l.jitter,
        mv_pixels: l.mv_pixels,
        near: l.near,
        far: l.far,
        reset: l.reset,
        depth: look(l.depth)?,
        motion: look(l.motion)?,
        fresh,
    })
}

#[cfg(test)]
mod defer_enable_tests {
    use super::{Latest, effective_frames, resolve_latest, should_poll_options};

    fn sample_latest(depth: usize, motion: usize) -> Latest {
        Latest {
            depth,
            motion,
            render: [1280, 720],
            jitter: [0.0; 2],
            mv_pixels: [1.0; 2],
            near: 10000.0,
            far: 0.15,
            reset: false,
            mv_jittered: false,
        }
    }

    #[test]
    fn constants_follow_mv_jittered() {
        let unjittered = super::constants(&sample_latest(0, 0));
        assert_eq!(unjittered.motionVectorsJittered, super::sl::Boolean::eFalse);
        let jittered = super::constants(&Latest { mv_jittered: true, ..sample_latest(0, 0) });
        assert_eq!(jittered.motionVectorsJittered, super::sl::Boolean::eTrue);
    }

    #[test]
    fn stays_off_until_first_inputs_then_clamps_to_card_max() {
        assert_eq!(effective_frames(1, 5, false, true, None), 0);
        assert_eq!(effective_frames(3, 1, false, true, Some(0)), 0);
        assert_eq!(effective_frames(0, 5, false, true, Some(0)), 0);
        assert_eq!(effective_frames(1, 5, true, true, Some(0)), 1);
        assert_eq!(effective_frames(5, 2, true, true, Some(0)), 2);
        assert_eq!(effective_frames(0, 5, true, true, Some(2)), 0);
    }

    #[test]
    fn unmapped_present_blocks_enable_but_allows_disable() {
        // Before arming: an unmapped present stays off even when asked > 0.
        assert_eq!(effective_frames(1, 5, false, false, None), 0);
        assert_eq!(effective_frames(2, 5, false, false, Some(0)), 0);
        // After arming and turning off: re-enabling waits for a mapped present.
        assert_eq!(effective_frames(1, 5, true, false, Some(0)), 0);
        // While already generating: transient unmapped presents keep the current mode (no churn),
        // but an explicit off request (asked == 0) disables immediately.
        assert_eq!(effective_frames(1, 5, true, false, Some(1)), 1);
        assert_eq!(effective_frames(2, 5, true, false, Some(1)), 1);
        assert_eq!(effective_frames(0, 5, true, false, Some(1)), 0);
    }

    #[test]
    fn polls_on_first_present_on_first_inputs_and_every_eighth_present() {
        // First present always initializes DLSS-G options.
        assert!(should_poll_options(None, 1, false, false));
        // Waiting in menus: only periodic 8-frame polls.
        assert!(!should_poll_options(Some(0), 5, false, false));
        assert!(should_poll_options(Some(0), 8, false, false));
        // First world present on a non-multiple-of-8 frame enables immediately.
        assert!(should_poll_options(Some(0), 3327, true, false));
        // Once inputs have arrived, no extra per-frame polling even if user turned FG off.
        assert!(!should_poll_options(Some(0), 3329, true, true));
        assert!(!should_poll_options(Some(1), 3329, true, true));
        assert!(should_poll_options(Some(0), 3336, true, true));
    }

    #[test]
    fn nonzero_handles_without_host_copies_do_not_arm_frame_generation() {
        let mut had_inputs = false;
        let first = Some(sample_latest(0x1000, 0x2000));

        // Stretch fallback passes nonzero handles, but neither has a host copy yet.
        let found = resolve_latest(first, |_| Option::<u32>::None);
        let has_inputs = had_inputs || found.is_some();
        assert!(!has_inputs);
        assert_eq!(effective_frames(1, 5, has_inputs, true, Some(0)), 0);
        assert!(!should_poll_options(Some(0), 17, has_inputs, had_inputs));
        assert!(!had_inputs);

        // Only depth has a host copy; motion is still missing -> still stays off.
        let found = resolve_latest(first, |h| (h == 0x1000).then_some(1u32));
        let has_inputs = had_inputs || found.is_some();
        assert!(!has_inputs);
        assert_eq!(effective_frames(1, 5, has_inputs, true, Some(0)), 0);

        // Both host copies resolve -> arms immediately on a non-multiple-of-8 present.
        let found = resolve_latest(first, |h| Some(h as u32));
        let has_inputs = had_inputs || found.is_some();
        assert!(has_inputs);
        assert!(should_poll_options(Some(0), 19, has_inputs, had_inputs));
        had_inputs |= has_inputs;
        assert_eq!(effective_frames(1, 5, has_inputs, true, Some(0)), 1);

        // Later transient lookup miss does not disarm or churn options.
        let found = resolve_latest(first, |_| Option::<u32>::None);
        let has_inputs = had_inputs || found.is_some();
        assert!(has_inputs);
        assert_eq!(effective_frames(1, 5, has_inputs, true, Some(1)), 1);
    }
}


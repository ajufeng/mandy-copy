//! Clock-model frame pacer (`FramePacer`), faithfully ported from `runtime/src/frame_pacer.h`.
//!
//! Features:
//! - Injectable [`Clock`] trait ([`SteadyClock`] for production, [`ManualClock`] for
//!   deterministic Layer 1 unit tests).
//! - Regular refresh-period vblank grid (`epoch + n * period_us`), per-event offsets
//!   (`Origin`, `Vblank`, `Flip`), delayed-frame catch-up, latency-bounded in-flight queue
//!   with mailbox replacement on overflow, and `ImmediateThresholdPercent` tearing decision.
//! - Continues advancing independently while the window is minimized (`0x0` extent) so
//!   title presentation watchdogs never trip.
//! - Optional `VK_KHR_present_id` / `VK_KHR_present_wait` latency statistics hook
//!   ([`PresentWaitStats`]).
//! - Immediate wakeup of all waiters on `suspend()`, `mark_device_lost()`, or `Drop`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, MutexGuard};

use super::inner::PacerInner;

/// Sentinel deadline representing an infinite wait (no timeout).
pub const NO_DEADLINE_US: u64 = u64::MAX;

/// Sentinel timeout in milliseconds representing an infinite wait (`INFINITE`).
pub const INFINITE_TIMEOUT_MS: u32 = u32::MAX;

/// Ring buffer capacity for recent frame-interval and latency percentile samples.
pub const FRAME_PACING_WINDOW: usize = 1024;

/// Maximum retained per-token frame statistics records.
pub(super) const MAX_STAT_RECORDS: usize = 64;

/// Frame event kind matching console `ScheduleFrameEventX` / `WaitFrameEventX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum FrameEventKind {
    /// Frame origin event (issues a consecutive frame token on wait completion).
    Origin = 0,
    /// Display vblank event.
    Vblank = 1,
    /// Display flip completion event.
    Flip = 2,
}

impl FrameEventKind {
    /// Number of distinct event kinds.
    pub const COUNT: usize = 3;

    /// Converts a raw numeric kind to [`FrameEventKind`].
    #[inline]
    pub const fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Origin),
            1 => Some(Self::Vblank),
            2 => Some(Self::Flip),
            _ => None,
        }
    }

    #[inline]
    pub(super) const fn index(self) -> usize {
        self as usize
    }
}

/// Flags passed to [`crate::FramePacer::wait_frame_event`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameWaitFlags(pub u32);

impl FrameWaitFlags {
    /// No special wait behavior.
    pub const NONE: Self = Self(0);
    /// Issue a consecutive frame token even when `Origin` wait times out (returns `TimedOutWithToken`).
    pub const TOKEN_ON_TIMEOUT: Self = Self(2);
    /// Alias matching `frame_pacer.h`'s `wait_flag_current_token`.
    pub const CURRENT_TOKEN: Self = Self::TOKEN_ON_TIMEOUT;

    /// Returns `true` if `TOKEN_ON_TIMEOUT` is set.
    #[inline]
    pub const fn token_on_timeout(self) -> bool {
        (self.0 & Self::TOKEN_ON_TIMEOUT.0) != 0
    }
}

/// Bitmask of frame statistic types requested from [`crate::FramePacer::get_frame_statistics`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameStatMask(pub u32);

impl FrameStatMask {
    /// Interval metadata (reserved).
    pub const FRAME_INTERVAL: Self = Self(0x01);
    /// Origin frame-event timestamp.
    pub const FRAME_EVENT: Self = Self(0x02);
    /// Render completion (reserved).
    pub const RENDER: Self = Self(0x04);
    /// Present submission timestamp.
    pub const PRESENT: Self = Self(0x08);
    /// Display flip / scanout timestamp.
    pub const DISPLAY: Self = Self(0x10);

    /// Combines two masks.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all bits of `flag` are present.
    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// How a presented frame is synchronized to the display.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PresentSync {
    /// Wait for the next vblank (FIFO).
    #[default]
    Vblank,
    /// Present immediately mid-scan (tearing allowed within `ImmediateThresholdPercent`).
    Immediate,
}

/// Decides whether a late frame should tear immediately or wait for the next vblank
/// according to `ImmediateThresholdPercent`.
#[inline]
pub fn decide_present_sync(
    late_by_us: u64,
    interval_us: u32,
    threshold_percent: f32,
) -> PresentSync {
    if threshold_percent.is_nan() || threshold_percent <= 0.0 || late_by_us == 0 || interval_us == 0
    {
        return PresentSync::Vblank;
    }
    let scanned_percent = 100.0 * (late_by_us % u64::from(interval_us)) as f64 / f64::from(interval_us);
    if scanned_percent <= f64::from(threshold_percent.min(100.0)) {
        PresentSync::Immediate
    } else {
        PresentSync::Vblank
    }
}

/// Percentage of the scanout period elapsed for a frame displayed mid-scan (`0.0` at vblank).
#[inline]
pub fn scan_percent(late_by_us: u64, interval_us: u32) -> f32 {
    if interval_us == 0 {
        0.0
    } else {
        (100.0 * (late_by_us % u64::from(interval_us)) as f64 / f64::from(interval_us)) as f32
    }
}

/// Status returned by pacer configuration and wait operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacerStatus {
    /// Operation succeeded.
    Ok,
    /// Wait timed out, but a consecutive token was issued because `TOKEN_ON_TIMEOUT` was set (`S_FALSE`).
    TimedOutWithToken,
    /// Wait timed out without issuing a token (`WAIT_TIMEOUT`).
    Timeout,
    /// Invalid argument (`E_INVALIDARG`).
    InvalidArg,
    /// Pacer is suspended, unconfigured, shutting down, or device-lost (`ERROR_INVALID_STATE`).
    InvalidState,
    /// Underlying Vulkan device was lost (`DXGI_ERROR_DEVICE_REMOVED`).
    DeviceLost,
}

/// Outcome of [`crate::FramePacer::wait_frame_event`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameWaitOutcome {
    /// Result status.
    pub status: PacerStatus,
    /// Newly issued frame token (non-zero for `Origin` on `Ok` or `TimedOutWithToken`).
    pub token: Option<u64>,
}

/// Token validation classification returned by [`crate::FramePacer::check_present_token`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenIssue {
    /// Valid monotonic token.
    None,
    /// Token `0` (null/unpaced present such as a loading screen).
    NullToken,
    /// Older than the most recently presented token.
    Stale,
    /// Identical to the most recently presented token.
    Repeated,
}

/// Lateness measurement for a frame about to be presented.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PresentTiming {
    /// Microseconds past the frame's target vblank (`0` if on time or unpaced).
    pub late_us: u64,
    /// Active refresh period in microseconds (`0` if unpaced or uncapped).
    pub period_us: u32,
}

/// Single frame statistic entry matching `GetFrameStatisticsX`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameStatistic {
    /// Which statistic type (`FrameStatMask::FRAME_EVENT`, `PRESENT`, or `DISPLAY`).
    pub stat_type: u32,
    /// Display plane index (0 for primary).
    pub plane_index: u32,
    /// Associated frame token.
    pub token: u64,
    /// Pacer clock timestamp in microseconds.
    pub time_us: u64,
    /// Scanout percentage for mid-scan displays (`0.0` at vblank).
    pub percent_scanned: f32,
}

/// Percentile summary over the most recent [`FRAME_PACING_WINDOW`] presented frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramePacingSummary {
    /// Total presented frames recorded.
    pub frames: u64,
    /// Number of present-to-present interval samples retained (`<= FRAME_PACING_WINDOW`).
    pub samples: u64,
    /// Active target period in microseconds (`0` when unpaced or uncapped).
    pub target_interval_us: u32,
    /// Mean present-to-present interval in microseconds.
    pub mean_us: f64,
    /// `mean_us - target_interval_us` (`0.0` when unpaced/uncapped or `samples == 0`).
    pub drift_us: f64,
    /// 50th percentile frame interval in microseconds.
    pub p50_us: u64,
    /// 95th percentile frame interval in microseconds.
    pub p95_us: u64,
    /// 99th percentile frame interval in microseconds.
    pub p99_us: u64,
    /// Number of origin-to-present latency samples retained.
    pub latency_samples: u64,
    /// 50th percentile origin-to-present latency in microseconds.
    pub latency_p50_us: u64,
    /// 95th percentile origin-to-present latency in microseconds.
    pub latency_p95_us: u64,
    /// 99th percentile origin-to-present latency in microseconds.
    pub latency_p99_us: u64,
}

/// Optional `VK_KHR_present_id` / `VK_KHR_present_wait` presentation statistics snapshot.
///
/// Used purely for telemetry and drift observability (never required for pacing liveness).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PresentWaitStats {
    /// Last `presentId` confirmed retired via `vkWaitForPresentKHR`.
    pub last_completed_present_id: u64,
    /// Total `vkWaitForPresentKHR` samples recorded.
    pub samples: u64,
    /// Most recent measured submit-to-display latency in microseconds.
    pub last_wait_latency_us: u64,
    /// Exponential moving average of submit-to-display latency in microseconds.
    pub ema_wait_latency_us: f64,
}

/// Injectable monotonic microsecond clock for [`crate::FramePacer`].
pub trait Clock: Send + Sync {
    /// Current monotonic timestamp in microseconds.
    fn now_us(&self) -> u64;

    /// Waits on `cv` with `guard` held until notified, `deadline_us` passes, or spuriously.
    fn wait<'a>(
        &self,
        guard: &mut MutexGuard<'a, PacerInner>,
        cv: &Condvar,
        deadline_us: u64,
    );

    /// Registers a wakeup callback invoked whenever a fake/manual clock advances time.
    fn set_wake(&self, _wake: Option<Arc<dyn Fn() + Send + Sync>>) {}
}

/// Production wall-clock [`Clock`] backed by `std::time::Instant`.
pub struct SteadyClock {
    start: Instant,
}

impl SteadyClock {
    /// Creates a new [`SteadyClock`] anchored at `Instant::now()`.
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Default for SteadyClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SteadyClock {
    fn now_us(&self) -> u64 {
        self.start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
    }

    fn wait<'a>(
        &self,
        guard: &mut MutexGuard<'a, PacerInner>,
        cv: &Condvar,
        deadline_us: u64,
    ) {
        if deadline_us == NO_DEADLINE_US {
            cv.wait(guard);
        } else if let Some(target) = self.start.checked_add(Duration::from_micros(deadline_us)) {
            let _ = cv.wait_until(guard, target);
        } else {
            cv.wait(guard);
        }
    }
}

/// Deterministic manual [`Clock`] that only advances when tests call [`Self::advance_us`].
pub struct ManualClock {
    now_us: AtomicU64,
    wake: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

impl ManualClock {
    /// Creates a new [`ManualClock`] starting at `0` microseconds.
    pub fn new() -> Self {
        Self {
            now_us: AtomicU64::new(0),
            wake: Mutex::new(None),
        }
    }

    /// Advances simulated time by `delta_us` microseconds (saturating on overflow) and wakes any waiting pacer threads.
    pub fn advance_us(&self, delta_us: u64) {
        let mut cur = self.now_us.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(delta_us);
            match self
                .now_us
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let cb = self.wake.lock().clone();
        if let Some(wake) = cb {
            wake();
        }
    }

    /// Sets simulated time directly (monotonically forward) and wakes waiting threads.
    pub fn set_us(&self, time_us: u64) {
        self.now_us.store(time_us, Ordering::Release);
        let cb = self.wake.lock().clone();
        if let Some(wake) = cb {
            wake();
        }
    }
}

impl Default for ManualClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for ManualClock {
    fn now_us(&self) -> u64 {
        self.now_us.load(Ordering::Acquire)
    }

    fn wait<'a>(
        &self,
        guard: &mut MutexGuard<'a, PacerInner>,
        cv: &Condvar,
        _deadline_us: u64,
    ) {
        cv.wait(guard);
    }

    fn set_wake(&self, wake: Option<Arc<dyn Fn() + Send + Sync>>) {
        *self.wake.lock() = wake;
    }
}

/// Monotonic frame token generator (`1, 2, 3, ...`; `0` is the null token).
#[derive(Default)]
pub struct FrameTokenSource {
    last: AtomicU64,
}

impl FrameTokenSource {
    /// Creates a fresh token source starting before token `1`.
    pub const fn new() -> Self {
        Self {
            last: AtomicU64::new(0),
        }
    }

    /// Issues the next strictly monotonic frame token (`>= 1`).
    #[inline]
    pub fn issue(&self) -> u64 {
        self.last.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Returns the highest frame token issued so far (`0` if none).
    #[inline]
    pub fn issued(&self) -> u64 {
        self.last.load(Ordering::Acquire)
    }
}

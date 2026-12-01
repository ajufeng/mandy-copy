//! Lightweight rolling FPS and average frame-time tracker for presentation telemetry
//! and live Wayland/window title updates (zero per-frame heap allocations, zero blocking).

use std::fmt::Write as _;
use std::time::{Duration, Instant};

/// Default rolling aggregation window for live FPS and average frame time (`500 ms`).
pub const DEFAULT_FPS_WINDOW: Duration = Duration::from_millis(500);

/// Default periodic `tracing::info!` telemetry cadence for headless and log consumers (`2 s`).
pub const DEFAULT_FPS_LOG_INTERVAL: Duration = Duration::from_secs(2);

/// Point-in-time rolling FPS and average frame-time measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FpsSnapshot {
    /// Frames per second measured over the completed rolling window.
    pub fps: f64,
    /// Mean frame interval in milliseconds over the completed rolling window.
    pub avg_frame_ms: f64,
    /// Number of presented frames accumulated inside the completed window.
    pub sample_frames: u64,
    /// Cumulative presented frames observed since tracker creation.
    pub total_frames: u64,
}

/// Result of recording one presented frame in [`FpsTracker`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FpsUpdate {
    /// Populated once per completed rolling window (default `~500 ms`).
    pub window_snapshot: Option<FpsSnapshot>,
    /// `true` when the periodic telemetry log interval (default `~2 s`) has elapsed.
    pub should_log: bool,
}

/// Allocation-free rolling window FPS and frame-time tracker.
#[derive(Clone, Debug)]
pub struct FpsTracker {
    window_duration: Duration,
    log_interval: Duration,
    window_start: Option<Instant>,
    last_log_at: Option<Instant>,
    window_frames: u64,
    total_frames: u64,
    latest: Option<FpsSnapshot>,
}

impl Default for FpsTracker {
    fn default() -> Self {
        Self::new(DEFAULT_FPS_WINDOW, DEFAULT_FPS_LOG_INTERVAL)
    }
}

impl FpsTracker {
    /// Creates a new tracker with explicit rolling window and periodic log durations.
    pub fn new(window_duration: Duration, log_interval: Duration) -> Self {
        Self {
            window_duration: window_duration.max(Duration::from_millis(1)),
            log_interval: log_interval.max(Duration::from_millis(1)),
            window_start: None,
            last_log_at: None,
            window_frames: 0,
            total_frames: 0,
            latest: None,
        }
    }

    /// Returns the most recently completed [`FpsSnapshot`], if any window has completed.
    #[inline]
    pub const fn latest(&self) -> Option<FpsSnapshot> {
        self.latest
    }

    /// Returns total presented frames observed by this tracker.
    #[inline]
    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// Records a presented frame at timestamp `now` without allocating or blocking.
    pub fn record_frame(&mut self, now: Instant) -> FpsUpdate {
        self.total_frames = self.total_frames.saturating_add(1);
        let Some(start) = self.window_start else {
            self.window_start = Some(now);
            self.last_log_at = Some(now);
            self.window_frames = 0;
            return FpsUpdate::default();
        };

        self.window_frames = self.window_frames.saturating_add(1);
        let elapsed = now.saturating_duration_since(start);
        if elapsed < self.window_duration {
            return FpsUpdate::default();
        }

        let elapsed_secs = elapsed.as_secs_f64();
        let (fps, avg_frame_ms) = if elapsed_secs > 0.0 && self.window_frames > 0 {
            let frames_f = self.window_frames as f64;
            (frames_f / elapsed_secs, (elapsed_secs * 1_000.0) / frames_f)
        } else {
            (0.0, 0.0)
        };

        let snap = FpsSnapshot {
            fps,
            avg_frame_ms,
            sample_frames: self.window_frames,
            total_frames: self.total_frames,
        };
        self.latest = Some(snap);
        self.window_start = Some(now);
        self.window_frames = 0;

        let should_log = match self.last_log_at {
            Some(prev) => now.saturating_duration_since(prev) >= self.log_interval,
            None => true,
        };
        if should_log {
            self.last_log_at = Some(now);
        }

        FpsUpdate {
            window_snapshot: Some(snap),
            should_log,
        }
    }
}

/// Formats `<base_title> — <fps:.1> FPS (<avg_frame_ms:.1> ms)` into caller-owned `out`,
/// reusing its existing heap capacity without allocating once warmed.
pub fn format_window_title(base_title: &str, snap: FpsSnapshot, out: &mut String) {
    out.clear();
    let fps = if snap.fps.is_finite() && snap.fps >= 0.0 {
        snap.fps
    } else {
        0.0
    };
    let ms = if snap.avg_frame_ms.is_finite() && snap.avg_frame_ms >= 0.0 {
        snap.avg_frame_ms
    } else {
        0.0
    };
    let _ = write!(out, "{base_title} — {fps:.1} FPS ({ms:.1} ms)");
}

/// Convenience wrapper returning a formatted window title `String`.
pub fn format_window_title_owned(base_title: &str, snap: FpsSnapshot) -> String {
    let mut out = String::with_capacity(base_title.len() + 32);
    format_window_title(base_title, snap, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_window_computes_steady_60fps_and_2s_log_cadence() {
        let mut tracker = FpsTracker::new(Duration::from_millis(500), Duration::from_secs(2));
        let t0 = Instant::now();
        let frame_dt = Duration::from_nanos(16_666_667); // ~60 Hz

        let mut snapshots = Vec::new();
        let mut log_hits = 0usize;

        // Simulate 4.5 seconds (270 frames at 60 Hz).
        for i in 0..=270u32 {
            let upd = tracker.record_frame(t0 + frame_dt * i);
            if let Some(snap) = upd.window_snapshot {
                snapshots.push(snap);
            }
            if upd.should_log {
                log_hits += 1;
            }
        }

        assert!(
            snapshots.len() >= 8,
            "expected >= 8 500ms windows across 4.5s, got {}",
            snapshots.len()
        );
        for snap in &snapshots {
            assert!(
                (snap.fps - 60.0).abs() < 0.25,
                "expected ~60.0 FPS, got {}",
                snap.fps
            );
            assert!(
                (snap.avg_frame_ms - 16.667).abs() < 0.1,
                "expected ~16.7 ms frame time, got {}",
                snap.avg_frame_ms
            );
            assert!(snap.sample_frames >= 30);
        }
        assert_eq!(log_hits, 2, "expected 2 periodic 2s log triggers across 4.5s");
        assert_eq!(tracker.total_frames(), 271);
    }

    #[test]
    fn format_window_title_matches_expected_layout_and_reuses_capacity() {
        let snap = FpsSnapshot {
            fps: 60.0,
            avg_frame_ms: 16.666_667,
            sample_frames: 30,
            total_frames: 120,
        };
        let mut buf = String::with_capacity(64);
        let initial_ptr = buf.as_ptr();
        let initial_cap = buf.capacity();

        format_window_title("Leonida", snap, &mut buf);
        assert_eq!(buf, "Leonida — 60.0 FPS (16.7 ms)");
        assert_eq!(buf.as_ptr(), initial_ptr);
        assert_eq!(buf.capacity(), initial_cap);

        let snap2 = FpsSnapshot {
            fps: 30.24,
            avg_frame_ms: 33.07,
            sample_frames: 15,
            total_frames: 135,
        };
        format_window_title("Leonida", snap2, &mut buf);
        assert_eq!(buf, "Leonida — 30.2 FPS (33.1 ms)");
        assert_eq!(buf.as_ptr(), initial_ptr);

        assert_eq!(
            format_window_title_owned("Leonida", snap),
            "Leonida — 60.0 FPS (16.7 ms)"
        );
    }

    #[test]
    fn non_finite_values_clamp_safely_in_title_formatter() {
        let bad = FpsSnapshot {
            fps: f64::NAN,
            avg_frame_ms: f64::INFINITY,
            sample_frames: 0,
            total_frames: 0,
        };
        assert_eq!(
            format_window_title_owned("Leonida", bad),
            "Leonida — 0.0 FPS (0.0 ms)"
        );
    }
}

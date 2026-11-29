//! Lock-free runtime telemetry counters, rolling frame-time percentiles, JSON & HUD formatting.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::DiagError;

/// Default rolling window size for frame-time percentile tracking (power of two).
pub const DEFAULT_FRAME_TIME_WINDOW: usize = 256;
/// Maximum allowed rolling window size for frame-time samples.
const MAX_FRAME_TIME_WINDOW: usize = 16_384;
/// High bit tagging initialized frame-time ring slots so concurrent snapshots never observe
/// unwritten `0` µs placeholders during warmup while preserving legitimate `0` µs samples.
const FRAME_TIME_VALID_BIT: u64 = 1u64 << 63;
/// Mask extracting the 63-bit microsecond payload from a tagged frame-time slot.
const FRAME_TIME_VALUE_MASK: u64 = FRAME_TIME_VALID_BIT - 1;

/// Rolling frame-time percentile statistics in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameTimeStats {
    /// Number of valid frame-time samples included in these percentiles.
    pub sample_count: u32,
    /// Minimum observed frame time in microseconds.
    pub min_us: u64,
    /// Mean observed frame time in microseconds.
    pub avg_us: u64,
    /// 50th percentile (median) frame time in microseconds.
    pub p50_us: u64,
    /// 95th percentile frame time in microseconds.
    pub p95_us: u64,
    /// 99th percentile frame time in microseconds.
    pub p99_us: u64,
    /// Maximum observed frame time in microseconds.
    pub max_us: u64,
}

impl FrameTimeStats {
    /// Computes percentile statistics from an arbitrary slice of microsecond frame times.
    pub fn from_samples(samples: &[u64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let n = sorted.len();
        let sum: u128 = sorted.iter().map(|&v| u128::from(v)).sum();
        let avg_us = (sum / n as u128).min(u128::from(u64::MAX)) as u64;

        Self {
            sample_count: n.min(u32::MAX as usize) as u32,
            min_us: sorted[0],
            avg_us,
            p50_us: nearest_rank_percentile(&sorted, 50),
            p95_us: nearest_rank_percentile(&sorted, 95),
            p99_us: nearest_rank_percentile(&sorted, 99),
            max_us: sorted[n - 1],
        }
    }

    /// Estimated frames per second derived from [`Self::p50_us`] (`0.0` when empty or zero).
    #[inline]
    pub fn fps_from_p50(&self) -> f64 {
        if self.p50_us == 0 {
            0.0
        } else {
            1_000_000.0 / (self.p50_us as f64)
        }
    }
}

#[inline]
fn nearest_rank_percentile(sorted: &[u64], pct: usize) -> u64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    let rank = (u128::try_from(pct).unwrap_or(0) * u128::try_from(n).unwrap_or(0)).div_ceil(100);
    let idx = usize::try_from(rank.saturating_sub(1))
        .unwrap_or(n - 1)
        .min(n - 1);
    sorted[idx]
}

/// Point-in-time snapshot of all runtime telemetry counters and frame-time percentiles.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub frames_presented: u64,
    pub submits_total: u64,
    pub draws_total: u64,
    pub dispatches_total: u64,
    pub pso_hits: u64,
    pub pso_misses: u64,
    pub pso_slow_builds_500ms: u64,
    pub veh_faults: u64,
    pub dirty_frames_scanned: u64,
    pub staging_bytes: u64,
    pub quiescence_releases: u64,
    pub device_lost_count: u64,
    pub frame_times: FrameTimeStats,
}

impl TelemetrySnapshot {
    /// Returns PSO cache hit ratio in `[0.0, 1.0]` (`1.0` when zero lookups occurred).
    #[inline]
    pub fn pso_hit_rate(&self) -> f64 {
        let total = self.pso_hits.saturating_add(self.pso_misses);
        if total == 0 {
            1.0
        } else {
            (self.pso_hits as f64) / (total as f64)
        }
    }

    /// Serializes this snapshot as compact JSON.
    pub fn to_json(&self) -> Result<String, DiagError> {
        Ok(serde_json::to_string(self)?)
    }

    /// Serializes this snapshot as pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, DiagError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Formats a compact single-line HUD summary suitable for window titles or overlay banners.
    pub fn format_hud_line(&self) -> String {
        let ft = self.frame_times;
        let fps = ft.fps_from_p50();
        let p50_ms = ft.p50_us as f64 / 1000.0;
        let p95_ms = ft.p95_us as f64 / 1000.0;
        let p99_ms = ft.p99_us as f64 / 1000.0;
        let max_ms = ft.max_us as f64 / 1000.0;
        let staging_mib = self.staging_bytes as f64 / (1024.0 * 1024.0);

        format!(
            "FPS:{fps:.1} (p50:{p50_ms:.2}ms p95:{p95_ms:.2}ms p99:{p99_ms:.2}ms max:{max_ms:.2}ms) | \
             frames:{} sub:{} draws:{} disp:{} | \
             PSO:{}/{} (slow:{}) | \
             VEH:{} dirty:{} stg:{staging_mib:.2}MiB | \
             qrel:{} lost:{}",
            self.frames_presented,
            self.submits_total,
            self.draws_total,
            self.dispatches_total,
            self.pso_hits,
            self.pso_misses,
            self.pso_slow_builds_500ms,
            self.veh_faults,
            self.dirty_frames_scanned,
            self.quiescence_releases,
            self.device_lost_count,
        )
    }
}

/// Lock-free live telemetry recorder safe for concurrent hot-path updates across all threads.
pub struct TelemetryRecorder {
    frames_presented: AtomicU64,
    submits_total: AtomicU64,
    draws_total: AtomicU64,
    dispatches_total: AtomicU64,
    pso_hits: AtomicU64,
    pso_misses: AtomicU64,
    pso_slow_builds_500ms: AtomicU64,
    veh_faults: AtomicU64,
    dirty_frames_scanned: AtomicU64,
    staging_bytes: AtomicU64,
    quiescence_releases: AtomicU64,
    device_lost_count: AtomicU64,
    frame_time_cursor: AtomicU64,
    frame_time_mask: usize,
    frame_time_ring_us: Box<[AtomicU64]>,
}

impl Default for TelemetryRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl TelemetryRecorder {
    /// Creates a recorder with [`DEFAULT_FRAME_TIME_WINDOW`] (256) rolling frame-time samples.
    pub fn new() -> Self {
        Self::with_frame_window(DEFAULT_FRAME_TIME_WINDOW)
    }

    /// Creates a recorder with a rolling frame-time window rounded up to the next power of two.
    pub fn with_frame_window(min_window: usize) -> Self {
        let cap = min_window
            .clamp(2, MAX_FRAME_TIME_WINDOW)
            .next_power_of_two();
        let mut ring = Vec::with_capacity(cap);
        for _ in 0..cap {
            ring.push(AtomicU64::new(0));
        }
        Self {
            frames_presented: AtomicU64::new(0),
            submits_total: AtomicU64::new(0),
            draws_total: AtomicU64::new(0),
            dispatches_total: AtomicU64::new(0),
            pso_hits: AtomicU64::new(0),
            pso_misses: AtomicU64::new(0),
            pso_slow_builds_500ms: AtomicU64::new(0),
            veh_faults: AtomicU64::new(0),
            dirty_frames_scanned: AtomicU64::new(0),
            staging_bytes: AtomicU64::new(0),
            quiescence_releases: AtomicU64::new(0),
            device_lost_count: AtomicU64::new(0),
            frame_time_cursor: AtomicU64::new(0),
            frame_time_mask: cap - 1,
            frame_time_ring_us: ring.into_boxed_slice(),
        }
    }

    /// Returns the fixed capacity of the rolling frame-time ring.
    #[inline]
    pub fn frame_window_capacity(&self) -> usize {
        self.frame_time_ring_us.len()
    }

    #[inline]
    pub fn inc_frames_presented(&self) {
        self.frames_presented.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_submits(&self, count: u64) {
        self.submits_total.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_draws(&self, count: u64) {
        self.draws_total.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_dispatches(&self, count: u64) {
        self.dispatches_total.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_pso_hits(&self, count: u64) {
        self.pso_hits.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_pso_misses(&self, count: u64) {
        self.pso_misses.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_pso_slow_builds_500ms(&self, count: u64) {
        self.pso_slow_builds_500ms
            .fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_veh_faults(&self, count: u64) {
        self.veh_faults.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_dirty_frames_scanned(&self, count: u64) {
        self.dirty_frames_scanned
            .fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_staging_bytes(&self, bytes: u64) {
        self.staging_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_quiescence_releases(&self, count: u64) {
        self.quiescence_releases.fetch_add(count, Ordering::Relaxed);
    }

    #[inline]
    pub fn inc_device_lost(&self) {
        self.device_lost_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Records a single frame duration sample in microseconds into the rolling ring.
    #[inline]
    pub fn record_frame_time_us(&self, duration_us: u64) {
        let idx = (self.frame_time_cursor.fetch_add(1, Ordering::Relaxed) as usize)
            & self.frame_time_mask;
        let tagged = duration_us.min(FRAME_TIME_VALUE_MASK) | FRAME_TIME_VALID_BIT;
        self.frame_time_ring_us[idx].store(tagged, Ordering::Release);
    }

    /// Records a [`Duration`] into the rolling frame-time ring.
    #[inline]
    pub fn record_frame_duration(&self, duration: Duration) {
        let us = duration.as_micros().min(u128::from(FRAME_TIME_VALUE_MASK)) as u64;
        self.record_frame_time_us(us);
    }

    /// Convenience helper incrementing `frames_presented` and recording the frame duration.
    #[inline]
    pub fn record_present(&self, duration: Duration) {
        self.inc_frames_presented();
        self.record_frame_duration(duration);
    }

    /// Captures a point-in-time [`TelemetrySnapshot`] with computed frame-time percentiles.
    pub fn snapshot(&self) -> TelemetrySnapshot {
        let cap = self.frame_time_ring_us.len();
        let mut samples = Vec::with_capacity(cap);
        for slot in &self.frame_time_ring_us {
            let raw = slot.load(Ordering::Acquire);
            if (raw & FRAME_TIME_VALID_BIT) != 0 {
                samples.push(raw & FRAME_TIME_VALUE_MASK);
            }
        }

        TelemetrySnapshot {
            frames_presented: self.frames_presented.load(Ordering::Relaxed),
            submits_total: self.submits_total.load(Ordering::Relaxed),
            draws_total: self.draws_total.load(Ordering::Relaxed),
            dispatches_total: self.dispatches_total.load(Ordering::Relaxed),
            pso_hits: self.pso_hits.load(Ordering::Relaxed),
            pso_misses: self.pso_misses.load(Ordering::Relaxed),
            pso_slow_builds_500ms: self.pso_slow_builds_500ms.load(Ordering::Relaxed),
            veh_faults: self.veh_faults.load(Ordering::Relaxed),
            dirty_frames_scanned: self.dirty_frames_scanned.load(Ordering::Relaxed),
            staging_bytes: self.staging_bytes.load(Ordering::Relaxed),
            quiescence_releases: self.quiescence_releases.load(Ordering::Relaxed),
            device_lost_count: self.device_lost_count.load(Ordering::Relaxed),
            frame_times: FrameTimeStats::from_samples(&samples),
        }
    }
}

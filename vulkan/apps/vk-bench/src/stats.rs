//! Benchmark harness statistics, counting allocator, GPU context, and Markdown/JSON reporting.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ash::vk;
use serde::Serialize;
use vk_backend::{
    DeviceConfig, InstanceConfig, SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance,
};

// ============================================================================
// Thread-Gated Zero-Overhead Counting Allocator
// ============================================================================

/// Global allocator wrapper forwarding directly to [`System`] while optionally counting
/// current-thread allocations during steady-state zero-alloc verification checks.
pub struct CountingAllocator;

static ACTIVE_TRACKERS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static TLS_TRACKING: Cell<bool> = const { Cell::new(false) };
    static TLS_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TLS_REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static TLS_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[inline]
fn record_alloc(size: usize, is_realloc: bool) {
    if ACTIVE_TRACKERS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let _ = TLS_TRACKING.try_with(|active| {
        if active.get() {
            if is_realloc {
                let _ = TLS_REALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            } else {
                let _ = TLS_ALLOC_COUNT.try_with(|c| c.set(c.get().saturating_add(1)));
            }
            let _ = TLS_ALLOC_BYTES.try_with(|b| b.set(b.get().saturating_add(size)));
        }
    });
}

// SAFETY: Every `GlobalAlloc` method delegates directly to `std::alloc::System` with identical
// arguments. The fast-path guard is a single relaxed atomic load, and per-thread counters use
// `const`-initialized `thread_local!` `Cell`s (no `Drop`, no lazy allocation), so accessing them
// cannot allocate or re-enter `GlobalAlloc`.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size(), false);
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants; forwarded to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` invariants; forwarded to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size(), false);
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` invariants; forwarded to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc(new_size, true);
        // SAFETY: Caller upholds `GlobalAlloc::realloc` invariants; forwarded to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

/// Snapshot of heap allocations observed on the current thread during a scoped check.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocCounts {
    pub allocs: usize,
    pub reallocs: usize,
    pub bytes: usize,
}

impl AllocCounts {
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.allocs == 0 && self.reallocs == 0 && self.bytes == 0
    }
}

/// RAII scope tracking heap allocations strictly on the current thread without cross-thread races.
pub struct AllocTracker;

impl AllocTracker {
    pub fn start() -> Self {
        TLS_ALLOC_COUNT.with(|c| c.set(0));
        TLS_REALLOC_COUNT.with(|c| c.set(0));
        TLS_ALLOC_BYTES.with(|b| b.set(0));
        TLS_TRACKING.with(|a| a.set(true));
        ACTIVE_TRACKERS.fetch_add(1, Ordering::SeqCst);
        Self
    }

    pub fn counts(&self) -> AllocCounts {
        AllocCounts {
            allocs: TLS_ALLOC_COUNT.with(Cell::get),
            reallocs: TLS_REALLOC_COUNT.with(Cell::get),
            bytes: TLS_ALLOC_BYTES.with(Cell::get),
        }
    }
}

impl Drop for AllocTracker {
    fn drop(&mut self) {
        TLS_TRACKING.with(|a| a.set(false));
        ACTIVE_TRACKERS.fetch_sub(1, Ordering::SeqCst);
    }
}

// ============================================================================
// Configuration, Target Checks, Statistics & Report Types
// ============================================================================

/// Runtime benchmark configuration parsed from CLI arguments.
#[derive(Clone, Debug, Default)]
pub struct BenchConfig {
    pub suites: Option<Vec<String>>,
    pub filter: Option<String>,
    pub json_out: Option<String>,
    pub markdown: bool,
    pub quick: bool,
    pub smoke: bool,
    pub no_gpu: bool,
    pub iters_override: Option<usize>,
}

impl BenchConfig {
    /// Returns `true` if a benchmark `(suite, name)` matches the active `--suite` and `--filter`.
    pub fn matches(&self, suite: &str, name: &str) -> bool {
        if let Some(ref target_suites) = self.suites {
            let matched = target_suites
                .iter()
                .any(|s| s.eq_ignore_ascii_case(suite));
            if !matched {
                return false;
            }
        }
        let Some(ref pat) = self.filter else {
            return true;
        };
        let p = pat.to_ascii_lowercase();
        suite.to_ascii_lowercase().contains(&p)
            || name.to_ascii_lowercase().contains(&p)
            || format!("{suite}/{name}").to_ascii_lowercase().contains(&p)
    }

    /// Computes effective `(warmup, iterations)` respecting `--smoke`, `--quick`, and `--iters`.
    pub fn resolve_counts(&self, default_warmup: usize, default_iters: usize) -> (usize, usize) {
        let warmup = if self.smoke {
            default_warmup.min(1)
        } else if self.quick {
            default_warmup.min(2)
        } else {
            default_warmup
        };
        let iters = match self.iters_override {
            Some(n) => n.max(1),
            None if self.smoke => 2,
            None if self.quick => (default_iters / 10).clamp(3, 15),
            None => default_iters.max(1),
        };
        (warmup, iters)
    }
}

/// Plan §1.4 target verification outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum TargetStatus {
    Pass,
    Warn,
    Info,
}

impl TargetStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Warn => "WARN",
            Self::Info => "INFO",
        }
    }
}

/// Optional quantitative performance target evaluated against measured statistics.
#[derive(Clone, Debug)]
pub enum TargetSpec {
    /// Informational metric with no hard threshold.
    Info,
    /// Requires `p50_ns <= limit_ns`.
    MaxP50Ns { label: String, limit_ns: f64 },
    /// Requires `mean_ns <= limit_ns`.
    MaxMeanNs { label: String, limit_ns: f64 },
    /// Explicit pre-evaluated check (e.g. zero-allocation or cache-hit check).
    Explicit { label: String, status: TargetStatus },
}

impl TargetSpec {
    pub fn max_p50_us(limit_us: f64) -> Self {
        Self::MaxP50Ns {
            label: format!("< {limit_us:.0} us"),
            limit_ns: limit_us * 1_000.0,
        }
    }

    pub fn max_p50_ns(limit_ns: f64) -> Self {
        Self::MaxP50Ns {
            label: format!("< {limit_ns:.0} ns"),
            limit_ns,
        }
    }

    pub fn max_mean_ms(limit_ms: f64) -> Self {
        Self::MaxMeanNs {
            label: format!("< {limit_ms:.1} ms"),
            limit_ns: limit_ms * 1_000_000.0,
        }
    }

    pub fn evaluate(&self, p50_ns: f64, mean_ns: f64) -> (Option<String>, TargetStatus) {
        match self {
            Self::Info => (None, TargetStatus::Info),
            Self::MaxP50Ns { label, limit_ns } => {
                let status = if p50_ns <= *limit_ns {
                    TargetStatus::Pass
                } else {
                    TargetStatus::Warn
                };
                (Some(label.clone()), status)
            }
            Self::MaxMeanNs { label, limit_ns } => {
                let status = if mean_ns <= *limit_ns {
                    TargetStatus::Pass
                } else {
                    TargetStatus::Warn
                };
                (Some(label.clone()), status)
            }
            Self::Explicit { label, status } => (Some(label.clone()), *status),
        }
    }
}

/// Structured throughput measurement derived from mean latency.
#[derive(Clone, Debug)]
pub enum Throughput {
    OpsPerSec(f64),
    DrawsPerSec(f64),
    SubmitsPerSec(f64),
    MInstPerSec(f64),
    MWordsPerSec(f64),
    MOpsPerSec(f64),
    MiBPerSec(f64),
    GiBPerSec(f64),
    Fps(f64),
}

impl Throughput {
    pub fn to_parts(&self) -> (Option<f64>, Option<String>) {
        match *self {
            Self::OpsPerSec(v) => (Some(v), Some("ops/s".to_owned())),
            Self::DrawsPerSec(v) => (Some(v), Some("draws/s".to_owned())),
            Self::SubmitsPerSec(v) => (Some(v), Some("submits/s".to_owned())),
            Self::MInstPerSec(v) => (Some(v), Some("M inst/s".to_owned())),
            Self::MWordsPerSec(v) => (Some(v), Some("M words/s".to_owned())),
            Self::MOpsPerSec(v) => (Some(v), Some("M ops/s".to_owned())),
            Self::MiBPerSec(v) => (Some(v), Some("MiB/s".to_owned())),
            Self::GiBPerSec(v) => (Some(v), Some("GiB/s".to_owned())),
            Self::Fps(v) => (Some(v), Some("FPS".to_owned())),
        }
    }
}

/// Computed nanosecond summary statistics for a single benchmark.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleStats {
    pub iterations: usize,
    pub min_ns: f64,
    pub p50_ns: f64,
    pub p95_ns: f64,
    pub p99_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
}

impl SampleStats {
    /// Computes exact min, p50, p95, p99, max, and mean from nanosecond samples.
    /// When `unit_divisor > 1.0`, scales every latency statistic down to per-unit time.
    pub fn from_samples(mut samples_ns: Vec<f64>, unit_divisor: f64) -> Self {
        assert!(!samples_ns.is_empty(), "SampleStats requires >= 1 sample");
        let div = unit_divisor.max(1.0);
        for s in &mut samples_ns {
            *s /= div;
        }
        samples_ns.sort_by(|a, b| a.total_cmp(b));
        let n = samples_ns.len();
        let sum: f64 = samples_ns.iter().sum();
        Self {
            iterations: n,
            min_ns: samples_ns[0],
            p50_ns: percentile(&samples_ns, 0.50),
            p95_ns: percentile(&samples_ns, 0.95),
            p99_ns: percentile(&samples_ns, 0.99),
            max_ns: samples_ns[n - 1],
            mean_ns: sum / (n as f64),
        }
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = ((sorted.len() - 1) as f64 * p).clamp(0.0, (sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - (lo as f64);
        sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}

/// One measured benchmark row in both Markdown and JSON reports.
#[derive(Clone, Debug, Serialize)]
pub struct BenchResult {
    pub suite: String,
    pub name: String,
    pub iterations: usize,
    pub min_ns: f64,
    pub p50_ns: f64,
    pub p95_ns: f64,
    pub p99_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
    pub throughput_value: Option<f64>,
    pub throughput_unit: Option<String>,
    pub target: Option<String>,
    pub status: TargetStatus,
    pub notes: String,
}

impl BenchResult {
    pub fn from_stats(
        suite: &str,
        name: &str,
        stats: SampleStats,
        throughput: Throughput,
        target: TargetSpec,
        notes: impl Into<String>,
    ) -> Self {
        let (throughput_value, throughput_unit) = throughput.to_parts();
        let (target_label, status) = target.evaluate(stats.p50_ns, stats.mean_ns);
        Self {
            suite: suite.to_owned(),
            name: name.to_owned(),
            iterations: stats.iterations,
            min_ns: stats.min_ns,
            p50_ns: stats.p50_ns,
            p95_ns: stats.p95_ns,
            p99_ns: stats.p99_ns,
            max_ns: stats.max_ns,
            mean_ns: stats.mean_ns,
            throughput_value,
            throughput_unit,
            target: target_label,
            status,
            notes: notes.into(),
        }
    }

    pub fn skipped(suite: &str, name: &str, reason: impl Into<String>) -> Self {
        Self {
            suite: suite.to_owned(),
            name: name.to_owned(),
            iterations: 0,
            min_ns: 0.0,
            p50_ns: 0.0,
            p95_ns: 0.0,
            p99_ns: 0.0,
            max_ns: 0.0,
            mean_ns: 0.0,
            throughput_value: None,
            throughput_unit: None,
            target: None,
            status: TargetStatus::Info,
            notes: reason.into(),
        }
    }
}

/// Complete structured benchmark report for longitudinal JSON tracking and Markdown display.
#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    pub timestamp_unix_s: u64,
    pub profile: String,
    pub target_os: String,
    pub target_arch: String,
    pub quick_mode: bool,
    pub gpu_enabled: bool,
    pub gpu_device_name: Option<String>,
    pub vvl_active: bool,
    pub vvl_error_count: u64,
    pub results: Vec<BenchResult>,
}

impl BenchReport {
    pub fn new(cfg: &BenchConfig, gpu: Option<&GpuContext>) -> Self {
        let timestamp_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let profile = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        Self {
            timestamp_unix_s,
            profile: profile.to_owned(),
            target_os: std::env::consts::OS.to_owned(),
            target_arch: std::env::consts::ARCH.to_owned(),
            quick_mode: cfg.quick,
            gpu_enabled: gpu.is_some(),
            gpu_device_name: gpu.map(|g| g.device.caps().identity.device_name.clone()),
            vvl_active: gpu.is_some_and(|g| g.instance.is_validation_active()),
            vvl_error_count: 0,
            results: Vec::new(),
        }
    }

    /// Formats the benchmark report as a crisp GitHub-Flavored Markdown table.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        let gpu_label = self
            .gpu_device_name
            .as_deref()
            .unwrap_or("disabled (--no-gpu or unavailable)");
        out.push_str(&format!(
            "# vk-bench Results ({}, {}/{}, quick={}, GPU: {}, VVL: {})\n\n",
            self.profile,
            self.target_os,
            self.target_arch,
            self.quick_mode,
            gpu_label,
            if self.vvl_active { "active" } else { "off" }
        ));
        out.push_str(
            "| Suite | Benchmark | Iters | min | p50 | p95 | p99 | mean | Throughput | Target | Status | Notes |\n",
        );
        out.push_str(
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |\n",
        );
        for r in &self.results {
            let tp = match (r.throughput_value, &r.throughput_unit) {
                (Some(v), Some(u)) => format_throughput(v, u),
                _ => "-".to_owned(),
            };
            let target = r.target.as_deref().unwrap_or("-");
            if r.iterations == 0 {
                out.push_str(&format!(
                    "| {} | {} | 0 | - | - | - | - | - | - | {} | {} | {} |\n",
                    r.suite,
                    r.name,
                    target,
                    r.status.as_str(),
                    r.notes
                ));
            } else {
                out.push_str(&format!(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                    r.suite,
                    r.name,
                    r.iterations,
                    format_ns(r.min_ns),
                    format_ns(r.p50_ns),
                    format_ns(r.p95_ns),
                    format_ns(r.p99_ns),
                    format_ns(r.mean_ns),
                    tp,
                    target,
                    r.status.as_str(),
                    r.notes
                ));
            }
        }
        out
    }

    /// Serializes the benchmark report as pretty JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Measures a closure across deterministic warm-up + measured iterations using `black_box`
/// strictly before stopping the timer so LLVM cannot sink computation past `start.elapsed()`.
pub fn measure_samples<T, F>(
    warmup: usize,
    iters: usize,
    unit_divisor: f64,
    mut f: F,
) -> SampleStats
where
    F: FnMut() -> T,
{
    for _ in 0..warmup {
        let _ = black_box(f());
    }
    let mut samples = Vec::with_capacity(iters.max(1));
    for _ in 0..iters.max(1) {
        let start = Instant::now();
        let out = black_box(f());
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        drop(out);
        samples.push(elapsed_ns);
    }
    SampleStats::from_samples(samples, unit_divisor)
}

/// Measures a closure with a separate per-iteration unmeasured setup AND teardown (`drop(state)`
/// executes strictly after `start.elapsed()`).
pub fn measure_with_setup<S, T, Setup, Run>(
    warmup: usize,
    iters: usize,
    unit_divisor: f64,
    mut setup: Setup,
    mut run: Run,
) -> SampleStats
where
    Setup: FnMut(usize) -> S,
    Run: FnMut(&mut S) -> T,
{
    for i in 0..warmup {
        let mut state = setup(i);
        let out = black_box(run(&mut state));
        drop(out);
        drop(state);
    }
    let mut samples = Vec::with_capacity(iters.max(1));
    for i in 0..iters.max(1) {
        let mut state = setup(warmup + i);
        let start = Instant::now();
        let out = black_box(run(&mut state));
        let elapsed_ns = start.elapsed().as_nanos() as f64;
        drop(out);
        drop(state);
        samples.push(elapsed_ns);
    }
    SampleStats::from_samples(samples, unit_divisor)
}

/// Formats binary throughput (`1024^2` MiB / `1024^3` GiB) from `bytes` and `mean_ns`,
/// selecting `GiB/s` when `>= 1.0 GiB/s` and `MiB/s` otherwise.
pub fn binary_bandwidth(bytes: usize, mean_ns: f64) -> Throughput {
    if mean_ns <= 0.0 {
        return Throughput::MiBPerSec(0.0);
    }
    let mib_s = (bytes as f64 / (1024.0 * 1024.0)) * 1e9 / mean_ns;
    if mib_s >= 1024.0 {
        Throughput::GiBPerSec(mib_s / 1024.0)
    } else {
        Throughput::MiBPerSec(mib_s)
    }
}

/// Formats nanosecond latency concisely (`ns`, `us`, `ms`, `s`).
pub fn format_ns(ns: f64) -> String {
    if ns < 1_000.0 {
        format!("{ns:.1} ns")
    } else if ns < 1_000_000.0 {
        format!("{:.2} us", ns / 1_000.0)
    } else if ns < 1_000_000_000.0 {
        format!("{:.2} ms", ns / 1_000_000.0)
    } else {
        format!("{:.2} s", ns / 1_000_000_000.0)
    }
}

fn format_throughput(val: f64, unit: &str) -> String {
    if unit == "ops/s" || unit == "draws/s" || unit == "submits/s" {
        if val >= 1_000_000.0 {
            format!("{:.2} M {unit}", val / 1_000_000.0)
        } else if val >= 1_000.0 {
            format!("{:.1} K {unit}", val / 1_000.0)
        } else {
            format!("{val:.1} {unit}")
        }
    } else {
        format!("{val:.2} {unit}")
    }
}

// ============================================================================
// Shared Headless Vulkan GPU Context
// ============================================================================

/// Shared headless Vulkan instance + device used across GPU benchmarks.
pub struct GpuContext {
    pub instance: Arc<VulkanInstance>,
    pub device: Arc<VulkanDevice>,
}

impl GpuContext {
    /// Probes and creates a headless Vulkan 1.4/1.3 device with `ValidationMode::Auto`
    /// (zero validation overhead unless `VK_INSTANCE_LAYERS` / `LEONIDA_VK_VALIDATION` is set).
    pub fn try_new() -> Result<Self, String> {
        let inst_cfg = InstanceConfig {
            app_name: "vk-bench".to_owned(),
            api_version: vk::make_api_version(0, 1, 4, 0),
            surface_mode: SurfaceMode::Headless,
            validation: ValidationMode::Auto,
            synchronization_validation: true,
            request_swapchain_colorspace: false,
        };
        let instance = Arc::new(
            VulkanInstance::new(&inst_cfg)
                .map_err(|e| format!("VulkanInstance unavailable: {e}"))?,
        );
        let dev_cfg = DeviceConfig {
            allow_bring_up_tier: true,
            ..DeviceConfig::default()
        };
        let device = Arc::new(
            VulkanDevice::new(Arc::clone(&instance), &dev_cfg)
                .map_err(|e| format!("VulkanDevice unavailable: {e}"))?,
        );
        Ok(Self { instance, device })
    }

    /// Waits for device idle, drops the Vulkan device cleanly, and verifies 0 validation errors.
    pub fn shutdown_and_verify_vvl(self) -> Result<u64, String> {
        let Self { instance, device } = self;
        let _ = device.wait_idle();
        drop(device);
        let errs = instance.validation_error_count();
        if errs > 0 {
            return Err(format!(
                "VVL reported {errs} validation error(s): {:?}",
                instance.validation_errors()
            ));
        }
        Ok(errs)
    }
}

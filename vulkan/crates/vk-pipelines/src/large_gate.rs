//! Host-RAM-bounded [`LargeModuleGate`] limiting concurrent large-SPIR-V-module compiles.

use std::collections::VecDeque;

use parking_lot::{Condvar, Mutex};

use crate::pool::CompilePriority;

/// Default SPIR-V byte threshold above which a compile passes through [`LargeModuleGate`].
pub const DEFAULT_LARGE_MODULE_THRESHOLD_BYTES: usize = 256 * 1024;
/// Conservative driver compiler host-RAM expansion factor per SPIR-V byte.
pub const BYTES_PER_SPIRV_BYTE: u64 = 512;
/// Fallback host-RAM budget (4 GiB) when OS available memory cannot be queried.
pub const DEFAULT_FALLBACK_RAM_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Estimates peak driver host-RAM consumption for compiling a module of `spirv_bytes`.
#[inline]
pub const fn estimate_compile_ram_bytes(spirv_bytes: usize) -> u64 {
    (spirv_bytes as u64).saturating_mul(BYTES_PER_SPIRV_BYTE)
}

/// Queries OS available physical memory (respecting Linux cgroup v2 `memory.max` on Linux and
/// `GlobalMemoryStatusEx` on Windows), returning `None` if unavailable on the current platform.
pub fn query_available_host_memory_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let mut avail_kb = None;
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                let tok = rest.split_whitespace().next()?;
                avail_kb = tok.parse::<u64>().ok();
                break;
            }
        }
        let avail_bytes = avail_kb?.saturating_mul(1024);
        let cgroup_room = query_linux_cgroup_room().unwrap_or(u64::MAX);
        Some(avail_bytes.min(cgroup_room).max(1))
    }
    #[cfg(windows)]
    {
        query_windows_available_memory_bytes()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

#[cfg(windows)]
fn query_windows_available_memory_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is properly initialized with `dw_length == size_of::<MemoryStatusEx>()`
    // and valid for writes by `kernel32!GlobalMemoryStatusEx`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 && status.ull_avail_phys > 0 {
        Some(status.ull_avail_phys)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn query_linux_cgroup_room() -> Option<u64> {
    let content = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = content.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
    if rel.is_empty() {
        return None;
    }
    let mut room = u64::MAX;
    let mut dir = rel.to_owned();
    loop {
        let base = if dir == "/" {
            "/sys/fs/cgroup".to_owned()
        } else {
            format!("/sys/fs/cgroup{dir}")
        };
        if let (Ok(max_s), Ok(cur_s)) = (
            std::fs::read_to_string(format!("{base}/memory.max")),
            std::fs::read_to_string(format!("{base}/memory.current")),
        ) && let (Ok(max_v), Ok(cur_v)) = (max_s.trim().parse::<u64>(), cur_s.trim().parse::<u64>())
        {
            room = room.min(max_v.saturating_sub(cur_v));
        }
        if dir == "/" {
            break;
        }
        match dir.rfind('/') {
            Some(0) => dir = "/".to_owned(),
            Some(pos) => dir.truncate(pos),
            None => break,
        }
    }
    (room != u64::MAX).then_some(room)
}

/// Configuration for [`LargeModuleGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LargeModuleGateConfig {
    /// Minimum SPIR-V size in bytes gated by [`LargeModuleGate`].
    pub threshold_bytes: usize,
    /// Fixed host-RAM budget in bytes; `None` computes 75% of queried available RAM (or fallback).
    pub ram_budget_bytes: Option<u64>,
    /// Hard upper bound on concurrent large-module compiles (`>= 1`).
    pub max_inflight: usize,
}

impl Default for LargeModuleGateConfig {
    fn default() -> Self {
        Self {
            threshold_bytes: DEFAULT_LARGE_MODULE_THRESHOLD_BYTES,
            ram_budget_bytes: None,
            max_inflight: 4,
        }
    }
}

/// Telemetry snapshot for [`LargeModuleGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LargeModuleStats {
    pub inflight: usize,
    pub max_observed_inflight: usize,
    pub used_estimate_bytes: u64,
    pub total_admitted: u64,
    pub total_waited: u64,
}

struct LargeGateWaiter {
    id: u64,
    estimate: u64,
    passed_bytes: u64,
}

struct LargeGateState {
    inflight: usize,
    max_observed_inflight: usize,
    used_estimate: u64,
    demanded_scopes: usize,
    next_waiter_id: u64,
    fg_queue: VecDeque<LargeGateWaiter>,
    prewarm_queue: VecDeque<LargeGateWaiter>,
    total_admitted: u64,
    total_waited: u64,
}

/// Bounds concurrent large-SPIR-V-module compilations against a configurable host-RAM budget
/// so parallel driver compilations cannot exhaust host memory.
pub struct LargeModuleGate {
    config: LargeModuleGateConfig,
    state: Mutex<LargeGateState>,
    changed: Condvar,
}

impl LargeModuleGate {
    /// Creates a new [`LargeModuleGate`].
    pub fn new(mut config: LargeModuleGateConfig) -> Self {
        config.max_inflight = config.max_inflight.max(1);
        Self {
            config,
            state: Mutex::new(LargeGateState {
                inflight: 0,
                max_observed_inflight: 0,
                used_estimate: 0,
                demanded_scopes: 0,
                next_waiter_id: 1,
                fg_queue: VecDeque::new(),
                prewarm_queue: VecDeque::new(),
                total_admitted: 0,
                total_waited: 0,
            }),
            changed: Condvar::new(),
        }
    }

    /// Returns the active threshold in SPIR-V bytes.
    #[inline]
    pub const fn threshold_bytes(&self) -> usize {
        self.config.threshold_bytes
    }

    /// Returns the effective host-RAM budget in bytes.
    pub fn effective_budget_bytes(&self) -> u64 {
        if let Some(fixed) = self.config.ram_budget_bytes {
            return fixed;
        }
        match query_available_host_memory_bytes() {
            Some(avail) => (avail / 4).saturating_mul(3),
            None => DEFAULT_FALLBACK_RAM_BUDGET_BYTES,
        }
    }

    /// Returns current gate telemetry.
    pub fn stats(&self) -> LargeModuleStats {
        let st = self.state.lock();
        LargeModuleStats {
            inflight: st.inflight,
            max_observed_inflight: st.max_observed_inflight,
            used_estimate_bytes: st.used_estimate,
            total_admitted: st.total_admitted,
            total_waited: st.total_waited,
        }
    }

    /// Marks an active foreground demand batch so speculative prewarm compiles yield.
    pub fn enter_demand_scope(&self) -> LargeModuleDemandGuard<'_> {
        let mut st = self.state.lock();
        st.demanded_scopes = st.demanded_scopes.saturating_add(1);
        LargeModuleDemandGuard { gate: self }
    }

    /// Acquires a compilation slot for a shader of `spirv_bytes`.
    ///
    /// Modules smaller than `threshold_bytes` bypass the gate immediately. When `inflight == 0`,
    /// one large module is always admitted even if its estimate exceeds the budget.
    pub fn enter(&self, spirv_bytes: usize, priority: CompilePriority) -> LargeModuleTicket<'_> {
        if spirv_bytes < self.config.threshold_bytes {
            return LargeModuleTicket {
                gate: self,
                estimate: 0,
                active: false,
            };
        }
        let estimate = estimate_compile_ram_bytes(spirv_bytes);
        // Query OS memory outside the mutex to avoid holding the gate lock across `/proc` I/O.
        let initial_budget = self.effective_budget_bytes();
        let mut st = self.state.lock();
        let id = st.next_waiter_id;
        st.next_waiter_id = st.next_waiter_id.saturating_add(1);

        let queue = match priority {
            CompilePriority::Foreground => &mut st.fg_queue,
            CompilePriority::Prewarm => &mut st.prewarm_queue,
        };
        queue.push_back(LargeGateWaiter {
            id,
            estimate,
            passed_bytes: 0,
        });

        let mut waited = false;
        let mut budget = initial_budget;
        loop {
            if self.is_next_admitted(&st, id, priority, budget) {
                break;
            }
            waited = true;
            self.changed.wait(&mut st);
            if self.config.ram_budget_bytes.is_none() {
                drop(st);
                budget = self.effective_budget_bytes();
                st = self.state.lock();
            }
        }

        let queue = match priority {
            CompilePriority::Foreground => &mut st.fg_queue,
            CompilePriority::Prewarm => &mut st.prewarm_queue,
        };
        if let Some(pos) = queue.iter().position(|w| w.id == id) {
            if pos != 0
                && let Some(front) = queue.front_mut()
            {
                front.passed_bytes = front.passed_bytes.saturating_add(estimate);
            }
            queue.remove(pos);
        }

        st.used_estimate = st.used_estimate.saturating_add(estimate);
        st.inflight = st.inflight.saturating_add(1);
        st.max_observed_inflight = st.max_observed_inflight.max(st.inflight);
        st.total_admitted = st.total_admitted.saturating_add(1);
        if waited {
            st.total_waited = st.total_waited.saturating_add(1);
        }
        if !st.fg_queue.is_empty() || !st.prewarm_queue.is_empty() {
            self.changed.notify_all();
        }
        LargeModuleTicket {
            gate: self,
            estimate,
            active: true,
        }
    }

    fn is_next_admitted(
        &self,
        st: &LargeGateState,
        id: u64,
        priority: CompilePriority,
        budget: u64,
    ) -> bool {
        if priority == CompilePriority::Prewarm
            && (!st.fg_queue.is_empty() || st.demanded_scopes > 0)
        {
            return false;
        }
        let limit = match priority {
            CompilePriority::Foreground => budget,
            CompilePriority::Prewarm => budget / 4,
        };
        let queue = match priority {
            CompilePriority::Foreground => &st.fg_queue,
            CompilePriority::Prewarm => &st.prewarm_queue,
        };
        let Some(first) = queue.front() else {
            return false;
        };
        for w in queue {
            if w.id != first.id
                && first
                    .passed_bytes
                    .saturating_add(w.estimate)
                    .saturating_add(first.estimate)
                    > limit
            {
                continue;
            }
            let fits = st.inflight == 0
                || (st.inflight < self.config.max_inflight
                    && st.used_estimate.saturating_add(w.estimate) <= limit);
            if fits {
                return w.id == id;
            }
        }
        false
    }

    fn leave(&self, estimate: u64) {
        let mut st = self.state.lock();
        st.used_estimate = st.used_estimate.saturating_sub(estimate);
        st.inflight = st.inflight.saturating_sub(1);
        self.changed.notify_all();
    }
}

/// RAII ticket returned by [`LargeModuleGate::enter`].
pub struct LargeModuleTicket<'a> {
    gate: &'a LargeModuleGate,
    estimate: u64,
    active: bool,
}

impl Drop for LargeModuleTicket<'_> {
    fn drop(&mut self) {
        if self.active {
            self.gate.leave(self.estimate);
        }
    }
}

/// RAII guard for a foreground demand batch inside [`LargeModuleGate`].
pub struct LargeModuleDemandGuard<'a> {
    gate: &'a LargeModuleGate,
}

impl Drop for LargeModuleDemandGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.gate.state.lock();
        st.demanded_scopes = st.demanded_scopes.saturating_sub(1);
        self.gate.changed.notify_all();
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn windows_global_memory_status_ex_reports_available_ram() {
        let avail = query_available_host_memory_bytes()
            .expect("GlobalMemoryStatusEx must report available physical RAM on Windows");
        assert!(
            avail >= 64 * 1024 * 1024,
            "expected at least 64 MiB available host RAM, got {avail}"
        );
        let gate = LargeModuleGate::new(LargeModuleGateConfig::default());
        assert_eq!(gate.effective_budget_bytes(), (avail / 4).saturating_mul(3));
    }
}

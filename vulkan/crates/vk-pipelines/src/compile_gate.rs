//! Calibrated per-kind [`AdaptiveCompileGate`] mediating between `PipelineCompilerPool`
//! workers and physical-queue submission owner threads.
//!
//! Zero vendor names or PCI IDs appear here: driver locking behavior is calibrated and
//! adapted dynamically per [`PipelineKind`] (`Compute` vs `GraphicsOrMesh`) strictly from
//! observed submission timings alongside concurrent pipeline creations.
//!
//! **Architectural Contract (Plan v5.1 §1.5 & §3.7):**
//! - Acquired strictly by `PipelineCompilerPool` workers (`enter_compile`) and physical
//!   queue-owner threads (`enter_submit`).
//! - **NEVER** acquired on the `QueueScheduler` actor thread.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use parking_lot::{Condvar, Mutex};

pub use crate::clock::{Clock, FakeClock, MonotonicClock};

/// Number of independent compile-gate pipeline kinds (`Compute`, `GraphicsOrMesh`).
pub const PIPELINE_KIND_COUNT: usize = 2;

/// Default maximum wait for a single submission behind pending-verdict creates (`15 s`).
pub const DEFAULT_MAX_CREATE_WAIT_MS: u64 = 15_000;
/// Default rolling window for probe budget accounting (`10 s`).
pub const DEFAULT_WINDOW_MS: u64 = 10_000;
/// Default cumulative wait budget inside [`DEFAULT_WINDOW_MS`] before early probe (`250 ms`).
pub const DEFAULT_WINDOW_BUDGET_MS: u64 = 250;
/// Default maximum wait behind creates of a kind confirmed to hold submissions (`60 s`).
pub const DEFAULT_MAX_HOLDING_CREATE_MS: u64 = 60_000;
/// Submission duration below which a concurrent probe counts as "quick" (`250 ms`).
pub const DEFAULT_PROBE_QUICK_MS: u64 = 250;
/// Submission duration at or above which a concurrent probe may count as "held" (`2,000 ms`).
pub const DEFAULT_PROBE_HELD_MS: u64 = 2_000;
/// Maximum delay between a create leaving and a held submission returning (`500 ms`).
pub const DEFAULT_HELD_RETURN_MS: u64 = 500;
/// Minimum span between the first and last quick probe before disarming a kind (`1,000 ms`).
pub const DEFAULT_PROBE_SPAN_MS: u64 = 1_000;
/// Number of quick probes required across [`DEFAULT_PROBE_SPAN_MS`] to disarm a kind.
pub const DEFAULT_QUICK_PROBES_REQUIRED: u32 = 2;

const RECENT_WAITS_MAX: usize = 4096;
const RECENT_LEAVES_CAP: usize = 32;

/// Pipeline class tracked independently by [`AdaptiveCompileGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum PipelineKind {
    /// Compute pipeline creation (`vkCreateComputePipelines`).
    Compute = 0,
    /// Graphics, mesh, or GPL pipeline creation (`vkCreateGraphicsPipelines`).
    GraphicsOrMesh = 1,
}

impl PipelineKind {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Self {
        match idx {
            0 => Self::Compute,
            _ => Self::GraphicsOrMesh,
        }
    }
}

/// Operating policy of [`AdaptiveCompileGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompileGateMode {
    /// Gate disabled: creates and submits never block each other.
    Off,
    /// Always gate both pipeline kinds without adaptive probing.
    Always,
    /// Classic mode: gate compute creates only, no adaptive probing.
    Classic,
    /// Adaptive per-kind probing with bounded waits and automatic re-arm on held submits.
    #[default]
    Adaptive,
}

/// Per-kind verdict determined by calibration or live submission probes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GateVerdict {
    /// No verdict yet; submissions wait up to the plain limit or rolling window budget.
    #[default]
    Pending,
    /// Driver does not hold submissions behind creates of this kind (still timed for re-arm).
    DriverDoesNotHold,
    /// Driver holds submissions behind creates of this kind; submissions wait up to
    /// `max_holding_create_ms`.
    DriverHolds,
}

/// Configuration for [`AdaptiveCompileGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompileGateConfig {
    pub mode: CompileGateMode,
    /// Maximum wait for a submission behind pending-verdict creates (`0` = unbounded).
    pub max_create_wait_ms: u64,
    /// Rolling window duration in milliseconds for cumulative probe wait budget.
    pub window_ms: u64,
    /// Cumulative submission wait budget inside `window_ms` before probing (`0` = disabled).
    pub window_budget_ms: u64,
    /// Maximum wait behind creates of a `DriverHolds` kind (`0` = unbounded).
    pub max_holding_create_ms: u64,
    /// Submission duration strictly below which a probe counts as quick.
    pub probe_quick_ms: u64,
    /// Submission duration at or above which a probe may mark a kind `DriverHolds`.
    pub probe_held_ms: u64,
    /// Maximum delay between a create finishing and a held submission returning.
    pub held_return_ms: u64,
    /// Minimum time span between first and final quick probe to mark `DriverDoesNotHold`.
    pub probe_span_ms: u64,
    /// Number of quick probes required to mark `DriverDoesNotHold`.
    pub quick_probes_required: u32,
}

impl Default for CompileGateConfig {
    fn default() -> Self {
        Self {
            mode: CompileGateMode::Adaptive,
            max_create_wait_ms: DEFAULT_MAX_CREATE_WAIT_MS,
            window_ms: DEFAULT_WINDOW_MS,
            window_budget_ms: DEFAULT_WINDOW_BUDGET_MS,
            max_holding_create_ms: DEFAULT_MAX_HOLDING_CREATE_MS,
            probe_quick_ms: DEFAULT_PROBE_QUICK_MS,
            probe_held_ms: DEFAULT_PROBE_HELD_MS,
            held_return_ms: DEFAULT_HELD_RETURN_MS,
            probe_span_ms: DEFAULT_PROBE_SPAN_MS,
            quick_probes_required: DEFAULT_QUICK_PROBES_REQUIRED,
        }
    }
}

/// Diagnostic metadata attached to an active `vkCreate*Pipelines` call.
#[derive(Clone, Debug)]
pub struct CompileCreateInfo {
    pub kind: PipelineKind,
    pub label: String,
    pub spirv_bytes: usize,
}

impl CompileCreateInfo {
    /// Creates diagnostic info for a pipeline create.
    pub fn new(kind: PipelineKind, label: impl Into<String>, spirv_bytes: usize) -> Self {
        Self {
            kind,
            label: label.into(),
            spirv_bytes,
        }
    }
}

/// Snapshot of a pipeline create currently executing inside the Vulkan driver.
#[derive(Clone, Debug)]
pub struct InDriverSnapshot {
    pub seq: u64,
    pub kind: PipelineKind,
    pub label: String,
    pub spirv_bytes: usize,
    pub elapsed_ms: u64,
    pub blocking_submits: bool,
}

/// Telemetry counters exported by [`AdaptiveCompileGate::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CompileGateStats {
    pub submits_waited: u64,
    pub submit_wait_total_ms: u64,
    pub submit_wait_max_ms: u64,
    pub submits_went_ahead: u64,
    pub creates_waited: u64,
    pub create_wait_total_ms: u64,
    pub create_wait_max_ms: u64,
    pub active_creates: usize,
    pub verdicts: [GateVerdict; PIPELINE_KIND_COUNT],
    pub rearmed: [bool; PIPELINE_KIND_COUNT],
}

#[derive(Clone, Debug)]
struct InDriverCreate {
    seq: u64,
    info: CompileCreateInfo,
    since_ms: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct RecentLeave {
    seq: u64,
    leave_ms: u64,
    kind: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct WaitInterval {
    start_ms: u64,
    end_ms: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct SubmitAhead {
    active: bool,
    since_ms: u64,
    last_create_seq: u64,
    kinds_mask: u8,
    went_ahead: bool,
    probe: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GoAheadReason {
    PlainLimit,
    ProbeBudget,
    HeldLimit,
}

struct GateState {
    config: CompileGateConfig,
    submits_active_or_waiting: u32,
    last_create_seq: u64,
    overdue_through: u64,
    held_overdue_through: u64,
    in_driver: Vec<InDriverCreate>,
    verdicts: [GateVerdict; PIPELINE_KIND_COUNT],
    rearmed: [bool; PIPELINE_KIND_COUNT],
    quick_probes: [u32; PIPELINE_KIND_COUNT],
    first_quick_ms: [u64; PIPELINE_KIND_COUNT],
    recent_waits: VecDeque<WaitInterval>,
    recent_leaves: [RecentLeave; RECENT_LEAVES_CAP],
    recent_leaves_count: usize,
    stats: CompileGateStats,
}

impl GateState {
    fn new(config: CompileGateConfig) -> Self {
        Self {
            config,
            submits_active_or_waiting: 0,
            last_create_seq: 0,
            overdue_through: 0,
            held_overdue_through: 0,
            in_driver: Vec::new(),
            verdicts: [GateVerdict::Pending; PIPELINE_KIND_COUNT],
            rearmed: [false; PIPELINE_KIND_COUNT],
            quick_probes: [0; PIPELINE_KIND_COUNT],
            first_quick_ms: [0; PIPELINE_KIND_COUNT],
            recent_waits: VecDeque::new(),
            recent_leaves: [RecentLeave::default(); RECENT_LEAVES_CAP],
            recent_leaves_count: 0,
            stats: CompileGateStats::default(),
        }
    }

    #[inline]
    fn kind_gated(&self, kind: PipelineKind) -> bool {
        match self.config.mode {
            CompileGateMode::Off => false,
            CompileGateMode::Classic => kind == PipelineKind::Compute,
            CompileGateMode::Always | CompileGateMode::Adaptive => true,
        }
    }

    #[inline]
    fn kind_off(&self, kind: PipelineKind) -> bool {
        !self.kind_gated(kind) || self.verdicts[kind.index()] == GateVerdict::DriverDoesNotHold
    }

    #[inline]
    fn is_blocking(&self, c: &InDriverCreate) -> bool {
        if self.kind_off(c.info.kind) {
            return false;
        }
        if self.verdicts[c.info.kind.index()] == GateVerdict::DriverHolds {
            c.seq > self.held_overdue_through
        } else {
            c.seq > self.overdue_through
        }
    }

    fn has_blocking(&self) -> bool {
        self.in_driver.iter().any(|c| self.is_blocking(c))
    }

    fn has_held_blocking(&self) -> bool {
        self.in_driver.iter().any(|c| {
            self.kind_gated(c.info.kind)
                && self.verdicts[c.info.kind.index()] == GateVerdict::DriverHolds
                && c.seq > self.held_overdue_through
        })
    }

    fn all_blocking_kinds_pending(&self) -> bool {
        self.in_driver
            .iter()
            .filter(|c| self.is_blocking(c))
            .all(|c| self.verdicts[c.info.kind.index()] == GateVerdict::Pending)
    }

    fn beside(&self, now_ms: u64, went_ahead: bool, probe: bool) -> SubmitAhead {
        if self.in_driver.is_empty() {
            return SubmitAhead::default();
        }
        let mut kinds_mask = 0u8;
        for c in &self.in_driver {
            kinds_mask |= 1u8 << c.info.kind.index();
        }
        SubmitAhead {
            active: true,
            since_ms: now_ms,
            last_create_seq: self.last_create_seq,
            kinds_mask,
            went_ahead,
            probe,
        }
    }

    fn remember_wait(&mut self, start_ms: u64, end_ms: u64) {
        if end_ms <= start_ms {
            return;
        }
        let cutoff = end_ms.saturating_sub(self.config.window_ms);
        while self
            .recent_waits
            .front()
            .is_some_and(|w| w.end_ms <= cutoff)
        {
            self.recent_waits.pop_front();
        }
        if self.recent_waits.len() >= RECENT_WAITS_MAX {
            self.recent_waits.pop_front();
        }
        self.recent_waits.push_back(WaitInterval { start_ms, end_ms });
    }

    fn recent_waits_ms(&self, now_ms: u64) -> u64 {
        let from = now_ms.saturating_sub(self.config.window_ms);
        let mut total = 0u64;
        for w in &self.recent_waits {
            let clamped_end = w.end_ms.min(now_ms);
            let clamped_start = w.start_ms.max(from);
            if clamped_end > clamped_start {
                total = total.saturating_add(clamped_end - clamped_start);
            }
        }
        total
    }

    fn record_probe(&mut self, ahead: SubmitAhead, now_ms: u64) -> bool {
        if self.config.mode != CompileGateMode::Adaptive || !ahead.active || !ahead.probe {
            return false;
        }
        let took_ms = now_ms.saturating_sub(ahead.since_ms);
        let mut still_kinds = 0u8;
        for c in &self.in_driver {
            if c.seq <= ahead.last_create_seq {
                still_kinds |= 1u8 << c.info.kind.index();
            }
        }
        still_kinds &= ahead.kinds_mask;

        let mut woke_any = false;
        for k in 0..PIPELINE_KIND_COUNT {
            if (ahead.kinds_mask & (1u8 << k)) == 0 {
                continue;
            }
            let kind = PipelineKind::from_index(k);
            if took_ms >= self.config.probe_held_ms {
                let leave_count = self.recent_leaves_count.min(RECENT_LEAVES_CAP);
                let left_just_before = self.recent_leaves[..leave_count].iter().any(|l| {
                    usize::from(l.kind) == k
                        && l.seq <= ahead.last_create_seq
                        && l.leave_ms >= ahead.since_ms
                        && now_ms.saturating_sub(l.leave_ms) <= self.config.held_return_ms
                });
                if left_just_before {
                    woke_any |= self.judge(kind, took_ms, now_ms);
                }
            } else if (still_kinds & (1u8 << k)) != 0 {
                woke_any |= self.judge(kind, took_ms, now_ms);
            }
        }
        woke_any
    }

    fn judge(&mut self, kind: PipelineKind, took_ms: u64, now_ms: u64) -> bool {
        let k = kind.index();
        if self.verdicts[k] == GateVerdict::DriverHolds {
            return false;
        }
        if took_ms >= self.config.probe_held_ms {
            let was_off = self.verdicts[k] == GateVerdict::DriverDoesNotHold;
            self.verdicts[k] = GateVerdict::DriverHolds;
            self.rearmed[k] = was_off;
            tracing::warn!(
                ?kind,
                took_ms,
                rearmed = was_off,
                "adaptive compile gate detected driver-held submission; keeping kind gated"
            );
            return false;
        }
        if self.verdicts[k] != GateVerdict::Pending || took_ms >= self.config.probe_quick_ms {
            return false;
        }
        if self.quick_probes[k] == 0 {
            self.first_quick_ms[k] = now_ms;
        }
        self.quick_probes[k] = self.quick_probes[k].saturating_add(1);
        if self.quick_probes[k] < self.config.quick_probes_required
            || now_ms.saturating_sub(self.first_quick_ms[k]) < self.config.probe_span_ms
        {
            return false;
        }
        self.verdicts[k] = GateVerdict::DriverDoesNotHold;
        tracing::info!(
            ?kind,
            quick_probes = self.quick_probes[k],
            "adaptive compile gate disarmed kind after quick concurrent probes"
        );
        true
    }
}

/// Calibrated per-kind adaptive compile gate protecting queue submissions from
/// concurrent driver pipeline-compilation stalls.
pub struct AdaptiveCompileGate<C: Clock = MonotonicClock> {
    clock: Arc<C>,
    state: Mutex<GateState>,
    changed: Condvar,
    waiting_submits: AtomicU32,
}

impl AdaptiveCompileGate<MonotonicClock> {
    /// Creates an adaptive compile gate backed by the real monotonic clock.
    pub fn new(config: CompileGateConfig) -> Self {
        Self::with_clock(config, Arc::new(MonotonicClock::new()))
    }
}

impl<C: Clock> AdaptiveCompileGate<C> {
    /// Creates an adaptive compile gate using a caller-provided [`Clock`].
    pub fn with_clock(config: CompileGateConfig, clock: Arc<C>) -> Self {
        Self {
            clock,
            state: Mutex::new(GateState::new(config)),
            changed: Condvar::new(),
            waiting_submits: AtomicU32::new(0),
        }
    }

    /// Returns the clock used by this gate.
    #[inline]
    pub fn clock(&self) -> &Arc<C> {
        &self.clock
    }

    /// Wakes threads currently sleeping in `enter_submit` / `enter_compile` (used by tests
    /// advancing a [`FakeClock`]).
    #[inline]
    pub fn notify_clock_advanced(&self) {
        self.changed.notify_all();
    }

    /// Returns the number of submissions currently blocked waiting at the gate.
    #[inline]
    pub fn waiting_submits(&self) -> u32 {
        self.waiting_submits.load(Ordering::Acquire)
    }

    /// Returns the current [`GateVerdict`] for `kind`.
    pub fn verdict(&self, kind: PipelineKind) -> GateVerdict {
        self.state.lock().verdicts[kind.index()]
    }

    /// Applies an explicit startup calibration verdict for `kind`.
    pub fn set_calibrated_verdict(&self, kind: PipelineKind, verdict: GateVerdict) {
        let mut st = self.state.lock();
        let k = kind.index();
        st.verdicts[k] = verdict;
        if verdict == GateVerdict::Pending {
            st.quick_probes[k] = 0;
            st.first_quick_ms[k] = 0;
            st.rearmed[k] = false;
        }
        if verdict == GateVerdict::DriverDoesNotHold {
            self.changed.notify_all();
        }
    }

    /// Returns a snapshot of gate statistics and current per-kind verdicts.
    pub fn stats(&self) -> CompileGateStats {
        let st = self.state.lock();
        let mut out = st.stats;
        out.active_creates = st.in_driver.len();
        out.verdicts = st.verdicts;
        out.rearmed = st.rearmed;
        out
    }

    /// Returns snapshots of all pipeline creates currently inside the driver.
    pub fn in_driver_snapshot(&self) -> Vec<InDriverSnapshot> {
        let st = self.state.lock();
        let now = self.clock.now_ms();
        st.in_driver
            .iter()
            .map(|c| InDriverSnapshot {
                seq: c.seq,
                kind: c.info.kind,
                label: c.info.label.clone(),
                spirv_bytes: c.info.spirv_bytes,
                elapsed_ms: now.saturating_sub(c.since_ms),
                blocking_submits: st.is_blocking(c),
            })
            .collect()
    }

    /// Acquires a compile turn on a `PipelineCompilerPool` worker thread.
    ///
    /// Incoming creates yield whenever a queue-owner submission is waiting or active.
    pub fn enter_compile(&self, info: CompileCreateInfo) -> CompileGuard<'_, C> {
        let mut st = self.state.lock();
        if !st.kind_gated(info.kind) {
            return CompileGuard {
                gate: self,
                seq: 0,
                waited_ms: 0,
            };
        }
        let mut waited_ms = 0u64;
        if st.submits_active_or_waiting > 0 && !st.kind_off(info.kind) {
            let start = self.clock.now_ms();
            while st.submits_active_or_waiting > 0 && !st.kind_off(info.kind) {
                self.changed.wait(&mut st);
            }
            waited_ms = self.clock.now_ms().saturating_sub(start);
            st.stats.creates_waited = st.stats.creates_waited.saturating_add(1);
            st.stats.create_wait_total_ms = st.stats.create_wait_total_ms.saturating_add(waited_ms);
            st.stats.create_wait_max_ms = st.stats.create_wait_max_ms.max(waited_ms);
        }
        st.last_create_seq = st.last_create_seq.saturating_add(1);
        let seq = st.last_create_seq;
        let now = self.clock.now_ms();
        st.in_driver.push(InDriverCreate {
            seq,
            info,
            since_ms: now,
        });
        CompileGuard {
            gate: self,
            seq,
            waited_ms,
        }
    }

    fn leave_compile(&self, seq: u64) {
        if seq == 0 {
            return;
        }
        let mut st = self.state.lock();
        if let Some(pos) = st.in_driver.iter().position(|c| c.seq == seq) {
            let removed = st.in_driver.remove(pos);
            let idx = st.recent_leaves_count % RECENT_LEAVES_CAP;
            st.recent_leaves[idx] = RecentLeave {
                seq,
                leave_ms: self.clock.now_ms(),
                kind: removed.info.kind.index() as u8,
            };
            st.recent_leaves_count = st.recent_leaves_count.saturating_add(1);
        }
        if st.submits_active_or_waiting > 0 {
            self.changed.notify_all();
        }
    }

    /// Acquires a submission turn on a physical queue-owner thread (NEVER on `QueueScheduler`).
    pub fn enter_submit(&self, probe: bool) -> SubmitGuard<'_, C> {
        struct SubmitWaitCleanup<'g, C: Clock> {
            gate: &'g AdaptiveCompileGate<C>,
            armed: bool,
            counted_waiter: bool,
        }
        impl<C: Clock> Drop for SubmitWaitCleanup<'_, C> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                if self.counted_waiter {
                    self.gate.waiting_submits.fetch_sub(1, Ordering::Release);
                }
                let mut st = self.gate.state.lock();
                st.submits_active_or_waiting = st.submits_active_or_waiting.saturating_sub(1);
                if st.submits_active_or_waiting == 0 {
                    self.gate.changed.notify_all();
                }
            }
        }

        // Declared BEFORE `st` so on panic `st` drops first and releases `self.state` before cleanup locks it.
        let mut cleanup = SubmitWaitCleanup {
            gate: self,
            armed: false,
            counted_waiter: false,
        };
        let mut st = self.state.lock();
        if st.config.mode == CompileGateMode::Off {
            return SubmitGuard {
                gate: self,
                active: false,
                ahead: SubmitAhead::default(),
                waited_ms: 0,
            };
        }
        st.submits_active_or_waiting = st.submits_active_or_waiting.saturating_add(1);
        cleanup.armed = true;
        if !st.has_blocking() {
            let now = self.clock.now_ms();
            let ahead = st.beside(now, false, probe);
            cleanup.armed = false;
            return SubmitGuard {
                gate: self,
                active: true,
                ahead,
                waited_ms: 0,
            };
        }

        let start = self.clock.now_ms();
        self.waiting_submits.fetch_add(1, Ordering::Release);
        cleanup.counted_waiter = true;
        let mut go_ahead: Option<GoAheadReason> = None;

        while st.has_blocking() {
            let now = self.clock.now_ms();
            let waited = now.saturating_sub(start);
            let held_blocking = st.has_held_blocking();
            let plain_budget = if probe
                && st.config.mode == CompileGateMode::Adaptive
                && st.all_blocking_kinds_pending()
            {
                st.config.window_budget_ms
            } else {
                0
            };
            let window_total = if plain_budget > 0 {
                st.recent_waits_ms(now).saturating_add(waited)
            } else {
                0
            };

            let (limit, budget, reason) = if !held_blocking {
                let r = if st.config.max_create_wait_ms > 0 && waited >= st.config.max_create_wait_ms
                {
                    Some(GoAheadReason::PlainLimit)
                } else if plain_budget > 0 && window_total >= plain_budget {
                    Some(GoAheadReason::ProbeBudget)
                } else {
                    None
                };
                (st.config.max_create_wait_ms, plain_budget, r)
            } else {
                let lim = st.config.max_holding_create_ms;
                let r = if lim > 0 && waited >= lim {
                    Some(GoAheadReason::HeldLimit)
                } else {
                    None
                };
                (lim, 0, r)
            };

            if let Some(why) = reason {
                go_ahead = Some(why);
                st.overdue_through = st.last_create_seq;
                if why == GoAheadReason::HeldLimit {
                    st.held_overdue_through = st.last_create_seq;
                }
                self.changed.notify_all();
                break;
            }

            let mut step = 250u64;
            if limit > 0 {
                step = step.min(limit.saturating_sub(waited));
            }
            if budget > 0 {
                step = step.min(budget.saturating_sub(window_total));
            }
            st = self.clock.wait_timeout(&self.changed, st, step.max(1));
        }

        self.waiting_submits.fetch_sub(1, Ordering::Release);
        cleanup.counted_waiter = false;
        let end = self.clock.now_ms();
        cleanup.armed = false;
        let waited_ms = end.saturating_sub(start);
        st.remember_wait(start, end);
        st.stats.submits_waited = st.stats.submits_waited.saturating_add(1);
        st.stats.submit_wait_total_ms = st.stats.submit_wait_total_ms.saturating_add(waited_ms);
        st.stats.submit_wait_max_ms = st.stats.submit_wait_max_ms.max(waited_ms);
        if go_ahead.is_some() {
            st.stats.submits_went_ahead = st.stats.submits_went_ahead.saturating_add(1);
        }
        let ahead = st.beside(end, go_ahead.is_some(), probe);
        SubmitGuard {
            gate: self,
            active: true,
            ahead,
            waited_ms,
        }
    }

    fn leave_submit(&self, ahead: SubmitAhead) {
        let mut st = self.state.lock();
        let now = self.clock.now_ms();
        let disarmed = st.record_probe(ahead, now);
        st.submits_active_or_waiting = st.submits_active_or_waiting.saturating_sub(1);
        if st.submits_active_or_waiting == 0 || disarmed {
            self.changed.notify_all();
        }
    }
}

/// RAII guard for an active `vkCreate*Pipelines` call inside [`AdaptiveCompileGate`].
pub struct CompileGuard<'a, C: Clock = MonotonicClock> {
    gate: &'a AdaptiveCompileGate<C>,
    seq: u64,
    waited_ms: u64,
}

impl<C: Clock> CompileGuard<'_, C> {
    #[inline]
    pub const fn waited_ms(&self) -> u64 {
        self.waited_ms
    }
}

impl<C: Clock> Drop for CompileGuard<'_, C> {
    fn drop(&mut self) {
        self.gate.leave_compile(self.seq);
    }
}

/// RAII guard for an active queue submission inside [`AdaptiveCompileGate`].
pub struct SubmitGuard<'a, C: Clock = MonotonicClock> {
    gate: &'a AdaptiveCompileGate<C>,
    active: bool,
    ahead: SubmitAhead,
    waited_ms: u64,
}

impl<C: Clock> SubmitGuard<'_, C> {
    #[inline]
    pub const fn waited_ms(&self) -> u64 {
        self.waited_ms
    }

    #[inline]
    pub const fn went_ahead(&self) -> bool {
        self.ahead.went_ahead
    }
}

impl<C: Clock> Drop for SubmitGuard<'_, C> {
    fn drop(&mut self) {
        if self.active {
            self.gate.leave_submit(self.ahead);
        }
    }
}

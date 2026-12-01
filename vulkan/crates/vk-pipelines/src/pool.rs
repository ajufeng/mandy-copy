//! Off-scheduler [`PipelineCompilerPool`] with priority lanes, 8 MiB worker stacks,
//! panic-unwind isolation, and O(1) non-blocking [`LookupResult`].
//!
//! Re-exports [`LargeModuleGate`] from [`crate::large_gate`].

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::compile_gate::{
    AdaptiveCompileGate, Clock, CompileCreateInfo, MonotonicClock, PipelineKind,
};
use crate::error::PipelineError;

pub use crate::large_gate::{
    BYTES_PER_SPIRV_BYTE, DEFAULT_FALLBACK_RAM_BUDGET_BYTES,
    DEFAULT_LARGE_MODULE_THRESHOLD_BYTES, LargeModuleDemandGuard, LargeModuleGate,
    LargeModuleGateConfig, LargeModuleStats, LargeModuleTicket, MAX_LARGE_MODULE_INFLIGHT_CAP,
    estimate_compile_ram_bytes, query_available_host_memory_bytes,
};

/// Explicit 8 MiB worker thread stack size preventing driver shader-compiler stack overflow.
pub const WORKER_STACK_SIZE_BYTES: usize = 8 * 1024 * 1024;

/// Active-presentation window (`500 ms`) following [`PipelineCompilerPool::note_frame_presented`]
/// during which background [`CompilePriority::Prewarm`] concurrency is throttled to a single
/// low-priority worker so UI/gameplay frame pacing stays smooth even on a cold cache.
pub const ACTIVE_PRESENT_WINDOW_MS: u64 = 500;

/// Best-effort OS thread priority demotion for background `Prewarm` workers so heavy shader
/// translation and driver compilation never starve guest UI/gameplay/present threads.
///
/// - On Linux: switches the calling thread to `SCHED_BATCH` and `nice +10` (`PRIO_PROCESS = 0`).
/// - On Windows: sets the calling thread to `THREAD_PRIORITY_BELOW_NORMAL` (`-1`).
/// - Errors (e.g., restricted container/sandbox policies) are ignored safely.
pub fn lower_current_thread_priority_for_prewarm() {
    #[cfg(target_os = "linux")]
    {
        #[repr(C)]
        struct SchedParam {
            sched_priority: i32,
        }
        const SCHED_BATCH: i32 = 3;
        const PRIO_PROCESS: i32 = 0;
        const PREWARM_NICE: i32 = 10;

        unsafe extern "C" {
            fn sched_setscheduler(pid: i32, policy: i32, param: *const SchedParam) -> i32;
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }

        let param = SchedParam { sched_priority: 0 };
        // SAFETY: `pid == 0` targets the calling Linux thread; `param` is a valid `SchedParam`
        // with `sched_priority == 0` as required by `SCHED_BATCH`. Failure is non-fatal.
        unsafe {
            let _ = sched_setscheduler(0, SCHED_BATCH, &raw const param);
            let _ = setpriority(PRIO_PROCESS, 0, PREWARM_NICE);
        }
    }

    #[cfg(windows)]
    {
        const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;

        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(h_thread: *mut core::ffi::c_void, n_priority: i32) -> i32;
        }

        // SAFETY: `GetCurrentThread` returns the standard pseudo-handle for the calling Win32
        // thread, which is always valid to pass to `SetThreadPriority`. Failure is non-fatal.
        unsafe {
            let handle = GetCurrentThread();
            let _ = SetThreadPriority(handle, THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
}

/// Computes the default compiler worker count `clamp(cores / 2, 2, 8)`.
pub fn default_worker_count() -> usize {
    let cores = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    (cores / 2).clamp(2, 8)
}

/// Priority lane for off-scheduler pipeline compilation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CompilePriority {
    /// Draw/dispatch-triggered compile; always dequeued ahead of [`CompilePriority::Prewarm`].
    #[default]
    Foreground,
    /// Speculative journal/cache prewarm or background LTO upgrade.
    Prewarm,
}

/// Canonical 256-bit BLAKE3 pipeline cache key.
pub type PipelineKey = [u8; 32];

/// Non-blocking O(1) lookup outcome for `QueueScheduler` callers.
#[derive(Clone, Debug)]
pub enum LookupResult<T> {
    /// Compiled pipeline is ready for immediate command-buffer binding.
    Ready(T),
    /// Compilation is in-flight on [`PipelineCompilerPool`]; attach to this ticket.
    Pending(CompileTicket<T>),
    /// Previous compilation failed permanently (or panicked on a worker thread).
    Failed(PipelineError),
}

struct TicketInner<T> {
    key: PipelineKey,
    result: Mutex<Option<Result<T, PipelineError>>>,
    ready: Condvar,
}

/// Handle to an asynchronous off-scheduler pipeline compilation.
#[derive(Clone)]
pub struct CompileTicket<T> {
    inner: Arc<TicketInner<T>>,
}

impl<T: std::fmt::Debug> std::fmt::Debug for CompileTicket<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompileTicket")
            .field("key_prefix", &&self.inner.key[..4])
            .finish()
    }
}

impl<T: Clone> CompileTicket<T> {
    fn new(key: PipelineKey) -> Self {
        Self {
            inner: Arc::new(TicketInner {
                key,
                result: Mutex::new(None),
                ready: Condvar::new(),
            }),
        }
    }

    fn complete(&self, outcome: Result<T, PipelineError>) {
        let mut guard = self.inner.result.lock();
        if guard.is_none() {
            *guard = Some(outcome);
            self.inner.ready.notify_all();
        }
    }

    #[inline]
    pub fn key(&self) -> PipelineKey {
        self.inner.key
    }

    /// Non-blocking poll returning `Some(result)` once compilation completes.
    pub fn poll(&self) -> Option<Result<T, PipelineError>> {
        self.inner.result.lock().clone()
    }

    /// Blocks the calling off-scheduler thread until compilation finishes.
    pub fn wait(&self) -> Result<T, PipelineError> {
        let mut guard = self.inner.result.lock();
        while guard.is_none() {
            self.inner.ready.wait(&mut guard);
        }
        guard.clone().expect("ticket populated before wakeup")
    }

    /// Blocks up to `timeout` waiting for compilation completion.
    pub fn wait_timeout(&self, timeout: Duration) -> Option<Result<T, PipelineError>> {
        let mut guard = self.inner.result.lock();
        if guard.is_none() {
            let _ = self.inner.ready.wait_for(&mut guard, timeout);
        }
        guard.clone()
    }
}

/// Configuration for [`PipelineCompilerPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompilerPoolConfig {
    /// Number of worker threads (defaults to `clamp(cores / 2, 2, 8)`).
    pub worker_count: usize,
    /// Per-worker stack size in bytes (defaults to `8 MiB`).
    pub stack_size_bytes: usize,
}

impl Default for CompilerPoolConfig {
    fn default() -> Self {
        Self {
            worker_count: default_worker_count(),
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        }
    }
}

/// Telemetry counters for [`PipelineCompilerPool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    pub worker_count: usize,
    pub stack_size_bytes: usize,
    pub ready_count: usize,
    pub pending_count: usize,
    pub failed_count: usize,
    pub completed_foreground: u64,
    pub completed_prewarm: u64,
    pub panics_caught: u64,
}

enum CacheSlot<T> {
    Ready(T),
    Pending(CompileTicket<T>),
    Failed(PipelineError),
}

struct CompileJob<T> {
    key: PipelineKey,
    kind: PipelineKind,
    label: String,
    spirv_bytes: usize,
    priority: CompilePriority,
    is_upgrade: bool,
    ticket: CompileTicket<T>,
    build_fn: Box<dyn FnOnce() -> Result<T, PipelineError> + Send + 'static>,
}

struct PoolQueueState<T> {
    fg_queue: VecDeque<CompileJob<T>>,
    prewarm_queue: VecDeque<CompileJob<T>>,
    active_prewarm: usize,
    /// Non-upgrade prewarm keys transiently between `prewarm_queue.pop_front()` and
    /// `large_gate.try_enter_prewarm()`, closing the micro-window for `promote_to_foreground`.
    trying_prewarm: FxHashSet<PipelineKey>,
    /// Keys promoted to `Foreground` while in `trying_prewarm`.
    pending_promotions: FxHashSet<PipelineKey>,
}

struct PoolShared<T, C: Clock> {
    /// Strict acyclic lock order: `table` -> `queue` -> `large_gate.state` (non-blocking queries
    /// only, e.g. `has_foreground_demand` / `prewarm_large_slot_available`). Neither `table` nor
    /// `queue` is ever held across blocking `large_gate.enter()`, `compile_gate`, `build_fn`,
    /// `ticket.complete`, or worker thread `join()`.
    table: RwLock<FxHashMap<PipelineKey, CacheSlot<T>>>,
    queue: Mutex<PoolQueueState<T>>,
    /// Condvar parked on by foreground-only normal-priority workers.
    fg_cv: Condvar,
    /// Condvar parked on by background-eligible (prewarm + foreground) workers.
    bg_cv: Condvar,
    max_prewarm_workers: usize,
    created_at: Instant,
    /// `0` = no frame presented yet; otherwise `elapsed_ms_since_created_at + 1`.
    last_present_ms: AtomicU64,
    compile_gate: Arc<AdaptiveCompileGate<C>>,
    large_gate: Arc<LargeModuleGate>,
    shutting_down: AtomicBool,
    completed_fg: AtomicU64,
    completed_prewarm: AtomicU64,
    panics_caught: AtomicU64,
}

impl<T, C: Clock> PoolShared<T, C> {
    #[inline]
    fn elapsed_stamp_ms(&self) -> u64 {
        let elapsed = self.created_at.elapsed().as_millis();
        u64::try_from(elapsed).unwrap_or(u64::MAX - 1).saturating_add(1)
    }

    #[inline]
    fn is_actively_presenting(&self) -> bool {
        let last = self.last_present_ms.load(Ordering::Acquire);
        if last == 0 {
            return false;
        }
        self.elapsed_stamp_ms().saturating_sub(last) <= ACTIVE_PRESENT_WINDOW_MS
    }

    #[inline]
    fn effective_max_prewarm_workers(&self) -> usize {
        if self.is_actively_presenting() {
            1
        } else {
            self.max_prewarm_workers
        }
    }
}

/// Off-scheduler worker pool compiling Vulkan pipelines asynchronously with priority lanes,
/// in-place `Prewarm` -> `Foreground` promotion, reserved foreground worker capacity,
/// 8 MiB worker stacks, panic-unwind guards, [`LargeModuleGate`], and [`AdaptiveCompileGate`].
pub struct PipelineCompilerPool<
    T: Clone + Send + Sync + 'static,
    C: Clock + 'static = MonotonicClock,
> {
    config: CompilerPoolConfig,
    shared: Arc<PoolShared<T, C>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl<T: Clone + Send + Sync + 'static, C: Clock + 'static> PipelineCompilerPool<T, C> {
    /// Spawns a new [`PipelineCompilerPool`] backed by `compile_gate` and `large_gate`.
    pub fn new(
        mut config: CompilerPoolConfig,
        compile_gate: Arc<AdaptiveCompileGate<C>>,
        large_gate: Arc<LargeModuleGate>,
    ) -> Result<Self, PipelineError> {
        config.worker_count = config.worker_count.max(1);
        config.stack_size_bytes = config.stack_size_bytes.max(WORKER_STACK_SIZE_BYTES);

        // When >= 2 workers exist, reserve at least half the pool (minimum 1 worker) for instant
        // `Foreground` preemption so queued or active `Prewarm` work never causes head-of-line
        // blocking of live draws/dispatches.
        let max_prewarm_workers = if config.worker_count >= 2 {
            (config.worker_count / 2)
                .max(1)
                .min(config.worker_count - 1)
        } else {
            1
        };

        let shared = Arc::new(PoolShared {
            table: RwLock::new(FxHashMap::default()),
            queue: Mutex::new(PoolQueueState {
                fg_queue: VecDeque::new(),
                prewarm_queue: VecDeque::new(),
                active_prewarm: 0,
                trying_prewarm: FxHashSet::default(),
                pending_promotions: FxHashSet::default(),
            }),
            fg_cv: Condvar::new(),
            bg_cv: Condvar::new(),
            max_prewarm_workers,
            created_at: Instant::now(),
            last_present_ms: AtomicU64::new(0),
            compile_gate,
            large_gate,
            shutting_down: AtomicBool::new(false),
            completed_fg: AtomicU64::new(0),
            completed_prewarm: AtomicU64::new(0),
            panics_caught: AtomicU64::new(0),
        });

        // Reserve `0..fg_only_workers` strictly for normal-priority `Foreground` compiles so
        // unprivileged one-way OS `nice`/priority demotion on background-eligible workers never
        // degrades foreground latency.
        let fg_only_workers = if config.worker_count >= 2 {
            config.worker_count.saturating_sub(max_prewarm_workers)
        } else {
            0
        };

        let mut handles = Vec::with_capacity(config.worker_count);
        for idx in 0..config.worker_count {
            let shared_w = Arc::clone(&shared);
            let allow_prewarm = idx >= fg_only_workers;
            let lower_priority = config.worker_count >= 2 && allow_prewarm;
            let handle = thread::Builder::new()
                .name(format!("vk-pso-worker-{idx}"))
                .stack_size(config.stack_size_bytes)
                .spawn(move || worker_loop(shared_w, allow_prewarm, lower_priority))
                .map_err(|err| {
                    shared.shutting_down.store(true, Ordering::Release);
                    shared.fg_cv.notify_all();
                    shared.bg_cv.notify_all();
                    PipelineError::InvalidDescriptor(format!(
                        "failed to spawn pipeline compiler worker {idx}: {err}"
                    ))
                })?;
            handles.push(handle);
        }

        Ok(Self {
            config,
            shared,
            workers: Mutex::new(handles),
        })
    }

    #[inline]
    pub const fn worker_count(&self) -> usize {
        self.config.worker_count
    }

    #[inline]
    pub const fn stack_size_bytes(&self) -> usize {
        self.config.stack_size_bytes
    }

    /// Returns `true` once [`Self::shutdown`] has begun.
    #[inline]
    pub fn is_shutting_down(&self) -> bool {
        self.shared.shutting_down.load(Ordering::Acquire)
    }

    /// Returns the number of queued + actively executing `Prewarm` jobs (for backpressure).
    pub fn prewarm_backlog(&self) -> usize {
        let q = self.shared.queue.lock();
        q.prewarm_queue.len().saturating_add(q.active_prewarm)
    }

    /// Records that a live frame was just presented, temporarily throttling background
    /// [`CompilePriority::Prewarm`] concurrency to a single low-priority worker for
    /// [`ACTIVE_PRESENT_WINDOW_MS`] so active UI/gameplay frame pacing stays smooth.
    #[inline]
    pub fn note_frame_presented(&self) {
        self.shared
            .last_present_ms
            .store(self.shared.elapsed_stamp_ms(), Ordering::Release);
    }

    /// Returns `true` when [`Self::note_frame_presented`] was called within the last
    /// [`ACTIVE_PRESENT_WINDOW_MS`].
    #[inline]
    pub fn is_actively_presenting(&self) -> bool {
        self.shared.is_actively_presenting()
    }

    /// Returns the current concurrent `Prewarm` worker cap (`1` while actively presenting,
    /// otherwise the pool's configured background prewarm lane width).
    #[inline]
    pub fn effective_max_prewarm_workers(&self) -> usize {
        self.shared.effective_max_prewarm_workers()
    }

    /// Wakes worker threads immediately (e.g. after a foreground `LargeModuleDemandGuard` drops).
    pub fn notify_workers(&self) {
        let _q = self.shared.queue.lock();
        self.shared.fg_cv.notify_all();
        self.shared.bg_cv.notify_all();
    }

    /// Promotes a queued `Prewarm` job matching `key` directly onto the `Foreground` lane.
    ///
    /// Returns `true` if a queued (non-upgrade) `Prewarm` job was promoted, or `false` if `key`
    /// is already on the `Foreground` lane, already executing `build_fn`, or already completed.
    pub fn promote_to_foreground(&self, key: &PipelineKey) -> bool {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return false;
        }
        let mut q = self.shared.queue.lock();
        if let Some(pos) = q
            .prewarm_queue
            .iter()
            .position(|j| !j.is_upgrade && j.key == *key)
        {
            let mut job = q.prewarm_queue.remove(pos).expect("position in bounds");
            job.priority = CompilePriority::Foreground;
            q.fg_queue.push_back(job);
            self.shared.fg_cv.notify_all();
            self.shared.bg_cv.notify_all();
            return true;
        }
        if q.trying_prewarm.contains(key) {
            q.pending_promotions.insert(*key);
            self.shared.fg_cv.notify_all();
            self.shared.bg_cv.notify_all();
            return true;
        }
        false
    }

    /// Performs a strictly O(1) non-blocking lookup without enqueuing work.
    pub fn lookup(&self, key: &PipelineKey) -> Option<LookupResult<T>> {
        let table = self.shared.table.read();
        table.get(key).map(|slot| match slot {
            CacheSlot::Ready(v) => LookupResult::Ready(v.clone()),
            CacheSlot::Pending(t) => LookupResult::Pending(t.clone()),
            CacheSlot::Failed(e) => LookupResult::Failed(e.clone()),
        })
    }

    /// Performs an O(1) lookup, enqueuing `build_fn` onto the requested priority lane on a miss.
    ///
    /// If `priority == CompilePriority::Foreground` and `key` is already `Pending` on the
    /// `Prewarm` lane, automatically promotes it to `Foreground` in place.
    ///
    /// **Never** invokes `build_fn` or any Vulkan pipeline creation call on the calling thread.
    pub fn lookup_or_enqueue<F>(
        &self,
        key: PipelineKey,
        kind: PipelineKind,
        label: impl Into<String>,
        spirv_bytes: usize,
        priority: CompilePriority,
        build_fn: F,
    ) -> LookupResult<T>
    where
        F: FnOnce() -> Result<T, PipelineError> + Send + 'static,
    {
        self.lookup_or_enqueue_tracked(key, kind, label, spirv_bytes, priority, build_fn)
            .0
    }

    /// Like [`Self::lookup_or_enqueue`], also returning `true` iff this call inserted and
    /// enqueued the job (and `false` if it attached to an existing `Ready`/`Pending`/`Failed` slot).
    pub fn lookup_or_enqueue_tracked<F>(
        &self,
        key: PipelineKey,
        kind: PipelineKind,
        label: impl Into<String>,
        spirv_bytes: usize,
        priority: CompilePriority,
        build_fn: F,
    ) -> (LookupResult<T>, bool)
    where
        F: FnOnce() -> Result<T, PipelineError> + Send + 'static,
    {
        if let Some(hit) = self.lookup(&key) {
            if priority == CompilePriority::Foreground && matches!(hit, LookupResult::Pending(_)) {
                let _ = self.promote_to_foreground(&key);
            }
            return (hit, false);
        }
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return (LookupResult::Failed(PipelineError::PoolShutdown), false);
        }

        let mut table = self.shared.table.write();
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return (LookupResult::Failed(PipelineError::PoolShutdown), false);
        }
        if let Some(slot) = table.get(&key) {
            let res = match slot {
                CacheSlot::Ready(v) => LookupResult::Ready(v.clone()),
                CacheSlot::Pending(t) => LookupResult::Pending(t.clone()),
                CacheSlot::Failed(e) => LookupResult::Failed(e.clone()),
            };
            drop(table);
            if priority == CompilePriority::Foreground && matches!(res, LookupResult::Pending(_)) {
                let _ = self.promote_to_foreground(&key);
            }
            return (res, false);
        }

        let ticket = CompileTicket::new(key);
        let job = CompileJob {
            key,
            kind,
            label: label.into(),
            spirv_bytes,
            priority,
            is_upgrade: false,
            ticket: ticket.clone(),
            build_fn: Box::new(build_fn),
        };
        table.insert(key, CacheSlot::Pending(ticket.clone()));

        // Acquire `queue` while holding `table` (strict `table -> queue` order) so no concurrent
        // caller can observe `Pending(ticket)` before `job` is present in the lane queue.
        let mut q = self.shared.queue.lock();
        if self.shared.shutting_down.load(Ordering::Acquire) {
            drop(q);
            table.insert(key, CacheSlot::Failed(PipelineError::PoolShutdown));
            drop(table);
            ticket.complete(Err(PipelineError::PoolShutdown));
            return (LookupResult::Failed(PipelineError::PoolShutdown), false);
        }
        match priority {
            CompilePriority::Foreground => {
                q.fg_queue.push_back(job);
                self.shared.fg_cv.notify_all();
                self.shared.bg_cv.notify_all();
            }
            CompilePriority::Prewarm => {
                q.prewarm_queue.push_back(job);
                self.shared.bg_cv.notify_one();
            }
        }
        drop(q);
        drop(table);
        (LookupResult::Pending(ticket), true)
    }

    /// Inserts or atomically replaces a ready pipeline entry.
    pub fn upsert_ready(&self, key: PipelineKey, value: T) {
        let pending = {
            let mut table = self.shared.table.write();
            match table.insert(key, CacheSlot::Ready(value.clone())) {
                Some(CacheSlot::Pending(ticket)) => Some(ticket),
                _ => None,
            }
        };
        if let Some(ticket) = pending {
            ticket.complete(Ok(value));
        }
    }

    /// Schedules an optional background upgrade job (e.g., GPL LTO optimization) on the
    /// [`CompilePriority::Prewarm`] lane without disturbing an existing `Ready` entry.
    pub fn enqueue_background_upgrade<F>(
        &self,
        key: PipelineKey,
        kind: PipelineKind,
        label: impl Into<String>,
        spirv_bytes: usize,
        build_fn: F,
    ) -> Option<CompileTicket<T>>
    where
        F: FnOnce() -> Result<T, PipelineError> + Send + 'static,
    {
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return None;
        }
        let ticket = CompileTicket::new(key);
        let job = CompileJob {
            key,
            kind,
            label: label.into(),
            spirv_bytes,
            priority: CompilePriority::Prewarm,
            is_upgrade: true,
            ticket: ticket.clone(),
            build_fn: Box::new(build_fn),
        };
        let mut q = self.shared.queue.lock();
        if self.shared.shutting_down.load(Ordering::Acquire) {
            return None;
        }
        q.prewarm_queue.push_back(job);
        self.shared.bg_cv.notify_one();
        Some(ticket)
    }

    /// Returns a telemetry snapshot of the compiler pool.
    pub fn stats(&self) -> PoolStats {
        let table = self.shared.table.read();
        let (mut ready, mut pending, mut failed) = (0, 0, 0);
        for slot in table.values() {
            match slot {
                CacheSlot::Ready(_) => ready += 1,
                CacheSlot::Pending(_) => pending += 1,
                CacheSlot::Failed(_) => failed += 1,
            }
        }
        PoolStats {
            worker_count: self.config.worker_count,
            stack_size_bytes: self.config.stack_size_bytes,
            ready_count: ready,
            pending_count: pending,
            failed_count: failed,
            completed_foreground: self.shared.completed_fg.load(Ordering::Relaxed),
            completed_prewarm: self.shared.completed_prewarm.load(Ordering::Relaxed),
            panics_caught: self.shared.panics_caught.load(Ordering::Relaxed),
        }
    }

    /// Gracefully stops all worker threads and fails any unstarted queued tickets cleanly.
    pub fn shutdown(&self) {
        if self.shared.shutting_down.swap(true, Ordering::AcqRel) {
            return;
        }
        let drained = {
            let mut q = self.shared.queue.lock();
            let mut out = Vec::with_capacity(q.fg_queue.len() + q.prewarm_queue.len());
            out.extend(q.fg_queue.drain(..));
            out.extend(q.prewarm_queue.drain(..));
            q.pending_promotions.clear();
            self.shared.fg_cv.notify_all();
            self.shared.bg_cv.notify_all();
            out
        };
        for job in drained {
            job.ticket.complete(Err(PipelineError::PoolShutdown));
        }
        let handles: Vec<JoinHandle<()>> = std::mem::take(&mut *self.workers.lock());
        for h in handles {
            let _ = h.join();
        }
        let pending_tickets = {
            let mut table = self.shared.table.write();
            let mut out = Vec::new();
            for slot in table.values_mut() {
                if let CacheSlot::Pending(ticket) = slot {
                    out.push(ticket.clone());
                    *slot = CacheSlot::Failed(PipelineError::PoolShutdown);
                }
            }
            out
        };
        for ticket in pending_tickets {
            ticket.complete(Err(PipelineError::PoolShutdown));
        }
    }
}

impl<T: Clone + Send + Sync + 'static, C: Clock + 'static> Drop for PipelineCompilerPool<T, C> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// RAII guard decrementing `active_prewarm` and waking pool workers whenever a `Prewarm` job
/// finishes (or unwinds).
struct ActivePrewarmGuard<'a, T, C: Clock> {
    shared: &'a PoolShared<T, C>,
}

impl<T, C: Clock> Drop for ActivePrewarmGuard<'_, T, C> {
    fn drop(&mut self) {
        let mut q = self.shared.queue.lock();
        q.active_prewarm = q.active_prewarm.saturating_sub(1);
        self.shared.bg_cv.notify_all();
    }
}

fn worker_loop<T: Clone + Send + Sync + 'static, C: Clock>(
    shared: Arc<PoolShared<T, C>>,
    allow_prewarm: bool,
    lower_priority: bool,
) {
    if lower_priority {
        lower_current_thread_priority_for_prewarm();
    }
    loop {
        let job = {
            let mut q = shared.queue.lock();
            loop {
                if shared.shutting_down.load(Ordering::Acquire) {
                    return;
                }
                // Strict priority ordering: Shutdown -> Foreground -> Prewarm.
                if let Some(job) = q.fg_queue.pop_front() {
                    break job;
                }
                if allow_prewarm && !q.prewarm_queue.is_empty() {
                    let prewarm_cap = shared.effective_max_prewarm_workers();
                    if q.active_prewarm < prewarm_cap
                        && !shared.large_gate.has_foreground_demand()
                    {
                        // Avoid head-of-line blocking small prewarm shaders behind queued large
                        // prewarm shaders when `LargeModuleGate` prewarm slots are already full.
                        let next_idx = if shared.large_gate.prewarm_large_slot_available() {
                            Some(0)
                        } else {
                            let threshold = shared.large_gate.threshold_bytes();
                            q.prewarm_queue
                                .iter()
                                .position(|j| j.spirv_bytes < threshold)
                        };
                        if let Some(idx) = next_idx {
                            let job = q.prewarm_queue.remove(idx).expect("index in bounds");
                            q.active_prewarm += 1;
                            if !job.is_upgrade {
                                q.trying_prewarm.insert(job.key);
                            }
                            break job;
                        }
                    }
                    // Prewarm work exists, but foreground demand, prewarm worker cap, or large
                    // prewarm slot saturation currently holds it back. Sleep boundedly so clearing
                    // `LargeModuleDemandGuard` always resumes prewarm while waking immediately on
                    // Foreground, job completion, or shutdown.
                    let _ = shared.bg_cv.wait_for(&mut q, Duration::from_millis(10));
                    continue;
                }
                // No runnable work for this worker class: park with zero CPU cost until signaled.
                if allow_prewarm {
                    shared.bg_cv.wait(&mut q);
                } else {
                    shared.fg_cv.wait(&mut q);
                }
            }
        };

        if job.priority == CompilePriority::Prewarm {
            // Keep `job.key` in `trying_prewarm` ONLY across `try_enter_prewarm`: once admitted,
            // clear `trying_prewarm`/`pending_promotions` immediately before `execute_job` so
            // `promote_to_foreground(&key)` accurately returns `false` while `build_fn` is running.
            let large_ticket_opt = {
                struct TryingPrewarmGuard<'a, T, C: Clock> {
                    shared: &'a PoolShared<T, C>,
                    key: PipelineKey,
                    armed: bool,
                }
                impl<T, C: Clock> Drop for TryingPrewarmGuard<'_, T, C> {
                    fn drop(&mut self) {
                        if self.armed {
                            let mut q = self.shared.queue.lock();
                            q.trying_prewarm.remove(&self.key);
                            q.pending_promotions.remove(&self.key);
                        }
                    }
                }
                let mut trying_guard = TryingPrewarmGuard {
                    shared: &shared,
                    key: job.key,
                    armed: !job.is_upgrade,
                };
                let admitted = shared.large_gate.try_enter_prewarm(job.spirv_bytes);
                if admitted.is_none() {
                    // Hand cleanup to the `None` branch so it consumes `pending_promotions`
                    // atomically under the same `queue` lock acquisition.
                    trying_guard.armed = false;
                }
                admitted
            };

            let Some(large_ticket) = large_ticket_opt else {
                // Foreground demand or prewarm RAM/concurrency cap currently blocks this job.
                // Return it to the back of `prewarm_queue` (avoiding head-of-line starvation),
                // honoring any concurrent promotion to `Foreground`, and NEVER sleep if
                // `fg_queue` already has waiting `Foreground` work!
                let mut q = shared.queue.lock();
                q.active_prewarm = q.active_prewarm.saturating_sub(1);
                let promoted = if !job.is_upgrade {
                    q.trying_prewarm.remove(&job.key);
                    q.pending_promotions.remove(&job.key)
                } else {
                    false
                };
                if shared.shutting_down.load(Ordering::Acquire) {
                    drop(q);
                    job.ticket.complete(Err(PipelineError::PoolShutdown));
                    return;
                }
                if promoted {
                    let mut fg_job = job;
                    fg_job.priority = CompilePriority::Foreground;
                    q.fg_queue.push_front(fg_job);
                    shared.fg_cv.notify_all();
                    shared.bg_cv.notify_all();
                } else {
                    q.prewarm_queue.push_back(job);
                    if q.fg_queue.is_empty() {
                        let _ = shared.bg_cv.wait_for(&mut q, Duration::from_millis(10));
                    }
                }
                continue;
            };

            let _prewarm_guard = ActivePrewarmGuard { shared: &shared };
            execute_job(&shared, job, Some(large_ticket));
        } else {
            execute_job(&shared, job, None);
        }
    }
}

fn execute_job<T: Clone + Send + Sync + 'static, C: Clock>(
    shared: &PoolShared<T, C>,
    job: CompileJob<T>,
    prewarm_large_ticket: Option<LargeModuleTicket<'_>>,
) {
    let CompileJob {
        key,
        kind,
        label,
        spirv_bytes,
        priority,
        is_upgrade,
        ticket,
        build_fn,
    } = job;

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let _large_ticket = match prewarm_large_ticket {
            Some(t) => t,
            None => shared.large_gate.enter(spirv_bytes, priority),
        };
        let _compile_guard = shared
            .compile_gate
            .enter_compile(CompileCreateInfo::new(kind, label, spirv_bytes));
        build_fn()
    }));

    let result = match outcome {
        Ok(res) => res,
        Err(payload) => {
            shared.panics_caught.fetch_add(1, Ordering::Relaxed);
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "non-string panic payload".to_owned()
            };
            tracing::error!(panic_msg = %msg, "caught panic in pipeline compiler worker");
            Err(PipelineError::WorkerPanicked(msg))
        }
    };

    match priority {
        CompilePriority::Foreground => {
            shared.completed_fg.fetch_add(1, Ordering::Relaxed);
        }
        CompilePriority::Prewarm => {
            shared.completed_prewarm.fetch_add(1, Ordering::Relaxed);
        }
    }

    let (final_result, pending_ticket_to_notify) = {
        let mut table = shared.table.write();
        match &result {
            Ok(val) => {
                // Prevent a slower non-upgrade job (e.g., GPL FastLink) from downgrading an
                // already-Ready upgraded slot (e.g., GPL LTO).
                if !is_upgrade
                    && let Some(CacheSlot::Ready(existing)) = table.get(&key)
                {
                    (Ok(existing.clone()), None)
                } else {
                    let prev_pending = match table.insert(key, CacheSlot::Ready(val.clone())) {
                        Some(CacheSlot::Pending(t)) => Some(t),
                        _ => None,
                    };
                    (Ok(val.clone()), prev_pending)
                }
            }
            Err(err) => {
                if !matches!(table.get(&key), Some(CacheSlot::Ready(_))) {
                    table.insert(key, CacheSlot::Failed(err.clone()));
                }
                (Err(err.clone()), None)
            }
        }
    };
    if let Some(pending_ticket) = pending_ticket_to_notify {
        pending_ticket.complete(final_result.clone());
    }
    ticket.complete(final_result);
}

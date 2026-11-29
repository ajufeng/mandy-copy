//! Off-scheduler [`PipelineCompilerPool`] with priority lanes, 8 MiB worker stacks,
//! panic-unwind isolation, and O(1) non-blocking [`LookupResult`].
//!
//! Re-exports [`LargeModuleGate`] from [`crate::large_gate`].

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crossbeam_channel::{Receiver, Select, Sender, unbounded};
use parking_lot::{Condvar, Mutex, RwLock};
use rustc_hash::FxHashMap;

use crate::compile_gate::{
    AdaptiveCompileGate, Clock, CompileCreateInfo, MonotonicClock, PipelineKind,
};
use crate::error::PipelineError;

pub use crate::large_gate::{
    BYTES_PER_SPIRV_BYTE, DEFAULT_FALLBACK_RAM_BUDGET_BYTES,
    DEFAULT_LARGE_MODULE_THRESHOLD_BYTES, LargeModuleDemandGuard, LargeModuleGate,
    LargeModuleGateConfig, LargeModuleStats, LargeModuleTicket, estimate_compile_ram_bytes,
    query_available_host_memory_bytes,
};

/// Explicit 8 MiB worker thread stack size preventing driver shader-compiler stack overflow.
pub const WORKER_STACK_SIZE_BYTES: usize = 8 * 1024 * 1024;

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

struct PoolShared<T, C: Clock> {
    table: RwLock<FxHashMap<PipelineKey, CacheSlot<T>>>,
    compile_gate: Arc<AdaptiveCompileGate<C>>,
    large_gate: Arc<LargeModuleGate>,
    shutting_down: AtomicBool,
    completed_fg: AtomicU64,
    completed_prewarm: AtomicU64,
    panics_caught: AtomicU64,
}

/// Off-scheduler worker pool compiling Vulkan pipelines asynchronously with priority lanes,
/// 8 MiB worker stacks, panic-unwind guards, [`LargeModuleGate`], and [`AdaptiveCompileGate`].
pub struct PipelineCompilerPool<
    T: Clone + Send + Sync + 'static,
    C: Clock + 'static = MonotonicClock,
> {
    config: CompilerPoolConfig,
    shared: Arc<PoolShared<T, C>>,
    fg_tx: Sender<CompileJob<T>>,
    prewarm_tx: Sender<CompileJob<T>>,
    shutdown_tx: Sender<()>,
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

        let (fg_tx, fg_rx) = unbounded::<CompileJob<T>>();
        let (prewarm_tx, prewarm_rx) = unbounded::<CompileJob<T>>();
        let (shutdown_tx, shutdown_rx) = unbounded::<()>();

        let shared = Arc::new(PoolShared {
            table: RwLock::new(FxHashMap::default()),
            compile_gate,
            large_gate,
            shutting_down: AtomicBool::new(false),
            completed_fg: AtomicU64::new(0),
            completed_prewarm: AtomicU64::new(0),
            panics_caught: AtomicU64::new(0),
        });

        let mut handles = Vec::with_capacity(config.worker_count);
        for idx in 0..config.worker_count {
            let shared_w = Arc::clone(&shared);
            let fg_rx_w = fg_rx.clone();
            let pre_rx_w = prewarm_rx.clone();
            let shut_rx_w = shutdown_rx.clone();
            let handle = thread::Builder::new()
                .name(format!("vk-pso-worker-{idx}"))
                .stack_size(config.stack_size_bytes)
                .spawn(move || worker_loop(shared_w, fg_rx_w, pre_rx_w, shut_rx_w))
                .map_err(|err| {
                    PipelineError::InvalidDescriptor(format!(
                        "failed to spawn pipeline compiler worker {idx}: {err}"
                    ))
                })?;
            handles.push(handle);
        }

        Ok(Self {
            config,
            shared,
            fg_tx,
            prewarm_tx,
            shutdown_tx,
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
            return (res, false);
        }

        let ticket = CompileTicket::new(key);
        table.insert(key, CacheSlot::Pending(ticket.clone()));
        drop(table);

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
        let send_res = match priority {
            CompilePriority::Foreground => self.fg_tx.send(job),
            CompilePriority::Prewarm => self.prewarm_tx.send(job),
        };
        if let Err(err) = send_res {
            let job = err.into_inner();
            job.ticket.complete(Err(PipelineError::PoolShutdown));
            self.shared
                .table
                .write()
                .insert(key, CacheSlot::Failed(PipelineError::PoolShutdown));
            return (LookupResult::Failed(PipelineError::PoolShutdown), false);
        }
        (LookupResult::Pending(ticket), true)
    }

    /// Inserts or atomically replaces a ready pipeline entry.
    pub fn upsert_ready(&self, key: PipelineKey, value: T) {
        let mut table = self.shared.table.write();
        if let Some(CacheSlot::Pending(ticket)) = table.insert(key, CacheSlot::Ready(value.clone()))
        {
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
        self.prewarm_tx.send(job).ok()?;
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
        for _ in 0..self.config.worker_count {
            let _ = self.shutdown_tx.send(());
        }
        let handles: Vec<JoinHandle<()>> = std::mem::take(&mut *self.workers.lock());
        for h in handles {
            let _ = h.join();
        }
        let mut table = self.shared.table.write();
        for slot in table.values_mut() {
            if let CacheSlot::Pending(ticket) = slot {
                ticket.complete(Err(PipelineError::PoolShutdown));
                *slot = CacheSlot::Failed(PipelineError::PoolShutdown);
            }
        }
    }
}

impl<T: Clone + Send + Sync + 'static, C: Clock + 'static> Drop for PipelineCompilerPool<T, C> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop<T: Clone + Send + Sync + 'static, C: Clock>(
    shared: Arc<PoolShared<T, C>>,
    fg_rx: Receiver<CompileJob<T>>,
    prewarm_rx: Receiver<CompileJob<T>>,
    shutdown_rx: Receiver<()>,
) {
    loop {
        if shared.shutting_down.load(Ordering::Acquire)
            || !matches!(
                shutdown_rx.try_recv(),
                Err(crossbeam_channel::TryRecvError::Empty)
            )
        {
            drain_on_shutdown(&fg_rx, &prewarm_rx);
            return;
        }
        // Strict priority ordering: Shutdown -> Foreground -> Prewarm.
        if let Ok(job) = fg_rx.try_recv() {
            execute_job(&shared, job);
            continue;
        }
        if let Ok(job) = prewarm_rx.try_recv() {
            execute_job(&shared, job);
            continue;
        }

        // Wait until ANY channel is ready, then re-poll in strict priority order on the next turn
        // (avoids `Select::select()`'s random fairness picking Prewarm over a ready Foreground).
        let mut sel = Select::new();
        sel.recv(&shutdown_rx);
        sel.recv(&fg_rx);
        sel.recv(&prewarm_rx);
        let _ = sel.ready();
    }
}

fn drain_on_shutdown<T: Clone>(fg_rx: &Receiver<CompileJob<T>>, pre_rx: &Receiver<CompileJob<T>>) {
    while let Ok(job) = fg_rx.try_recv() {
        job.ticket.complete(Err(PipelineError::PoolShutdown));
    }
    while let Ok(job) = pre_rx.try_recv() {
        job.ticket.complete(Err(PipelineError::PoolShutdown));
    }
}

fn execute_job<T: Clone + Send + Sync + 'static, C: Clock>(
    shared: &PoolShared<T, C>,
    job: CompileJob<T>,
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
        let _large_ticket = shared.large_gate.enter(spirv_bytes, priority);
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

    let final_result = {
        let mut table = shared.table.write();
        match &result {
            Ok(val) => {
                // Prevent a slower non-upgrade job (e.g., GPL FastLink) from downgrading an
                // already-Ready upgraded slot (e.g., GPL LTO).
                if !is_upgrade
                    && let Some(CacheSlot::Ready(existing)) = table.get(&key)
                {
                    Ok(existing.clone())
                } else {
                    if let Some(CacheSlot::Pending(pending_ticket)) =
                        table.insert(key, CacheSlot::Ready(val.clone()))
                    {
                        pending_ticket.complete(Ok(val.clone()));
                    }
                    Ok(val.clone())
                }
            }
            Err(err) => {
                if !matches!(table.get(&key), Some(CacheSlot::Ready(_))) {
                    table.insert(key, CacheSlot::Failed(err.clone()));
                }
                Err(err.clone())
            }
        }
    };
    ticket.complete(final_result);
}

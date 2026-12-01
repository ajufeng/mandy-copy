//! Live guest PSO / FSSM compilation bridge (`BridgePipelineHook`) connecting `DeviceX`
//! (`Create*PipelineState*`, `Deserialize*PipelineStateX`) -> `OfflineSpirvProvider` /
//! `OnlineRustSpirvProvider` -> [`vk_pipelines::PipelineLibrary`] -> [`crate::LiveVulkanSubmitter`].

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use ash::vk;
use parking_lot::{Condvar, Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
use vk_cmd_ir::{PipelineId, RecordedCommandList, Segment};
use vk_d3d12x::{GuestComputePsoRequest, GuestGraphicsPsoRequest, PipelineCreationHook};
use vk_pipelines::provider::stage_link_map_hash;
use vk_pipelines::{
    ColorBlendAttachment, CompilePriority, ComputePsoDesc, DerivedPsoOverride, GraphicsPsoDesc,
    LargeModuleDemandGuard, LookupResult, OfflineSpirvProvider, OnlineRustSpirvProvider,
    PipelineLibrary, PrimitiveTopologyKind, PsoSideEffects, ShaderProvider, ShaderRequest,
    ShaderStageInput,
    ShaderStageKind, compute_mrt_int_masks,
};
use vk_rdna_decode::{
    ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWaveSize, decode_blob_b,
    inspect_native_shader, parse_fspx_compute_parts,
};
use vk_shader_compiler::StageLinkMap;
use vk_textures::FormatSupport;

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::pso_helpers::{
    compute_graphics_stage_link, decode_raw_spirv_stage, detect_native_graphics_stage,
    effective_code_base, is_recognized_container, is_raw_spirv, map_decode_wave,
    native_ps_header_from_blob_a, native_vs_header_from_blob_b, try_synthesize_rect_list_gs,
};
use crate::submitter::LiveVulkanSubmitter;

#[derive(Clone)]
struct CompiledGraphicsMeta {
    desc: GraphicsPsoDesc,
    is_mesh: bool,
    inline_vb_table: bool,
    code_base: u64,
}

enum DeferredPso {
    Compute(GuestComputePsoRequest),
    Graphics(Box<GuestGraphicsPsoRequest>),
    Derived {
        base_id: PipelineId,
        overrides: Vec<DerivedPsoOverride>,
    },
}

enum DeferredSlot {
    Pending(DeferredPso),
    InFlight,
}

enum DirectMaterializeJob {
    Compute(PipelineId, GuestComputePsoRequest),
    Graphics(PipelineId, Box<GuestGraphicsPsoRequest>),
}

/// Maximum number of queued + active `Prewarm` compiles permitted in `PipelineCompilerPool`
/// before the background deferred-PSO prewarm worker pauses RDNA2->SPIR-V translation,
/// bounding host-RAM backlog while keeping prewarm compiler workers fed during splash/menus.
const PREWARM_MAX_BACKLOG: usize = 8;

/// Stack size for the background deferred-PSO prewarm worker (matches `PipelineCompilerPool`).
const PREWARM_WORKER_STACK_BYTES: usize = 8 * 1024 * 1024;

struct DeferredQueueState {
    slots: FxHashMap<PipelineId, DeferredSlot>,
    prewarm_order: VecDeque<PipelineId>,
    shutting_down: bool,
}

enum PrewarmClaim {
    Direct(DirectMaterializeJob),
    Derived(PipelineId, PipelineId, Vec<DerivedPsoOverride>),
    NoneReady,
}

struct PrewarmWorkerState {
    stopped: bool,
    handle: Option<JoinHandle<()>>,
}

/// RAII guard guaranteeing a claimed [`DeferredSlot::InFlight`] entry is always removed and
/// waiters on `deferred_done` are always notified even if compilation panics.
struct DeferredInFlightGuard<'a> {
    inner: &'a BridgePipelineInner,
    id: PipelineId,
}

impl Drop for DeferredInFlightGuard<'_> {
    fn drop(&mut self) {
        self.inner.finish_deferred(self.id);
    }
}

/// Outer RAII backstop ensuring every `InFlight` ID claimed by `materialize_for_segment` is
/// cleaned up and waiters notified even if a helper thread panics before unstarted slots run.
struct DeferredBatchGuard<'a> {
    inner: &'a BridgePipelineInner,
    ids: Vec<PipelineId>,
}

impl Drop for DeferredBatchGuard<'_> {
    fn drop(&mut self) {
        if self.ids.is_empty() {
            return;
        }
        let mut st = self.inner.deferred_state.lock();
        let mut removed = false;
        for id in &self.ids {
            if st.slots.remove(id).is_some() {
                removed = true;
            }
        }
        if removed {
            self.inner
                .deferred_count
                .store(st.slots.len(), Ordering::Release);
            self.inner.deferred_done.notify_all();
            self.inner.prewarm_wake.notify_all();
        }
    }
}

/// RAII guard marking an active foreground segment materialization so both the background
/// deferred-PSO prewarm thread and `PipelineCompilerPool` yield to `Foreground` work immediately.
struct ForegroundMaterializeGuard<'a> {
    inner: &'a BridgePipelineInner,
    large_demand: Option<LargeModuleDemandGuard<'a>>,
}

impl<'a> ForegroundMaterializeGuard<'a> {
    fn enter(inner: &'a BridgePipelineInner) -> Self {
        inner.foreground_active.fetch_add(1, Ordering::AcqRel);
        let large_demand = inner.pipeline_library.large_module_gate().enter_demand_scope();
        Self {
            inner,
            large_demand: Some(large_demand),
        }
    }
}

impl Drop for ForegroundMaterializeGuard<'_> {
    fn drop(&mut self) {
        // Release `LargeModuleDemandGuard` first so `has_foreground_demand()` is already `false`
        // before waking background prewarm threads and compiler pool workers.
        drop(self.large_demand.take());
        self.inner.foreground_active.fetch_sub(1, Ordering::AcqRel);
        self.inner.prewarm_wake.notify_all();
        self.inner.pipeline_library.notify_prewarm_workers();
    }
}

/// Shared interior of [`BridgePipelineHook`] held by both the public hook and its optional
/// background deferred-PSO prewarm worker (strictly acyclic: worker never owns `JoinHandle`).
struct BridgePipelineInner {
    pipeline_library: Arc<PipelineLibrary>,
    online_provider: Arc<OnlineRustSpirvProvider>,
    offline_provider: Option<Arc<OfflineSpirvProvider>>,
    submit_gate: Arc<PipelineSubmitGate>,
    submitter: Weak<LiveVulkanSubmitter>,
    default_wave_probe: vk_shader_compiler::ShaderManifest,
    native_probe_cache: RwLock<FxHashMap<[u8; 32], (DecodeWaveSize, bool)>>,
    cached_format_support: OnceLock<FormatSupport>,
    /// Deferred slot-57/67 pipeline-library PSOs (`Pending` or currently `InFlight` on a
    /// foreground materialization or background prewarm worker). Removing an entry after
    /// registration and notifying `deferred_done` guarantees zero TOCTOU gaps while letting
    /// independent PSOs translate in parallel across host CPU cores.
    deferred_state: Mutex<DeferredQueueState>,
    deferred_done: Condvar,
    prewarm_wake: Condvar,
    deferred_count: AtomicUsize,
    foreground_active: AtomicUsize,
    prewarm_started: AtomicBool,
    /// Retained graphics PSO descriptors keyed by `PipelineId` so `CreateDerivedPipelineState`
    /// (slot 55) clones and patches base state rather than silently aliasing.
    compiled_graphics_descs: RwLock<FxHashMap<PipelineId, CompiledGraphicsMeta>>,
    compiled_psos: AtomicU64,
    enqueued_psos: AtomicU64,
    prewarmed_psos: AtomicU64,
}

/// Live [`PipelineCreationHook`] implementation bridging `DeviceX` PSO creation into
/// `PipelineLibrary` + `PipelineSubmitGate` + `LiveVulkanSubmitter`, with throttled opportunistic
/// background `CompilePriority::Prewarm` draining of deferred slot-57/67 pipeline-library PSOs.
pub struct BridgePipelineHook {
    inner: Arc<BridgePipelineInner>,
    prewarm_worker: Mutex<PrewarmWorkerState>,
}

impl BridgePipelineHook {
    pub fn new(
        pipeline_library: Arc<PipelineLibrary>,
        online_provider: Arc<OnlineRustSpirvProvider>,
        offline_provider: Option<Arc<OfflineSpirvProvider>>,
        submit_gate: Arc<PipelineSubmitGate>,
        submitter: Weak<LiveVulkanSubmitter>,
        default_wave_probe: vk_shader_compiler::ShaderManifest,
    ) -> Self {
        let inner = Arc::new(BridgePipelineInner {
            pipeline_library,
            online_provider,
            offline_provider,
            submit_gate,
            submitter,
            default_wave_probe,
            native_probe_cache: RwLock::new(FxHashMap::default()),
            cached_format_support: OnceLock::new(),
            deferred_state: Mutex::new(DeferredQueueState {
                slots: FxHashMap::default(),
                prewarm_order: VecDeque::new(),
                shutting_down: false,
            }),
            deferred_done: Condvar::new(),
            prewarm_wake: Condvar::new(),
            deferred_count: AtomicUsize::new(0),
            foreground_active: AtomicUsize::new(0),
            prewarm_started: AtomicBool::new(false),
            compiled_graphics_descs: RwLock::new(FxHashMap::default()),
            compiled_psos: AtomicU64::new(0),
            enqueued_psos: AtomicU64::new(0),
            prewarmed_psos: AtomicU64::new(0),
        });
        Self {
            inner,
            prewarm_worker: Mutex::new(PrewarmWorkerState {
                stopped: false,
                handle: None,
            }),
        }
    }

    /// Gracefully stops and joins the opportunistic background deferred-PSO prewarm worker.
    /// Idempotent and automatically invoked on [`Drop`] prior to `VulkanDevice` destruction.
    pub fn shutdown(&self) {
        let handle = {
            let mut w = self.prewarm_worker.lock();
            w.stopped = true;
            w.handle.take()
        };
        {
            let mut st = self.inner.deferred_state.lock();
            st.shutting_down = true;
            self.inner.deferred_done.notify_all();
            self.inner.prewarm_wake.notify_all();
        }
        if let Some(h) = handle {
            let _ = h.join();
        }
    }

    fn ensure_prewarm_worker_started(&self) {
        if self.inner.prewarm_started.load(Ordering::Acquire) {
            return;
        }
        let mut w = self.prewarm_worker.lock();
        if w.stopped || w.handle.is_some() {
            return;
        }
        let inner = Arc::clone(&self.inner);
        match std::thread::Builder::new()
            .name("leonida-pso-prewarm".to_owned())
            .stack_size(PREWARM_WORKER_STACK_BYTES)
            .spawn(move || prewarm_worker_loop(inner))
        {
            Ok(handle) => {
                w.handle = Some(handle);
                self.inner.prewarm_started.store(true, Ordering::Release);
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "failed spawning background deferred-PSO prewarm worker; continuing on-demand"
                );
            }
        }
    }

    /// Materializes any deferred Xbox pipeline-library PSOs referenced by `segment` before
    /// `PipelineSubmitGate::await_segment_pipelines` runs.
    ///
    /// Translates independent compute/graphics PSOs in parallel across host CPU cores while
    /// holding a foreground demand scope so speculative background prewarm yields immediately.
    pub(crate) fn materialize_for_segment(&self, list: &RecordedCommandList, segment: &Segment) {
        self.inner.materialize_for_segment(list, segment);
    }

    /// Returns total PSOs immediately compiled and registered through this hook.
    #[inline]
    pub fn compiled_psos(&self) -> u64 {
        self.inner.compiled_psos.load(Ordering::Relaxed)
    }

    /// Returns total PSOs enqueued for asynchronous off-scheduler compilation.
    #[inline]
    pub fn enqueued_psos(&self) -> u64 {
        self.inner.enqueued_psos.load(Ordering::Relaxed)
    }

    /// Returns total deferred slot-57/67 PSOs processed by the background `Prewarm` worker.
    #[inline]
    pub fn prewarmed_psos(&self) -> u64 {
        self.inner.prewarmed_psos.load(Ordering::Relaxed)
    }

    /// Returns the number of deferred slot-57/67 PSOs currently pending or in-flight.
    #[inline]
    pub fn deferred_pending_count(&self) -> usize {
        self.inner.deferred_count.load(Ordering::Acquire)
    }
}

impl Drop for BridgePipelineHook {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Maximum queued+active `Prewarm` jobs allowed while live frames are actively presenting
/// (keeps CPU-heavy shader translation paced to the single low-priority prewarm compiler worker).
const PREWARM_ACTIVE_PRESENT_MAX_BACKLOG: usize = 2;

fn prewarm_worker_loop(inner: Arc<BridgePipelineInner>) {
    vk_pipelines::lower_current_thread_priority_for_prewarm();
    loop {
        let claim = {
            let mut st = inner.deferred_state.lock();
            loop {
                if st.shutting_down
                    || inner.pipeline_library.is_shutting_down()
                    || inner.submitter.strong_count() == 0
                {
                    return;
                }
                if st.prewarm_order.is_empty() {
                    inner.prewarm_wake.wait(&mut st);
                    continue;
                }
                let backlog_cap = if inner.pipeline_library.is_actively_presenting() {
                    PREWARM_ACTIVE_PRESENT_MAX_BACKLOG
                } else {
                    PREWARM_MAX_BACKLOG
                };
                if inner.foreground_active.load(Ordering::Acquire) > 0
                    || inner.pipeline_library.large_module_gate().has_foreground_demand()
                    || inner.pipeline_library.prewarm_backlog() >= backlog_cap
                {
                    let _ = inner
                        .prewarm_wake
                        .wait_for(&mut st, Duration::from_millis(15));
                    continue;
                }
                match inner.claim_one_prewarm_locked(&mut st) {
                    PrewarmClaim::NoneReady => {
                        let _ = inner
                            .prewarm_wake
                            .wait_for(&mut st, Duration::from_millis(10));
                    }
                    ready => break ready,
                }
            }
        };

        let outcome = catch_unwind(AssertUnwindSafe(|| match claim {
            PrewarmClaim::Direct(job) => {
                inner.run_direct_job(job, CompilePriority::Prewarm);
            }
            PrewarmClaim::Derived(derived_id, base_id, overrides) => {
                let _guard = DeferredInFlightGuard {
                    inner: &inner,
                    id: derived_id,
                };
                inner.compile_derived_from_base(
                    base_id,
                    derived_id,
                    &overrides,
                    CompilePriority::Prewarm,
                );
            }
            PrewarmClaim::NoneReady => {}
        }));
        match outcome {
            Ok(()) => {
                inner.prewarmed_psos.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                tracing::error!("caught panic in background deferred-PSO prewarm worker");
            }
        }
    }
}

impl BridgePipelineInner {
    fn claim_one_prewarm_locked(&self, st: &mut DeferredQueueState) -> PrewarmClaim {
        let max_attempts = st.prewarm_order.len();
        let mut removed_pending = false;
        let result = 'scan: {
            for _ in 0..max_attempts {
                let Some(id) = st.prewarm_order.pop_front() else {
                    break 'scan PrewarmClaim::NoneReady;
                };
                let Some(slot) = st.slots.get(&id) else {
                    continue;
                };
                match slot {
                    DeferredSlot::InFlight => continue,
                    DeferredSlot::Pending(DeferredPso::Compute(_) | DeferredPso::Graphics(_)) => {
                        let Some(slot_mut) = st.slots.get_mut(&id) else {
                            continue;
                        };
                        let DeferredSlot::Pending(entry) =
                            std::mem::replace(slot_mut, DeferredSlot::InFlight)
                        else {
                            unreachable!("matched Pending");
                        };
                        break 'scan match entry {
                            DeferredPso::Compute(req) => {
                                PrewarmClaim::Direct(DirectMaterializeJob::Compute(id, req))
                            }
                            DeferredPso::Graphics(req) => {
                                PrewarmClaim::Direct(DirectMaterializeJob::Graphics(id, req))
                            }
                            DeferredPso::Derived { .. } => unreachable!(),
                        };
                    }
                    DeferredSlot::Pending(DeferredPso::Derived { .. }) => {
                        // Walk base chain so bases always prewarm before derived PSOs, without
                        // ever blocking the prewarm worker on another thread's `InFlight` slot.
                        let mut visiting = FxHashSet::default();
                        let mut cur = id;
                        let mut depth = 0u8;
                        loop {
                            if !visiting.insert(cur) || depth > 8 {
                                if matches!(st.slots.get(&id), Some(DeferredSlot::Pending(_))) {
                                    st.slots.remove(&id);
                                    removed_pending = true;
                                }
                                break;
                            }
                            let next_base = match st.slots.get(&cur) {
                                Some(DeferredSlot::Pending(DeferredPso::Derived {
                                    base_id,
                                    ..
                                })) => *base_id,
                                _ => break,
                            };
                            match st.slots.get(&next_base) {
                                None => {
                                    // `next_base` is already materialized; claim `cur` now.
                                    if cur != id {
                                        st.prewarm_order.push_front(id);
                                    }
                                    let slot_mut = st
                                        .slots
                                        .get_mut(&cur)
                                        .expect("cur checked Pending");
                                    let DeferredSlot::Pending(DeferredPso::Derived {
                                        base_id,
                                        overrides,
                                    }) = std::mem::replace(slot_mut, DeferredSlot::InFlight)
                                    else {
                                        unreachable!("cur checked Pending::Derived");
                                    };
                                    break 'scan PrewarmClaim::Derived(cur, base_id, overrides);
                                }
                                Some(DeferredSlot::InFlight) => {
                                    // Base is actively compiling elsewhere; defer without blocking.
                                    st.prewarm_order.push_back(id);
                                    break;
                                }
                                Some(DeferredSlot::Pending(
                                    DeferredPso::Compute(_) | DeferredPso::Graphics(_),
                                )) => {
                                    // Prewarm the base directly first, then revisit `id`.
                                    st.prewarm_order.push_front(id);
                                    let slot_mut = st
                                        .slots
                                        .get_mut(&next_base)
                                        .expect("base checked Pending");
                                    let DeferredSlot::Pending(entry) =
                                        std::mem::replace(slot_mut, DeferredSlot::InFlight)
                                    else {
                                        unreachable!("base checked Pending");
                                    };
                                    break 'scan match entry {
                                        DeferredPso::Compute(req) => PrewarmClaim::Direct(
                                            DirectMaterializeJob::Compute(next_base, req),
                                        ),
                                        DeferredPso::Graphics(req) => PrewarmClaim::Direct(
                                            DirectMaterializeJob::Graphics(next_base, req),
                                        ),
                                        DeferredPso::Derived { .. } => unreachable!(),
                                    };
                                }
                                Some(DeferredSlot::Pending(DeferredPso::Derived { .. })) => {
                                    cur = next_base;
                                    depth = depth.saturating_add(1);
                                }
                            }
                        }
                    }
                }
            }
            PrewarmClaim::NoneReady
        };
        if removed_pending {
            self.deferred_count
                .store(st.slots.len(), Ordering::Release);
            self.deferred_done.notify_all();
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn claim_deferred_locked(
        map: &mut FxHashMap<PipelineId, DeferredSlot>,
        id: PipelineId,
        depth: u8,
        visiting: &mut FxHashSet<PipelineId>,
        direct_jobs: &mut Vec<DirectMaterializeJob>,
        derived_jobs: &mut Vec<(PipelineId, PipelineId, Vec<DerivedPsoOverride>)>,
        await_ids: &mut Vec<PipelineId>,
        removed_pending: &mut bool,
    ) {
        if !visiting.insert(id) {
            // Break cyclic derived PSO references cleanly without self-awaiting.
            return;
        }
        if depth > 8 {
            // Only remove unowned `Pending` slots; never remove another thread's `InFlight` slot.
            if matches!(map.get(&id), Some(DeferredSlot::Pending(_))) {
                map.remove(&id);
                *removed_pending = true;
            }
            visiting.remove(&id);
            return;
        }
        match map.get_mut(&id) {
            None => {}
            Some(DeferredSlot::InFlight) => {
                await_ids.push(id);
            }
            Some(slot @ DeferredSlot::Pending(_)) => {
                let DeferredSlot::Pending(entry) =
                    std::mem::replace(slot, DeferredSlot::InFlight)
                else {
                    unreachable!("matched Pending");
                };
                match entry {
                    DeferredPso::Compute(req) => {
                        direct_jobs.push(DirectMaterializeJob::Compute(id, req));
                    }
                    DeferredPso::Graphics(req) => {
                        direct_jobs.push(DirectMaterializeJob::Graphics(id, req));
                    }
                    DeferredPso::Derived { base_id, overrides } => {
                        Self::claim_deferred_locked(
                            map,
                            base_id,
                            depth + 1,
                            visiting,
                            direct_jobs,
                            derived_jobs,
                            await_ids,
                            removed_pending,
                        );
                        derived_jobs.push((id, base_id, overrides));
                    }
                }
            }
        }
        visiting.remove(&id);
    }

    fn finish_deferred(&self, id: PipelineId) {
        let mut st = self.deferred_state.lock();
        if st.slots.remove(&id).is_some() {
            self.deferred_count
                .store(st.slots.len(), Ordering::Release);
        }
        self.deferred_done.notify_all();
        self.prewarm_wake.notify_all();
    }

    fn run_direct_job(&self, job: DirectMaterializeJob, priority: CompilePriority) {
        match job {
            DirectMaterializeJob::Compute(id, req) => {
                let _guard = DeferredInFlightGuard { inner: self, id };
                self.compile_compute_pso(req, priority);
            }
            DirectMaterializeJob::Graphics(id, req) => {
                let _guard = DeferredInFlightGuard { inner: self, id };
                self.compile_graphics_pso(*req, priority);
            }
        }
    }

    /// Materializes any deferred Xbox pipeline-library PSOs referenced by `segment` before
    /// `PipelineSubmitGate::await_segment_pipelines` runs.
    ///
    /// Translates independent compute/graphics PSOs in parallel across host CPU cores so large
    /// first-time shader bursts (e.g. 200+ 3D-pass shaders) never serialize on one thread.
    fn materialize_for_segment(&self, list: &RecordedCommandList, segment: &Segment) {
        if self.deferred_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let required = PipelineSubmitGate::extract_segment_pipelines(list, segment);
        if required.is_empty() {
            return;
        }

        let mut direct_jobs = Vec::new();
        let mut derived_jobs = Vec::new();
        let mut await_ids = Vec::new();
        {
            let mut st = self.deferred_state.lock();
            let mut visiting = FxHashSet::default();
            let mut removed_pending = false;
            for id in required {
                Self::claim_deferred_locked(
                    &mut st.slots,
                    id,
                    0,
                    &mut visiting,
                    &mut direct_jobs,
                    &mut derived_jobs,
                    &mut await_ids,
                    &mut removed_pending,
                );
            }
            self.deferred_count
                .store(st.slots.len(), Ordering::Release);
            if removed_pending {
                self.deferred_done.notify_all();
            }
        }

        if direct_jobs.is_empty() && derived_jobs.is_empty() && await_ids.is_empty() {
            return;
        }

        // Hold a foreground demand scope across materialization so speculative background prewarm
        // yields CPU and `LargeModuleGate` headroom immediately to live draws/dispatches.
        let _fg_demand = ForegroundMaterializeGuard::enter(self);

        // Track every ID owned by this invocation so cyclic/duplicate references never self-wait.
        let mut owned_derived_ids: FxHashSet<PipelineId> =
            derived_jobs.iter().map(|&(id, _, _)| id).collect();
        let mut owned_all_ids: FxHashSet<PipelineId> = owned_derived_ids.clone();
        for job in &direct_jobs {
            match job {
                DirectMaterializeJob::Compute(id, _) | DirectMaterializeJob::Graphics(id, _) => {
                    owned_all_ids.insert(*id);
                }
            }
        }
        await_ids.retain(|id| !owned_all_ids.contains(id));
        let mut batch_cleanup = DeferredBatchGuard {
            inner: self,
            ids: owned_all_ids.iter().copied().collect(),
        };

        if direct_jobs.len() == 1 {
            if let Some(job) = direct_jobs.pop() {
                self.run_direct_job(job, CompilePriority::Foreground);
            }
        } else if direct_jobs.len() > 1 {
            let max_workers = std::thread::available_parallelism()
                .map(std::num::NonZeroUsize::get)
                .unwrap_or(4)
                .clamp(2, 16);
            let total_participants = direct_jobs.len().min(max_workers);
            let helper_threads = total_participants.saturating_sub(1);
            let job_slots: Vec<Mutex<Option<DirectMaterializeJob>>> =
                direct_jobs.into_iter().map(|j| Mutex::new(Some(j))).collect();
            let next_idx = AtomicUsize::new(0);

            std::thread::scope(|scope| {
                for _ in 0..helper_threads {
                    let jobs_ref = &job_slots;
                    let idx_ref = &next_idx;
                    let _ = std::thread::Builder::new()
                        .name("leonida-pso-mat".to_owned())
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            loop {
                                let i = idx_ref.fetch_add(1, Ordering::AcqRel);
                                let Some(slot) = jobs_ref.get(i) else {
                                    break;
                                };
                                if let Some(job) = slot.lock().take() {
                                    self.run_direct_job(job, CompilePriority::Foreground);
                                }
                            }
                        });
                }
                // Caller participates too (guarantees progress even if thread spawn fails).
                loop {
                    let i = next_idx.fetch_add(1, Ordering::AcqRel);
                    let Some(slot) = job_slots.get(i) else {
                        break;
                    };
                    if let Some(job) = slot.lock().take() {
                        self.run_direct_job(job, CompilePriority::Foreground);
                    }
                }
            });
        }

        // Guard every remaining derived ID so unwinding mid-loop never leaks `InFlight` markers.
        let mut derived_guards: Vec<DeferredInFlightGuard<'_>> = derived_jobs
            .iter()
            .map(|&(id, _, _)| DeferredInFlightGuard { inner: self, id })
            .collect();
        for ((derived_id, base_id, overrides), guard) in
            derived_jobs.into_iter().zip(derived_guards.drain(..))
        {
            if !owned_derived_ids.contains(&base_id) {
                let mut st = self.deferred_state.lock();
                while st.slots.contains_key(&base_id) {
                    self.deferred_done.wait(&mut st);
                }
            }
            self.compile_derived_from_base(
                base_id,
                derived_id,
                &overrides,
                CompilePriority::Foreground,
            );
            drop(guard);
            owned_derived_ids.remove(&derived_id);
        }
        batch_cleanup.ids.clear();

        if !await_ids.is_empty() {
            let mut st = self.deferred_state.lock();
            while await_ids.iter().any(|id| st.slots.contains_key(id)) {
                self.deferred_done.wait(&mut st);
            }
        }
    }

    fn compile_derived_from_base(
        &self,
        base_id: PipelineId,
        derived_id: PipelineId,
        overrides: &[DerivedPsoOverride],
        priority: CompilePriority,
    ) {
        let base_meta = self.compiled_graphics_descs.read().get(&base_id).cloned();
        if let Some(mut meta) = base_meta {
            for ov in overrides {
                meta.desc.apply_derived_override(ov);
            }
            if meta.desc.rendering.depth_format == vk::Format::UNDEFINED
                && meta.desc.rendering.stencil_format == vk::Format::UNDEFINED
            {
                meta.desc.depth_stencil.depth_test_enable = false;
                meta.desc.depth_stencil.depth_write_enable = false;
                meta.desc.depth_stencil.stencil_test_enable = false;
            }
            meta.desc.recompute_side_effects();
            self.compiled_graphics_descs
                .write()
                .insert(derived_id, meta.clone());
            self.submit_graphics_desc(derived_id, meta, priority);
            return;
        }
        // Only alias when no graphics descriptor exists (e.g. non-graphics/uncompiled base) and
        // no state override records were supplied.
        if overrides.is_empty()
            && let Some(submitter) = self.submitter.upgrade()
        {
            if submitter.alias_compiled_pipeline(base_id, derived_id) {
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            } else if self.submit_gate.alias_pending(base_id, derived_id) {
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn submit_graphics_desc(
        &self,
        id: PipelineId,
        meta: CompiledGraphicsMeta,
        priority: CompilePriority,
    ) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        if meta.desc.rect_list_gs_variant {
            submitter.mark_rect_list_gs_pipeline(id);
        }
        let caps = submitter.device.caps();
        let dynamic_vertex_stride = !meta.is_mesh
            && !meta.desc.vertex_input.bindings.is_empty()
            && caps.extended_dynamic_state
            && !(meta.desc.vertex_input.use_dynamic_vertex_input && caps.vertex_input_dynamic_state);
        match self
            .pipeline_library
            .get_or_enqueue_graphics(meta.desc, priority)
        {
            LookupResult::Ready(pso) => {
                submitter.register_compiled_pipeline_with_code_base(
                    id,
                    pso,
                    meta.is_mesh,
                    dynamic_vertex_stride,
                    meta.inline_vb_table,
                    meta.code_base,
                );
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                // Pass `None` for the promotion descriptor: `PipelineSubmitGate::prioritize_foreground`
                // promotes directly by `ticket.key()` inside `PipelineLibrary` without retaining
                // duplicate SPIR-V vectors in `pending_psos`.
                self.submit_gate.register_pending_graphics_with_code_base(
                    id,
                    ticket,
                    meta.is_mesh,
                    dynamic_vertex_stride,
                    meta.inline_vb_table,
                    meta.code_base,
                    None,
                );
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Failed(err) => {
                tracing::warn!(
                    pso_id = id.0,
                    error = %err,
                    "BridgePipelineHook graphics PSO compilation failed"
                );
            }
        }
    }

    fn cached_native_probe(&self, bytes: &[u8]) -> (DecodeWaveSize, bool) {
        let key = *blake3::hash(bytes).as_bytes();
        if let Some(&hit) = self.native_probe_cache.read().get(&key) {
            return hit;
        }
        let res = inspect_native_shader(bytes);
        self.native_probe_cache.write().insert(key, res);
        res
    }

    fn resolve_stage_input(
        &self,
        bytes: &[u8],
        stage: ShaderStageKind,
        header: Option<&ProgramHeader<'_>>,
        pso_id: u64,
        mrt_int_masks: (u8, u8),
        stage_link: Option<&StageLinkMap>,
    ) -> Option<(ShaderStageInput, bool)> {
        if bytes.is_empty() {
            return None;
        }
        let target_caps = *self.online_provider.target_caps();
        let wave = if let Some(hdr) = header {
            map_decode_wave(hdr.wave_size)
        } else if !is_recognized_container(bytes) && !is_raw_spirv(bytes) {
            map_decode_wave(self.cached_native_probe(bytes).0)
        } else {
            self.default_wave_probe.program_wave
        };
        let mut spec_key = target_caps.default_specialization_key(stage.into(), wave);
        if stage == ShaderStageKind::Fragment {
            spec_key.uint_mrt_mask = mrt_int_masks.0;
            spec_key.sint_mrt_mask = mrt_int_masks.1;
        }
        if let Some(lm) = stage_link {
            spec_key.stage_link_hash = stage_link_map_hash(lm);
        }

        // Fast-path: raw little-endian SPIR-V module supplied directly by guest/harness.
        if let Some(input) = decode_raw_spirv_stage(bytes, spec_key.digest()) {
            return Some((input, true));
        }

        let digest_hex = blake3::hash(bytes).to_hex().to_string();
        let req = ShaderRequest {
            shader_id: digest_hex,
            raw_rdna_bytes: Some(bytes.to_vec()),
            spec_key,
        };

        // Try offline pre-translated SPIR-V cache first when configured, then fall back to
        // in-process Rust RDNA2/FSSM -> SPIR-V compiler (`OnlineRustSpirvProvider`).
        let artifact = if let Some(ref offline) = self.offline_provider
            && let Ok(art) = offline.resolve(&req)
        {
            art
        } else {
            tracing::trace!(
                pso_id,
                stage = ?stage,
                bytes_len = bytes.len(),
                wave = ?wave,
                "BridgePipelineHook translating shader blob"
            );
            let t_tr = std::time::Instant::now();
            match self
                .online_provider
                .resolve_with_header_and_link_map(&req, header, stage_link)
            {
                Ok(art) => {
                    let tr_ms = t_tr.elapsed().as_millis();
                    if tr_ms >= 200 {
                        tracing::debug!(
                            pso_id,
                            stage = ?stage,
                            bytes_len = bytes.len(),
                            spirv_words = art.spirv.len(),
                            tr_ms,
                            "slow RDNA2->SPIR-V shader translation"
                        );
                    }
                    art
                }
                Err(err) => {
                    tracing::debug!(
                        pso_id,
                        stage = ?stage,
                        bytes_len = bytes.len(),
                        wave = ?wave,
                        error = %err,
                        "BridgePipelineHook could not resolve guest shader blob"
                    );
                    return None;
                }
            }
        };

        if !artifact.manifest.literal_samplers.is_empty()
            && let Some(submitter) = self.submitter.upgrade()
            && let Some(dm) = submitter.descriptor_mgr.read().as_ref().and_then(Weak::upgrade)
        {
            for &words in &artifact.manifest.literal_samplers {
                let _ = dm.register_literal_sampler(words);
            }
        }

        let writes_buffer = artifact.manifest.writes_buffer;
        let input = ShaderStageInput::new(artifact.spirv, artifact.spec_digest, writes_buffer);
        Some((input, writes_buffer))
    }

    fn compile_compute_pso(&self, req: GuestComputePsoRequest, priority: CompilePriority) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        // Standard D3D12 `CreateComputePipelineState` populates `req.cs`;
        // Xbox slot 67 `DeserializeComputePipelineStateX` places RDNA2 code in `req.kind6`
        // and its 28-byte dispatch state in `req.kind0` (`kind1`/`kind7` are metadata, never code!).
        let (bytes, parsed_header) = if let Some(cs) = req.cs.as_deref() {
            (cs, None)
        } else if let Some(kind6) = req.kind6.as_deref() {
            let hdr = req
                .kind0
                .as_deref()
                .and_then(|k0| parse_fspx_compute_parts(k0, kind6).ok());
            (kind6, hdr)
        } else {
            return;
        };
        let Some((shader, writes_buffer)) = self.resolve_stage_input(
            bytes,
            ShaderStageKind::Compute,
            parsed_header.as_ref(),
            req.id.0,
            (0, 0),
            None,
        ) else {
            return;
        };

        let code_base = effective_code_base(req.code_base, bytes);
        let desc = ComputePsoDesc {
            shader,
            spec_params: None,
            side_effects: PsoSideEffects {
                writes_uav_or_bda: writes_buffer,
                ..PsoSideEffects::default()
            },
        };
        match self.pipeline_library.get_or_enqueue_compute(desc, priority) {
            LookupResult::Ready(pso) => {
                submitter.register_compiled_pipeline_with_code_base(
                    req.id, pso, false, false, false, code_base,
                );
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                // Pass `None` for the promotion descriptor: `PipelineSubmitGate::prioritize_foreground`
                // promotes directly by `ticket.key()` inside `PipelineLibrary` without retaining
                // duplicate SPIR-V vectors in `pending_psos`.
                self.submit_gate
                    .register_pending_compute_with_code_base(req.id, ticket, code_base, None);
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Failed(err) => {
                tracing::warn!(
                    pso_id = req.id.0,
                    error = %err,
                    "BridgePipelineHook compute PSO compilation failed"
                );
            }
        }
    }

    fn compile_graphics_pso(&self, req: GuestGraphicsPsoRequest, priority: CompilePriority) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        let blob_b = req
            .pipeline_blob
            .as_deref()
            .and_then(decode_blob_b);

        // Standard D3D12 populates `req.vs`/`req.ps`/`req.gs`; stream PSOs may populate
        // `req.as_shader`/`req.ms_shader`; Xbox slot 57 (`DeserializeGraphicsPipelineStateX`)
        // carries up to 3 native stage blobs (`prog_a`, `prog_b`, `prog_ms`).
        let mut vs_blob: Option<(&[u8], u64)> = req.vs.as_deref().map(|b| (b, req.code_base));
        let mut ms_blob: Option<(&[u8], u64)> =
            req.ms_shader.as_deref().map(|b| (b, req.code_base));
        let mut ps_blob: Option<(&[u8], u64)> = req.ps.as_deref().map(|b| (b, req.code_base));

        if (vs_blob.is_none() && ms_blob.is_none()) || ps_blob.is_none() {
            let slot_blobs = [
                (req.prog_a.as_deref(), req.prog_vas[0], DecodeStage::Ps),
                (req.prog_b.as_deref(), req.prog_vas[1], DecodeStage::Vs),
                (req.prog_ms.as_deref(), req.prog_vas[2], DecodeStage::Ms),
            ];
            let mut deferred_positional: Vec<(&[u8], u64, DecodeStage)> = Vec::new();
            for (blob_opt, va, default_stage) in slot_blobs {
                let Some(blob) = blob_opt else { continue };
                match detect_native_graphics_stage(blob) {
                    Some(DecodeStage::Vs) if vs_blob.is_none() => vs_blob = Some((blob, va)),
                    Some(DecodeStage::Ms) if ms_blob.is_none() => ms_blob = Some((blob, va)),
                    Some(DecodeStage::Ps) if ps_blob.is_none() => ps_blob = Some((blob, va)),
                    _ => deferred_positional.push((blob, va, default_stage)),
                }
            }
            for (blob, va, default_stage) in deferred_positional {
                match default_stage {
                    DecodeStage::Vs if vs_blob.is_none() => vs_blob = Some((blob, va)),
                    DecodeStage::Ms if ms_blob.is_none() => ms_blob = Some((blob, va)),
                    DecodeStage::Ps if ps_blob.is_none() => ps_blob = Some((blob, va)),
                    _ => {}
                }
            }
        }
        if vs_blob.is_some() {
            ms_blob = None;
        }

        // Compute cross-stage VS/MS/GS -> PS `StageLinkMap` when both producer and consumer are
        // recognized containers (`DXBC`/`FSSM`/`FSPX`) with non-trivial semantic remapping.
        let has_guest_gs = vs_blob.is_some()
            && submitter.device.caps().geometry_shader
            && req.gs.as_deref().is_some_and(|b| !b.is_empty());
        let ps_producer = if has_guest_gs {
            req.gs.as_deref().map(|b| (b, DecodeStage::Gs))
        } else if let Some((b, _)) = vs_blob {
            Some((b, DecodeStage::Vs))
        } else {
            ms_blob.map(|(b, _)| (b, DecodeStage::Ms))
        };
        let stage_link = match (ps_producer, ps_blob.map(|(b, _)| b)) {
            (Some((prod_bytes, prod_stage)), Some(ps_bytes)) => compute_graphics_stage_link(
                prod_bytes,
                prod_stage,
                ps_bytes,
                self.online_provider.target_caps(),
            ),
            _ => None,
        };
        let vs_ms_link = if has_guest_gs { None } else { stage_link.as_ref() };

        let (vs_input, ms_input, pre_writes, inline_vb_table, primary_code_base) =
            if let Some((vs_bytes, vs_va)) = vs_blob {
                let mut inline_vb = false;
                let synth_hdr = if !is_recognized_container(vs_bytes)
                    && !is_raw_spirv(vs_bytes)
                    && let Some(ref bb) = blob_b
                    && !bb.elements.is_empty()
                {
                    let (wave, uses_fetch) = self.cached_native_probe(vs_bytes);
                    inline_vb = !uses_fetch;
                    Some(native_vs_header_from_blob_b(vs_bytes, wave, bb, inline_vb))
                } else {
                    None
                };
                let Some((inp, writes)) = self.resolve_stage_input(
                    vs_bytes,
                    ShaderStageKind::Vertex,
                    synth_hdr.as_ref(),
                    req.id.0,
                    (0, 0),
                    vs_ms_link,
                ) else {
                    return;
                };
                (
                    Some(inp),
                    None,
                    writes,
                    inline_vb,
                    effective_code_base(vs_va, vs_bytes),
                )
            } else if let Some((ms_bytes, ms_va)) = ms_blob {
                if !self.online_provider.target_caps().mesh_shader {
                    return;
                }
                let Some((inp, writes)) = self.resolve_stage_input(
                    ms_bytes,
                    ShaderStageKind::Mesh,
                    None,
                    req.id.0,
                    (0, 0),
                    vs_ms_link,
                ) else {
                    return;
                };
                (
                    None,
                    Some(inp),
                    writes,
                    false,
                    effective_code_base(ms_va, ms_bytes),
                )
            } else {
                return;
            };

        let (ts_input, ts_writes) = if ms_input.is_some()
            && submitter.device.caps().task_shader
            && let Some(as_bytes) = req.as_shader.as_deref()
        {
            let target_caps = *self.online_provider.target_caps();
            let spec_digest = target_caps
                .default_specialization_key(
                    ShaderStageKind::Mesh.into(),
                    self.default_wave_probe.program_wave,
                )
                .digest();
            if let Some(inp) = decode_raw_spirv_stage(as_bytes, spec_digest) {
                (Some(inp), true)
            } else {
                tracing::debug!(
                    pso_id = req.id.0,
                    "non-SPIR-V amplification shader blob cannot be lowered yet; aborting PSO"
                );
                return;
            }
        } else {
            (None, false)
        };

        let (gs_input, gs_writes) = if vs_input.is_some()
            && submitter.device.caps().geometry_shader
            && let Some(gs_bytes) = req.gs.as_deref()
        {
            match self.resolve_stage_input(
                gs_bytes,
                ShaderStageKind::Geometry,
                None,
                req.id.0,
                (0, 0),
                stage_link.as_ref(),
            ) {
                Some((inp, w)) => (Some(inp), w),
                None => return,
            }
        } else {
            (None, false)
        };

        let is_mesh = ms_input.is_some();
        let mut desc = GraphicsPsoDesc {
            vertex_shader: vs_input,
            task_shader: ts_input,
            mesh_shader: ms_input,
            geometry_shader: gs_input,
            fragment_shader: None,
            ..GraphicsPsoDesc::default()
        };
        if let Some(ref bb) = blob_b {
            desc.apply_blob_b(bb);
            if inline_vb_table {
                // Pipeline-library VS fetches vertices directly via BDA `V#` table (`s[0:1]`),
                // not fixed-function Vulkan `OpVariable Input` locations.
                desc.vertex_input.bindings.clear();
                desc.vertex_input.attributes.clear();
                desc.vertex_input.binding_divisors.clear();
            }
        } else if let Some(ref fs) = req.fixed_state {
            desc.apply_fixed_state(fs);
            if !fs.has_explicit_formats
                && desc.rendering.color_formats.is_empty()
                && desc.rendering.depth_format == vk::Format::UNDEFINED
                && desc.rendering.stencil_format == vk::Format::UNDEFINED
            {
                desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
                desc.apply_blend_spec(&fs.blend);
            }
        } else if desc.rendering.color_formats.is_empty() {
            desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
        }
        if let Some(ref blob_a) = req.blob_a_state {
            desc.apply_blob_a(blob_a);
        }

        // Synthesize a Vulkan Geometry Shader for Xbox `RECTLIST` PSOs (topology type 19) so
        // 3-vertex rectangles expand post-VS in `vec4<f32>` space (handling packed `UNORM`
        // attributes, VB0-less `SV_VertexID` rects, and indexed `RECTLIST` without compute copies).
        if desc.topology == PrimitiveTopologyKind::RectList
            && desc.geometry_shader.is_none()
            && submitter.device.caps().geometry_shader
            && let Some(ref vs) = desc.vertex_shader
        {
            match try_synthesize_rect_list_gs(
                &vs.spirv,
                self.online_provider.target_caps(),
                stage_link.as_ref(),
            ) {
                Ok(gs_stage) => {
                    desc.geometry_shader = Some(gs_stage);
                    desc.rect_list_gs_variant = true;
                }
                Err(reason) => {
                    tracing::debug!(
                        pso_id = req.id.0,
                        %reason,
                        "RECTLIST GS synthesis declined; falling back to compute VB expander"
                    );
                }
            }
        }

        // Propagate PSO integer RTV attachment formats (`*_UINT` / `*_SINT`, e.g. `R32G32_UINT`)
        // into fragment-shader compilation so raw native PS blobs emit matching integer outputs.
        let mrt_int_masks = compute_mrt_int_masks(&desc.rendering.color_formats);
        let ps_spi_addr = req
            .blob_a_state
            .as_ref()
            .and_then(|ba| ba.spi_ps_input_addr);
        let (ps_input, ps_writes, ps_code_base) = match ps_blob {
            Some((bytes, ps_va)) => {
                let synth_ps_hdr = if !is_recognized_container(bytes)
                    && !is_raw_spirv(bytes)
                    && let Some(spi_addr) = ps_spi_addr
                {
                    let (wave, _) = self.cached_native_probe(bytes);
                    Some(native_ps_header_from_blob_a(bytes, wave, spi_addr))
                } else {
                    None
                };
                match self.resolve_stage_input(
                    bytes,
                    ShaderStageKind::Fragment,
                    synth_ps_hdr.as_ref(),
                    req.id.0,
                    mrt_int_masks,
                    stage_link.as_ref(),
                ) {
                    Some((inp, w)) => (Some(inp), w, effective_code_base(ps_va, bytes)),
                    None => {
                        tracing::debug!(
                            pso_id = req.id.0,
                            "provided fragment shader blob failed to resolve; aborting graphics PSO registration"
                        );
                        return;
                    }
                }
            }
            None => (None, false, 0),
        };
        let code_base = if primary_code_base != 0 {
            primary_code_base
        } else {
            ps_code_base
        };
        desc.fragment_shader = ps_input;
        desc.side_effects = PsoSideEffects {
            writes_uav_or_bda: pre_writes || ts_writes || gs_writes || ps_writes,
            ..PsoSideEffects::default()
        };
        // Normalize DSV and `A8_UNORM` attachment formats against live device format support so
        // PSOs match the fallback Vulkan format selected by `OwnedGpuImage::from_d3d12_desc`.
        let fmt_support = *self.cached_format_support.get_or_init(|| {
            // SAFETY: `physical_device` belongs to `instance`.
            unsafe {
                FormatSupport::probe(
                    submitter.device.instance().raw(),
                    submitter.device.physical_device(),
                    submitter.device.caps(),
                )
            }
        });
        if !fmt_support.a8_unorm {
            for cf in &mut desc.rendering.color_formats {
                if *cf == vk::Format::A8_UNORM_KHR {
                    *cf = vk::Format::R8_UNORM;
                }
            }
        }
        let remap_ds = |fmt: vk::Format| -> vk::Format {
            match fmt {
                vk::Format::D16_UNORM_S8_UINT if !fmt_support.d16_unorm_s8_uint => {
                    if fmt_support.d24_unorm_s8_uint {
                        vk::Format::D24_UNORM_S8_UINT
                    } else {
                        vk::Format::D32_SFLOAT_S8_UINT
                    }
                }
                vk::Format::D24_UNORM_S8_UINT if !fmt_support.d24_unorm_s8_uint => {
                    vk::Format::D32_SFLOAT_S8_UINT
                }
                other => other,
            }
        };
        desc.rendering.depth_format = remap_ds(desc.rendering.depth_format);
        desc.rendering.stencil_format = remap_ds(desc.rendering.stencil_format);
        if desc.blend_attachments.len() < desc.rendering.color_formats.len() {
            desc.blend_attachments
                .resize(desc.rendering.color_formats.len(), ColorBlendAttachment::default());
        }
        // Only disable depth/stencil test when no DSV format is attached (matches Xbox Blob A contract).
        if desc.rendering.depth_format == vk::Format::UNDEFINED
            && desc.rendering.stencil_format == vk::Format::UNDEFINED
        {
            desc.depth_stencil.depth_test_enable = false;
            desc.depth_stencil.depth_write_enable = false;
            desc.depth_stencil.stencil_test_enable = false;
        }
        desc.recompute_side_effects();

        let meta = CompiledGraphicsMeta {
            desc,
            is_mesh,
            inline_vb_table,
            code_base,
        };
        self.compiled_graphics_descs
            .write()
            .insert(req.id, meta.clone());
        self.submit_graphics_desc(req.id, meta, priority);
    }
}

impl PipelineCreationHook for BridgePipelineHook {
    fn on_create_compute_pso(&self, req: GuestComputePsoRequest) {
        if req.cs.is_none() && req.kind6.is_some() {
            // Defer Xbox slot-67 pipeline-library deserializations off the guest render thread,
            // and drain them opportunistically on the background `Prewarm` lane during idle/menus.
            {
                let mut st = self.inner.deferred_state.lock();
                if st.shutting_down {
                    return;
                }
                let id = req.id;
                st.slots
                    .insert(id, DeferredSlot::Pending(DeferredPso::Compute(req)));
                st.prewarm_order.push_back(id);
                self.inner
                    .deferred_count
                    .store(st.slots.len(), Ordering::Release);
                self.inner.prewarm_wake.notify_one();
            }
            self.ensure_prewarm_worker_started();
            return;
        }
        self.inner
            .compile_compute_pso(req, CompilePriority::Foreground);
    }

    fn on_create_graphics_pso(&self, req: GuestGraphicsPsoRequest) {
        if req.vs.is_none()
            && req.ms_shader.is_none()
            && (req.prog_a.is_some() || req.prog_b.is_some() || req.prog_ms.is_some())
        {
            // Defer Xbox slot-57 pipeline-library deserializations off the guest render thread,
            // and drain them opportunistically on the background `Prewarm` lane during idle/menus.
            {
                let mut st = self.inner.deferred_state.lock();
                if st.shutting_down {
                    return;
                }
                let id = req.id;
                st.slots.insert(
                    id,
                    DeferredSlot::Pending(DeferredPso::Graphics(Box::new(req))),
                );
                st.prewarm_order.push_back(id);
                self.inner
                    .deferred_count
                    .store(st.slots.len(), Ordering::Release);
                self.inner.prewarm_wake.notify_one();
            }
            self.ensure_prewarm_worker_started();
            return;
        }
        self.inner
            .compile_graphics_pso(req, CompilePriority::Foreground);
    }

    fn on_create_derived_pso(
        &self,
        base_id: PipelineId,
        derived_id: PipelineId,
        overrides: &[DerivedPsoOverride],
    ) {
        if self.inner.deferred_count.load(Ordering::Acquire) > 0 {
            let mut st = self.inner.deferred_state.lock();
            loop {
                if st.shutting_down {
                    return;
                }
                match st.slots.get(&base_id) {
                    Some(DeferredSlot::Pending(_)) => {
                        st.slots.insert(
                            derived_id,
                            DeferredSlot::Pending(DeferredPso::Derived {
                                base_id,
                                overrides: overrides.to_vec(),
                            }),
                        );
                        st.prewarm_order.push_back(derived_id);
                        self.inner
                            .deferred_count
                            .store(st.slots.len(), Ordering::Release);
                        self.inner.prewarm_wake.notify_one();
                        drop(st);
                        self.ensure_prewarm_worker_started();
                        return;
                    }
                    Some(DeferredSlot::InFlight) => {
                        self.inner.deferred_done.wait(&mut st);
                    }
                    None => break,
                }
            }
        }
        self.inner.compile_derived_from_base(
            base_id,
            derived_id,
            overrides,
            CompilePriority::Foreground,
        );
    }
}

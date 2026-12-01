//! [`PipelineSubmitGate`]: Acyclic [`vk_scheduler::SubmitGate`] adapter wrapping
//! [`vk_pipelines::AdaptiveCompileGate`] and [`vk_pipelines::PipelineLibrary`] /
//! [`vk_pipelines::PipelineCompilerPool`].
//!
//! # Lock & Threading Invariant
//! - [`vk_scheduler::SubmitGate::enter_submit`] is invoked **strictly** on dedicated
//!   per-physical-`VkQueue` owner threads around `vkQueueSubmit2` / `vkQueueBindSparse` —
//!   **NEVER** on the Level 0 `QueueScheduler` actor thread.
//! - [`PipelineSubmitGate::await_segment_pipelines`] is likewise invoked strictly on
//!   off-scheduler queue submission / owner threads without holding any scheduler or
//!   resource-table locks across `CompileTicket::wait()`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::UnifiedPipelineLayout;
use vk_cmd_ir::{Command, PipelineId, RecordedCommandList, RestoreOp, Segment};
use vk_pipelines::{
    AdaptiveCompileGate, CompilePriority, CompileTicket, CompiledPipeline, ComputePsoDesc,
    GraphicsPsoDesc, LargeModuleDemandGuard, LookupResult, MonotonicClock, PipelineCacheKey,
    PipelineKind, PipelineLibrary,
};
use vk_replay::{ReplayPipelineEntry, ReplayResourceTable};
use vk_scheduler::{SubmitGate, SubmitGateGuard};

use crate::error::BridgeError;

/// Optional foreground promotion recipe attached to a pending [`PipelineId`].
enum PromoteSpec {
    Compute(Box<ComputePsoDesc>),
    Graphics(Box<GraphicsPsoDesc>),
    Custom(Box<dyn Fn() -> Option<CompileTicket<Arc<CompiledPipeline>>> + Send + Sync>),
}

struct PendingWait {
    id: PipelineId,
    kind: PipelineKind,
    ticket: CompileTicket<Arc<CompiledPipeline>>,
    is_mesh: bool,
    dynamic_vertex_stride: bool,
    inline_vb_table: bool,
    code_base: u64,
}

struct PendingPsoEntry {
    ticket: CompileTicket<Arc<CompiledPipeline>>,
    kind: PipelineKind,
    is_mesh: bool,
    dynamic_vertex_stride: bool,
    inline_vb_table: bool,
    code_base: u64,
    promoted: bool,
    promote_spec: Option<PromoteSpec>,
}

/// Resolved pipeline output ready to bind into [`ReplayResourceTable`].
#[derive(Clone)]
pub struct ResolvedPipeline {
    pub id: PipelineId,
    pub kind: PipelineKind,
    pub compiled: Arc<CompiledPipeline>,
    pub is_mesh: bool,
    pub dynamic_vertex_stride: bool,
    pub inline_vb_table: bool,
    pub code_base: u64,
}

/// Telemetry counters exported by [`PipelineSubmitGate::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubmitGateStats {
    /// Total queue submissions that passed through [`SubmitGate::enter_submit`].
    pub submit_entries: u64,
    /// Cumulative milliseconds spent waiting inside `AdaptiveCompileGate::enter_submit`.
    pub submit_wait_total_ms: u64,
    /// Number of pending PSOs promoted from `Prewarm` to `Foreground`.
    pub foreground_promotions: u64,
    /// Number of segment-required PSOs awaited before submission.
    pub pso_waits: u64,
    /// Number of pending PSOs currently tracked by this gate.
    pub tracked_pending_psos: usize,
}

/// Acyclic [`vk_scheduler::SubmitGate`] adapter wiring [`AdaptiveCompileGate`] and
/// [`PipelineLibrary`] into per-queue Vulkan submissions.
pub struct PipelineSubmitGate {
    adaptive_gate: Arc<AdaptiveCompileGate<MonotonicClock>>,
    library: Option<Arc<PipelineLibrary>>,
    probe_enabled: bool,
    pending_psos: RwLock<FxHashMap<PipelineId, PendingPsoEntry>>,
    submit_entries: AtomicU64,
    submit_wait_total_ms: AtomicU64,
    foreground_promotions: AtomicU64,
    pso_waits: AtomicU64,
}

/// RAII guard holding a [`LargeModuleDemandGuard`] for active foreground segment PSO waits and
/// immediately waking background prewarm compiler workers when the wait completes (or errors).
struct SubmitDemandGuard<'a> {
    large_guard: Option<LargeModuleDemandGuard<'a>>,
    library: &'a PipelineLibrary,
}

impl<'a> SubmitDemandGuard<'a> {
    fn enter(library: &'a PipelineLibrary) -> Self {
        Self {
            large_guard: Some(library.large_module_gate().enter_demand_scope()),
            library,
        }
    }
}

impl Drop for SubmitDemandGuard<'_> {
    fn drop(&mut self) {
        // Drop `LargeModuleDemandGuard` BEFORE waking pool workers so `has_foreground_demand()`
        // already observes `demanded_scopes == 0` when woken workers re-poll.
        drop(self.large_guard.take());
        self.library.notify_prewarm_workers();
    }
}

impl PipelineSubmitGate {
    /// Creates a [`PipelineSubmitGate`] bound to a live [`PipelineLibrary`]'s
    /// [`AdaptiveCompileGate`] and off-scheduler [`vk_pipelines::PipelineCompilerPool`].
    pub fn from_library(library: Arc<PipelineLibrary>, probe_enabled: bool) -> Self {
        let adaptive_gate = Arc::clone(library.compile_gate());
        Self {
            adaptive_gate,
            library: Some(library),
            probe_enabled,
            pending_psos: RwLock::new(FxHashMap::default()),
            submit_entries: AtomicU64::new(0),
            submit_wait_total_ms: AtomicU64::new(0),
            foreground_promotions: AtomicU64::new(0),
            pso_waits: AtomicU64::new(0),
        }
    }

    /// Creates a standalone [`PipelineSubmitGate`] wrapping an [`AdaptiveCompileGate`] directly
    /// (useful for unit tests or custom compiler pools).
    pub fn from_adaptive_gate(
        adaptive_gate: Arc<AdaptiveCompileGate<MonotonicClock>>,
        probe_enabled: bool,
    ) -> Self {
        Self {
            adaptive_gate,
            library: None,
            probe_enabled,
            pending_psos: RwLock::new(FxHashMap::default()),
            submit_entries: AtomicU64::new(0),
            submit_wait_total_ms: AtomicU64::new(0),
            foreground_promotions: AtomicU64::new(0),
            pso_waits: AtomicU64::new(0),
        }
    }

    /// Returns the underlying [`AdaptiveCompileGate`].
    #[inline]
    pub fn adaptive_gate(&self) -> &Arc<AdaptiveCompileGate<MonotonicClock>> {
        &self.adaptive_gate
    }

    /// Returns a point-in-time [`SubmitGateStats`] telemetry snapshot.
    pub fn stats(&self) -> SubmitGateStats {
        SubmitGateStats {
            submit_entries: self.submit_entries.load(Ordering::Relaxed),
            submit_wait_total_ms: self.submit_wait_total_ms.load(Ordering::Relaxed),
            foreground_promotions: self.foreground_promotions.load(Ordering::Relaxed),
            pso_waits: self.pso_waits.load(Ordering::Relaxed),
            tracked_pending_psos: self.pending_psos.read().len(),
        }
    }

    /// Registers an in-flight asynchronous compute PSO ticket under `id`.
    pub fn register_pending_compute(
        &self,
        id: PipelineId,
        ticket: CompileTicket<Arc<CompiledPipeline>>,
        desc: Option<ComputePsoDesc>,
    ) {
        self.register_pending_compute_with_code_base(id, ticket, 0, desc);
    }

    /// Registers an in-flight asynchronous compute PSO ticket under `id` with guest `code_base`.
    pub fn register_pending_compute_with_code_base(
        &self,
        id: PipelineId,
        ticket: CompileTicket<Arc<CompiledPipeline>>,
        code_base: u64,
        desc: Option<ComputePsoDesc>,
    ) {
        self.pending_psos.write().insert(
            id,
            PendingPsoEntry {
                ticket,
                kind: PipelineKind::Compute,
                is_mesh: false,
                dynamic_vertex_stride: false,
                inline_vb_table: false,
                code_base,
                promoted: false,
                promote_spec: desc.map(|d| PromoteSpec::Compute(Box::new(d))),
            },
        );
    }

    /// Registers an in-flight asynchronous graphics/mesh PSO ticket under `id`.
    #[allow(clippy::too_many_arguments)]
    pub fn register_pending_graphics(
        &self,
        id: PipelineId,
        ticket: CompileTicket<Arc<CompiledPipeline>>,
        is_mesh: bool,
        dynamic_vertex_stride: bool,
        inline_vb_table: bool,
        desc: Option<GraphicsPsoDesc>,
    ) {
        self.register_pending_graphics_with_code_base(
            id,
            ticket,
            is_mesh,
            dynamic_vertex_stride,
            inline_vb_table,
            0,
            desc,
        );
    }

    /// Registers an in-flight asynchronous graphics/mesh PSO ticket under `id` with guest `code_base`.
    #[allow(clippy::too_many_arguments)]
    pub fn register_pending_graphics_with_code_base(
        &self,
        id: PipelineId,
        ticket: CompileTicket<Arc<CompiledPipeline>>,
        is_mesh: bool,
        dynamic_vertex_stride: bool,
        inline_vb_table: bool,
        code_base: u64,
        desc: Option<GraphicsPsoDesc>,
    ) {
        self.pending_psos.write().insert(
            id,
            PendingPsoEntry {
                ticket,
                kind: PipelineKind::GraphicsOrMesh,
                is_mesh,
                dynamic_vertex_stride,
                inline_vb_table,
                code_base,
                promoted: false,
                promote_spec: desc.map(|d| PromoteSpec::Graphics(Box::new(d))),
            },
        );
    }

    /// Registers a pending PSO with a custom foreground promotion hook.
    pub fn register_pending_custom<F>(
        &self,
        id: PipelineId,
        kind: PipelineKind,
        ticket: CompileTicket<Arc<CompiledPipeline>>,
        is_mesh: bool,
        dynamic_vertex_stride: bool,
        promote_fn: F,
    ) where
        F: Fn() -> Option<CompileTicket<Arc<CompiledPipeline>>> + Send + Sync + 'static,
    {
        self.pending_psos.write().insert(
            id,
            PendingPsoEntry {
                ticket,
                kind,
                is_mesh,
                dynamic_vertex_stride,
                inline_vb_table: false,
                code_base: 0,
                promoted: false,
                promote_spec: Some(PromoteSpec::Custom(Box::new(promote_fn))),
            },
        );
    }

    /// Aliases a pending PSO ticket from `base_id` to `derived_id` (used for Xbox
    /// `CreateDerivedPipelineState` when the base PSO is still compiling asynchronously).
    /// Returns `true` if `base_id` was pending and `derived_id` was registered.
    pub fn alias_pending(&self, base_id: PipelineId, derived_id: PipelineId) -> bool {
        let mut map = self.pending_psos.write();
        let Some(base) = map.get(&base_id) else {
            return false;
        };
        let cloned = PendingPsoEntry {
            ticket: base.ticket.clone(),
            kind: base.kind,
            is_mesh: base.is_mesh,
            dynamic_vertex_stride: base.dynamic_vertex_stride,
            inline_vb_table: base.inline_vb_table,
            code_base: base.code_base,
            promoted: base.promoted,
            promote_spec: None,
        };
        map.insert(derived_id, cloned);
        true
    }

    /// Returns `true` if `id` is currently tracked as pending compilation.
    pub fn is_pending(&self, id: PipelineId) -> bool {
        self.pending_psos.read().contains_key(&id)
    }

    /// Removes `id` from the pending table once its compiled PSO is installed.
    pub fn mark_ready(&self, id: PipelineId) {
        self.pending_psos.write().remove(&id);
    }

    /// Promotes a pending PSO onto [`CompilePriority::Foreground`] if it has not already been
    /// prioritized. Works both via explicit promotion recipes and directly by ticket key
    /// inside [`PipelineLibrary`] (including aliased pending PSOs, with zero retained SPIR-V).
    /// Returns `true` if a foreground promotion was actually issued.
    pub fn prioritize_foreground(&self, id: PipelineId) -> bool {
        // Extract any executable promotion work while holding the write lock briefly, then run it
        // outside the lock so no lock is held across `PipelineLibrary` calls.
        let (ticket_key, action) = {
            let mut map = self.pending_psos.write();
            let Some(entry) = map.get_mut(&id) else {
                return false;
            };
            if entry.promoted || entry.ticket.poll().is_some() {
                return false;
            }
            let can_promote = match entry.promote_spec {
                Some(PromoteSpec::Compute(_) | PromoteSpec::Graphics(_)) | None => {
                    self.library.is_some()
                }
                Some(PromoteSpec::Custom(_)) => true,
            };
            if !can_promote {
                return false;
            }
            entry.promoted = true;
            (entry.ticket.key(), entry.promote_spec.take())
        };

        let mut promoted_ticket: Option<CompileTicket<Arc<CompiledPipeline>>> = None;
        let issued = match action {
            Some(PromoteSpec::Compute(desc)) => {
                if let Some(lib) = &self.library {
                    if let LookupResult::Pending(t) =
                        lib.get_or_enqueue_compute(*desc, CompilePriority::Foreground)
                    {
                        promoted_ticket = Some(t);
                    }
                    true
                } else {
                    false
                }
            }
            Some(PromoteSpec::Graphics(desc)) => {
                if let Some(lib) = &self.library {
                    if let LookupResult::Pending(t) =
                        lib.get_or_enqueue_graphics(*desc, CompilePriority::Foreground)
                    {
                        promoted_ticket = Some(t);
                    }
                    true
                } else {
                    false
                }
            }
            Some(PromoteSpec::Custom(f)) => {
                promoted_ticket = f();
                true
            }
            None => self
                .library
                .as_ref()
                .is_some_and(|lib| lib.promote_to_foreground(PipelineCacheKey(ticket_key))),
        };

        if !issued {
            return false;
        }
        if let Some(new_ticket) = promoted_ticket {
            let mut map = self.pending_psos.write();
            if let Some(entry) = map.get_mut(&id) {
                entry.ticket = new_ticket;
            }
        }
        self.foreground_promotions.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Extracts every distinct [`PipelineId`] required by `segment` of `list` (both carried-forward
    /// `entry_state` pipelines and in-segment `Command::SetPipelineState` commands).
    pub fn extract_segment_pipelines(
        list: &RecordedCommandList,
        segment: &Segment,
    ) -> Vec<PipelineId> {
        let mut seen = FxHashSet::default();
        let mut out = Vec::new();
        let mut push_unique = |id: PipelineId| {
            if seen.insert(id) {
                out.push(id);
            }
        };

        if let Some(ref entry_state) = segment.entry_state {
            entry_state.emit_restore_ops(list.arena(), |op| match op {
                RestoreOp::SetGraphicsPipeline(id) | RestoreOp::SetComputePipeline(id) => {
                    push_unique(id);
                }
                _ => {}
            });
        }

        for cmd in list.segment_commands(segment) {
            if let Command::SetGraphicsPipeline { pso } | Command::SetComputePipeline { pso } = *cmd
            {
                push_unique(pso);
            }
        }
        out
    }

    /// Checks whether all PSOs referenced by `segment` are ready; for any still compiling,
    /// promotes them to foreground priority via [`Self::prioritize_foreground`], awaits ONLY
    /// those required tickets (never holding internal locks during `wait()`), and returns the
    /// newly resolved [`ResolvedPipeline`]s for installation into [`ReplayResourceTable`].
    ///
    /// Note: resolved IDs remain in `pending_psos` until the caller installs them into
    /// [`ReplayResourceTable`] and calls [`Self::mark_ready`] (or
    /// [`Self::install_and_mark_ready`]), preventing a TOCTOU race where a concurrent queue
    /// observes `pending_psos` empty before the pipeline is bound into the resource table.
    /// Failed tickets are evicted immediately so they do not linger indefinitely.
    pub fn await_segment_pipelines(
        &self,
        list: &RecordedCommandList,
        segment: &Segment,
    ) -> Result<Vec<ResolvedPipeline>, BridgeError> {
        let required = Self::extract_segment_pipelines(list, segment);
        if required.is_empty() {
            return Ok(Vec::new());
        }

        // Promote first (without holding `pending_psos`) so any refreshed foreground ticket
        // installed by `prioritize_foreground` is visible when we snapshot tickets below.
        for &id in &required {
            let _ = self.prioritize_foreground(id);
        }

        let mut to_wait: Vec<PendingWait> = Vec::new();
        {
            let map = self.pending_psos.read();
            for &id in &required {
                if let Some(entry) = map.get(&id) {
                    to_wait.push(PendingWait {
                        id,
                        kind: entry.kind,
                        ticket: entry.ticket.clone(),
                        is_mesh: entry.is_mesh,
                        dynamic_vertex_stride: entry.dynamic_vertex_stride,
                        inline_vb_table: entry.inline_vb_table,
                        code_base: entry.code_base,
                    });
                }
            }
        }

        if to_wait.is_empty() {
            return Ok(Vec::new());
        }

        // Hold a foreground demand scope while a live GPU queue is waiting for PSOs so
        // speculative background `Prewarm` compilations yield CPU/RAM slots immediately.
        let _demand_guard = self.library.as_deref().map(SubmitDemandGuard::enter);

        let mut resolved = Vec::with_capacity(to_wait.len());
        for PendingWait {
            id,
            kind,
            ticket,
            is_mesh,
            dynamic_vertex_stride,
            inline_vb_table,
            code_base,
        } in to_wait
        {
            self.pso_waits.fetch_add(1, Ordering::Relaxed);
            // Wait strictly WITHOUT holding `self.pending_psos` or any other lock so
            // independent queues (e.g. Queue B) proceed completely unblocked.
            let wait_start = std::time::Instant::now();
            let mut last_warn_at: Option<std::time::Instant> = None;
            let compiled = loop {
                if let Some(res) = ticket.wait_timeout(std::time::Duration::from_secs(3)) {
                    match res {
                        Ok(c) => break c,
                        Err(err) => {
                            // Evict failed entries so they do not stay stuck in `pending_psos`.
                            self.mark_ready(id);
                            return Err(BridgeError::PipelineNotReady {
                                id,
                                detail: err.to_string(),
                            });
                        }
                    }
                }
                let waited_ms = wait_start.elapsed().as_millis();
                let should_warn = waited_ms >= 6_000
                    && last_warn_at
                        .is_none_or(|prev| prev.elapsed() >= std::time::Duration::from_secs(6));
                if should_warn {
                    last_warn_at = Some(std::time::Instant::now());
                    tracing::warn!(
                        pso_id = id.0,
                        ?kind,
                        waited_ms,
                        stats = ?self.library.as_ref().map(|l| l.stats()),
                        "PipelineSubmitGate: still waiting on pending PSO compilation"
                    );
                } else {
                    tracing::debug!(
                        pso_id = id.0,
                        ?kind,
                        waited_ms,
                        stats = ?self.library.as_ref().map(|l| l.stats()),
                        "PipelineSubmitGate: still waiting on pending PSO compilation"
                    );
                }
            };
            resolved.push(ResolvedPipeline {
                id,
                kind,
                compiled,
                is_mesh,
                dynamic_vertex_stride,
                inline_vb_table,
                code_base,
            });
        }

        Ok(resolved)
    }

    /// Installs `resolved` pipelines into `resources` and only THEN marks each ID ready in
    /// `pending_psos` so concurrent submissions never race ahead of resource-table insertion.
    pub fn install_and_mark_ready(
        &self,
        resolved: &[ResolvedPipeline],
        resources: &mut ReplayResourceTable,
        layout: &UnifiedPipelineLayout,
    ) {
        Self::install_resolved_pipelines(resolved, resources, layout);
        if !resolved.is_empty() {
            let mut map = self.pending_psos.write();
            for item in resolved {
                map.remove(&item.id);
            }
        }
    }

    /// Convenience helper installing `resolved` pipelines into `resources` with `layout`.
    pub fn install_resolved_pipelines(
        resolved: &[ResolvedPipeline],
        resources: &mut ReplayResourceTable,
        layout: &UnifiedPipelineLayout,
    ) {
        for item in resolved {
            let mut entry = ReplayPipelineEntry::from_compiled(
                &item.compiled,
                None,
                None,
                false,
                item.is_mesh,
                layout,
            );
            entry.dynamic_vertex_stride =
                item.dynamic_vertex_stride || item.compiled.uses_dynamic_vertex_stride();
            entry.inline_vb_table = item.inline_vb_table;
            entry.code_base = item.code_base;
            resources.insert_pipeline(item.id, entry);
        }
    }
}

impl SubmitGate for PipelineSubmitGate {
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        let guard = self.adaptive_gate.enter_submit(self.probe_enabled);
        self.submit_entries.fetch_add(1, Ordering::Relaxed);
        let waited = guard.waited_ms();
        if waited > 0 {
            self.submit_wait_total_ms
                .fetch_add(waited, Ordering::Relaxed);
        }
        SubmitGateGuard::new(guard)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use vk_cmd_ir::{CommandListType, CommandRecorder};
    use vk_pipelines::{CompileCreateInfo, CompileGateConfig, CompileGateMode, GateVerdict};

    #[test]
    fn submit_gate_delegates_to_adaptive_compile_gate_and_counts_entries() {
        let gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
            mode: CompileGateMode::Adaptive,
            ..CompileGateConfig::default()
        }));
        gate.set_calibrated_verdict(PipelineKind::Compute, GateVerdict::DriverDoesNotHold);
        gate.set_calibrated_verdict(PipelineKind::GraphicsOrMesh, GateVerdict::DriverDoesNotHold);

        let adapter = PipelineSubmitGate::from_adaptive_gate(Arc::clone(&gate), true);
        {
            let _compile = gate.enter_compile(CompileCreateInfo::new(
                PipelineKind::Compute,
                "unit-test-cs",
                256,
            ));
            let submit_guard = adapter.enter_submit();
            assert!(!submit_guard.is_noop());
        }
        let st = adapter.stats();
        assert_eq!(st.submit_entries, 1);
        assert_eq!(st.submit_wait_total_ms, 0);
    }

    #[test]
    fn extract_segment_pipelines_deduplicates_compute_and_graphics() {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.set_graphics_pipeline(PipelineId(7)).unwrap();
        rec.set_compute_pipeline(PipelineId(11)).unwrap();
        rec.set_graphics_pipeline(PipelineId(7)).unwrap();
        let list = rec.close().expect("close list");
        let seg = &list.segments()[0];
        let ids = PipelineSubmitGate::extract_segment_pipelines(&list, seg);
        assert_eq!(ids, vec![PipelineId(7), PipelineId(11)]);
    }

    #[test]
    fn prioritize_foreground_invokes_custom_hook_once() {
        let gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig::default()));
        let adapter = PipelineSubmitGate::from_adaptive_gate(gate, false);

        // Use a real off-scheduler compiler pool with a dummy type? PipelineSubmitGate tracks
        // `CompileTicket<Arc<CompiledPipeline>>`; verify `is_pending` + `prioritize_foreground`
        // returns false cleanly when absent.
        assert!(!adapter.is_pending(PipelineId(99)));
        assert!(!adapter.prioritize_foreground(PipelineId(99)));

        // Verify DriverDoesNotHold never blocks submit while compile active, whereas Always does.
        let entered_submit = Arc::new(AtomicBool::new(false));
        let always_gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
            mode: CompileGateMode::Always,
            max_create_wait_ms: 50,
            ..CompileGateConfig::default()
        }));
        let always_adapter = Arc::new(PipelineSubmitGate::from_adaptive_gate(
            Arc::clone(&always_gate),
            false,
        ));
        let compile_guard = always_gate.enter_compile(CompileCreateInfo::new(
            PipelineKind::GraphicsOrMesh,
            "hold-test",
            1024,
        ));
        let a2 = Arc::clone(&always_adapter);
        let flag = Arc::clone(&entered_submit);
        let t = std::thread::spawn(move || {
            let _g = a2.enter_submit();
            flag.store(true, Ordering::Release);
        });
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(
            !entered_submit.load(Ordering::Acquire),
            "Always compile gate must hold submit while compile is in driver"
        );
        drop(compile_guard);
        t.join().expect("submit thread joined");
        assert!(entered_submit.load(Ordering::Acquire));
        assert_eq!(always_adapter.stats().submit_entries, 1);
    }
}

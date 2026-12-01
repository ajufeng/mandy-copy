//! High-level [`PipelineLibrary`] orchestrating off-scheduler compilation, GPL fast-linking
//! with optional background LTO upgrade, monolithic fallback, per-pipeline disk caching,
//! `OMSetSampleMaskX` masked twin PSOs, and clean RAII Vulkan teardown.

use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;
use rustc_hash::FxHashSet;
use vk_backend::{UnifiedPipelineLayout, VulkanDevice};

use crate::cache::{
    CacheTelemetrySnapshot, JournalEntry, PipelineCacheKey, PipelineCacheStore,
    PipelineCacheTelemetry,
};
use crate::compile_gate::{
    AdaptiveCompileGate, CompileGateConfig, CompileGateStats, MonotonicClock, PipelineKind,
};
use crate::error::PipelineError;
use crate::gpl::{GplCacheStats, GplLibraryCache};
use crate::pool::{
    CompilePriority, CompileTicket, CompilerPoolConfig, LargeModuleGate, LargeModuleGateConfig,
    LargeModuleStats, LookupResult, PipelineCompilerPool, PoolStats,
};
use crate::provider::hash_spirv_words;
use crate::pso::{
    CompiledPipeline, ComputePsoDesc, GraphicsPsoDesc, build_compute_pipeline,
    build_monolithic_graphics_pipeline,
};
use crate::sample_mask::{FULL_QUAD_PIXEL_MASK, SampleMaskSource, SampleMaskTwinCache};

/// Configuration for [`PipelineLibrary`].
#[derive(Clone, Debug)]
pub struct PipelineLibraryConfig {
    /// Optional root directory for crash-safe per-pipeline `.vkcache` files & journal.
    pub cache_root_dir: Option<PathBuf>,
    /// Enable `VK_EXT_graphics_pipeline_library` fast-linking when
    /// `caps.graphics_pipeline_library && caps.graphics_pipeline_library_fast_linking`.
    pub enable_gpl_fast_link: bool,
    /// Automatically schedule a background `CompilePriority::Prewarm` LTO upgrade after
    /// GPL fast-linking finishes.
    pub enable_background_lto_upgrade: bool,
    /// Compiler worker pool settings (defaults to `clamp(cores / 2, 2, 8)` & 8 MiB stacks).
    pub pool: CompilerPoolConfig,
    /// Adaptive per-kind compile gate settings.
    pub compile_gate: CompileGateConfig,
    /// Large-SPIR-V-module host-RAM gate settings.
    pub large_module_gate: LargeModuleGateConfig,
}

impl Default for PipelineLibraryConfig {
    fn default() -> Self {
        Self {
            cache_root_dir: None,
            enable_gpl_fast_link: true,
            enable_background_lto_upgrade: false,
            pool: CompilerPoolConfig::default(),
            compile_gate: CompileGateConfig::default(),
            large_module_gate: LargeModuleGateConfig::default(),
        }
    }
}

/// Aggregate telemetry snapshot for [`PipelineLibrary`].
#[derive(Clone, Copy, Debug)]
pub struct PipelineLibraryStats {
    pub gpl_fast_link_active: bool,
    pub pool: PoolStats,
    pub cache: CacheTelemetrySnapshot,
    pub gpl: GplCacheStats,
    pub compile_gate: CompileGateStats,
    pub large_module_gate: LargeModuleStats,
}

/// Off-scheduler Vulkan pipeline library with O(1) non-blocking lookups, GPL fast-linking,
/// monolithic fallback, `OMSetSampleMaskX` masked twins, crash-safe per-pipeline disk caching,
/// and strict RAII teardown (zero leaked Vulkan handles).
pub struct PipelineLibrary {
    // Field declaration order enforces safe drop order:
    // 1. `pool` shuts down & joins all workers before any Vulkan cache/layout/device drops.
    // 2. `gpl_cache` drops all partial `VkPipeline` libraries.
    // 3. `layout` drops `VkPipelineLayout` / `VkDescriptorSetLayout`s.
    // 4. `device` drops last.
    pool: PipelineCompilerPool<Arc<CompiledPipeline>, MonotonicClock>,
    lto_scheduled: Mutex<FxHashSet<PipelineCacheKey>>,
    gpl_cache: Arc<GplLibraryCache>,
    sample_mask_cache: Arc<SampleMaskTwinCache>,
    cache_store: Option<Arc<PipelineCacheStore>>,
    /// In-memory set of `key_hex` entries already persisted in `known_pipelines.journal` so
    /// cache hits and repeated builds skip redundant journal appends + `fsync`s.
    journaled_keys: Arc<Mutex<FxHashSet<String>>>,
    telemetry: Arc<PipelineCacheTelemetry>,
    compile_gate: Arc<AdaptiveCompileGate<MonotonicClock>>,
    large_gate: Arc<LargeModuleGate>,
    layout: Arc<UnifiedPipelineLayout>,
    device: Arc<VulkanDevice>,
    use_gpl_fast_link: bool,
    enable_background_lto_upgrade: bool,
}

impl PipelineLibrary {
    /// Creates a new [`PipelineLibrary`] bound to `device` and `layout`.
    pub fn new(
        device: Arc<VulkanDevice>,
        layout: Arc<UnifiedPipelineLayout>,
        config: PipelineLibraryConfig,
    ) -> Result<Self, PipelineError> {
        let telemetry = Arc::new(PipelineCacheTelemetry::new());
        let cache_store = match &config.cache_root_dir {
            Some(dir) => Some(Arc::new(PipelineCacheStore::open(
                dir,
                device.cache_identity_hash(),
                Arc::clone(&telemetry),
            )?)),
            None => None,
        };
        let mut initial_journal_keys = FxHashSet::default();
        if let Some(ref store) = cache_store {
            match store.load_journal() {
                Ok(entries) => {
                    initial_journal_keys.reserve(entries.len());
                    for entry in entries {
                        initial_journal_keys.insert(entry.key_hex);
                    }
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "failed loading existing pipeline journal; starting with empty dedup set"
                    );
                }
            }
        }
        let journaled_keys = Arc::new(Mutex::new(initial_journal_keys));
        let compile_gate = Arc::new(AdaptiveCompileGate::new(config.compile_gate));
        let large_gate = Arc::new(LargeModuleGate::new(config.large_module_gate));
        let pool = PipelineCompilerPool::new(
            config.pool,
            Arc::clone(&compile_gate),
            Arc::clone(&large_gate),
        )?;

        let caps = device.caps();
        let use_gpl_fast_link = config.enable_gpl_fast_link
            && caps.graphics_pipeline_library
            && caps.graphics_pipeline_library_fast_linking;

        Ok(Self {
            pool,
            lto_scheduled: Mutex::new(FxHashSet::default()),
            gpl_cache: Arc::new(GplLibraryCache::new()),
            sample_mask_cache: Arc::new(SampleMaskTwinCache::new()),
            cache_store,
            journaled_keys,
            telemetry,
            compile_gate,
            large_gate,
            layout,
            device,
            use_gpl_fast_link,
            enable_background_lto_upgrade: config.enable_background_lto_upgrade && use_gpl_fast_link,
        })
    }

    /// Returns `true` when GPL 4-part fast-linking is active on this device.
    #[inline]
    pub const fn is_gpl_fast_link_active(&self) -> bool {
        self.use_gpl_fast_link
    }

    /// Returns the shared [`AdaptiveCompileGate`] (for physical queue-owner threads only!).
    #[inline]
    pub fn compile_gate(&self) -> &Arc<AdaptiveCompileGate<MonotonicClock>> {
        &self.compile_gate
    }

    /// Returns the shared [`LargeModuleGate`].
    #[inline]
    pub fn large_module_gate(&self) -> &Arc<LargeModuleGate> {
        &self.large_gate
    }

    /// Returns the per-pipeline disk cache store, if configured.
    #[inline]
    pub fn cache_store(&self) -> Option<&Arc<PipelineCacheStore>> {
        self.cache_store.as_ref()
    }

    /// Returns the `VkPipelineCreationFeedback`-driven cache telemetry.
    #[inline]
    pub fn telemetry(&self) -> &Arc<PipelineCacheTelemetry> {
        &self.telemetry
    }

    /// Returns the `OMSetSampleMaskX` masked twin cache (including `sample_mask_failed`).
    #[inline]
    pub fn sample_mask_cache(&self) -> &Arc<SampleMaskTwinCache> {
        &self.sample_mask_cache
    }

    /// Returns the canonical cache key for `desc`.
    pub fn compute_key(&self, desc: &ComputePsoDesc) -> PipelineCacheKey {
        PipelineCacheKey::compute_for_layout(
            self.device.cache_identity_hash(),
            self.layout.tier(),
            PipelineKind::Compute,
            &[desc.shader.spec_digest],
            desc.state_digest(),
        )
    }

    /// Returns the canonical cache key for `desc`.
    pub fn graphics_key(&self, desc: &GraphicsPsoDesc) -> PipelineCacheKey {
        let digests = desc.spec_digests();
        PipelineCacheKey::compute_for_layout(
            self.device.cache_identity_hash(),
            self.layout.tier(),
            PipelineKind::GraphicsOrMesh,
            &digests,
            desc.state_digest(),
        )
    }

    /// Strictly O(1) non-blocking lookup for `QueueScheduler` without enqueuing compilation.
    pub fn lookup(&self, key: PipelineCacheKey) -> Option<LookupResult<Arc<CompiledPipeline>>> {
        self.pool.lookup(&key.0)
    }

    /// Promotes a queued `Prewarm` compilation matching `key` directly onto the `Foreground` lane.
    pub fn promote_to_foreground(&self, key: PipelineCacheKey) -> bool {
        self.pool.promote_to_foreground(&key.0)
    }

    /// Returns the number of queued + active `Prewarm` compilations in the worker pool.
    pub fn prewarm_backlog(&self) -> usize {
        self.pool.prewarm_backlog()
    }

    /// Records that a live frame was just presented, throttling background `Prewarm` concurrency
    /// while active rendering is underway.
    #[inline]
    pub fn note_frame_presented(&self) {
        self.pool.note_frame_presented();
    }

    /// Returns `true` while live frames are actively presenting within
    /// [`crate::ACTIVE_PRESENT_WINDOW_MS`].
    #[inline]
    pub fn is_actively_presenting(&self) -> bool {
        self.pool.is_actively_presenting()
    }

    /// Wakes compiler pool workers immediately after a foreground demand scope finishes.
    pub fn notify_prewarm_workers(&self) {
        self.pool.notify_workers();
    }

    /// Returns `true` once [`Self::shutdown`] has begun.
    #[inline]
    pub fn is_shutting_down(&self) -> bool {
        self.pool.is_shutting_down()
    }

    /// O(1) lookup or asynchronous off-scheduler enqueue for a compute PSO.
    ///
    /// **Never** invokes `vkCreateComputePipelines` on the calling thread.
    pub fn get_or_enqueue_compute(
        &self,
        desc: ComputePsoDesc,
        priority: CompilePriority,
    ) -> LookupResult<Arc<CompiledPipeline>> {
        let key = self.compute_key(&desc);
        let spirv_bytes = desc.shader.byte_len();
        let device = Arc::clone(&self.device);
        let layout = Arc::clone(&self.layout);
        let cache_store = self.cache_store.clone();
        let journaled_keys = Arc::clone(&self.journaled_keys);
        let telemetry = Arc::clone(&self.telemetry);

        self.pool.lookup_or_enqueue(
            key.0,
            PipelineKind::Compute,
            "compute-pso",
            spirv_bytes,
            priority,
            move || {
                let pso = build_compute_pipeline(
                    device,
                    &layout,
                    &desc,
                    cache_store.as_deref(),
                    &telemetry,
                )?;
                if let Some(store) = &cache_store {
                    let entry = JournalEntry::new(
                        key,
                        PipelineKind::Compute,
                        vec![crate::cache::encode_hex(&desc.shader.spirv_blake3)],
                        desc.state_digest(),
                        false,
                        false,
                    );
                    append_journal_if_missing(store, &journaled_keys, &entry);
                }
                Ok(Arc::new(pso))
            },
        )
    }

    /// O(1) lookup or asynchronous off-scheduler enqueue for a graphics/mesh PSO.
    ///
    /// Uses GPL 4-part fast-linking when `is_gpl_fast_link_active()` is `true`, otherwise
    /// monolithic compilation. **Never** invokes `vkCreateGraphicsPipelines` on the calling thread.
    pub fn get_or_enqueue_graphics(
        &self,
        desc: GraphicsPsoDesc,
        priority: CompilePriority,
    ) -> LookupResult<Arc<CompiledPipeline>> {
        let key = self.graphics_key(&desc);
        let spirv_bytes = desc.total_spirv_bytes();
        let device = Arc::clone(&self.device);
        let layout = Arc::clone(&self.layout);
        let gpl_cache = Arc::clone(&self.gpl_cache);
        let cache_store = self.cache_store.clone();
        let journaled_keys = Arc::clone(&self.journaled_keys);
        let telemetry = Arc::clone(&self.telemetry);
        let use_gpl = self.use_gpl_fast_link;
        let retain_lto = self.enable_background_lto_upgrade;

        let (res, newly_enqueued) = self.pool.lookup_or_enqueue_tracked(
            key.0,
            PipelineKind::GraphicsOrMesh,
            if use_gpl { "graphics-gpl" } else { "graphics-mono" },
            spirv_bytes,
            priority,
            {
                let desc_build = desc.clone();
                move || {
                    let pso = if use_gpl {
                        gpl_cache.build_and_link(
                            device,
                            &layout,
                            &desc_build,
                            retain_lto,
                            false,
                            cache_store.as_deref(),
                            &telemetry,
                        )?
                    } else {
                        build_monolithic_graphics_pipeline(
                            device,
                            &layout,
                            &desc_build,
                            cache_store.as_deref(),
                            &telemetry,
                        )?
                    };
                    if let Some(store) = &cache_store {
                        let entry = JournalEntry::new(
                            key,
                            PipelineKind::GraphicsOrMesh,
                            Vec::new(),
                            desc_build.state_digest(),
                            use_gpl,
                            desc_build.sample_mask_twin,
                        );
                        append_journal_if_missing(store, &journaled_keys, &entry);
                    }
                    Ok(Arc::new(pso))
                }
            },
        );

        if retain_lto && newly_enqueued {
            let _ = self.schedule_lto_upgrade(desc);
        }
        res
    }

    /// Schedules an optional background `CompilePriority::Prewarm` LTO upgrade for a GPL graphics
    /// PSO (deduplicated per key), atomically upgrading the pool's `Ready` entry once LTO completes.
    pub fn schedule_lto_upgrade(
        &self,
        desc: GraphicsPsoDesc,
    ) -> Option<CompileTicket<Arc<CompiledPipeline>>> {
        if !self.use_gpl_fast_link {
            return None;
        }
        let key = self.graphics_key(&desc);
        if !self.lto_scheduled.lock().insert(key) {
            return None;
        }
        let spirv_bytes = desc.total_spirv_bytes();
        let device = Arc::clone(&self.device);
        let layout = Arc::clone(&self.layout);
        let gpl_cache = Arc::clone(&self.gpl_cache);
        let cache_store = self.cache_store.clone();
        let telemetry = Arc::clone(&self.telemetry);

        let ticket = self.pool.enqueue_background_upgrade(
            key.0,
            PipelineKind::GraphicsOrMesh,
            "graphics-gpl-lto",
            spirv_bytes,
            move || {
                let pso = gpl_cache.build_and_link(
                    device,
                    &layout,
                    &desc,
                    true,
                    true,
                    cache_store.as_deref(),
                    &telemetry,
                )?;
                Ok(Arc::new(pso))
            },
        );
        if ticket.is_none() {
            self.lto_scheduled.lock().remove(&key);
        }
        ticket
    }

    /// Returns the number of unique graphics PSOs scheduled for background GPL LTO upgrade.
    pub fn scheduled_lto_count(&self) -> usize {
        self.lto_scheduled.lock().len()
    }

    /// Resolves an `OMSetSampleMaskX` draw for `quad_mask`:
    /// - If `quad_mask == 0x0F` (plain unmasked draw), the PSO has no fragment shader, or the
    ///   device lacks `shaderDemoteToHelperInvocation`, routes directly to the base PSO.
    /// - Otherwise patches the fragment shader into its masked twin using the active
    ///   `UnifiedPipelineLayout::tier()` (`Full160` offset `152` vs `TailUbo128` `(1,0)` offset `24`).
    /// - If patching fails with [`PipelineError::SampleMaskUnsupported`] or verification error
    ///   (e.g., `PostDepthCoverage`), caches `sample_mask_failed` and falls back safely to the base PSO.
    pub fn get_or_enqueue_masked_twin(
        &self,
        mut base_desc: GraphicsPsoDesc,
        quad_mask: u8,
        priority: CompilePriority,
    ) -> LookupResult<Arc<CompiledPipeline>> {
        if (quad_mask & 0x0F) == FULL_QUAD_PIXEL_MASK
            || !self.device.caps().shader_demote_to_helper_invocation
        {
            return self.get_or_enqueue_graphics(base_desc, priority);
        }
        let Some(fs) = base_desc.fragment_shader.as_ref() else {
            return self.get_or_enqueue_graphics(base_desc, priority);
        };
        let source = SampleMaskSource::from_layout_tier(self.layout.tier());
        match self
            .sample_mask_cache
            .get_or_patch(fs.spirv_blake3, &fs.spirv, source)
        {
            Ok(Some(patched_words)) => {
                if let Some(fs_mut) = base_desc.fragment_shader.as_mut() {
                    fs_mut.spirv_blake3 = hash_spirv_words(&patched_words);
                    fs_mut.spirv = patched_words;
                }
                base_desc.sample_mask_twin = true;
                self.get_or_enqueue_graphics(base_desc, priority)
            }
            Ok(None) => {
                // Cached `sample_mask_failed`: safe fallback to base PSO.
                self.get_or_enqueue_graphics(base_desc, priority)
            }
            Err(err) => LookupResult::Failed(err),
        }
    }

    /// Synchronous compute compile helper (for offline prewarm CLI and tests).
    pub fn compile_compute_sync(
        &self,
        desc: &ComputePsoDesc,
    ) -> Result<Arc<CompiledPipeline>, PipelineError> {
        let pso = Arc::new(build_compute_pipeline(
            Arc::clone(&self.device),
            &self.layout,
            desc,
            self.cache_store.as_deref(),
            &self.telemetry,
        )?);
        self.pool.upsert_ready(pso.cache_key().0, Arc::clone(&pso));
        Ok(pso)
    }

    /// Synchronous graphics compile helper (uses GPL fast-link if active, else monolithic).
    pub fn compile_graphics_sync(
        &self,
        desc: &GraphicsPsoDesc,
    ) -> Result<Arc<CompiledPipeline>, PipelineError> {
        let pso = if self.use_gpl_fast_link {
            self.gpl_cache.build_and_link(
                Arc::clone(&self.device),
                &self.layout,
                desc,
                self.enable_background_lto_upgrade,
                false,
                self.cache_store.as_deref(),
                &self.telemetry,
            )?
        } else {
            build_monolithic_graphics_pipeline(
                Arc::clone(&self.device),
                &self.layout,
                desc,
                self.cache_store.as_deref(),
                &self.telemetry,
            )?
        };
        let pso = Arc::new(pso);
        self.pool.upsert_ready(pso.cache_key().0, Arc::clone(&pso));
        Ok(pso)
    }

    /// Returns an aggregate telemetry snapshot across all subsystems.
    pub fn stats(&self) -> PipelineLibraryStats {
        PipelineLibraryStats {
            gpl_fast_link_active: self.use_gpl_fast_link,
            pool: self.pool.stats(),
            cache: self.telemetry.snapshot(),
            gpl: self.gpl_cache.stats(),
            compile_gate: self.compile_gate.stats(),
            large_module_gate: self.large_gate.stats(),
        }
    }

    /// Explicitly shuts down compiler workers and releases cached GPL partial libraries.
    pub fn shutdown(&self) {
        self.pool.shutdown();
        self.gpl_cache.clear();
    }
}

impl Drop for PipelineLibrary {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Appends `entry` to `known_pipelines.journal` strictly when `entry.key_hex` has not yet been
/// persisted, eliminating redundant duplicate journal lines and `fsync` calls on warm cache hits
/// while preserving crash-safe durability for cold compiles or truncated/missing journal files.
fn append_journal_if_missing(
    store: &PipelineCacheStore,
    journaled_keys: &Mutex<FxHashSet<String>>,
    entry: &JournalEntry,
) {
    {
        let mut seen = journaled_keys.lock();
        if !seen.insert(entry.key_hex.clone()) {
            return;
        }
    }
    if store.append_journal_entry(entry).is_err() {
        journaled_keys.lock().remove(&entry.key_hex);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use vk_spv_ir::SpecKeyDigest;

    #[test]
    fn append_journal_if_missing_deduplicates_across_restarts_and_recovers_truncated_tail() {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "vk_pipelines_journal_dedup_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let telemetry = Arc::new(PipelineCacheTelemetry::new());
        let store = PipelineCacheStore::open(&root, [0x77; 32], telemetry).expect("open store");

        let k1 = PipelineCacheKey::compute(
            [0x77; 32],
            PipelineKind::Compute,
            &[SpecKeyDigest::from_bytes([0x01; 32])],
            [0x10; 32],
        );
        let k2 = PipelineCacheKey::compute(
            [0x77; 32],
            PipelineKind::GraphicsOrMesh,
            &[SpecKeyDigest::from_bytes([0x02; 32])],
            [0x20; 32],
        );
        let e1 = JournalEntry::new(k1, PipelineKind::Compute, vec!["cs1".into()], [0x10; 32], false, false);
        let e2 = JournalEntry::new(k2, PipelineKind::GraphicsOrMesh, Vec::new(), [0x20; 32], false, false);

        // Cold run: first append writes 1 line; repeated append is a no-op.
        let seen = Mutex::new(FxHashSet::default());
        append_journal_if_missing(&store, &seen, &e1);
        let len_after_first = fs::metadata(store.journal_path()).expect("meta").len();
        append_journal_if_missing(&store, &seen, &e1);
        assert_eq!(
            fs::metadata(store.journal_path()).expect("meta").len(),
            len_after_first,
            "duplicate in-session journal append must be skipped"
        );
        assert_eq!(store.load_journal().expect("load").len(), 1);

        // Simulated restart with a crash-truncated trailing line: `k1` is seeded as already
        // present (skipped), while `k2` is absent and gets durably appended on a fresh line.
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(store.journal_path())
                .expect("open journal");
            f.write_all(b"{\"schema_version\":1,\"key_hex\":\"truncated")
                .expect("write torn tail");
        }
        let reloaded_seen: Mutex<FxHashSet<String>> = Mutex::new(
            store
                .load_journal()
                .expect("reload journal")
                .into_iter()
                .map(|e| e.key_hex)
                .collect(),
        );
        let len_before_warm = fs::metadata(store.journal_path()).expect("meta").len();
        append_journal_if_missing(&store, &reloaded_seen, &e1);
        assert_eq!(
            fs::metadata(store.journal_path()).expect("meta").len(),
            len_before_warm,
            "warm restart must skip re-appending already-journaled key"
        );
        append_journal_if_missing(&store, &reloaded_seen, &e2);
        let entries = store.load_journal().expect("load after k2");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].key_hex, e1.key_hex);
        assert_eq!(entries[1].key_hex, e2.key_hex);

        let _ = fs::remove_dir_all(&root);
    }
}

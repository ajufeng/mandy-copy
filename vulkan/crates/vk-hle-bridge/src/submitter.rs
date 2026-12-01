//! [`LiveVulkanSubmitter`]: Live Vulkan command-buffer replay, per-queue `VkCommandPool`
//! & timeline-tracked `VkCommandBuffer` recycling, block sub-allocation (`VulkanSubAllocator`),
//! sharded `RwLock` resource/ownership tables, and non-blocking [`vk_scheduler`] submission.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::{QueueRole, UnifiedPipelineLayout, VulkanDevice};
use vk_cmd_ir::{GpuVa, PipelineId, RecordedCommandList, ResourceId};
use vk_d3d12x::D3d12ResourceDesc;
use vk_memory::{AddressSpace, PhysFrameId, SubmissionSnapshot};
use vk_pipelines::CompiledPipeline;
use vk_present::SurfaceExtent;
use vk_replay::{
    DEFAULT_SUBALLOC_BLOCK_BYTES, OwnedBdaBuffer, ReplayBufferBinding, ReplayImageBinding,
    ReplayPipelineEntry, ReplayPipelines, ReplayResourceTable, ReplayStats, SubAllocStats,
    VulkanSubAllocator,
};
use vk_scheduler::{
    ALL_QUEUE_ROLES, LogicalQueueId, QUEUE_ROLE_COUNT, SchedulerHandle, SubmissionReceipt,
    SubmitWork, WaitSet, extract_segment_writes, queue_role_index,
};
use vk_textures::TextureRegistry;

use crate::bindless_descriptors::BridgeDescriptorManager;
use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::error::BridgeError;
use crate::sparse_bridge::LiveSparseBridge;
use crate::submitter_helpers::OwnedGpuImage;
use crate::submitter_hooks::{
    InFlightBatch, PresentRetireState, QueueCommandPool, SubmitterAttachmentViewProvider,
};
pub(crate) use crate::submitter_render_tex::{ImageDescriptorInfo, map_vk_err};
pub use crate::submitter_render_tex::{
    OwnedRenderTexture, PresentSourceInfo, SubmitSegmentOutcome,
};
use crate::submitter_render_tex::emit_initial_dynamic_state_defaults;

/// First synthetic [`ResourceId`] reserved for on-demand title-placed textures materialized by
/// `CreatePlacedShaderResourceViewX` (slot 70), disjoint from COM `DeviceState::alloc_resource_id`.
pub(crate) const FIRST_PLACED_RESOURCE_ID: u64 = 1u64 << 62;

/// Metadata for a title-placed texture materialized on demand from `CreatePlacedShaderResourceViewX`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlacedTextureRecord {
    pub(crate) id: ResourceId,
    pub(crate) desc: D3d12ResourceDesc,
}

/// Live Vulkan command-IR replay and submission engine bridging `vk-cmd-ir`, `vk-replay`,
/// `vk-pipelines`, `vk-textures`, and `vk-scheduler`.
pub struct LiveVulkanSubmitter {
    pub(crate) device: Arc<VulkanDevice>,
    pub(crate) layout: Arc<UnifiedPipelineLayout>,
    pub(crate) scheduler: SchedulerHandle,
    pub(crate) submit_gate: Arc<PipelineSubmitGate>,
    pub(crate) suballoc: Arc<VulkanSubAllocator>,
    pub(crate) replay_pipelines: RwLock<Option<Arc<ReplayPipelines>>>,
    pub(crate) resources: RwLock<ReplayResourceTable>,
    pub(crate) owned_buffers: RwLock<FxHashMap<ResourceId, OwnedBdaBuffer>>,
    pub(crate) owned_textures: Arc<RwLock<FxHashMap<ResourceId, OwnedGpuImage>>>,
    pub(crate) owned_pipelines: RwLock<FxHashMap<PipelineId, Arc<CompiledPipeline>>>,
    pub(crate) rect_list_gs_pipelines: RwLock<FxHashSet<PipelineId>>,
    pub(crate) texture_va_to_id: RwLock<FxHashMap<u64, ResourceId>>,
    pub(crate) placed_textures: RwLock<FxHashMap<u64, PlacedTextureRecord>>,
    pub(crate) placed_tex_lock: Mutex<()>,
    pub(crate) next_placed_resource_id: AtomicU64,
    pub(crate) cpu_tex_sync: crate::cpu_tex_sync::CpuTextureSyncManager,
    pub(crate) sparse_bridge: RwLock<Option<Arc<LiveSparseBridge>>>,
    pub(crate) address_space: RwLock<Option<Arc<AddressSpace>>>,
    pub(crate) descriptor_mgr: RwLock<Option<Weak<BridgeDescriptorManager>>>,
    pub(crate) texture_registry: RwLock<Option<Arc<Mutex<TextureRegistry>>>>,
    pub(crate) pipeline_hook: RwLock<Option<Weak<crate::pso_bridge::BridgePipelineHook>>>,
    pub(crate) retired_buffers: Mutex<VecDeque<(u64, OwnedBdaBuffer)>>,
    pub(crate) retired_textures: Mutex<VecDeque<(u64, u64, OwnedGpuImage)>>,
    pub(crate) present_retire: Mutex<PresentRetireState>,
    pub(crate) queue_pools: [Mutex<QueueCommandPool>; QUEUE_ROLE_COUNT],
    pub(crate) latest_dispatched: Arc<[AtomicU64; QUEUE_ROLE_COUNT]>,
    pub(crate) direct_chain_timeline: Mutex<vk::Semaphore>,
    pub(crate) next_chain_val: Arc<AtomicU64>,
    pub(crate) global_submit_seq: AtomicU64,
    total_replayed_segments: AtomicU64,
    total_reclaimed_cmds: AtomicU64,
    pub(crate) destroyed: AtomicBool,
}

impl LiveVulkanSubmitter {
    /// Initializes immutable shared [`ReplayPipelines`], [`ReplayResourceTable`],
    /// [`VulkanSubAllocator`], timeline chain semaphore, and per-queue command pools (each with
    /// independent `ReplayRecorder`, `TailUboRing`, and `ImageLayoutOverlay`).
    pub fn new(
        device: Arc<VulkanDevice>,
        layout: Arc<UnifiedPipelineLayout>,
        set0_descriptor_set: Option<vk::DescriptorSet>,
        scheduler: SchedulerHandle,
        submit_gate: Arc<PipelineSubmitGate>,
    ) -> Result<Self, BridgeError> {
        let separate_ds = device.caps().separate_depth_stencil_layouts;
        let replay_pipelines = Arc::new(ReplayPipelines::new(Arc::clone(&device), layout.tier())?);
        let owned_textures = Arc::new(RwLock::new(FxHashMap::default()));
        let mut resources = ReplayResourceTable::new(separate_ds);
        resources.set0_descriptor_set = set0_descriptor_set;
        resources.set_zero_page_buffer(replay_pipelines.zero_page_vertex_buffer());
        resources.set_attachment_view_provider(Arc::new(SubmitterAttachmentViewProvider::new(
            Arc::downgrade(&owned_textures),
        )));

        let suballoc = VulkanSubAllocator::new(Arc::clone(&device), DEFAULT_SUBALLOC_BLOCK_BYTES);

        let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type);
        // SAFETY: `device` has `timelineSemaphore` enabled.
        let chain_sem = unsafe {
            device
                .raw()
                .create_semaphore(&sem_ci, None)
                .map_err(|r| map_vk_err("vkCreateSemaphore(direct_chain)", r))?
        };

        let mut pools_vec = Vec::with_capacity(QUEUE_ROLE_COUNT);
        for &role in &ALL_QUEUE_ROLES {
            let fam = device.queues().by_role(role).family_index;
            let qpool = match QueueCommandPool::new(role, fam, &layout, &replay_pipelines, separate_ds) {
                Ok(p) => p,
                Err(err) => {
                    // SAFETY: Clean up `chain_sem` on initialization failure to avoid VVL leaks.
                    unsafe { device.raw().destroy_semaphore(chain_sem, None) };
                    return Err(err);
                }
            };
            pools_vec.push(Mutex::new(qpool));
        }
        let queue_pools: [Mutex<QueueCommandPool>; QUEUE_ROLE_COUNT] = pools_vec
            .try_into()
            .unwrap_or_else(|_| unreachable!("ALL_QUEUE_ROLES length == QUEUE_ROLE_COUNT"));

        Ok(Self {
            device,
            layout,
            scheduler,
            submit_gate,
            suballoc,
            replay_pipelines: RwLock::new(Some(replay_pipelines)),
            resources: RwLock::new(resources),
            owned_buffers: RwLock::new(FxHashMap::default()),
            owned_textures,
            owned_pipelines: RwLock::new(FxHashMap::default()),
            rect_list_gs_pipelines: RwLock::new(FxHashSet::default()),
            texture_va_to_id: RwLock::new(FxHashMap::default()),
            placed_textures: RwLock::new(FxHashMap::default()),
            placed_tex_lock: Mutex::new(()),
            next_placed_resource_id: AtomicU64::new(FIRST_PLACED_RESOURCE_ID),
            cpu_tex_sync: crate::cpu_tex_sync::CpuTextureSyncManager::new(),
            sparse_bridge: RwLock::new(None),
            address_space: RwLock::new(None),
            descriptor_mgr: RwLock::new(None),
            texture_registry: RwLock::new(None),
            pipeline_hook: RwLock::new(None),
            retired_buffers: Mutex::new(VecDeque::new()),
            retired_textures: Mutex::new(VecDeque::new()),
            present_retire: Mutex::new(PresentRetireState::default()),
            queue_pools,
            latest_dispatched: Arc::new(core::array::from_fn(|_| AtomicU64::new(0))),
            direct_chain_timeline: Mutex::new(chain_sem),
            next_chain_val: Arc::new(AtomicU64::new(1)),
            global_submit_seq: AtomicU64::new(0),
            total_replayed_segments: AtomicU64::new(0),
            total_reclaimed_cmds: AtomicU64::new(0),
            destroyed: AtomicBool::new(false),
        })
    }

    /// Returns the underlying [`SchedulerHandle`].
    #[inline]
    pub fn scheduler(&self) -> &SchedulerHandle {
        &self.scheduler
    }

    /// Returns the attached [`PipelineSubmitGate`].
    #[inline]
    pub fn submit_gate(&self) -> &Arc<PipelineSubmitGate> {
        &self.submit_gate
    }

    /// Returns the shared [`VulkanSubAllocator`] backing buffers and textures.
    #[inline]
    pub fn suballocator(&self) -> &Arc<VulkanSubAllocator> {
        &self.suballoc
    }

    /// Returns live block sub-allocator telemetry (number of `VkDeviceMemory` blocks vs live resources).
    pub fn suballoc_stats(&self) -> SubAllocStats {
        self.suballoc.stats()
    }

    /// Returns total segments replayed and submitted through this submitter.
    #[inline]
    pub fn total_replayed_segments(&self) -> u64 {
        self.total_replayed_segments.load(Ordering::Relaxed)
    }

    /// Returns total retired command buffers recycled across all queues.
    #[inline]
    pub fn total_reclaimed_cmds(&self) -> u64 {
        self.total_reclaimed_cmds.load(Ordering::Relaxed)
    }

    fn install_buffer(&self, id: ResourceId, buf: OwnedBdaBuffer, binding: ReplayBufferBinding) -> bool {
        let prev = {
            let mut owned = self.owned_buffers.write();
            if self.destroyed.load(Ordering::Acquire) {
                return false;
            }
            owned.insert(id, buf)
        };
        let seq = {
            let mut res = self.resources.write();
            res.insert_buffer(id, binding);
            self.global_submit_seq.load(Ordering::Acquire)
        };
        if let Some(prev) = prev {
            self.retired_buffers.lock().push_back((seq, prev));
        }
        true
    }

    /// Creates a sub-allocated host-visible, coherent, BDA-enabled Vulkan buffer and binds it to
    /// `id` / `guest_va`.
    pub fn create_host_bda_buffer(
        &self,
        id: ResourceId,
        size: u64,
        guest_va: GpuVa,
    ) -> Result<ReplayBufferBinding, BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost(
                "LiveVulkanSubmitter shut down".into(),
            ));
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let required =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let buf = OwnedBdaBuffer::new_suballocated(
            Arc::clone(&self.device),
            &self.suballoc,
            size.max(16),
            usage,
            required,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let binding = ReplayBufferBinding {
            buffer: buf.raw(),
            offset: 0,
            size: buf.size(),
            device_address: buf.device_address(),
            guest_va,
        };
        if !self.install_buffer(id, buf, binding) {
            return Err(BridgeError::DeviceLost("LiveVulkanSubmitter shut down".into()));
        }
        Ok(binding)
    }

    /// Registers an externally created [`OwnedBdaBuffer`] under `id` and `guest_va`.
    pub fn register_bda_buffer(
        &self,
        id: ResourceId,
        guest_va: GpuVa,
        buf: OwnedBdaBuffer,
    ) -> ReplayBufferBinding {
        let binding = ReplayBufferBinding {
            buffer: buf.raw(),
            offset: 0,
            size: buf.size(),
            device_address: buf.device_address(),
            guest_va,
        };
        self.install_buffer(id, buf, binding);
        binding
    }

    /// Returns the registered [`ReplayBufferBinding`] for `id`, if already created.
    pub fn lookup_buffer_binding(&self, id: ResourceId) -> Option<ReplayBufferBinding> {
        self.resources.read().buffer(id)
    }

    /// Returns the registered [`ReplayImageBinding`] for `id`, if already created.
    pub fn lookup_image_binding(&self, id: ResourceId) -> Option<ReplayImageBinding> {
        self.resources.read().image(id)
    }

    /// Writes `bytes` at `offset` into the host-mapped Vulkan buffer registered under `id`.
    pub fn write_buffer_bytes(
        &self,
        id: ResourceId,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), BridgeError> {
        let mut map = self.owned_buffers.write();
        let buf = map.get_mut(&id).ok_or_else(|| {
            BridgeError::InvalidArgument(format!("buffer {id:?} not registered"))
        })?;
        buf.write_bytes(offset, bytes)?;
        Ok(())
    }

    /// Reads `len` bytes at `offset` from the host-mapped Vulkan buffer registered under `id`.
    pub fn read_buffer_bytes(
        &self,
        id: ResourceId,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, BridgeError> {
        let map = self.owned_buffers.read();
        let buf = map.get(&id).ok_or_else(|| {
            BridgeError::InvalidArgument(format!("buffer {id:?} not registered"))
        })?;
        Ok(buf.read_bytes(offset, len)?)
    }

    /// Returns the GPU BDA (`VkDeviceAddress`) of a registered buffer resource.
    pub fn buffer_device_address(&self, id: ResourceId) -> Option<u64> {
        self.owned_buffers
            .read()
            .get(&id)
            .map(OwnedBdaBuffer::device_address)
    }

    /// Resolves a guest VA to its live GPU `VkDeviceAddress` through `ReplayResourceTable`.
    #[allow(dead_code)]
    pub(crate) fn resolve_guest_bda(&self, guest_va: u64) -> Option<u64> {
        self.resources.read().resolve_bda(GpuVa(guest_va))
    }

    /// Creates a sub-allocated device-local 2D render-target + sampled texture under `id`.
    pub fn create_render_target_texture(
        &self,
        id: ResourceId,
        width: u32,
        height: u32,
        format: vk::Format,
        dxgi_format: u32,
    ) -> Result<ReplayImageBinding, BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost(
                "LiveVulkanSubmitter shut down".into(),
            ));
        }
        let tex = OwnedGpuImage::new_color_2d(
            Arc::clone(&self.device),
            &self.suballoc,
            width,
            height,
            format,
            dxgi_format,
        )?;
        let binding = tex.replay_binding();
        let view = tex.replay_view(id);
        let prev = {
            let mut owned = self.owned_textures.write();
            if self.destroyed.load(Ordering::Acquire) {
                return Err(BridgeError::DeviceLost(
                    "LiveVulkanSubmitter shut down".into(),
                ));
            }
            owned.insert(id, tex)
        };
        let pe = self.capture_present_retire_epoch();
        let seq = {
            let mut res = self.resources.write();
            res.insert_image(id, binding, vk::ImageLayout::UNDEFINED);
            if let Some(view) = view {
                res.insert_view(view);
            }
            self.global_submit_seq.load(Ordering::Acquire)
        };
        if let Some(prev) = prev {
            self.retired_textures.lock().push_back((seq, pe, prev));
        }
        Ok(binding)
    }

    /// Looks up a registered 2D texture for [`vk_present::PresentComposer`] composition.
    pub fn lookup_present_source(&self, id: ResourceId) -> Option<PresentSourceInfo> {
        let textures = self.owned_textures.read();
        let tex = textures.get(&id)?;
        let ext = tex.extent();
        let layout = self
            .resources
            .read()
            .layouts
            .get(id, 0, 0, vk::ImageAspectFlags::COLOR);
        Some(PresentSourceInfo {
            image: tex.raw(),
            view: tex.view(),
            format: tex.format(),
            extent: SurfaceExtent::new(ext.width, ext.height),
            layout,
        })
    }

    pub(crate) fn lookup_image_descriptor_info(&self, id: ResourceId) -> Option<ImageDescriptorInfo> {
        let textures = self.owned_textures.read();
        let tex = textures.get(&id)?;
        Some(ImageDescriptorInfo {
            image: tex.raw(),
            image_type: tex.image_type(),
            format: tex.format(),
            aspects: tex.aspects(),
            extent: tex.extent(),
            mip_levels: tex.mip_levels(),
            array_layers: tex.array_layers(),
            samples: tex.samples(),
            is_volume: tex.is_volume(),
            supports_sampled: tex.supports_sampled(),
            supports_storage: tex.supports_storage(),
        })
    }

    /// Updates the tracked layout for subresource `(mip 0, layer 0)` of `id` after an external
    /// pass (such as `PresentComposer`) transitions it.
    pub fn update_image_layout(&self, id: ResourceId, new_layout: vk::ImageLayout) {
        self.resources
            .write()
            .layouts
            .set(id, 0, 0, vk::ImageAspectFlags::COLOR, new_layout);
    }

    /// Registers a compiled pipeline in both the live ownership table and [`ReplayResourceTable`].
    pub fn register_compiled_pipeline(
        &self,
        id: PipelineId,
        pso: Arc<CompiledPipeline>,
        is_mesh: bool,
        dynamic_vertex_stride: bool,
        inline_vb_table: bool,
    ) -> ReplayPipelineEntry {
        self.register_compiled_pipeline_with_code_base(
            id,
            pso,
            is_mesh,
            dynamic_vertex_stride,
            inline_vb_table,
            0,
        )
    }

    /// Records that `id` was compiled with a synthesized `RECTLIST` Geometry Shader baked into its
    /// primary `VkPipeline` so [`ReplayRecorder`] routes `RECTLIST` draws straight to the GS
    /// instead of falling back to the compute vertex-buffer expander.
    pub(crate) fn mark_rect_list_gs_pipeline(&self, id: PipelineId) {
        self.rect_list_gs_pipelines.write().insert(id);
    }

    /// Registers a compiled pipeline with an explicit per-PSO guest `code_base` virtual address
    /// for PC-relative `s_getpc_b64` constant loads.
    pub fn register_compiled_pipeline_with_code_base(
        &self,
        id: PipelineId,
        pso: Arc<CompiledPipeline>,
        is_mesh: bool,
        dynamic_vertex_stride: bool,
        inline_vb_table: bool,
        code_base: u64,
    ) -> ReplayPipelineEntry {
        let rect_list_gs = self
            .rect_list_gs_pipelines
            .read()
            .contains(&id)
            .then_some(pso.as_ref());
        let mut entry = ReplayPipelineEntry::from_compiled(
            &pso,
            None,
            rect_list_gs,
            false,
            is_mesh,
            &self.layout,
        );
        entry.dynamic_vertex_stride = dynamic_vertex_stride || pso.uses_dynamic_vertex_stride();
        entry.inline_vb_table = inline_vb_table;
        entry.code_base = code_base;
        {
            let mut owned = self.owned_pipelines.write();
            if self.destroyed.load(Ordering::Acquire) {
                return entry;
            }
            owned.insert(id, pso);
        }
        self.resources.write().insert_pipeline(id, entry);
        self.submit_gate.mark_ready(id);
        entry
    }

    /// Replays segment `seg_idx` of `list` into a primary `VkCommandBuffer` on `role` and
    /// Replays segment `seg_idx` of `list` into a primary `VkCommandBuffer` on `role` and
    /// enqueues it **non-blockingly** onto `vk-scheduler` on `(role, logical_queue_id)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_recorded_segment_inner(
        &self,
        role: QueueRole,
        logical_queue_id: LogicalQueueId,
        list: Arc<RecordedCommandList>,
        seg_idx: usize,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<(SubmissionReceipt, ReplayStats), BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost(
                "LiveVulkanSubmitter shut down".into(),
            ));
        }
        let activity = self.scheduler.begin_submission_activity();
        let t0 = std::time::Instant::now();
        let seg = list.segments().get(seg_idx).ok_or_else(|| {
            BridgeError::InvalidArgument(format!("segment index {seg_idx} out of bounds"))
        })?;

        // 1. Materialize deferred library PSOs & gate pending PSOs WITHOUT holding pool/table locks.
        if let Some(hook) = self.pipeline_hook.read().as_ref().and_then(Weak::upgrade) {
            hook.materialize_for_segment(&list, seg);
        }
        let t1 = std::time::Instant::now();
        let resolved_psos = self.submit_gate.await_segment_pipelines(&list, seg)?;
        let t2 = std::time::Instant::now();
        if !resolved_psos.is_empty() {
            {
                let mut owned = self.owned_pipelines.write();
                if self.destroyed.load(Ordering::Acquire) {
                    return Err(BridgeError::DeviceLost(
                        "LiveVulkanSubmitter shut down".into(),
                    ));
                }
                for item in &resolved_psos {
                    owned.insert(item.id, Arc::clone(&item.compiled));
                }
            }
            let mut resources = self.resources.write();
            self.submit_gate
                .install_and_mark_ready(&resolved_psos, &mut resources, &self.layout);
            let rect_ids = self.rect_list_gs_pipelines.read();
            if !rect_ids.is_empty() {
                for item in &resolved_psos {
                    if rect_ids.contains(&item.id)
                        && let Some(mut entry) = resources.pipeline(item.id)
                    {
                        entry.rect_list_gs = Some(entry.base);
                        resources.insert_pipeline(item.id, entry);
                    }
                }
            }
        }

        // 1.4 Collect writable ranges & ensure mixed-page baselines BEFORE snapshot capture so
        //     `capture_submission_snapshot` advances baselines to exact `T_snap` bytes without
        //     clobbering concurrent CPU edits (strictly outside `qpool`).
        let writable_ranges = self.collect_sparse_writable_ranges(&list, seg);

        // 1.5 Consume `SubmissionSnapshot` (or capture pending AddressSpace work) into live
        //     `vkQueueBindSparse` + `SnapshotDelta` uploads & filtered descriptor patches OUTSIDE
        //     any pool or resource locks. Arm RAII abort guard so any error before `scheduler.submit`
        //     cleans up planned readbacks / overflow staging buffers cleanly.
        let sparse_sync = self.prepare_sparse_sync(snapshot)?;
        let t3 = std::time::Instant::now();
        let bridge_timeline = sparse_sync.as_ref().map_or(0, |s| s.bridge_timeline);
        let abort_guard = crate::submitter_sparse::SparseAbortGuard::arm(self, bridge_timeline);
        let cpu_tex_uploads =
            self.prepare_cpu_texture_uploads(role, &list, seg, sparse_sync.as_ref());
        let t4 = std::time::Instant::now();
        // 1.6 Plan post-segment GPU-to-CPU `ReadbackRing` copies strictly OUTSIDE `qpool`.
        let dispatched_ticket = Arc::new(AtomicU64::new(0));
        let planned_readbacks = self.plan_sparse_post_readbacks(
            role,
            &writable_ranges,
            &dispatched_ticket,
            bridge_timeline,
        )?;

        // 2. Record under per-queue `pool_slot` with shared `ReplayPipelines` and `resources.read()`.
        //    Reserve `submit_seq` under `resources.read()`, merge layout overlay, push `InFlightBatch`,
        //    and drop `qpool` strictly BEFORE blocking `scheduler.submit()`.
        let pipelines = self.replay_pipelines.read().as_ref().cloned()
            .ok_or_else(|| BridgeError::DeviceLost("ReplayPipelines already torn down".into()))?;
        let role_idx = queue_role_index(role);
        let pool_slot = &self.queue_pools[role_idx];
        let (cmd, submit_seq, replay_stats) = {
            let mut qpool = pool_slot.lock();
            if self.destroyed.load(Ordering::Acquire) {
                return Err(BridgeError::DeviceLost(
                    "LiveVulkanSubmitter shut down".into(),
                ));
            }
            let reclaimed = qpool.reclaim_retired(&self.scheduler)?;
            if reclaimed > 0 {
                self.total_reclaimed_cmds
                    .fetch_add(reclaimed as u64, Ordering::Relaxed);
            }

            let cmd = qpool.acquire_cmd(&self.device)?;
            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` was freshly allocated or reset after GPU retirement.
            if let Err(r) = unsafe { self.device.raw().begin_command_buffer(cmd, &begin_ci) } {
                qpool.free_cmds.push(cmd);
                return Err(map_vk_err("vkBeginCommandBuffer", r));
            }
            if role == QueueRole::Direct {
                // SAFETY: `cmd` is recording on the graphics-capable `Direct` queue family.
                unsafe { emit_initial_dynamic_state_defaults(&self.device, cmd) };
            }
            qpool.layout_overlay.clear();
            let qpool_ref = &mut *qpool;
            // Hold shared `self.resources.read()` across sparse/texture pre-uploads, replay, AND
            // `global_submit_seq` bump so `on_destroy_resource(id)` never races a recording batch.
            let (replay_res, submit_seq) = {
                let resources = self.resources.read();
                // SAFETY: `cmd` is recording on `role`'s queue family outside any render pass.
                unsafe {
                    self.record_sparse_and_texture_pre_uploads(
                        cmd,
                        role,
                        sparse_sync.as_ref(),
                        &resources,
                        &mut qpool_ref.layout_overlay,
                        &cpu_tex_uploads,
                    );
                }
                // SAFETY: `cmd` is recording on `role`'s queue family outside any render pass.
                let res = unsafe {
                    qpool_ref.recorder.replay_segment_shared(
                        &pipelines,
                        qpool_ref.tail_ubo_ring.as_mut(),
                        cmd,
                        role,
                        &resources,
                        &mut qpool_ref.layout_overlay,
                        &list,
                        seg,
                    )
                };
                let seq = self.global_submit_seq.fetch_add(1, Ordering::AcqRel) + 1;
                (res, seq)
            };
            let replayed = match replay_res {
                Ok(r) => r,
                Err(err) => {
                    qpool.layout_overlay.clear();
                    qpool.reset_and_return_unsubmitted(&self.device, cmd);
                    return Err(BridgeError::Replay(err));
                }
            };
            // SAFETY: Replay closed all passes; lock-free recording of pre-planned readback copies.
            let _ = unsafe { self.record_sparse_planned_readbacks(cmd, role, &planned_readbacks) };
            // SAFETY: Matching `begin_command_buffer` succeeded and replay closed all passes.
            if let Err(res) = unsafe { self.device.raw().end_command_buffer(cmd) } {
                qpool.layout_overlay.clear();
                qpool.reset_and_return_unsubmitted(&self.device, cmd);
                return Err(map_vk_err("vkEndCommandBuffer", res));
            }
            if !qpool.layout_overlay.is_empty() {
                let mut res = self.resources.write();
                qpool.layout_overlay.apply_to(&mut res);
            }

            let replay_stats = replayed.stats;
            self.retire_cpu_texture_staging(submit_seq, cpu_tex_uploads);
            qpool.in_flight.push_back(InFlightBatch {
                cmd,
                submit_seq,
                dispatched_ticket: Arc::clone(&dispatched_ticket),
                _scratch_batch: replayed.scratch_batch,
                _recorded_list: Some(Arc::clone(&list)),
            });
            (cmd, submit_seq, replay_stats)
        };

        let ticket_cell = Arc::clone(&dispatched_ticket);
        let latest_all = Arc::clone(&self.latest_dispatched);

        let mut work = SubmitWork::from_command_buffer(cmd);
        work.extra_waits = extra_waits;
        work.entry_gate = seg.entry_wait.map(Into::into);
        work.writes = extract_segment_writes(&list, seg);
        work.recorded_list = Some(Arc::clone(&list));
        work.logical_queue_id = logical_queue_id;
        work.on_dispatched = Some(Box::new(move |ticket, _, _| {
            latest_all[role_idx].fetch_max(ticket.value, Ordering::Release);
            ticket_cell.store(ticket.value, Ordering::Release);
        }));
        for &fid in touched_frames {
            work.touched_frames.push(fid);
        }
        if let Some(ref sync) = sparse_sync
            && !sync.touched_frames.is_empty()
        {
            let mut seen: FxHashSet<PhysFrameId> = work.touched_frames.iter().copied().collect();
            for &fid in &sync.touched_frames {
                if seen.insert(fid) {
                    work.touched_frames.push(fid);
                }
            }
        }

        // Host-side PSO compilation and command recording are complete; release the submission
        // activity guard strictly BEFORE potentially credit-blocking `scheduler.submit()` so
        // `GateEngine` never misclassifies a blocked submitter as actively compiling.
        drop(activity);

        // SAFETY: `cmd` is executable on `role`'s family; `cmd`, `scratch_batch`, and `list` are
        // already retained in `qpool.in_flight` until `dispatched_ticket` retires on GPU. No
        // leveled locks are held across this potentially credit-blocking call.
        let receipt = match unsafe { self.scheduler.submit(role, work) } {
            Ok(r) => r,
            Err(err) => {
                pool_slot
                    .lock()
                    .remove_unsubmitted_batch(&self.device, submit_seq);
                return Err(BridgeError::Scheduler(err));
            }
        };

        // Submission accepted by `QueueScheduler`: disarm abort guard and register timeline ticket.
        abort_guard.disarm();
        if bridge_timeline > 0 {
            self.track_sparse_ticket(bridge_timeline, role, dispatched_ticket);
        }

        self.total_replayed_segments.fetch_add(1, Ordering::Relaxed);
        let total_ms = t0.elapsed().as_millis();
        if total_ms >= 50 {
            tracing::debug!(
                ?role,
                lane = logical_queue_id.0,
                total_ms,
                mat_ms = t1.duration_since(t0).as_millis(),
                pso_ms = t2.duration_since(t1).as_millis(),
                sparse_ms = t3.duration_since(t2).as_millis(),
                tex_ms = t4.duration_since(t3).as_millis(),
                rec_sub_ms = t4.elapsed().as_millis(),
                resolved_psos = resolved_psos.len(),
                cmds = seg.command_end.saturating_sub(seg.command_start),
                "slow LiveVulkanSubmitter segment"
            );
        }
        Ok((receipt, replay_stats))
    }

    /// Reclaims all retired command buffers, `ScratchBatch`es, and deferred-dropped resources
    /// across all 5 queue roles, and polls completed GPU-to-CPU sparse readbacks.
    pub fn reclaim_retired(&self) -> Result<usize, BridgeError> {
        let _ = self.poll_sparse_readbacks();
        // Snapshot `global_submit_seq` BEFORE scanning `queue_pools` so a submission allocated
        // after a pool is scanned can never have its resources prematurely reclaimed.
        let ceiling = self.global_submit_seq.load(Ordering::Acquire);
        let mut total = 0usize;
        let mut oldest_active: Option<u64> = None;
        for slot in &self.queue_pools {
            let mut qpool = slot.lock();
            total += qpool.reclaim_retired(&self.scheduler)?;
            if let Some(seq) = qpool.oldest_in_flight_seq() {
                oldest_active = Some(oldest_active.map_or(seq, |cur| cur.min(seq)));
            }
        }
        if total > 0 {
            self.total_reclaimed_cmds
                .fetch_add(total as u64, Ordering::Relaxed);
        }
        let safe_present_epoch = self.poll_present_retire_epoch();
        let cap = ceiling.saturating_add(1);
        let safe_before = oldest_active.map_or(cap, |o| o.min(cap));
        {
            let mut bufs = self.retired_buffers.lock();
            while let Some(&(seq, _)) = bufs.front() {
                if seq < safe_before {
                    bufs.pop_front();
                } else {
                    break;
                }
            }
        }
        {
            let mut texs = self.retired_textures.lock();
            while let Some(&(seq, pe, _)) = texs.front() {
                if seq < safe_before && pe <= safe_present_epoch {
                    texs.pop_front();
                } else {
                    break;
                }
            }
        }
        Ok(total)
    }

    /// Drains GPU work idle and destroys all per-queue `VkCommandPool`s, `ReplayContext`,
    /// chain timeline semaphore, buffers, render textures, and pipeline references cleanly.
    pub fn drain_and_destroy_pools(&self) {
        let was_destroyed = self.destroyed.swap(true, Ordering::AcqRel);
        if !was_destroyed {
            let _ = self.device.wait_idle();
        }
        for slot in &self.queue_pools {
            slot.lock().destroy(&self.device);
        }
        self.replay_pipelines.write().take();
        self.present_retire.lock().clear();
        self.owned_textures.write().clear();
        self.owned_buffers.write().clear();
        self.owned_pipelines.write().clear();
        self.rect_list_gs_pipelines.write().clear();
        self.texture_va_to_id.write().clear();
        self.placed_textures.write().clear();
        self.cpu_tex_sync.clear();
        self.sparse_bridge.write().take();
        self.address_space.write().take();
        self.descriptor_mgr.write().take();
        self.texture_registry.write().take();
        self.retired_textures.lock().clear();
        self.retired_buffers.lock().clear();
        let mut sem_guard = self.direct_chain_timeline.lock();
        if *sem_guard != vk::Semaphore::null() {
            // SAFETY: Device is idle and no submissions reference `direct_chain_timeline`.
            unsafe { self.device.raw().destroy_semaphore(*sem_guard, None) };
            *sem_guard = vk::Semaphore::null();
        }
    }
}

impl Drop for LiveVulkanSubmitter {
    fn drop(&mut self) {
        self.drain_and_destroy_pools();
    }
}

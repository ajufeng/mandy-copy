//! [`LiveVulkanSubmitter`]: Live Vulkan command-buffer replay, per-queue `VkCommandPool`
//! & timeline-tracked `VkCommandBuffer` recycling, block sub-allocation (`VulkanSubAllocator`),
//! sharded `RwLock` resource/ownership tables, and non-blocking [`vk_scheduler`] submission.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_backend::{QueueRole, UnifiedPipelineLayout, VulkanDevice};
use vk_cmd_ir::{GpuVa, PipelineId, RecordedCommandList, ResourceId};
use vk_memory::{PhysFrameId, SubmissionSnapshot};
use vk_pipelines::CompiledPipeline;
use vk_present::SurfaceExtent;
use vk_replay::{
    DEFAULT_SUBALLOC_BLOCK_BYTES, OwnedBdaBuffer, ReplayBufferBinding, ReplayContext,
    ReplayImageBinding, ReplayPipelineEntry, ReplayResourceTable, ReplayStats, SubAllocStats,
    VulkanSubAllocator,
};
use vk_scheduler::{
    ALL_QUEUE_ROLES, DispatchOutcome, FenceId, QUEUE_ROLE_COUNT, SchedulerHandle,
    SubmissionReceipt, SubmitWork, WaitSet, extract_segment_writes, queue_role_index,
};

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::error::BridgeError;
pub use crate::submitter_helpers::OwnedRenderTexture;
use crate::submitter_helpers::{OwnedGpuImage, emit_initial_dynamic_state_defaults};
use crate::submitter_hooks::{InFlightBatch, PresentRetireState, QueueCommandPool};

/// Snapshot of a bound image resource ready to be read by `vk_present::PresentComposer`.
#[derive(Clone, Copy, Debug)]
pub struct PresentSourceInfo {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: SurfaceExtent,
    pub layout: vk::ImageLayout,
}

/// Snapshot of a live GPU image's metadata for Bindless Set 0 descriptor updates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageDescriptorInfo {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub is_volume: bool,
    pub supports_sampled: bool,
    pub supports_storage: bool,
}

/// Outcome returned when [`LiveVulkanSubmitter`] replays and submits a command-list segment.
#[derive(Clone, Debug)]
pub struct SubmitSegmentOutcome {
    pub dispatch: DispatchOutcome,
    pub replay_stats: ReplayStats,
}

pub(crate) fn map_vk_err(op: &str, r: vk::Result) -> BridgeError {
    if r == vk::Result::ERROR_DEVICE_LOST {
        BridgeError::DeviceLost(format!("{op}: {r:?}"))
    } else {
        BridgeError::InvalidArgument(format!("{op}: {r:?}"))
    }
}

/// Live Vulkan command-IR replay and submission engine bridging `vk-cmd-ir`, `vk-replay`,
/// `vk-pipelines`, `vk-textures`, and `vk-scheduler`.
pub struct LiveVulkanSubmitter {
    pub(crate) device: Arc<VulkanDevice>,
    pub(crate) layout: Arc<UnifiedPipelineLayout>,
    pub(crate) scheduler: SchedulerHandle,
    pub(crate) submit_gate: Arc<PipelineSubmitGate>,
    pub(crate) suballoc: Arc<VulkanSubAllocator>,
    replay_ctx: Mutex<Option<ReplayContext>>,
    pub(crate) resources: RwLock<ReplayResourceTable>,
    pub(crate) owned_buffers: RwLock<FxHashMap<ResourceId, OwnedBdaBuffer>>,
    pub(crate) owned_textures: RwLock<FxHashMap<ResourceId, OwnedGpuImage>>,
    pub(crate) owned_pipelines: RwLock<FxHashMap<PipelineId, Arc<CompiledPipeline>>>,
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
    /// Initializes `ReplayContext`, `ReplayResourceTable`, `VulkanSubAllocator`, timeline chain
    /// semaphore, and per-queue command pools.
    pub fn new(
        device: Arc<VulkanDevice>,
        layout: Arc<UnifiedPipelineLayout>,
        set0_descriptor_set: Option<vk::DescriptorSet>,
        scheduler: SchedulerHandle,
        submit_gate: Arc<PipelineSubmitGate>,
    ) -> Result<Self, BridgeError> {
        let replay_ctx = ReplayContext::new(Arc::clone(&device), layout.tier(), Some(&layout))?;
        let mut resources = ReplayResourceTable::new(device.caps().separate_depth_stencil_layouts);
        resources.set0_descriptor_set = set0_descriptor_set;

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

        let queue_pools = core::array::from_fn(|i| {
            let role = ALL_QUEUE_ROLES[i];
            let fam = device.queues().by_role(role).family_index;
            Mutex::new(QueueCommandPool::new(role, fam, &layout))
        });

        Ok(Self {
            device,
            layout,
            scheduler,
            submit_gate,
            suballoc,
            replay_ctx: Mutex::new(Some(replay_ctx)),
            resources: RwLock::new(resources),
            owned_buffers: RwLock::new(FxHashMap::default()),
            owned_textures: RwLock::new(FxHashMap::default()),
            owned_pipelines: RwLock::new(FxHashMap::default()),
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
        {
            let mut owned = self.owned_buffers.write();
            if self.destroyed.load(Ordering::Acquire) {
                return Err(BridgeError::DeviceLost(
                    "LiveVulkanSubmitter shut down".into(),
                ));
            }
            if let Some(prev) = owned.insert(id, buf) {
                let seq = self.global_submit_seq.load(Ordering::Acquire);
                self.retired_buffers.lock().push_back((seq, prev));
            }
        }
        self.resources.write().insert_buffer(id, binding);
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
        {
            let mut owned = self.owned_buffers.write();
            if self.destroyed.load(Ordering::Acquire) {
                return binding;
            }
            if let Some(prev) = owned.insert(id, buf) {
                let seq = self.global_submit_seq.load(Ordering::Acquire);
                self.retired_buffers.lock().push_back((seq, prev));
            }
        }
        self.resources.write().insert_buffer(id, binding);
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
        {
            let mut owned = self.owned_textures.write();
            if self.destroyed.load(Ordering::Acquire) {
                return Err(BridgeError::DeviceLost(
                    "LiveVulkanSubmitter shut down".into(),
                ));
            }
            if let Some(prev) = owned.insert(id, tex) {
                let seq = self.global_submit_seq.load(Ordering::Acquire);
                let pe = self.capture_present_retire_epoch();
                self.retired_textures.lock().push_back((seq, pe, prev));
            }
        }
        let mut res = self.resources.write();
        res.insert_image(id, binding, vk::ImageLayout::UNDEFINED);
        res.insert_view(view);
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
            view: tex.view(),
            format: tex.format(),
            aspects: tex.aspects(),
            mip_levels: tex.mip_levels(),
            array_layers: tex.array_layers(),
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
    ) -> ReplayPipelineEntry {
        let mut entry =
            ReplayPipelineEntry::from_compiled(&pso, None, None, false, is_mesh, &self.layout);
        entry.dynamic_vertex_stride = dynamic_vertex_stride;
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
    /// enqueues it **non-blockingly** onto `vk-scheduler` (never blocking on `receipt.wait()` so
    /// multi-segment `WaitValue` chains cannot self-deadlock).
    pub fn enqueue_recorded_segment(
        &self,
        role: QueueRole,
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
        let seg = list.segments().get(seg_idx).ok_or_else(|| {
            BridgeError::InvalidArgument(format!("segment index {seg_idx} out of bounds"))
        })?;

        // 1. Gate pending PSOs WITHOUT holding any pool or table locks.
        let resolved_psos = self.submit_gate.await_segment_pipelines(&list, seg)?;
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
        }

        // 2. Record under per-queue `pool_slot` (reserving `submit_seq` while holding
        //    `self.resources.write()` and registering `InFlightBatch` BEFORE releasing `qpool`),
        //    then DROP `qpool` strictly BEFORE calling blocking `self.scheduler.submit()`!
        let role_idx = queue_role_index(role);
        let pool_slot = &self.queue_pools[role_idx];
        let dispatched_ticket = Arc::new(AtomicU64::new(0));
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

            let (cmd, replayed, submit_seq) = {
                let mut ctx_guard = self.replay_ctx.lock();
                let ctx = ctx_guard.as_mut().ok_or_else(|| {
                    BridgeError::DeviceLost("ReplayContext already torn down".into())
                })?;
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

                // Hold `self.resources.write()` across BOTH replay AND `global_submit_seq` bump so
                // concurrent `on_destroy_resource(id)` never observes a stale `seq < submit_seq`.
                let (replay_res, submit_seq) = {
                    let mut resources = self.resources.write();
                    // SAFETY: `cmd` is recording on `role`'s queue family outside any render pass.
                    let res = unsafe {
                        qpool.recorder.replay_segment_into_raw_cmd(
                            ctx,
                            cmd,
                            role,
                            &mut resources,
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
                        qpool.reset_and_return_unsubmitted(&self.device, cmd);
                        return Err(BridgeError::Replay(err));
                    }
                };
                // SAFETY: Matching `begin_command_buffer` succeeded and replay closed all passes.
                if let Err(res) = unsafe { self.device.raw().end_command_buffer(cmd) } {
                    qpool.reset_and_return_unsubmitted(&self.device, cmd);
                    return Err(map_vk_err("vkEndCommandBuffer", res));
                }
                (cmd, replayed, submit_seq)
            };

            let replay_stats = replayed.stats;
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
        work.snapshot = snapshot;
        work.on_dispatched = Some(Box::new(move |ticket, _, _| {
            latest_all[role_idx].fetch_max(ticket.value, Ordering::Release);
            ticket_cell.store(ticket.value, Ordering::Release);
        }));
        for &fid in touched_frames {
            work.touched_frames.push(fid);
        }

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

        self.total_replayed_segments.fetch_add(1, Ordering::Relaxed);
        Ok((receipt, replay_stats))
    }

    /// Replays and enqueues every segment of `list` non-blockingly on `role` (returns one
    /// [`SubmissionReceipt`] per segment without blocking on `receipt.wait()`).
    pub fn enqueue_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
        mut snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, BridgeError> {
        let seg_count = list.segments().len();
        // Multi-segment or `WaitValue`-gated lists MUST NOT pin `snapshot`'s `SubmitCreditPermit`
        // inside a held gate (`vk-scheduler` drops per-message permits on actor dequeue, whereas
        // `work.snapshot` is held until gate dispatch — pinning it on segment 0 would self-deadlock
        // segment 1..N when `credit_capacity == 1`). Release `snapshot` up front so every segment
        // acquires and immediately returns a dequeue-scoped credit without blocking on held gates.
        if seg_count > 1 || list.segments().iter().any(|s| s.entry_wait.is_some()) {
            drop(snapshot.take());
        }
        let mut receipts = Vec::with_capacity(seg_count);
        for seg_idx in 0..seg_count {
            let waits = if seg_idx == 0 {
                extra_waits.clone()
            } else {
                WaitSet::new()
            };
            let (receipt, _) = self.enqueue_recorded_segment(
                role,
                Arc::clone(&list),
                seg_idx,
                waits,
                touched_frames,
                snapshot.take(),
            )?;
            receipts.push(receipt);
        }
        Ok(receipts)
    }

    /// Replays every segment of `list` into primary `VkCommandBuffer`s on `role`, gates any
    /// compiling PSOs via [`PipelineSubmitGate`], and submits each segment to `vk-scheduler`.
    pub fn submit_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
    ) -> Result<Vec<SubmitSegmentOutcome>, BridgeError> {
        let seg_count = list.segments().len();
        let mut outcomes = Vec::with_capacity(seg_count);
        for seg_idx in 0..seg_count {
            let waits = if seg_idx == 0 {
                extra_waits.clone()
            } else {
                WaitSet::new()
            };
            outcomes.push(self.submit_recorded_segment(
                role,
                Arc::clone(&list),
                seg_idx,
                waits,
                touched_frames,
            )?);
        }
        Ok(outcomes)
    }

    /// Replays segment `seg_idx` of `list` into a recycled primary `VkCommandBuffer` for `role`,
    /// submits it to `vk-scheduler`, and returns its [`SubmitSegmentOutcome`] once dispatched.
    pub fn submit_recorded_segment(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        seg_idx: usize,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
    ) -> Result<SubmitSegmentOutcome, BridgeError> {
        let (receipt, replay_stats) =
            self.enqueue_recorded_segment(role, list, seg_idx, extra_waits, touched_frames, None)?;
        let dispatch = receipt.wait()?;
        Ok(SubmitSegmentOutcome {
            dispatch,
            replay_stats,
        })
    }

    /// Queues a GPU timeline fence signal on `role` so `FenceRegistry` / Console Fence Slot 12
    /// advances to `value` once preceding work on `role` retires on the GPU.
    pub fn signal_fence_on_queue(
        &self,
        role: QueueRole,
        fence_id: FenceId,
        value: u64,
    ) -> Result<DispatchOutcome, BridgeError> {
        let receipt = self.scheduler.enqueue_fence_signal(role, fence_id, value)?;
        Ok(receipt.wait()?)
    }

    /// Reclaims all retired command buffers, `ScratchBatch`es, and deferred-dropped resources
    /// across all 5 queue roles.
    pub fn reclaim_retired(&self) -> Result<usize, BridgeError> {
        let mut total = 0usize;
        let mut oldest_active: Option<u64> = None;
        for slot in &self.queue_pools {
            let mut qpool = slot.lock();
            let n = qpool.reclaim_retired(&self.scheduler)?;
            total += n;
            if let Some(seq) = qpool.oldest_in_flight_seq() {
                oldest_active = Some(oldest_active.map_or(seq, |cur| cur.min(seq)));
            }
        }
        if total > 0 {
            self.total_reclaimed_cmds
                .fetch_add(total as u64, Ordering::Relaxed);
        }
        let safe_present_epoch = self.poll_present_retire_epoch();
        // Reclaim deferred-dropped buffers/textures strictly after all submissions <= retire_seq retired.
        let safe_before = oldest_active.unwrap_or(u64::MAX);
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
        self.replay_ctx.lock().take();
        self.present_retire.lock().clear();
        self.owned_textures.write().clear();
        self.owned_buffers.write().clear();
        self.owned_pipelines.write().clear();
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

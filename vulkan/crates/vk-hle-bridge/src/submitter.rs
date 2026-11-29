//! [`LiveVulkanSubmitter`]: Live Vulkan command-buffer replay, per-queue `VkCommandPool`
//! & timeline-tracked `VkCommandBuffer` recycling, and [`vk_scheduler`] submission bridge.
//!
//! Translates `vk-cmd-ir` [`RecordedCommandList`] segments into real Vulkan primary
//! command buffers via `vk-replay` (`ReplayContext` + `ReplayRecorder` + `ReplayResourceTable`),
//! gates pending PSO compilation through [`PipelineSubmitGate`] strictly off the Level 0
//! scheduler actor thread, submits via `vk-scheduler`'s per-physical-`VkQueue` owner threads
//! (`vkQueueSubmit2` with timeline semaphore waits & signals), and recycles command buffers +
//! `ScratchBatch`es strictly after GPU timeline retirement (zero VVL "command buffer in use"
//! errors).

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use vk_backend::{QueueRole, UnifiedPipelineLayout, VulkanDevice};
use vk_cmd_ir::{GpuVa, PipelineId, RecordedCommandList, ResourceId};
use vk_memory::PhysFrameId;
use vk_pipelines::CompiledPipeline;
use vk_present::SurfaceExtent;
use vk_replay::{
    OwnedBdaBuffer, ReplayBufferBinding, ReplayContext, ReplayImageBinding, ReplayPipelineEntry,
    ReplayRecorder, ReplayResourceTable, ReplayStats, ScratchBatch,
};
use vk_scheduler::{
    ALL_QUEUE_ROLES, DispatchOutcome, FenceId, QUEUE_ROLE_COUNT, QueueTicket, SchedulerHandle,
    SubmitWork, WaitSet, extract_segment_writes, queue_role_index,
};

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::error::BridgeError;
pub use crate::submitter_helpers::OwnedRenderTexture;
use crate::submitter_helpers::emit_initial_dynamic_state_defaults;

/// Snapshot of a bound image resource ready to be read by `vk_present::PresentComposer`.
#[derive(Clone, Copy, Debug)]
pub struct PresentSourceInfo {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub format: vk::Format,
    pub extent: SurfaceExtent,
    pub layout: vk::ImageLayout,
}

/// Outcome returned when [`LiveVulkanSubmitter`] replays and submits a command-list segment.
#[derive(Clone, Debug)]
pub struct SubmitSegmentOutcome {
    pub dispatch: DispatchOutcome,
    pub replay_stats: ReplayStats,
}

fn map_vk_err(op: &str, r: vk::Result) -> BridgeError {
    if r == vk::Result::ERROR_DEVICE_LOST {
        BridgeError::DeviceLost(format!("{op}: {r:?}"))
    } else {
        BridgeError::InvalidArgument(format!("{op}: {r:?}"))
    }
}

struct InFlightBatch {
    cmd: vk::CommandBuffer,
    ticket: QueueTicket,
    _scratch_batch: ScratchBatch,
    _recorded_list: Option<Arc<RecordedCommandList>>,
}

struct AbandonedBatch {
    _scratch_batch: ScratchBatch,
    _recorded_list: Option<Arc<RecordedCommandList>>,
}

struct QueueCommandPool {
    role: QueueRole,
    family_index: u32,
    pool: vk::CommandPool,
    free_cmds: Vec<vk::CommandBuffer>,
    in_flight: VecDeque<InFlightBatch>,
    abandoned_batches: Vec<AbandonedBatch>,
    recorder: ReplayRecorder,
}

impl QueueCommandPool {
    fn new(role: QueueRole, family_index: u32, layout: &UnifiedPipelineLayout) -> Self {
        Self {
            role,
            family_index,
            pool: vk::CommandPool::null(),
            free_cmds: Vec::new(),
            in_flight: VecDeque::new(),
            abandoned_batches: Vec::new(),
            recorder: ReplayRecorder::new(layout.tier()),
        }
    }

    fn ensure_pool(&mut self, device: &VulkanDevice) -> Result<vk::CommandPool, BridgeError> {
        if self.pool != vk::CommandPool::null() {
            return Ok(self.pool);
        }
        let ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(self.family_index);
        // SAFETY: `device` is valid and `self.family_index` is the queue family of `self.role`.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&ci, None)
                .map_err(|r| map_vk_err(&format!("vkCreateCommandPool({:?})", self.role), r))?
        };
        self.pool = pool;
        Ok(pool)
    }

    fn reclaim_retired(&mut self, scheduler: &SchedulerHandle) -> Result<usize, BridgeError> {
        let mut reclaimed = 0usize;
        while let Some(front) = self.in_flight.front() {
            let done = scheduler.wait_ticket(front.ticket, Duration::ZERO)?;
            if !done {
                break;
            }
            if let Some(batch) = self.in_flight.pop_front() {
                self.free_cmds.push(batch.cmd);
                // Dropping `batch._scratch_batch` immediately returns device-local scratch chunks.
                reclaimed += 1;
            }
        }
        Ok(reclaimed)
    }

    fn acquire_cmd(&mut self, device: &VulkanDevice) -> Result<vk::CommandBuffer, BridgeError> {
        let pool = self.ensure_pool(device)?;
        if let Some(cmd) = self.free_cmds.pop() {
            // SAFETY: `cmd` was reclaimed strictly after its `QueueTicket` retired on GPU.
            unsafe {
                device
                    .raw()
                    .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                    .map_err(|r| map_vk_err("vkResetCommandBuffer", r))?;
            }
            return Ok(cmd);
        }
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` is valid and owned exclusively by `self`.
        let cmds = unsafe {
            device
                .raw()
                .allocate_command_buffers(&alloc_ci)
                .map_err(|r| map_vk_err("vkAllocateCommandBuffers", r))?
        };
        Ok(cmds[0])
    }

    /// Resets a failed, never-submitted command buffer back to the initial state before returning
    /// it to `free_cmds`. If reset fails (e.g. `DEVICE_LOST`), leaves it to `destroy_command_pool`.
    fn reset_and_return_unsubmitted(&mut self, device: &VulkanDevice, cmd: vk::CommandBuffer) {
        // SAFETY: `cmd` was never submitted to any queue and belongs to `self.pool` (created with
        // `RESET_COMMAND_BUFFER`), so resetting it is valid from recording or executable states
        // (including inside an active dynamic render pass).
        let reset_ok = unsafe {
            device
                .raw()
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .is_ok()
        };
        if reset_ok {
            self.free_cmds.push(cmd);
        }
    }

    fn destroy(&mut self, device: &VulkanDevice) {
        self.in_flight.clear();
        self.abandoned_batches.clear();
        self.free_cmds.clear();
        if self.pool != vk::CommandPool::null() {
            // SAFETY: Caller has waited for GPU idle before destroying per-queue command pools.
            unsafe { device.raw().destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

/// Live Vulkan command-IR replay and submission engine bridging `vk-cmd-ir`, `vk-replay`,
/// `vk-pipelines`, `vk-textures`, and `vk-scheduler`.
pub struct LiveVulkanSubmitter {
    device: Arc<VulkanDevice>,
    layout: Arc<UnifiedPipelineLayout>,
    scheduler: SchedulerHandle,
    submit_gate: Arc<PipelineSubmitGate>,
    replay_ctx: Mutex<Option<ReplayContext>>,
    resources: Mutex<ReplayResourceTable>,
    owned_buffers: Mutex<FxHashMap<ResourceId, OwnedBdaBuffer>>,
    owned_textures: Mutex<FxHashMap<ResourceId, OwnedRenderTexture>>,
    owned_pipelines: Mutex<FxHashMap<PipelineId, Arc<CompiledPipeline>>>,
    queue_pools: [Mutex<QueueCommandPool>; QUEUE_ROLE_COUNT],
    total_replayed_segments: AtomicU64,
    total_reclaimed_cmds: AtomicU64,
    destroyed: AtomicBool,
}

impl LiveVulkanSubmitter {
    /// Initializes `ReplayContext`, `ReplayResourceTable`, and per-queue command pools.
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
            replay_ctx: Mutex::new(Some(replay_ctx)),
            resources: Mutex::new(resources),
            owned_buffers: Mutex::new(FxHashMap::default()),
            owned_textures: Mutex::new(FxHashMap::default()),
            owned_pipelines: Mutex::new(FxHashMap::default()),
            queue_pools,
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

    /// Creates a host-visible, coherent, BDA-enabled Vulkan buffer and binds it to `id` / `guest_va`.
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
        let buf = OwnedBdaBuffer::new(
            Arc::clone(&self.device),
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
            let mut owned = self.owned_buffers.lock();
            if self.destroyed.load(Ordering::Acquire) {
                return Err(BridgeError::DeviceLost(
                    "LiveVulkanSubmitter shut down".into(),
                ));
            }
            owned.insert(id, buf);
        }
        self.resources.lock().insert_buffer(id, binding);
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
            let mut owned = self.owned_buffers.lock();
            if self.destroyed.load(Ordering::Acquire) {
                return binding;
            }
            owned.insert(id, buf);
        }
        self.resources.lock().insert_buffer(id, binding);
        binding
    }

    /// Writes `bytes` at `offset` into the host-mapped Vulkan buffer registered under `id`.
    pub fn write_buffer_bytes(
        &self,
        id: ResourceId,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), BridgeError> {
        let mut map = self.owned_buffers.lock();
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
        let map = self.owned_buffers.lock();
        let buf = map.get(&id).ok_or_else(|| {
            BridgeError::InvalidArgument(format!("buffer {id:?} not registered"))
        })?;
        Ok(buf.read_bytes(offset, len)?)
    }

    /// Returns the GPU BDA (`VkDeviceAddress`) of a registered buffer resource.
    pub fn buffer_device_address(&self, id: ResourceId) -> Option<u64> {
        self.owned_buffers.lock().get(&id).map(OwnedBdaBuffer::device_address)
    }

    /// Creates a device-local 2D render-target + sampled texture and binds its image + view under `id`.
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
        let tex = OwnedRenderTexture::new_color_2d(
            Arc::clone(&self.device),
            width,
            height,
            format,
            dxgi_format,
        )?;
        let binding = tex.replay_binding();
        let view = tex.replay_view(id);
        {
            let mut owned = self.owned_textures.lock();
            if self.destroyed.load(Ordering::Acquire) {
                return Err(BridgeError::DeviceLost(
                    "LiveVulkanSubmitter shut down".into(),
                ));
            }
            owned.insert(id, tex);
        }
        let mut res = self.resources.lock();
        res.insert_image(id, binding, vk::ImageLayout::UNDEFINED);
        res.insert_view(view);
        Ok(binding)
    }

    /// Looks up a registered 2D texture for [`vk_present::PresentComposer`] composition.
    pub fn lookup_present_source(&self, id: ResourceId) -> Option<PresentSourceInfo> {
        let textures = self.owned_textures.lock();
        let tex = textures.get(&id)?;
        let ext = tex.texture().extent();
        let layout = self
            .resources
            .lock()
            .layouts
            .get(id, 0, 0, vk::ImageAspectFlags::COLOR);
        Some(PresentSourceInfo {
            image: tex.texture().raw(),
            view: tex.view(),
            format: tex.texture().format(),
            extent: SurfaceExtent::new(ext.width, ext.height),
            layout,
        })
    }

    /// Updates the tracked layout for subresource `(mip 0, layer 0)` of `id` after an external
    /// pass (such as `PresentComposer`) transitions it.
    pub fn update_image_layout(&self, id: ResourceId, new_layout: vk::ImageLayout) {
        self.resources
            .lock()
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
            let mut owned = self.owned_pipelines.lock();
            if self.destroyed.load(Ordering::Acquire) {
                return entry;
            }
            owned.insert(id, pso);
        }
        self.resources.lock().insert_pipeline(id, entry);
        self.submit_gate.mark_ready(id);
        entry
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

    /// Replays segment `seg_idx` of `list` into a recycled primary `VkCommandBuffer` for `role`
    /// and submits it to `vk-scheduler` (`vkQueueSubmit2` on the physical queue owner thread).
    pub fn submit_recorded_segment(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        seg_idx: usize,
        extra_waits: WaitSet,
        touched_frames: &[PhysFrameId],
    ) -> Result<SubmitSegmentOutcome, BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost("LiveVulkanSubmitter shut down".into()));
        }
        let seg = list.segments().get(seg_idx).ok_or_else(|| {
            BridgeError::InvalidArgument(format!("segment index {seg_idx} out of bounds"))
        })?;

        // 1. Gate pending PSOs required by this segment WITHOUT holding any pool or table locks,
        //    so independent queues (e.g. Queue B) proceed completely unblocked!
        //    IDs are marked ready strictly AFTER installation into `owned_pipelines` and
        //    `resources` to eliminate any TOCTOU window for concurrent queues.
        let resolved_psos = self.submit_gate.await_segment_pipelines(&list, seg)?;
        if !resolved_psos.is_empty() {
            {
                let mut owned = self.owned_pipelines.lock();
                if self.destroyed.load(Ordering::Acquire) {
                    return Err(BridgeError::DeviceLost(
                        "LiveVulkanSubmitter shut down".into(),
                    ));
                }
                for item in &resolved_psos {
                    owned.insert(item.id, Arc::clone(&item.compiled));
                }
            }
            let mut resources = self.resources.lock();
            self.submit_gate
                .install_and_mark_ready(&resolved_psos, &mut resources, &self.layout);
        }

        // 2. Serialize per-queue `record -> scheduler.submit` under `pool_slot` so tracked image
        //    layout mutations in `self.resources.layouts` are always submitted in exact recording
        //    order on `role`, then release `pool_slot` strictly before `receipt.wait()`.
        let pool_slot = &self.queue_pools[queue_role_index(role)];
        let (cmd, replayed, receipt) = {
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

            let (cmd, replayed) = {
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

                let replay_res = {
                    let mut resources = self.resources.lock();
                    // SAFETY: `cmd` is recording on `role`'s queue family outside any render pass.
                    unsafe {
                        qpool.recorder.replay_segment_into_raw_cmd(
                            ctx,
                            cmd,
                            role,
                            &mut resources,
                            &list,
                            seg,
                        )
                    }
                };

                let replayed = match replay_res {
                    Ok(r) => r,
                    Err(err) => {
                        // Reset rather than `vkEndCommandBuffer` so an active dynamic render pass
                        // never triggers `VUID-vkEndCommandBuffer-commandBuffer-00060`.
                        qpool.reset_and_return_unsubmitted(&self.device, cmd);
                        return Err(BridgeError::Replay(err));
                    }
                };

                // SAFETY: Matching `begin_command_buffer` succeeded above and replay closed any
                // active rendering pass cleanly.
                if let Err(res) = unsafe { self.device.raw().end_command_buffer(cmd) } {
                    qpool.reset_and_return_unsubmitted(&self.device, cmd);
                    return Err(map_vk_err("vkEndCommandBuffer", res));
                }

                (cmd, replayed)
            };

            // 3. Build `SubmitWork` and enqueue onto `vk-scheduler` while still holding `qpool`
            //    (preventing same-queue submission reordering). `ctx_guard` and `resources` have
            //    already been released above.
            let mut work = SubmitWork::from_command_buffer(cmd);
            work.extra_waits = extra_waits;
            work.entry_gate = seg.entry_wait.map(Into::into);
            work.writes = extract_segment_writes(&list, seg);
            work.recorded_list = Some(Arc::clone(&list));
            for &fid in touched_frames {
                work.touched_frames.push(fid);
            }

            // SAFETY: `cmd` is an executable primary command buffer on `role`'s family; `cmd`,
            // `replayed.scratch_batch`, and `list` are retained in `in_flight` (or
            // `abandoned_batches` on dispatch error) until GPU idle/retirement, and all referenced
            // buffers/textures/pipelines are owned by `self` until `drain_and_destroy_pools`.
            let receipt = match unsafe { self.scheduler.submit(role, work) } {
                Ok(r) => r,
                Err(err) => {
                    qpool.reset_and_return_unsubmitted(&self.device, cmd);
                    return Err(BridgeError::Scheduler(err));
                }
            };

            (cmd, replayed, receipt)
        };

        let dispatch = match receipt.wait() {
            Ok(d) => d,
            Err(err) => {
                // `cmd` was already handed to the scheduler; NEVER push it back to `free_cmds`
                // (avoids `VUID-vkResetCommandBuffer-commandBuffer-00045`). Retain its scratch
                // batch & recorded list until `drain_and_destroy_pools()` waits for device idle.
                pool_slot.lock().abandoned_batches.push(AbandonedBatch {
                    _scratch_batch: replayed.scratch_batch,
                    _recorded_list: Some(list),
                });
                return Err(BridgeError::Scheduler(err));
            }
        };

        // 4. Track `(cmd, ticket, scratch_batch)` until GPU timeline retirement.
        let replay_stats = replayed.stats;
        pool_slot.lock().in_flight.push_back(InFlightBatch {
            cmd,
            ticket: dispatch.ticket,
            _scratch_batch: replayed.scratch_batch,
            _recorded_list: Some(list),
        });
        self.total_replayed_segments.fetch_add(1, Ordering::Relaxed);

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

    /// Reclaims all retired command buffers and `ScratchBatch`es across all 5 queue roles.
    pub fn reclaim_retired(&self) -> Result<usize, BridgeError> {
        let mut total = 0usize;
        for slot in &self.queue_pools {
            let n = slot.lock().reclaim_retired(&self.scheduler)?;
            total += n;
        }
        if total > 0 {
            self.total_reclaimed_cmds
                .fetch_add(total as u64, Ordering::Relaxed);
        }
        Ok(total)
    }

    /// Drains GPU work idle and destroys all per-queue `VkCommandPool`s, `ReplayContext`,
    /// buffers, render textures, and pipeline references cleanly before `VulkanDevice` drops.
    ///
    /// Idempotent and safe to invoke multiple times (including from `Drop`) so no pool or
    /// owned resource can ever leak even under concurrent shutdown races.
    pub fn drain_and_destroy_pools(&self) {
        let was_destroyed = self.destroyed.swap(true, Ordering::AcqRel);
        if !was_destroyed {
            let _ = self.device.wait_idle();
        }
        for slot in &self.queue_pools {
            slot.lock().destroy(&self.device);
        }
        self.replay_ctx.lock().take();
        self.owned_textures.lock().clear();
        self.owned_buffers.lock().clear();
        self.owned_pipelines.lock().clear();
    }
}

impl Drop for LiveVulkanSubmitter {
    fn drop(&mut self) {
        self.drain_and_destroy_pools();
    }
}

//! [`vk_d3d12x::CommandReplayHook`], [`vk_d3d12x::ResourceCreationHook`], per-queue command
//! pool management (`QueueCommandPool`), and GPU-side timeline chaining helpers for
//! [`LiveVulkanSubmitter`].

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Duration;

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_backend::{QueueRole, UnifiedPipelineLayout, ViewKey, VulkanDevice};
use vk_cmd_ir::{GpuVa, PipelineId, RecordedCommandList, ResourceId};
use vk_d3d12x::{
    CommandReplayHook, D3d12HeapProperties, D3d12ResourceDesc, LiveResourceResult,
    ResourceCreationHook,
};
use vk_memory::SubmissionSnapshot;
use vk_replay::{
    AttachmentViewProvider, AttachmentViewRequest, ImageLayoutOverlay, OwnedBdaBuffer,
    ReplayImageBinding, ReplayImageView, ReplayPipelines, ReplayRecorder, ScratchBatch,
    TailUboRing,
};
use vk_scheduler::{
    QueueTicket, SchedulerError, SchedulerHandle, SubmissionReceipt, SubmitGate, SubmitWork,
    WaitSet, queue_role_index,
};

use crate::error::BridgeError;
use crate::submitter::{LiveVulkanSubmitter, map_vk_err};
use crate::submitter_helpers::OwnedGpuImage;

/// Lock-safe [`AttachmentViewProvider`] backed by [`LiveVulkanSubmitter::owned_textures`].
///
/// Resolves per-`(mip_slice, first_layer, layer_count, format, aspect)` RTV/DSV views on demand
/// during command-list replay without mutating [`vk_replay::ReplayResourceTable`] while keeping
/// every created `VkImageView` owned by its parent [`OwnedGpuImage`] until GPU retirement.
pub(crate) struct SubmitterAttachmentViewProvider {
    owned_textures: Weak<RwLock<FxHashMap<ResourceId, OwnedGpuImage>>>,
}

impl SubmitterAttachmentViewProvider {
    pub(crate) fn new(
        owned_textures: Weak<RwLock<FxHashMap<ResourceId, OwnedGpuImage>>>,
    ) -> Self {
        Self { owned_textures }
    }
}

impl AttachmentViewProvider for SubmitterAttachmentViewProvider {
    fn resolve_attachment_view(
        &self,
        req: AttachmentViewRequest,
        binding: &ReplayImageBinding,
    ) -> Option<ReplayImageView> {
        let map = self.owned_textures.upgrade()?;
        let guard = map.read();
        guard
            .get(&req.resource)?
            .get_or_create_attachment_view(req, binding)
    }
}

impl LiveVulkanSubmitter {
    /// Creates or returns a cached per-`T#` bindless `VkImageView` owned by `id`'s [`OwnedGpuImage`].
    pub(crate) fn get_or_create_bindless_image_view(
        &self,
        id: ResourceId,
        key: &ViewKey,
    ) -> Option<vk::ImageView> {
        let textures = self.owned_textures.read();
        textures.get(&id)?.get_or_create_bindless_view(key)
    }

    /// Returns `true` if `fmt` is legal for creating a `VkImageView` with `usage` on image `id`.
    pub(crate) fn supports_image_view_format_for_usage(
        &self,
        id: ResourceId,
        fmt: vk::Format,
        usage: vk::ImageUsageFlags,
    ) -> bool {
        let textures = self.owned_textures.read();
        textures
            .get(&id)
            .is_some_and(|tex| tex.supports_view_format_for_usage(fmt, usage))
    }

    /// Aliases a compiled pipeline registered under `base_id` to `derived_id` in both
    /// `owned_pipelines` and `ReplayResourceTable` so Xbox `CreateDerivedPipelineState` draws
    /// resolve to a live `VkPipeline`. Returns `true` if `base_id` was already compiled.
    pub fn alias_compiled_pipeline(&self, base_id: PipelineId, derived_id: PipelineId) -> bool {
        let base_pso = {
            let owned = self.owned_pipelines.read();
            owned.get(&base_id).cloned()
        };
        let base_entry = self.resources.read().pipeline(base_id);
        let (Some(pso), Some(entry)) = (base_pso, base_entry) else {
            return false;
        };
        {
            let mut owned = self.owned_pipelines.write();
            if self.destroyed.load(Ordering::Acquire) {
                return false;
            }
            owned.insert(derived_id, pso);
        }
        self.resources.write().insert_pipeline(derived_id, entry);
        self.submit_gate.mark_ready(derived_id);
        true
    }
}

#[derive(Default)]
pub(crate) struct PresentRetireState {
    epoch: u64,
    active_epochs: Vec<u64>,
    pending: Vec<(u64, vk::Semaphore, u64)>,
}

impl PresentRetireState {
    pub(crate) fn clear(&mut self) {
        self.pending.clear();
        self.active_epochs.clear();
    }

    pub(crate) fn begin_pin(&mut self) -> u64 {
        self.epoch = self.epoch.saturating_add(1);
        let pin_epoch = self.epoch;
        self.active_epochs.push(pin_epoch);
        pin_epoch
    }

    pub(crate) fn finish_pin(&mut self, pin_epoch: u64, timeline: vk::Semaphore, value: u64) {
        if let Some(pos) = self.active_epochs.iter().position(|&e| e == pin_epoch) {
            self.active_epochs.swap_remove(pos);
        }
        if timeline != vk::Semaphore::null() && value > 0 {
            self.pending.push((pin_epoch, timeline, value));
        }
    }

    pub(crate) fn abort_pin(&mut self, pin_epoch: u64) {
        if let Some(pos) = self.active_epochs.iter().position(|&e| e == pin_epoch) {
            self.active_epochs.swap_remove(pos);
        }
    }

    #[inline]
    pub(crate) fn capture_retire_epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn safe_retire_epoch<F: FnMut(vk::Semaphore) -> u64>(
        &mut self,
        mut query_counter: F,
    ) -> u64 {
        self.pending
            .retain(|&(_, sem, val)| query_counter(sem) < val);
        let min_active = self.active_epochs.iter().copied().min();
        let min_pending = self.pending.iter().map(|&(e, _, _)| e).min();
        match (min_active, min_pending) {
            (Some(a), Some(p)) => a.min(p).saturating_sub(1),
            (Some(a), None) => a.saturating_sub(1),
            (None, Some(p)) => p.saturating_sub(1),
            (None, None) => u64::MAX,
        }
    }
}

/// RAII pin guarding raw `VkImage`/`VkImageView` handles across `PresentBridge` composition
/// until the compose pass either submits its timeline signal or aborts cleanly.
pub(crate) struct PresentComposePin {
    submitter: Arc<LiveVulkanSubmitter>,
    pin_epoch: u64,
    finished: bool,
}

impl PresentComposePin {
    /// Atomically binds the submitted `PresentComposer` timeline signal and releases the pin.
    pub(crate) fn finish_with_timeline(mut self, timeline: vk::Semaphore, value: u64) {
        let mut st = self.submitter.present_retire.lock();
        if self.submitter.destroyed.load(Ordering::Acquire) {
            st.abort_pin(self.pin_epoch);
        } else {
            st.finish_pin(self.pin_epoch, timeline, value);
        }
        self.finished = true;
    }
}

impl Drop for PresentComposePin {
    fn drop(&mut self) {
        if !self.finished {
            self.submitter.present_retire.lock().abort_pin(self.pin_epoch);
        }
    }
}

pub(crate) struct InFlightBatch {
    pub(crate) cmd: vk::CommandBuffer,
    pub(crate) submit_seq: u64,
    /// `0` = still queued/held in scheduler; `u64::MAX` = abandoned; else GPU `QueueTicket::value`.
    pub(crate) dispatched_ticket: Arc<AtomicU64>,
    pub(crate) _scratch_batch: ScratchBatch,
    pub(crate) _recorded_list: Option<Arc<RecordedCommandList>>,
}

pub(crate) struct AbandonedBatch {
    pub(crate) _scratch_batch: ScratchBatch,
    pub(crate) _recorded_list: Option<Arc<RecordedCommandList>>,
}

pub(crate) struct QueueCommandPool {
    role: QueueRole,
    family_index: u32,
    pool: vk::CommandPool,
    pub(crate) free_cmds: Vec<vk::CommandBuffer>,
    pub(crate) in_flight: VecDeque<InFlightBatch>,
    abandoned_batches: Vec<AbandonedBatch>,
    pub(crate) recorder: ReplayRecorder,
    pub(crate) tail_ubo_ring: Option<TailUboRing>,
    pub(crate) layout_overlay: ImageLayoutOverlay,
}

impl QueueCommandPool {
    pub(crate) fn new(
        role: QueueRole,
        family_index: u32,
        layout: &UnifiedPipelineLayout,
        pipelines: &ReplayPipelines,
        separate_ds: bool,
    ) -> Result<Self, BridgeError> {
        let tail_ubo_ring = pipelines.create_tail_ubo_ring(Some(layout))?;
        Ok(Self {
            role,
            family_index,
            pool: vk::CommandPool::null(),
            free_cmds: Vec::new(),
            in_flight: VecDeque::new(),
            abandoned_batches: Vec::new(),
            recorder: ReplayRecorder::new(layout.tier()),
            tail_ubo_ring,
            layout_overlay: ImageLayoutOverlay::new(separate_ds),
        })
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

    pub(crate) fn reclaim_retired(
        &mut self,
        scheduler: &SchedulerHandle,
    ) -> Result<usize, BridgeError> {
        let mut reclaimed = 0usize;
        while let Some(front) = self.in_flight.front() {
            let val = front.dispatched_ticket.load(Ordering::Acquire);
            if val == 0 {
                break;
            }
            if val == u64::MAX {
                if let Some(batch) = self.in_flight.pop_front() {
                    self.abandoned_batches.push(AbandonedBatch {
                        _scratch_batch: batch._scratch_batch,
                        _recorded_list: batch._recorded_list,
                    });
                }
                continue;
            }
            let ticket = QueueTicket::new(self.role, val);
            let done = scheduler.wait_ticket(ticket, Duration::ZERO)?;
            if !done {
                break;
            }
            if let Some(batch) = self.in_flight.pop_front() {
                self.free_cmds.push(batch.cmd);
                reclaimed += 1;
            }
        }
        if self.in_flight.is_empty()
            && let Some(ref mut ring) = self.tail_ubo_ring
        {
            ring.reset_epoch();
        }
        Ok(reclaimed)
    }

    pub(crate) fn oldest_in_flight_seq(&self) -> Option<u64> {
        self.in_flight.front().map(|b| b.submit_seq)
    }

    pub(crate) fn remove_unsubmitted_batch(&mut self, device: &VulkanDevice, submit_seq: u64) {
        if let Some(pos) = self.in_flight.iter().position(|b| b.submit_seq == submit_seq)
            && let Some(batch) = self.in_flight.remove(pos)
        {
            self.reset_and_return_unsubmitted(device, batch.cmd);
        }
    }

    pub(crate) fn acquire_cmd(
        &mut self,
        device: &VulkanDevice,
    ) -> Result<vk::CommandBuffer, BridgeError> {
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

    pub(crate) fn reset_and_return_unsubmitted(
        &mut self,
        device: &VulkanDevice,
        cmd: vk::CommandBuffer,
    ) {
        // SAFETY: `cmd` was never submitted to any queue and belongs to `self.pool`.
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

    pub(crate) fn destroy(&mut self, device: &VulkanDevice) {
        self.in_flight.clear();
        self.abandoned_batches.clear();
        self.free_cmds.clear();
        self.layout_overlay.clear();
        self.tail_ubo_ring.take();
        if self.pool != vk::CommandPool::null() {
            // SAFETY: Caller has waited for GPU idle before destroying per-queue command pools.
            unsafe { device.raw().destroy_command_pool(self.pool, None) };
            self.pool = vk::CommandPool::null();
        }
    }
}

impl LiveVulkanSubmitter {
    /// Returns the highest `submit_seq` guaranteed retired across all 5 queue pools (`u64::MAX`
    /// when all queues are completely idle), plus the current `global_submit_seq`.
    pub(crate) fn retire_seq_watermark(&self) -> (u64, u64) {
        let current = self.global_submit_seq.load(Ordering::Acquire);
        let mut oldest: Option<u64> = None;
        for slot in &self.queue_pools {
            let qpool = slot.lock();
            if let Some(seq) = qpool.oldest_in_flight_seq() {
                oldest = Some(oldest.map_or(seq, |cur| cur.min(seq)));
            }
        }
        let completed = oldest.map_or(current, |seq| seq.saturating_sub(1));
        (current, completed)
    }

    /// Pins active `PresentBridge` texture handles before `lookup_present_source` so concurrent
    /// `on_destroy_resource` + `reclaim_retired` cannot destroy an image/view mid-compose.
    pub(crate) fn begin_present_compose(self: &Arc<Self>) -> PresentComposePin {
        let pin_epoch = self.present_retire.lock().begin_pin();
        PresentComposePin {
            submitter: Arc::clone(self),
            pin_epoch,
            finished: false,
        }
    }

    /// Captures the retirement present-epoch barrier for a texture being retired now.
    pub(crate) fn capture_present_retire_epoch(&self) -> u64 {
        self.present_retire.lock().capture_retire_epoch()
    }

    /// Polls pending `PresentComposer` timeline semaphores (non-blocking O(1) GPU counter check)
    /// and returns the highest present epoch guaranteed safe to destroy.
    pub(crate) fn poll_present_retire_epoch(&self) -> u64 {
        let mut st = self.present_retire.lock();
        st.safe_retire_epoch(|sem| {
            // SAFETY: `sem` belongs to `ComposeRing` which outlives `LiveVulkanSubmitter`.
            unsafe { self.device.raw().get_semaphore_counter_value(sem) }.unwrap_or(0)
        })
    }

    /// Captures a GPU-side timeline semaphore wait point `(VkSemaphore, value)` strictly ordered
    /// after all preceding `Direct`, `AsyncCompute`, and `AsyncCopy` submissions without calling
    /// `scheduler.wait_idle()`.
    ///
    /// Allocates `chain_val` strictly under the `Direct` physical queue's `exec_lock` so timeline
    /// signal values are guaranteed monotonically increasing in exact submission order
    /// (`VUID-vkQueueSubmit2-value-03280`) and propagates any `vkQueueSubmit2` error.
    pub(crate) fn capture_direct_chain_wait(
        &self,
        timeout: Duration,
    ) -> Result<(vk::Semaphore, u64), BridgeError> {
        if self.destroyed.load(Ordering::Acquire) {
            return Err(BridgeError::DeviceLost(
                "LiveVulkanSubmitter shut down".into(),
            ));
        }
        let _ = self.reclaim_retired();

        let chain_sem = *self.direct_chain_timeline.lock();
        if chain_sem == vk::Semaphore::null() {
            return Err(BridgeError::DeviceLost(
                "direct_chain_timeline already destroyed".into(),
            ));
        }

        let mut cross_waits = WaitSet::new();
        for role in [QueueRole::AsyncCompute, QueueRole::AsyncCopy] {
            let val = self.latest_dispatched[queue_role_index(role)].load(Ordering::Acquire);
            if val > 0 {
                cross_waits.add_all_commands(QueueTicket::new(role, val));
            }
        }

        let next_val = Arc::clone(&self.next_chain_val);
        let dev = Arc::clone(&self.device);
        let gate = Arc::clone(&self.submit_gate);
        let submit_result: Arc<Mutex<Option<Result<u64, vk::Result>>>> =
            Arc::new(Mutex::new(None));
        let res_cell = Arc::clone(&submit_result);

        let mut work = SubmitWork::new();
        work.extra_waits = cross_waits;
        work.on_dispatched = Some(Box::new(move |_ticket, _, _| {
            let _gate_guard = gate.enter_submit();
            let direct_q = &dev.queues().direct;
            let res = direct_q.with_exec_lock(|vk_q| {
                // Allocated strictly inside Direct `exec_lock` so timeline signal values are
                // monotonically increasing across concurrent callers (`VUID-vkQueueSubmit2-value-03280`).
                let val = next_val.fetch_add(1, Ordering::AcqRel);
                let signal_infos = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(chain_sem)
                    .value(val)
                    .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
                let submit_info =
                    vk::SubmitInfo2::default().signal_semaphore_infos(&signal_infos);
                // SAFETY: Runs on the `Direct` physical queue owner thread immediately after the
                // preceding `vkQueueSubmit2` under `SubmitGate -> exec_lock`; `chain_sem` remains
                // alive until `drain_and_destroy_pools()` waits device idle.
                unsafe {
                    dev.raw()
                        .queue_submit2(vk_q, &[submit_info], vk::Fence::null())
                }
                .map(|()| val)
            });
            *res_cell.lock() = Some(res);
        }));

        // SAFETY: `work` contains zero raw command buffers; `on_dispatched` stores `submit_result`
        // strictly before `receipt.wait_timeout` returns `Some(_)`.
        let receipt = unsafe { self.scheduler.submit(QueueRole::Direct, work)? };
        match receipt.wait_timeout(timeout)? {
            Some(_) => match submit_result.lock().take() {
                Some(Ok(val)) => Ok((chain_sem, val)),
                Some(Err(vk_err)) => Err(map_vk_err("vkQueueSubmit2(direct_chain)", vk_err)),
                None => Err(BridgeError::DeviceLost(
                    "direct chain signal callback did not execute".into(),
                )),
            },
            None => {
                let sched_stats = self.scheduler.stats().ok();
                tracing::warn!(
                    replayed_segments = self.total_replayed_segments(),
                    direct_latest = self.latest_dispatched[queue_role_index(QueueRole::Direct)]
                        .load(Ordering::Relaxed),
                    compute_latest = self.latest_dispatched[queue_role_index(QueueRole::AsyncCompute)]
                        .load(Ordering::Relaxed),
                    copy_latest = self.latest_dispatched[queue_role_index(QueueRole::AsyncCopy)]
                        .load(Ordering::Relaxed),
                    ?sched_stats,
                    "capture_direct_chain_wait timed out"
                );
                Err(BridgeError::InvalidArgument(
                    "direct queue dispatch timed out before PresentComposer".into(),
                ))
            }
        }
    }
}

impl CommandReplayHook for LiveVulkanSubmitter {
    fn submit_recorded_list(
        &self,
        role: QueueRole,
        list: Arc<RecordedCommandList>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError> {
        self.submit_recorded_list_on_lane(role, vk_scheduler::LogicalQueueId::DEFAULT, list, snapshot)
    }

    fn submit_recorded_list_on_lane(
        &self,
        role: QueueRole,
        logical_queue_id: vk_scheduler::LogicalQueueId,
        list: Arc<RecordedCommandList>,
        snapshot: Option<SubmissionSnapshot>,
    ) -> Result<Vec<SubmissionReceipt>, SchedulerError> {
        self.enqueue_recorded_list_on_lane(
            role,
            logical_queue_id,
            list,
            WaitSet::new(),
            &[],
            snapshot,
        )
        .map_err(|err| {
            tracing::warn!(?role, ?logical_queue_id, error = %err, "LiveVulkanSubmitter::submit_recorded_list failed");
            match err {
                BridgeError::Scheduler(s) => s,
                BridgeError::DeviceLost(msg) => SchedulerError::device_lost(msg, None),
                other => SchedulerError::InvalidArgument(other.to_string()),
            }
        })
    }

    fn query_clock_calibration(&self) -> Option<(u64, u64)> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        self.device
            .query_calibrated_timestamps()
            .ok()
            .flatten()
            .map(|sample| (sample.gpu_timestamp, sample.host_timestamp))
    }
}

impl ResourceCreationHook for LiveVulkanSubmitter {
    fn on_create_resource(
        &self,
        id: ResourceId,
        desc: &D3d12ResourceDesc,
        _heap_properties: &D3d12HeapProperties,
        _heap_flags: u32,
        gpu_va: GpuVa,
        size_bytes: u64,
        _placed_on_heap: bool,
    ) -> Option<LiveResourceResult> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        if desc.dimension == 1 {
            // If this placed buffer lives on live `AddressSpace` XMem inside the sparse arena,
            // let the unified `LiveSparseBridge` back `gpu_va` directly without shadow duplication.
            if _placed_on_heap && self.is_live_sparse_xmem_va(gpu_va.0) {
                return None;
            }
            // Buffer resource: sub-allocate host-visible BDA buffer from `VulkanSubAllocator`.
            let usage = vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            let required =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let buf = match OwnedBdaBuffer::new_suballocated(
                Arc::clone(&self.device),
                &self.suballoc,
                size_bytes.max(16),
                usage,
                required,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                true,
            ) {
                Ok(b) => b,
                Err(err) => {
                    tracing::warn!(
                        resource_id = id.0,
                        size_bytes,
                        error = %err,
                        "ResourceCreationHook failed to sub-allocate Vulkan buffer"
                    );
                    return None;
                }
            };
            let bda = buf.device_address();
            let mapped_ptr = buf.mapped_ptr().map(|p| p as usize);
            let shader_va = if _placed_on_heap && !gpu_va.is_null() {
                gpu_va.0
            } else {
                self.shader_va_for_bda(bda)
            };
            let binding = vk_replay::ReplayBufferBinding {
                buffer: buf.raw(),
                offset: 0,
                size: buf.size(),
                device_address: bda,
                guest_va: GpuVa(shader_va),
            };
            let prev = {
                let mut owned = self.owned_buffers.write();
                if self.destroyed.load(Ordering::Acquire) {
                    return None;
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
            return Some(LiveResourceResult {
                device_address: Some(shader_va),
                mapped_ptr,
            });
        }

        // Texture resource (1D / 2D / 3D): sub-allocate optimal Vulkan image + view.
        let tex = match OwnedGpuImage::from_d3d12_desc(
            Arc::clone(&self.device),
            &self.suballoc,
            desc,
        ) {
            Ok(t) => t,
            Err(err) => {
                tracing::debug!(
                    resource_id = id.0,
                    dimension = desc.dimension,
                    format = desc.format,
                    error = %err,
                    "ResourceCreationHook skipped unsupported texture format/dimension"
                );
                return None;
            }
        };
        let binding = tex.replay_binding();
        let view = tex.replay_view(id);
        let supports_transfer_dst = tex.supports_transfer_dst();
        let supports_sampled = tex.supports_sampled();
        let prev = {
            let mut owned = self.owned_textures.write();
            if self.destroyed.load(Ordering::Acquire) {
                return None;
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
        if !gpu_va.is_null() {
            self.texture_va_to_id.write().insert(gpu_va.0, id);
            self.cpu_tex_sync.register_texture(
                id,
                desc,
                gpu_va,
                binding.image,
                binding.aspects,
                binding.mip_levels,
                binding.array_layers,
                supports_transfer_dst,
                supports_sampled,
            );
        }
        if let Some(prev) = prev {
            self.retired_textures.lock().push_back((seq, pe, prev));
        }
        Some(LiveResourceResult::default())
    }

    fn on_destroy_resource(&self, id: ResourceId) {
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        self.texture_va_to_id.write().retain(|_, v| *v != id);
        self.cpu_tex_sync.unregister_texture(id);
        // Remove from `owned_*` BEFORE capturing `pe`, and purge from `ReplayResourceTable`
        // + snapshot `global_submit_seq` under the SAME `resources.write()` lock that
        // `enqueue_recorded_segment` holds across replay+bump so neither `PresentBridge` nor
        // any concurrent recorder can observe `id` after retirement snapshots.
        let buf = self.owned_buffers.write().remove(&id);
        let tex = self.owned_textures.write().remove(&id);
        let pe = self.capture_present_retire_epoch();
        let seq = {
            let mut res = self.resources.write();
            res.remove_resource(id);
            self.global_submit_seq.load(Ordering::Acquire)
        };
        if let Some(buf) = buf {
            self.retired_buffers.lock().push_back((seq, buf));
        }
        if let Some(tex) = tex {
            self.retired_textures.lock().push_back((seq, pe, tex));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn overlapping_present_composers_never_prematurely_reclaim_retired_texture() {
        let mut st = PresentRetireState::default();
        let sem1 = vk::Semaphore::from_raw(0x101);
        let sem2 = vk::Semaphore::from_raw(0x202);

        // Two overlapping PresentX composers both active before either submits.
        let pin1 = st.begin_pin();
        let pin2 = st.begin_pin();
        assert_eq!((pin1, pin2), (1, 2));

        // Texture owned by Composer 2 is retired while Composer 2 is still recording.
        let tex2_retire_epoch = st.capture_retire_epoch();
        assert_eq!(tex2_retire_epoch, 2);

        // Composer 1 submits and its GPU timeline retires BEFORE Composer 2 finishes.
        st.finish_pin(pin1, sem1, 1);
        let safe_while_c2_active = st.safe_retire_epoch(|s| if s == sem1 { 1 } else { 0 });
        assert!(
            tex2_retire_epoch > safe_while_c2_active,
            "tex2 (epoch {tex2_retire_epoch}) must stay pinned while Composer 2 is active (safe={safe_while_c2_active})"
        );

        // Composer 2 submits, still executing on GPU (counter=0 < val=1).
        st.finish_pin(pin2, sem2, 1);
        let safe_while_c2_gpu = st.safe_retire_epoch(|s| if s == sem1 { 1 } else { 0 });
        assert!(
            tex2_retire_epoch > safe_while_c2_gpu,
            "tex2 (epoch {tex2_retire_epoch}) must stay pinned while Composer 2 is in flight on GPU (safe={safe_while_c2_gpu})"
        );

        // Once Composer 2's timeline completes on GPU, tex2 becomes safe to reclaim.
        let safe_after_c2_done = st.safe_retire_epoch(|_| 1);
        assert!(tex2_retire_epoch <= safe_after_c2_done);

        // Aborted pin cleans up without leaking.
        let pin3 = st.begin_pin();
        let tex3_epoch = st.capture_retire_epoch();
        assert!(tex3_epoch > st.safe_retire_epoch(|_| 1));
        st.abort_pin(pin3);
        assert!(tex3_epoch <= st.safe_retire_epoch(|_| 1));
    }
}

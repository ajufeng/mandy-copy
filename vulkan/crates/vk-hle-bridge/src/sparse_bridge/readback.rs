//! GPU-to-CPU writeback queue (`GpuWriteBackQueue`, `MEM-03`):
//!
//! Tracks writable guest VA ranges touched by `writes_buffer: true` shaders, GPU copies,
//! UAV clears, `WriteValue32/64`, or explicit registration; copies GPU-modified bytes into the
//! non-sparse cached sysram `ReadbackRing` (`vkCmdCopyBuffer` + `TRANSFER_WRITE -> HOST_READ`);
//! and merges retired GPU bytes back into guest `AddressSpace` RAM via CPU-wins conflict merge
//! (`AddressSpace::merge_gpu_readback_cpu_wins`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use vk_backend::{QueueRole, VulkanDevice};
use vk_cmd_ir::{Command, PipelineId, RecordedCommandList, Segment, ValueSize};
use vk_memory::{AddressSpace, FrameHandle, MappingLease, PAGE_SIZE, align_down_page};
use vk_scheduler::{QueueTicket, SchedulerHandle};

use crate::error::BridgeError;
use crate::sparse_bridge::arena::LiveSparseArena;
use crate::sparse_bridge::backing_pool::LiveBackingPool;
use crate::sparse_bridge::uploads::role_consumer_stage_access;

/// Origin of a writable guest VA range tracked by [`GpuWriteBackQueue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WriteBackSource {
    /// Shader pipeline declared `writes_uav_or_bda == true`.
    ShaderBufferWrite,
    /// GPU `CopyBufferRegion` or `CopyMemory` destination.
    GpuCopy,
    /// GPU `ClearUavUint` / `ClearUavFloat` target.
    UavClear,
    /// In-stream GPU `WriteValue32` / `WriteValue64`.
    WriteValue,
    /// Explicitly registered writable guest range (e.g. test or HLE buffer).
    Explicit,
}

/// One guest virtual address range eligible for GPU-to-CPU readback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteBackRange {
    pub guest_va: u64,
    pub len: u64,
    pub source: WriteBackSource,
}

/// One scheduled GPU readback copy awaiting submission retirement before CPU-wins merge.
pub struct PendingReadback {
    pub role: QueueRole,
    pub ticket_value: Arc<AtomicU64>,
    pub lease: MappingLease,
    pub page_offset: usize,
    pub readback_ring_offset: u64,
    pub len: usize,
    pub retire_timeline: u64,
}

/// One ready-to-record `vkCmdCopyBuffer(sparse_chunk -> readback_ring)` copy item.
#[derive(Clone, Copy, Debug)]
pub struct PreparedReadbackCopy {
    pub src_buffer: vk::Buffer,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

/// Completed readback payload extracted from `ReadbackRing` (merged outside bridge lock).
pub struct ReadyReadbackPayload {
    pub lease: MappingLease,
    pub page_offset: usize,
    pub gpu_bytes: Vec<u8>,
    pub retire_timeline: u64,
}

/// Cumulative writeback queue statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WriteBackStats {
    pub ranges_enqueued: u64,
    pub readbacks_scheduled: u64,
    pub readbacks_merged: u64,
    pub stale_leases_skipped: u64,
    pub bytes_merged_to_cpu: u64,
}

/// Tracks writable guest ranges and manages in-flight cached-sysram GPU readbacks.
#[derive(Default)]
pub struct GpuWriteBackQueue {
    /// One-shot pending ranges queued for the next segment submission.
    queued_ranges: Vec<WriteBackRange>,
    /// Persistent registered writable ranges sampled whenever a `writes_buffer` shader executes.
    shader_writable_ranges: Vec<WriteBackRange>,
    /// Readbacks currently executing on the GPU.
    pending: Vec<PendingReadback>,
    pub stats: WriteBackStats,
}

impl GpuWriteBackQueue {
    /// Queues a one-shot guest range `[guest_va, guest_va + len)` for readback at the end of the
    /// next GPU segment submission.
    pub fn enqueue_range(&mut self, guest_va: u64, len: u64, source: WriteBackSource) {
        if guest_va == 0 || len == 0 {
            return;
        }
        self.queued_ranges.push(WriteBackRange {
            guest_va,
            len,
            source,
        });
        self.stats.ranges_enqueued += 1;
    }

    /// Registers a writable guest range that will be read back automatically whenever a
    /// `writes_uav_or_bda == true` shader executes on the GPU.
    pub fn register_shader_writable_range(&mut self, guest_va: u64, len: u64) {
        if guest_va == 0 || len == 0 {
            return;
        }
        if !self
            .shader_writable_ranges
            .iter()
            .any(|r| r.guest_va == guest_va && r.len == len)
        {
            self.shader_writable_ranges.push(WriteBackRange {
                guest_va,
                len,
                source: WriteBackSource::ShaderBufferWrite,
            });
        }
    }

    /// Removes a previously registered persistent shader-writable range.
    pub fn unregister_shader_writable_range(&mut self, guest_va: u64) {
        self.shader_writable_ranges
            .retain(|r| r.guest_va != guest_va);
    }

    /// Inspects `segment` commands and collects all guest VA ranges that need GPU readback
    /// (GPU copies, `WriteValue32/64`, UAV clears, `writes_buffer: true` shaders, and any
    /// explicitly enqueued one-shot ranges).
    pub fn collect_segment_ranges(
        &mut self,
        list: &RecordedCommandList,
        segment: &Segment,
        mut pso_writes_buffer: impl FnMut(PipelineId) -> bool,
    ) -> Vec<WriteBackRange> {
        let mut ranges = std::mem::take(&mut self.queued_ranges);
        let mut cur_gfx_pso: Option<PipelineId> = segment
            .entry_state
            .as_ref()
            .and_then(|s| s.graphics_pipeline);
        let mut cur_cmp_pso: Option<PipelineId> = segment
            .entry_state
            .as_ref()
            .and_then(|s| s.compute_pipeline);
        let mut saw_shader_write = false;

        for cmd in list.segment_commands(segment) {
            match *cmd {
                Command::SetGraphicsPipeline { pso } => cur_gfx_pso = Some(pso),
                Command::SetComputePipeline { pso } => cur_cmp_pso = Some(pso),
                Command::Dispatch { .. } => {
                    if cur_cmp_pso.is_some_and(&mut pso_writes_buffer) {
                        saw_shader_write = true;
                    }
                }
                Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DispatchMesh { .. } => {
                    if cur_gfx_pso.is_some_and(&mut pso_writes_buffer) {
                        saw_shader_write = true;
                    }
                }
                Command::CopyBufferRegion {
                    dst_va, size_bytes, ..
                }
                | Command::CopyMemory {
                    dst_va, size_bytes, ..
                } => {
                    if !dst_va.is_null() && size_bytes > 0 {
                        ranges.push(WriteBackRange {
                            guest_va: dst_va.0,
                            len: size_bytes,
                            source: WriteBackSource::GpuCopy,
                        });
                    }
                }
                Command::WriteValue { va, size, .. } => {
                    if !va.is_null() {
                        let bytes = match size {
                            ValueSize::U32 => 4,
                            ValueSize::U64 => 8,
                        };
                        ranges.push(WriteBackRange {
                            guest_va: va.0,
                            len: bytes,
                            source: WriteBackSource::WriteValue,
                        });
                    }
                }
                Command::ClearUavUint(desc_ref) => {
                    let d = list.arena().get_one(desc_ref);
                    if !d.gpu_descriptor_va.is_null() {
                        ranges.push(WriteBackRange {
                            guest_va: d.gpu_descriptor_va.0,
                            len: 256,
                            source: WriteBackSource::UavClear,
                        });
                    }
                }
                Command::ClearUavFloat(desc_ref) => {
                    let d = list.arena().get_one(desc_ref);
                    if !d.gpu_descriptor_va.is_null() {
                        ranges.push(WriteBackRange {
                            guest_va: d.gpu_descriptor_va.0,
                            len: 256,
                            source: WriteBackSource::UavClear,
                        });
                    }
                }
                _ => {}
            }
        }

        if saw_shader_write {
            ranges.extend_from_slice(&self.shader_writable_ranges);
        }
        ranges
    }

    /// Splits `ranges` on 64 KiB page boundaries and captures valid `MappingLease`s (and installs
    /// mixed-page baselines) from `address_space` **without** holding any bridge lock.
    pub fn capture_leases_for_ranges(
        address_space: &AddressSpace,
        ranges: &[WriteBackRange],
    ) -> Vec<(MappingLease, u32, u32)> {
        let mut out = Vec::new();
        for range in ranges {
            let mut cursor = range.guest_va;
            let end = range.guest_va.saturating_add(range.len);
            while cursor < end {
                let page_va = align_down_page(cursor);
                let page_end = page_va.saturating_add(PAGE_SIZE);
                let chunk_end = end.min(page_end);
                let page_offset = (cursor - page_va) as u32;
                let chunk_len = (chunk_end - cursor) as u32;
                if let Some(lease) = address_space.capture_lease(page_va) {
                    let fh = FrameHandle::new(lease.frame_id, lease.frame_gen);
                    // Ensure a baseline exists WITHOUT clobbering an existing baseline (preserving
                    // any concurrent CPU edits that landed since the last submission snapshot!).
                    let _ = address_space.ensure_mixed_page_baseline(fh);
                    // Avoid duplicate identical page subranges within the same segment.
                    if !out
                        .iter()
                        .any(|&(l, off, len)| l == lease && off == page_offset && len == chunk_len)
                    {
                        out.push((lease, page_offset, chunk_len));
                    }
                }
                cursor = chunk_end;
            }
        }
        out
    }

    /// Plans `ReadbackRing` copies for all captured leases and queues [`PendingReadback`] entries
    /// linked to `dispatched_ticket`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_readback_copies(
        &mut self,
        arena: &LiveSparseArena,
        pool: &mut LiveBackingPool,
        role: QueueRole,
        dispatched_ticket: &Arc<AtomicU64>,
        retire_timeline: u64,
        leases: &[(MappingLease, u32, u32)],
    ) -> Result<(Option<vk::Buffer>, Vec<PreparedReadbackCopy>), BridgeError> {
        if leases.is_empty() {
            return Ok((None, Vec::new()));
        }
        let mut copies = Vec::with_capacity(leases.len());
        let mut rb_buf: Option<vk::Buffer> = None;

        for &(lease, page_offset, len) in leases {
            let fh = FrameHandle::new(lease.frame_id, lease.frame_gen);
            let Some(&slot) = pool.frame_slots.get(&fh) else {
                continue;
            };
            let Some((src_buffer, tr, _)) = arena.translate(lease.va) else {
                continue;
            };
            let plan = match pool.strategy.plan_readback(
                lease,
                slot,
                page_offset,
                len,
                retire_timeline,
            ) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let ring = pool.ensure_readback_ring()?;
            rb_buf = Some(ring.buffer);
            copies.push(PreparedReadbackCopy {
                src_buffer,
                src_offset: tr.buffer_offset + u64::from(plan.src_offset),
                dst_offset: plan.readback_ring_offset,
                size: u64::from(plan.len),
            });
            self.pending.push(PendingReadback {
                role,
                ticket_value: Arc::clone(dispatched_ticket),
                lease: plan.lease,
                page_offset: plan.src_offset as usize,
                readback_ring_offset: plan.readback_ring_offset,
                len: plan.len as usize,
                retire_timeline,
            });
            self.stats.readbacks_scheduled += 1;
        }
        Ok((rb_buf, copies))
    }

    /// Extracts bytes from `ReadbackRing` for every pending readback whose GPU ticket has retired.
    pub fn drain_ready_payloads(
        &mut self,
        device: &VulkanDevice,
        scheduler: &SchedulerHandle,
        pool: &LiveBackingPool,
    ) -> Result<(Vec<ReadyReadbackPayload>, u64), BridgeError> {
        if self.pending.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let mut ready = Vec::new();
        let mut max_retired_timeline = 0u64;
        let mut still_pending = Vec::with_capacity(self.pending.len());
        let pending = std::mem::take(&mut self.pending);

        for item in pending {
            let val = item.ticket_value.load(Ordering::Acquire);
            if val == 0 {
                still_pending.push(item);
                continue;
            }
            let ticket = QueueTicket::new(item.role, val);
            let done = scheduler
                .wait_ticket(ticket, Duration::ZERO)
                .unwrap_or(false);
            if !done {
                still_pending.push(item);
                continue;
            }
            if let Some(ref ring) = pool.readback_ring {
                let gpu_bytes = ring.read(device, item.readback_ring_offset, item.len)?;
                max_retired_timeline = max_retired_timeline.max(item.retire_timeline);
                ready.push(ReadyReadbackPayload {
                    lease: item.lease,
                    page_offset: item.page_offset,
                    gpu_bytes,
                    retire_timeline: item.retire_timeline,
                });
            }
        }
        self.pending = still_pending;
        Ok((ready, max_retired_timeline))
    }

    /// Returns the number of readbacks still executing on the GPU.
    #[inline]
    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    /// Returns the lowest `retire_timeline` among still-pending (un-drained) readbacks, if any.
    #[inline]
    pub fn min_pending_timeline(&self) -> Option<u64> {
        self.pending.iter().map(|p| p.retire_timeline).min()
    }

    /// Drops any pending readback entries belonging to an aborted (unsubmitted) `bridge_timeline`.
    pub fn abort_timeline(&mut self, bridge_timeline: u64) {
        self.pending.retain(|p| p.retire_timeline != bridge_timeline);
    }
}

/// Records all GPU-to-CPU `ReadbackRing` copies at the end of a segment `VkCommandBuffer`,
/// bracketed by role-gated `producer -> COPY/TRANSFER_READ` and `COPY/TRANSFER_WRITE -> HOST_READ`
/// `sync2` barriers.
///
/// # Safety
/// `cmd` must be a valid primary `VkCommandBuffer` in recording state on `queue_role`'s family,
/// strictly outside any render pass instance.
pub unsafe fn record_readback_copies(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    queue_role: QueueRole,
    readback_buffer: Option<vk::Buffer>,
    copies: &[PreparedReadbackCopy],
) {
    let Some(dst_buf) = readback_buffer else {
        return;
    };
    if copies.is_empty() {
        return;
    }
    let (producer_stage, _) = role_consumer_stage_access(queue_role);
    let pre = [vk::MemoryBarrier2::default()
        .src_stage_mask(producer_stage)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
    let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);
    // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
    unsafe { device.raw().cmd_pipeline_barrier2(cmd, &pre_dep) };

    for copy in copies {
        let region = [vk::BufferCopy::default()
            .src_offset(copy.src_offset)
            .dst_offset(copy.dst_offset)
            .size(copy.size)];
        // SAFETY: Both sparse chunk (`TRANSFER_SRC`) and `ReadbackRing` (`TRANSFER_DST`) are valid.
        unsafe {
            device
                .raw()
                .cmd_copy_buffer(cmd, copy.src_buffer, dst_buf, &region);
        }
    }

    let post = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)];
    let post_dep = vk::DependencyInfo::default().memory_barriers(&post);
    // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
    unsafe { device.raw().cmd_pipeline_barrier2(cmd, &post_dep) };
}

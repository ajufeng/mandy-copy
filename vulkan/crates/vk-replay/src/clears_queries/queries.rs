//! Live Xbox GPU queries (`Occlusion`, `BinaryOcclusion`, `PipelineStatistics` 88-byte
//! struct via `statistics_sum.comp`, and `Timestamp`).

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{ActiveQuery, QueryHeapId, QueryKind, ResolveQueryDesc};

use crate::error::{ReplayError, VkResultCtx};
use crate::gpu_alloc::{ScratchBatch, as_bytes};
use crate::rendering::RenderingScope;
use crate::resources::{ReplayQueryPool, ReplayResourceTable};

use super::ClearQueryEngine;

/// Exact byte size of `D3D12_QUERY_DATA_PIPELINE_STATISTICS` (11 × `u64`).
pub const PIPELINE_STATISTICS_STRUCT_BYTES: u64 = 88;
/// Number of 64-bit counters in `D3D12_QUERY_DATA_PIPELINE_STATISTICS`.
pub const PIPELINE_STATISTICS_COUNTER_COUNT: u32 = 11;

/// Owned Vulkan query pool for `Occlusion`, `BinaryOcclusion`, `Timestamp`, or `PipelineStatistics`.
pub struct OwnedQueryPool {
    device: Arc<VulkanDevice>,
    pool: vk::QueryPool,
    kind: QueryKind,
    count: u32,
}

impl OwnedQueryPool {
    /// Creates a Vulkan query pool for `kind` with `count` slots (resets all slots on host when
    /// `hostQueryReset` is enabled).
    pub fn new(
        device: Arc<VulkanDevice>,
        kind: QueryKind,
        count: u32,
    ) -> Result<Self, ReplayError> {
        let count = count.max(1);
        let raw = device.raw();
        let (query_type, stats_flags) = match kind {
            QueryKind::Occlusion | QueryKind::BinaryOcclusion => {
                (vk::QueryType::OCCLUSION, vk::QueryPipelineStatisticFlags::empty())
            }
            QueryKind::Timestamp => {
                (vk::QueryType::TIMESTAMP, vk::QueryPipelineStatisticFlags::empty())
            }
            QueryKind::PipelineStatistics => {
                // Standard 11-bit D3D12 pipeline statistics mask matching Vulkan bit order.
                let mask = vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_VERTICES
                    | vk::QueryPipelineStatisticFlags::INPUT_ASSEMBLY_PRIMITIVES
                    | vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS
                    | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_INVOCATIONS
                    | vk::QueryPipelineStatisticFlags::GEOMETRY_SHADER_PRIMITIVES
                    | vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS
                    | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES
                    | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS
                    | vk::QueryPipelineStatisticFlags::TESSELLATION_CONTROL_SHADER_PATCHES
                    | vk::QueryPipelineStatisticFlags::TESSELLATION_EVALUATION_SHADER_INVOCATIONS
                    | vk::QueryPipelineStatisticFlags::COMPUTE_SHADER_INVOCATIONS;
                (vk::QueryType::PIPELINE_STATISTICS, mask)
            }
        };
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(count)
            .pipeline_statistics(stats_flags);
        // SAFETY: `ci` specifies valid query type and count for `device`.
        let pool = unsafe { raw.create_query_pool(&ci, None).vk_ctx("vkCreateQueryPool")? };
        if device.caps().host_query_reset {
            // SAFETY: `hostQueryReset` is enabled on `device`.
            unsafe { raw.reset_query_pool(pool, 0, count) };
        }
        Ok(Self {
            device,
            pool,
            kind,
            count,
        })
    }

    #[inline]
    pub fn raw(&self) -> vk::QueryPool {
        self.pool
    }

    #[inline]
    pub fn as_replay_pool(&self) -> ReplayQueryPool {
        ReplayQueryPool {
            pool: self.pool,
            kind: self.kind,
            count: self.count,
        }
    }
}

impl Drop for OwnedQueryPool {
    fn drop(&mut self) {
        // SAFETY: `self.pool` belongs to `self.device`.
        unsafe { self.device.raw().destroy_query_pool(self.pool, None) };
    }
}


#[derive(Clone, Copy)]
#[repr(C)]
struct StatisticsSumPush {
    total: u64,
    segments: u64,
    count: u32,
    flags: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct BinaryOcclusionPush {
    src: u64,
    dst: u64,
    count: u32,
    reserved: u32,
}


impl ClearQueryEngine {
    /// Records `BeginQuery` (`Occlusion`, `BinaryOcclusion`, `PipelineStatistics`; `Timestamp` is
    /// a no-op on begin per D3D12).
    ///
    /// # Safety
    /// `cmd` must be recording.
    pub unsafe fn record_begin_query(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        rendering: &mut RenderingScope,
        heap: QueryHeapId,
        kind: QueryKind,
        index: u32,
    ) -> Result<(), ReplayError> {
        if kind == QueryKind::Timestamp {
            return Ok(());
        }
        let qp = resources
            .query_pool(heap)
            .ok_or(ReplayError::MissingQueryHeap(heap))?;
        let raw = self.device.raw();
        let key = (heap, index);
        let (was_dirty, needs_reset) = {
            let track = self.query_tracking.lock();
            let dirty = track.dirty.contains(&key);
            let reset =
                dirty || (!self.device.caps().host_query_reset && !track.initialized.contains(&key));
            (dirty, reset)
        };
        if needs_reset || !rendering.is_active() {
            if rendering.is_active() {
                // `VUID-vkCmdResetQueryPool-renderpass`: resetting a dirty query slot must occur
                // outside dynamic rendering; suspend cleanly so the next draw resumes with LOAD.
                // SAFETY: Caller guarantees `cmd` is recording.
                unsafe { rendering.suspend(&self.device, cmd, resources) };
            }
            if was_dirty {
                // Ensure any earlier `vkCmdCopyQueryPoolResults` reading this slot has finished.
                let sync = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::NONE)];
                let dep = vk::DependencyInfo::default().memory_barriers(&sync);
                // SAFETY: `cmd` is recording outside dynamic rendering.
                unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
            }
            // SAFETY: Resetting a query slot is legal outside dynamic rendering.
            unsafe { raw.cmd_reset_query_pool(cmd, qp.pool, index, 1) };
            let mut track = self.query_tracking.lock();
            track.dirty.remove(&key);
            track.initialized.insert(key);
        }
        // SAFETY: `qp.pool` is live, reset, and `index < qp.count`.
        unsafe { raw.cmd_begin_query(cmd, qp.pool, index, vk::QueryControlFlags::empty()) };
        self.query_tracking.lock().dirty.insert(key);
        let q = ActiveQuery { heap, kind, index };
        if rendering.is_active() {
            rendering.track_query_begin(q);
        } else {
            rendering.track_outside_query_begin(q);
        }
        Ok(())
    }

    /// Records `EndQuery` (`Timestamp` emits `vkCmdWriteTimestamp2`; others emit `vkCmdEndQuery`).
    ///
    /// # Safety
    /// `cmd` must be recording.
    pub unsafe fn record_end_query(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        rendering: &mut RenderingScope,
        heap: QueryHeapId,
        kind: QueryKind,
        index: u32,
    ) -> Result<(), ReplayError> {
        let qp = resources
            .query_pool(heap)
            .ok_or(ReplayError::MissingQueryHeap(heap))?;
        let raw = self.device.raw();
        if kind == QueryKind::Timestamp {
            let key = (heap, index);
            let (was_dirty, needs_reset) = {
                let track = self.query_tracking.lock();
                let dirty = track.dirty.contains(&key);
                let reset = dirty
                    || (!self.device.caps().host_query_reset && !track.initialized.contains(&key));
                (dirty, reset)
            };
            if needs_reset || !rendering.is_active() {
                if rendering.is_active() {
                    // SAFETY: Caller guarantees `cmd` is recording.
                    unsafe { rendering.suspend(&self.device, cmd, resources) };
                }
                if was_dirty {
                    let sync = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COPY)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::NONE)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&sync);
                    // SAFETY: Outside dynamic rendering.
                    unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
                }
                // SAFETY: Outside dynamic rendering.
                unsafe { raw.cmd_reset_query_pool(cmd, qp.pool, index, 1) };
                let mut track = self.query_tracking.lock();
                track.dirty.remove(&key);
                track.initialized.insert(key);
            }
            // SAFETY: `vkCmdWriteTimestamp2` is valid both inside and outside dynamic rendering.
            unsafe {
                raw.cmd_write_timestamp2(
                    cmd,
                    vk::PipelineStageFlags2::BOTTOM_OF_PIPE,
                    qp.pool,
                    index,
                );
            }
            self.query_tracking.lock().dirty.insert(key);
            return Ok(());
        }
        let q = ActiveQuery { heap, kind, index };
        // If this query was already closed during a rendering-scope suspend, don't double-end it.
        if rendering.suspended_queries().contains(&q) {
            rendering.track_query_end(q);
            return Ok(());
        }
        // `VUID-vkCmdEndQuery-None-07007`: a query begun outside dynamic rendering MUST also end
        // outside dynamic rendering, so suspend the active rendering scope cleanly first.
        if rendering.is_active() && rendering.is_outside_query(q) {
            // SAFETY: Caller guarantees `cmd` is recording.
            unsafe { rendering.suspend(&self.device, cmd, resources) };
        }
        // SAFETY: Matching `BeginQuery` was recorded on `qp.pool` at `index` in matching RP scope.
        unsafe { raw.cmd_end_query(cmd, qp.pool, index) };
        rendering.track_query_end(q);
        Ok(())
    }

    /// Records `ResolveQueryData` strictly outside dynamic rendering.
    ///
    /// - `Occlusion` & `Timestamp`: `vkCmdCopyQueryPoolResults(WAIT | 64_BIT)` directly into `dst_va`
    ///   (bouncing through scratch if `dst_off` is not 8-byte aligned).
    /// - `BinaryOcclusion`: copies 64-bit counts into scratch then dispatches
    ///   `binary_occlusion.comp` (`val != 0 ? 1 : 0`) into `dst_va`.
    /// - `PipelineStatistics`: copies `desc.count` independent 88-byte
    ///   `D3D12_QUERY_DATA_PIPELINE_STATISTICS` records (stride 88) into `dst_va` (bouncing
    ///   through scratch if `dst_off` is not 8-byte aligned). Use [`Self::dispatch_statistics_sum`]
    ///   to combine split sub-pass segments of a single query.
    ///
    /// Returns `Ok(true)` if an internal compute pipeline was dispatched.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering.
    pub unsafe fn record_resolve_query_data(
        &self,
        cmd: vk::CommandBuffer,
        resources: &ReplayResourceTable,
        scratch_batch: &mut ScratchBatch,
        desc: &ResolveQueryDesc,
    ) -> Result<bool, ReplayError> {
        if desc.count == 0 {
            return Ok(false);
        }
        let qp = resources
            .query_pool(desc.heap)
            .ok_or(ReplayError::MissingQueryHeap(desc.heap))?;
        let max_dst_bytes = u64::from(desc.count).saturating_mul(8).max(1);
        let (dst_buf, dst_off, dst_bda, _) = resources
            .resolve_va_bounded(desc.dst_va, max_dst_bytes)
            .ok_or(ReplayError::UnresolvableVa(desc.dst_va))?;
        let raw = self.device.raw();
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;

        match desc.kind {
            QueryKind::Occlusion | QueryKind::Timestamp => {
                // SAFETY: `cmd` is outside dynamic rendering.
                unsafe {
                    copy_query_results_aligned(
                        raw,
                        cmd,
                        qp.pool,
                        desc.start_index,
                        desc.count,
                        dst_buf,
                        dst_off,
                        8,
                        flags,
                        scratch_batch,
                    )?;
                }
                Ok(false)
            }
            QueryKind::BinaryOcclusion => {
                let raw_slice = scratch_batch.alloc(u64::from(desc.count) * 8, 16)?;
                let pre = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)];
                let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);
                let push = BinaryOcclusionPush {
                    src: raw_slice.device_address,
                    dst: dst_bda,
                    count: desc.count,
                    reserved: 0,
                };
                let post = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                let post_dep = vk::DependencyInfo::default().memory_barriers(&post);
                // SAFETY: `cmd` is outside dynamic rendering.
                unsafe {
                    raw.cmd_copy_query_pool_results(
                        cmd,
                        qp.pool,
                        desc.start_index,
                        desc.count,
                        raw_slice.buffer,
                        raw_slice.offset,
                        8,
                        flags,
                    );
                    raw.cmd_pipeline_barrier2(cmd, &pre_dep);
                    self.binary_occ_pipeline
                        .dispatch(cmd, as_bytes(&push), desc.count.div_ceil(64), 1, 1);
                    raw.cmd_pipeline_barrier2(cmd, &post_dep);
                }
                Ok(true)
            }
            QueryKind::PipelineStatistics => {
                // Copy `desc.count` distinct 88-byte `D3D12_QUERY_DATA_PIPELINE_STATISTICS` records
                // directly into `dst_buf + dst_off` (one 88-byte record per resolved query).
                // SAFETY: `cmd` is outside dynamic rendering.
                unsafe {
                    copy_query_results_aligned(
                        raw,
                        cmd,
                        qp.pool,
                        desc.start_index,
                        desc.count,
                        dst_buf,
                        dst_off,
                        PIPELINE_STATISTICS_STRUCT_BYTES,
                        flags,
                        scratch_batch,
                    )?;
                }
                Ok(false)
            }
        }
    }

    /// Dispatches `statistics_sum.comp` directly to sum `segment_count` 88-byte pipeline-statistics
    /// records at `segments_bda` into the 88-byte `D3D12_QUERY_DATA_PIPELINE_STATISTICS` struct
    /// at `total_bda`.
    ///
    /// # Safety
    /// `cmd` must be recording **outside** dynamic rendering.
    pub unsafe fn dispatch_statistics_sum(
        &self,
        cmd: vk::CommandBuffer,
        total_bda: u64,
        segments_bda: u64,
        segment_count: u32,
        mesh_mode: bool,
        overwrite: bool,
    ) {
        let raw = self.device.raw();
        let pre = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre);
        let push = StatisticsSumPush {
            total: total_bda,
            segments: segments_bda,
            count: segment_count,
            flags: u32::from(mesh_mode) | (u32::from(overwrite) << 1),
        };
        let post = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
        let post_dep = vk::DependencyInfo::default().memory_barriers(&post);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &pre_dep);
            self.stats_sum_pipeline.dispatch(cmd, as_bytes(&push), 1, 1, 1);
            raw.cmd_pipeline_barrier2(cmd, &post_dep);
        }
    }
}

/// Copies `count` 64-bit query records (each `stride` bytes) from `pool` into `dst_buf + dst_off`,
/// bouncing through an aligned `scratch_batch` allocation whenever `dst_off` is not 8-byte aligned
/// (`VUID-vkCmdCopyQueryPoolResults-flags-00823`).
#[allow(clippy::too_many_arguments)]
unsafe fn copy_query_results_aligned(
    raw: &ash::Device,
    cmd: vk::CommandBuffer,
    pool: vk::QueryPool,
    start_index: u32,
    count: u32,
    dst_buf: vk::Buffer,
    dst_off: u64,
    stride: u64,
    flags: vk::QueryResultFlags,
    scratch_batch: &mut ScratchBatch,
) -> Result<(), ReplayError> {
    if dst_off.is_multiple_of(8) {
        // SAFETY: `cmd` is outside dynamic rendering and `dst_off` is 8-byte aligned.
        unsafe {
            raw.cmd_copy_query_pool_results(
                cmd,
                pool,
                start_index,
                count,
                dst_buf,
                dst_off,
                stride,
                flags,
            );
        }
    } else {
        let total_bytes = u64::from(count).saturating_mul(stride);
        let bounce = scratch_batch.alloc(total_bytes, 16)?;
        let mid = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let mid_dep = vk::DependencyInfo::default().memory_barriers(&mid);
        let region = [vk::BufferCopy::default()
            .src_offset(bounce.offset)
            .dst_offset(dst_off)
            .size(total_bytes)];
        // SAFETY: `bounce` is 16-byte aligned and disjoint from `dst_buf`; `cmd` is outside RP.
        unsafe {
            raw.cmd_copy_query_pool_results(
                cmd,
                pool,
                start_index,
                count,
                bounce.buffer,
                bounce.offset,
                stride,
                flags,
            );
            raw.cmd_pipeline_barrier2(cmd, &mid_dep);
            raw.cmd_copy_buffer(cmd, bounce.buffer, dst_buf, &region);
        }
    }
    Ok(())
}


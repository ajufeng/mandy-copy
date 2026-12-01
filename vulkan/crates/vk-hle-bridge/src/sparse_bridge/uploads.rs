//! `SnapshotDelta` sparse arena uploads & dual-home filtered descriptor-heap patching (`MEM-02`).
//!
//! Translates `AddressSpace` 256 B piece deltas into:
//! - Direct zero-copy host writes into mapped `RebarHostSparse` 32 MiB units (when uncontended), or
//! - Staged `StagingRing -> vkCmdCopyBuffer` copies with queue-role-gated `sync2` WAR+WAW and
//!   `TRANSFER_WRITE -> SHADER_READ / ALL_COMMANDS` barriers (on `DeviceLocalStagedSparse` or
//!   in-flight GPU conflicts).
//!
//! Simultaneously mirrors raw guest descriptor-heap mutations through
//! [`vk_backend::DescriptorFilterEngine`], resolving valid GFX10 `T#` slots to bindless Set 0
//! `dword 6` tags strictly inside the `< 4 GiB` filtered alias + 64 MiB unbound guard tail.

use ash::vk;
use rustc_hash::FxHashSet;
use vk_backend::{DescriptorFilterEngine, QueueRole, VulkanDevice};
use vk_memory::{
    AddressSpace, DescriptorPatchPlan, FrameHandle, PAGE_SIZE, PhysFrameId, SnapshotDelta,
    UploadPlan,
};

use crate::error::BridgeError;
use crate::sparse_bridge::arena::LiveSparseArena;
use crate::sparse_bridge::backing_pool::{LiveBackingPool, LiveRingBuffer};

/// One staged `vkCmdCopyBuffer` upload from `StagingRing` (or a transient overflow staging
/// buffer when a burst exceeds ring headroom) into a sparse arena chunk.
#[derive(Clone, Copy, Debug)]
pub struct PreparedStagedCopy {
    /// Explicit source `VkBuffer` (`StagingRing` or transient overflow buffer).
    pub src_buffer: vk::Buffer,
    pub staging_offset: u64,
    pub dst_buffer: vk::Buffer,
    pub dst_offset: u64,
    pub size: u64,
}

/// One inline `vkCmdUpdateBuffer` patch (`<= 64 KiB`, 4-byte aligned) into a filtered descriptor page.
#[derive(Clone, Debug)]
pub struct PreparedInlinePatch {
    pub dst_buffer: vk::Buffer,
    pub dst_offset: u64,
    pub bytes: Vec<u8>,
}

/// One GPU-side `vkCmdFillBuffer(0)` zero-initialization for a newly bound unmapped or recycled
/// sparse `BackingSlot` (0 staging bytes; runs strictly before `staged_copies`).
#[derive(Clone, Copy, Debug)]
pub struct PreparedZeroFill {
    pub dst_buffer: vk::Buffer,
    pub dst_offset: u64,
    pub size: u64,
}

/// Pre-planned GPU upload batch ready to record at the start of a segment `VkCommandBuffer`.
#[derive(Default)]
pub struct PreparedUploadBatch {
    pub zero_fills: Vec<PreparedZeroFill>,
    /// Frames whose zero-fill was scheduled on GPU for this batch (restored on `abort_submission`).
    pub gpu_zeroed_frames: Vec<FrameHandle>,
    /// Filtered descriptor-heap page VAs whose zero-fill was scheduled on GPU (restored on abort).
    pub gpu_zeroed_filtered_vas: Vec<u64>,
    pub staged_copies: Vec<PreparedStagedCopy>,
    pub inline_patches: Vec<PreparedInlinePatch>,
    /// Transient non-sparse staging buffers allocated when `StagingRing` wrap/overflow would
    /// otherwise collide with still-in-flight GPU staging bytes or earlier copies in this batch.
    pub overflow_buffers: Vec<LiveRingBuffer>,
    /// Next 16-byte-aligned write offset inside `overflow_buffers.last()` so burst overflow
    /// slices coalesce into a single `VkBuffer`/`VkDeviceMemory` instead of 1 alloc per slice.
    pub overflow_write_head: u64,
    /// `true` iff at least one copy in this batch wrote into the persistent `StagingRing`.
    pub uses_staging_ring: bool,
    pub touched_frames: Vec<PhysFrameId>,
    pub direct_bytes: u64,
    pub staged_bytes: u64,
    pub descriptor_patches: u64,
}

impl PreparedUploadBatch {
    /// Returns `true` if this batch records any GPU buffer write (`vkCmdCopyBuffer` / `vkCmdFillBuffer` / `vkCmdUpdateBuffer`).
    #[inline]
    pub fn has_gpu_writes(&self) -> bool {
        !self.zero_fills.is_empty()
            || !self.staged_copies.is_empty()
            || !self.inline_patches.is_empty()
    }
}

/// Resolves every mapped guest 64 KiB page VA for dirty frames in `delta` directly from
/// `address_space` (strictly OUTSIDE `bridge.inner` lock) so `TitleCpu` textures placed outside
/// the Vulkan sparse arena aperture still observe live CPU edits.
pub(crate) fn collect_address_space_dirty_vas(
    address_space: &AddressSpace,
    delta: Option<&SnapshotDelta>,
) -> Vec<u64> {
    let Some(d) = delta else {
        return Vec::new();
    };
    let mut seen_frames: FxHashSet<FrameHandle> = FxHashSet::default();
    let mut seen_vas: FxHashSet<u64> = FxHashSet::default();
    let mut out = Vec::new();
    for span in &d.spans {
        if span.len == 0 || !seen_frames.insert(span.frame) {
            continue;
        }
        for va in address_space.mapped_vas_for_frame(span.frame) {
            if seen_vas.insert(va) {
                out.push(va);
            }
        }
    }
    out
}

/// Collects deduplicated 64 KiB page-aligned guest VAs touched by `page_updates`, `aspace_vas`,
/// or `delta`.
pub(crate) fn collect_dirty_page_vas(
    pool: &LiveBackingPool,
    page_updates: &[(u64, bool)],
    aspace_vas: &[u64],
    delta: Option<&SnapshotDelta>,
) -> Vec<u64> {
    let mut seen: FxHashSet<u64> = FxHashSet::default();
    let mut out = Vec::new();
    for &(va, bound) in page_updates {
        if bound && seen.insert(va) {
            out.push(va);
        }
    }
    for &va in aspace_vas {
        if seen.insert(va) {
            out.push(va);
        }
    }
    if let Some(d) = delta {
        for span in &d.spans {
            if span.len == 0 {
                continue;
            }
            if let Some(vas) = pool.frame_to_vas.get(&span.frame) {
                for &va in vas {
                    if seen.insert(va) {
                        out.push(va);
                    }
                }
            }
        }
    }
    out
}

/// Writes `slice` into either the persistent `StagingRing` (only when neither this chunk wrapped
/// nor a prior wrap is still unreclaimed) or a dedicated transient staging buffer owned by `batch`
/// so still-in-flight GPU staging bytes and earlier batch copies are NEVER overwritten.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_slice_safe(
    device: &VulkanDevice,
    pool: &mut LiveBackingPool,
    chunk: vk_memory::StagingChunk,
    slice: &[u8],
    dst_buffer: vk::Buffer,
    dst_offset: u64,
    bridge_timeline: u64,
    batch: &mut PreparedUploadBatch,
) -> Result<(), BridgeError> {
    if chunk.requires_recycle_submit {
        pool.staging_overflow_until_timeline =
            pool.staging_overflow_until_timeline.max(bridge_timeline);
    }
    let overflow_active = chunk.requires_recycle_submit
        || pool.staging_overflow_until_timeline > pool.last_reclaimed_timeline;
    if !overflow_active {
        let staging = pool.ensure_staging_ring()?;
        staging.write(device, chunk.staging_offset, slice)?;
        batch.uses_staging_ring = true;
        batch.staged_copies.push(PreparedStagedCopy {
            src_buffer: staging.buffer,
            staging_offset: chunk.staging_offset,
            dst_buffer,
            dst_offset,
            size: slice.len() as u64,
        });
    } else {
        // Ring free headroom exhausted (burst > 128 MiB or earlier GPU submits still in flight):
        // coalesce all overflow slices in this batch into 2 MiB+ transient staging buffers so a
        // burst never allocates 1 `VkDeviceMemory` per 256 B slice.
        pool.staging_overflow_until_timeline =
            pool.staging_overflow_until_timeline.max(bridge_timeline);
        const OVERFLOW_CHUNK_MIN_BYTES: u64 = 2 * 1024 * 1024;
        let slice_len = slice.len() as u64;
        let aligned_off = (batch.overflow_write_head + 15) & !15;
        let can_reuse = batch
            .overflow_buffers
            .last()
            .is_some_and(|b| aligned_off.saturating_add(slice_len) <= b.size);
        let (src_buffer, staging_offset) = if can_reuse {
            let buf = batch
                .overflow_buffers
                .last()
                .expect("checked overflow buffer present");
            buf.write(device, aligned_off, slice)?;
            batch.overflow_write_head = aligned_off + slice_len;
            (buf.buffer, aligned_off)
        } else {
            let alloc_bytes = slice_len.max(OVERFLOW_CHUNK_MIN_BYTES);
            let overflow = LiveRingBuffer::new(
                device,
                alloc_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            overflow.write(device, 0, slice)?;
            let buf_raw = overflow.buffer;
            batch.overflow_buffers.push(overflow);
            batch.overflow_write_head = slice_len;
            (buf_raw, 0)
        };
        batch.staged_copies.push(PreparedStagedCopy {
            src_buffer,
            staging_offset,
            dst_buffer,
            dst_offset,
            size: slice_len,
        });
    }
    batch.staged_bytes += slice.len() as u64;
    Ok(())
}

impl PreparedUploadBatch {
    #[inline]
    pub fn has_gpu_commands(&self) -> bool {
        !self.zero_fills.is_empty()
            || !self.staged_copies.is_empty()
            || !self.inline_patches.is_empty()
    }

    /// Prepends GPU zero-fill commands and merges frame-hazard tracking from `prior` into `self`.
    pub fn merge_zero_init_from(&mut self, mut prior: Self) {
        if !prior.zero_fills.is_empty() {
            prior.zero_fills.append(&mut self.zero_fills);
            self.zero_fills = prior.zero_fills;
        }
        self.gpu_zeroed_frames.extend(prior.gpu_zeroed_frames);
        self.gpu_zeroed_filtered_vas
            .extend(prior.gpu_zeroed_filtered_vas);
        if !prior.touched_frames.is_empty() {
            let mut seen: FxHashSet<PhysFrameId> = self.touched_frames.iter().copied().collect();
            for fid in prior.touched_frames {
                if seen.insert(fid) {
                    self.touched_frames.push(fid);
                }
            }
        }
    }
}

/// Resolves all newly bound unmapped or recycled sparse `BackingSlot`s in
/// `pool.pending_gpu_zero_frames`:
/// - When host-mapped (`RebarHostSparse`/`HeadlessLavapipeSparse`) and no GPU work is in flight,
///   zeroes the 64 KiB slot directly on CPU before any subsequent direct host writes.
/// - Otherwise schedules a zero-staging-byte `vkCmdFillBuffer(0)` into `batch.zero_fills` which
///   executes strictly before any `staged_copies` in this batch.
pub fn resolve_pending_slot_zeros(
    arena: &LiveSparseArena,
    pool: &mut LiveBackingPool,
    any_gpu_in_flight: bool,
    batch: &mut PreparedUploadBatch,
) -> Result<(), BridgeError> {
    if pool.pending_gpu_zero_frames.is_empty() && pool.pending_gpu_zero_filtered_vas.is_empty() {
        return Ok(());
    }
    let can_direct_zero = pool.strategy.allows_host_map_sparse_units() && !any_gpu_in_flight;
    let mut touched_seen: FxHashSet<PhysFrameId> = batch.touched_frames.iter().copied().collect();

    if !pool.pending_gpu_zero_frames.is_empty() {
        let pending: Vec<FrameHandle> = pool.pending_gpu_zero_frames.iter().copied().collect();
        for frame in pending {
            let Some(&slot) = pool.frame_slots.get(&frame) else {
                pool.pending_gpu_zero_frames.remove(&frame);
                continue;
            };
            if can_direct_zero {
                pool.direct_zero_slot(slot)?;
                pool.pending_gpu_zero_frames.remove(&frame);
                continue;
            }
            let Some(alias_va) = pool
                .frame_to_vas
                .get(&frame)
                .and_then(|vas| vas.first().copied())
            else {
                // Keep pending until this frame is bound to an arena VA.
                continue;
            };
            let Some((dst_buffer, tr, _)) = arena.translate(alias_va) else {
                continue;
            };
            batch.zero_fills.push(PreparedZeroFill {
                dst_buffer,
                dst_offset: tr.buffer_offset,
                size: PAGE_SIZE,
            });
            batch.gpu_zeroed_frames.push(frame);
            if touched_seen.insert(frame.id) {
                batch.touched_frames.push(frame.id);
            }
            pool.pending_gpu_zero_frames.remove(&frame);
        }
    }

    if !pool.pending_gpu_zero_filtered_vas.is_empty() {
        let pending_vas: Vec<u64> = pool.pending_gpu_zero_filtered_vas.iter().copied().collect();
        for page_va in pending_vas {
            let Some(&slot) = pool.filtered_page_slots.get(&page_va) else {
                pool.pending_gpu_zero_filtered_vas.remove(&page_va);
                continue;
            };
            if can_direct_zero {
                pool.direct_zero_slot(slot)?;
                pool.pending_gpu_zero_filtered_vas.remove(&page_va);
                continue;
            }
            let Some((dst_buffer, tr, _)) = arena.translate(page_va) else {
                continue;
            };
            batch.zero_fills.push(PreparedZeroFill {
                dst_buffer,
                dst_offset: tr.buffer_offset,
                size: PAGE_SIZE,
            });
            batch.gpu_zeroed_filtered_vas.push(page_va);
            pool.pending_gpu_zero_filtered_vas.remove(&page_va);
        }
    }
    Ok(())
}

/// Plans all host-direct and GPU-staged uploads for `delta` (including dual-home filtered
/// descriptor-heap patching for any dirty page overlapping a registered descriptor heap).
#[allow(clippy::too_many_arguments)]
pub fn plan_delta_uploads(
    device: &VulkanDevice,
    arena: &LiveSparseArena,
    pool: &mut LiveBackingPool,
    filter: &mut DescriptorFilterEngine,
    delta: &SnapshotDelta,
    bridge_timeline: u64,
    mut is_frame_in_flight: impl FnMut(PhysFrameId) -> bool,
    mut resolve_tsharp: impl FnMut(u64, [u32; 8]) -> Option<u32>,
) -> Result<PreparedUploadBatch, BridgeError> {
    let mut batch = PreparedUploadBatch::default();
    let mut touched_set: FxHashSet<PhysFrameId> = FxHashSet::default();

    for span in &delta.spans {
        if span.len == 0 {
            continue;
        }
        let bytes = delta.span_bytes(span);
        if bytes.is_empty() {
            continue;
        }
        let Some(alias_va) = pool
            .frame_to_vas
            .get(&span.frame)
            .and_then(|vas| vas.first().copied())
        else {
            continue;
        };
        let Some((dst_buffer, tr, _)) = arena.translate(alias_va) else {
            continue;
        };
        let (slot, _) = pool.ensure_frame_slot(span.frame)?;
        let in_flight = is_frame_in_flight(span.frame.id);
        let plan = pool.strategy.plan_upload(
            span.frame,
            slot,
            u64::from(span.page_offset),
            u64::from(span.len),
            in_flight,
            bridge_timeline,
        )?;

        match plan {
            UploadPlan::DirectHostWrite {
                slot,
                page_offset,
                len,
            } => {
                let copy_len = (len as usize).min(bytes.len());
                pool.direct_write_slot(slot, page_offset, &bytes[..copy_len])?;
                batch.direct_bytes += copy_len as u64;
            }
            UploadPlan::StagedCopy {
                dst_offset, chunks, ..
            } => {
                for chunk in chunks {
                    let src_start = chunk.src_offset;
                    let src_end = (src_start + chunk.len as usize).min(bytes.len());
                    if src_start >= src_end {
                        continue;
                    }
                    let slice = &bytes[src_start..src_end];
                    stage_slice_safe(
                        device,
                        pool,
                        chunk,
                        slice,
                        dst_buffer,
                        tr.buffer_offset + dst_offset + (src_start as u64),
                        bridge_timeline,
                        &mut batch,
                    )?;
                }
            }
        }

        if touched_set.insert(span.frame.id) {
            batch.touched_frames.push(span.frame.id);
        }

        // Check every alias of this frame for overlap with registered dual-home descriptor heaps.
        let aliases: Vec<u64> = pool
            .frame_to_vas
            .get(&span.frame)
            .cloned()
            .unwrap_or_default();
        for va in aliases {
            let raw_va = va + u64::from(span.page_offset);
            let patches = filter.sync_raw_slice(raw_va, bytes, &mut resolve_tsharp);
            for patch in patches {
                plan_filtered_descriptor_patch(
                    device,
                    arena,
                    pool,
                    patch.page_va,
                    patch.page_offset,
                    &patch.bytes,
                    in_flight,
                    bridge_timeline,
                    &mut batch,
                )?;
            }
        }
    }

    Ok(batch)
}

/// Plans a single dual-home filtered descriptor-heap page patch into `batch`.
#[allow(clippy::too_many_arguments)]
pub fn plan_filtered_descriptor_patch(
    device: &VulkanDevice,
    arena: &LiveSparseArena,
    pool: &mut LiveBackingPool,
    page_va: u64,
    page_offset: u32,
    patch_bytes: &[u8],
    in_flight: bool,
    bridge_timeline: u64,
    batch: &mut PreparedUploadBatch,
) -> Result<(), BridgeError> {
    if patch_bytes.is_empty() {
        return Ok(());
    }
    let aligned_page_va = page_va & !(PAGE_SIZE - 1);
    let Some(&slot) = pool.filtered_page_slots.get(&aligned_page_va) else {
        return Ok(());
    };
    let Some((dst_buffer, tr, _)) = arena.translate(aligned_page_va) else {
        return Ok(());
    };
    let plan = pool.strategy.plan_descriptor_patch(
        aligned_page_va,
        slot,
        page_offset,
        patch_bytes,
        in_flight,
        bridge_timeline,
    )?;
    match plan {
        DescriptorPatchPlan::NoOp => {}
        DescriptorPatchPlan::DirectHostPatch {
            slot,
            page_offset,
            len,
        } => {
            let n = (len as usize).min(patch_bytes.len());
            pool.direct_write_slot(slot, page_offset, &patch_bytes[..n])?;
            batch.direct_bytes += n as u64;
            batch.descriptor_patches += 1;
        }
        DescriptorPatchPlan::InlineUpdateBuffer {
            page_offset, bytes, ..
        } => {
            // `vkCmdUpdateBuffer` requires 4-byte aligned offset and size (`VUID-vkCmdUpdateBuffer-dstOffset-00036`).
            if (page_offset & 3) == 0 && (bytes.len() & 3) == 0 && !bytes.is_empty() {
                batch.staged_bytes += bytes.len() as u64;
                batch.inline_patches.push(PreparedInlinePatch {
                    dst_buffer,
                    dst_offset: tr.buffer_offset + u64::from(page_offset),
                    bytes,
                });
                batch.descriptor_patches += 1;
            } else {
                // Fall back to StagingRing copy for sub-4B unaligned byte diffs.
                let staged_plan = pool.strategy.plan_upload(
                    vk_memory::FrameHandle::new(PhysFrameId(0), 1),
                    slot,
                    u64::from(page_offset),
                    bytes.len() as u64,
                    true,
                    bridge_timeline,
                )?;
                if let UploadPlan::StagedCopy { chunks, .. } = staged_plan {
                    for chunk in chunks {
                        let s = chunk.src_offset;
                        let e = (s + chunk.len as usize).min(bytes.len());
                        if s < e {
                            stage_slice_safe(
                                device,
                                pool,
                                chunk,
                                &bytes[s..e],
                                dst_buffer,
                                tr.buffer_offset + u64::from(page_offset) + (s as u64),
                                bridge_timeline,
                                batch,
                            )?;
                        }
                    }
                    batch.descriptor_patches += 1;
                }
            }
        }
        DescriptorPatchPlan::StagedDescriptorCopy {
            page_offset, chunk, ..
        } => {
            let s = chunk.src_offset;
            let e = (s + chunk.len as usize).min(patch_bytes.len());
            if s < e {
                stage_slice_safe(
                    device,
                    pool,
                    chunk,
                    &patch_bytes[s..e],
                    dst_buffer,
                    tr.buffer_offset + u64::from(page_offset) + (s as u64),
                    bridge_timeline,
                    batch,
                )?;
                batch.descriptor_patches += 1;
            }
        }
    }
    Ok(())
}

/// Returns queue-role-safe consumer stage and access masks so SyncVal/VVL never sees graphics or
/// compute pipeline stages on a transfer-only `AsyncCopy` queue.
#[inline]
pub fn role_consumer_stage_access(role: QueueRole) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    match role {
        QueueRole::AsyncCopy => (
            vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::TRANSFER_READ | vk::AccessFlags2::TRANSFER_WRITE,
        ),
        QueueRole::AsyncCompute => (
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
        QueueRole::Direct | QueueRole::Present | QueueRole::SparseBind => (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        ),
    }
}

/// Records all staged `vkCmdCopyBuffer` and inline `vkCmdUpdateBuffer` uploads into `cmd`
/// strictly outside dynamic rendering, bracketed by role-gated `sync2` WAR+WAW and
/// `TRANSFER_WRITE -> consumer` memory barriers.
///
/// # Safety
/// `cmd` must be a valid primary `VkCommandBuffer` in recording state on `queue_role`'s family,
/// outside any render pass instance.
pub unsafe fn record_upload_batch(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    queue_role: QueueRole,
    batch: &PreparedUploadBatch,
) {
    if !batch.has_gpu_commands() {
        return;
    }
    let (consumer_stage, consumer_access) = role_consumer_stage_access(queue_role);

    // Pre-copy WAR + WAW barrier ensuring any prior shader/transfer access completes before copy.
    let pre_barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(consumer_stage)
        .src_access_mask(consumer_access)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
    let pre_dep = vk::DependencyInfo::default().memory_barriers(&pre_barrier);
    // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
    unsafe { device.raw().cmd_pipeline_barrier2(cmd, &pre_dep) };

    for zf in &batch.zero_fills {
        // SAFETY: `zf.dst_buffer` is a live sparse chunk `VkBuffer` and `zf.dst_offset`/`zf.size`
        // are 64 KiB page-aligned (4-byte multiple).
        unsafe {
            device
                .raw()
                .cmd_fill_buffer(cmd, zf.dst_buffer, zf.dst_offset, zf.size, 0);
        }
    }

    if !batch.zero_fills.is_empty()
        && (!batch.staged_copies.is_empty() || !batch.inline_patches.is_empty())
    {
        // Order GPU-side slot zero-fills strictly before subsequent staged copies/inline patches
        // targeting the same sparse buffer (0 SyncVal WAW hazards).
        let mid_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
        let mid_dep = vk::DependencyInfo::default().memory_barriers(&mid_barrier);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { device.raw().cmd_pipeline_barrier2(cmd, &mid_dep) };
    }

    for copy in &batch.staged_copies {
        let region = [vk::BufferCopy::default()
            .src_offset(copy.staging_offset)
            .dst_offset(copy.dst_offset)
            .size(copy.size)];
        // SAFETY: Both `copy.src_buffer` (`StagingRing` or transient overflow buffer) and
        // `copy.dst_buffer` (sparse chunk) are live `CONCURRENT` buffers with matching usage.
        unsafe {
            device
                .raw()
                .cmd_copy_buffer(cmd, copy.src_buffer, copy.dst_buffer, &region);
        }
    }

    for patch in &batch.inline_patches {
        // SAFETY: `patch.dst_offset` and `patch.bytes.len()` were validated 4-byte aligned and <= 64 KiB.
        unsafe {
            device
                .raw()
                .cmd_update_buffer(cmd, patch.dst_buffer, patch.dst_offset, &patch.bytes);
        }
    }

    // Post-copy visibility barrier: `TRANSFER_WRITE -> SHADER_READ / ALL_COMMANDS` (role-gated).
    let post_barrier = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(consumer_stage)
        .dst_access_mask(consumer_access)];
    let post_dep = vk::DependencyInfo::default().memory_barriers(&post_barrier);
    // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
    unsafe { device.raw().cmd_pipeline_barrier2(cmd, &post_dep) };
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vk_backend::{DeviceConfig, DeviceSelection, InstanceConfig, SurfaceMode, ValidationMode, VulkanInstance};
    use vk_memory::StagingChunk;

    use super::*;

    #[test]
    fn staging_wrap_latches_overflow_for_subsequent_chunks_until_reclaimed() {
        let inst = Arc::new(
            VulkanInstance::new(&InstanceConfig {
                app_name: "uploads-wrap-test".into(),
                surface_mode: SurfaceMode::Headless,
                validation: ValidationMode::Auto,
                ..InstanceConfig::default()
            })
            .expect("instance"),
        );
        let dev = Arc::new(
            VulkanDevice::new(
                Arc::clone(&inst),
                &DeviceConfig {
                    selection: DeviceSelection::from_env(),
                    enable_swapchain: false,
                    ..DeviceConfig::default()
                },
            )
            .expect("device"),
        );
        let mut pool = LiveBackingPool::new(Arc::clone(&dev), None, false).expect("pool");
        let mut batch = PreparedUploadBatch::default();

        // 1. Pre-wrap normal chunk lands in persistent StagingRing (offset 0).
        let c0 = StagingChunk {
            src_offset: 0,
            staging_offset: 0,
            len: 64,
            requires_recycle_submit: false,
        };
        stage_slice_safe(&dev, &mut pool, c0, &[0x11u8; 64], vk::Buffer::null(), 0, 1, &mut batch)
            .expect("c0");
        let ring_buf = pool.staging_ring.as_ref().expect("ring").buffer;
        assert_eq!(batch.staged_copies[0].src_buffer, ring_buf);
        assert!(batch.overflow_buffers.is_empty());

        // 2. Wrap triggers `requires_recycle_submit = true` at timeline 2 -> latches overflow!
        let c1 = StagingChunk {
            src_offset: 0,
            staging_offset: 0,
            len: 64,
            requires_recycle_submit: true,
        };
        stage_slice_safe(&dev, &mut pool, c1, &[0x22u8; 64], vk::Buffer::null(), 64, 2, &mut batch)
            .expect("c1");
        assert_ne!(batch.staged_copies[1].src_buffer, ring_buf);
        assert_eq!(batch.overflow_buffers.len(), 1);
        assert_eq!(pool.staging_overflow_until_timeline, 2);

        // 3. Very next chunk reports `requires_recycle_submit = false` (StagingRing reset internally),
        //    but overflow is STILL active (`2 > last_reclaimed_timeline == 0`), so it MUST ALSO
        //    route to the overflow buffer (coalesced at offset 64) and NEVER touch `ring_buf`!
        let c2 = StagingChunk {
            src_offset: 0,
            staging_offset: 64,
            len: 64,
            requires_recycle_submit: false,
        };
        stage_slice_safe(&dev, &mut pool, c2, &[0x33u8; 64], vk::Buffer::null(), 128, 2, &mut batch)
            .expect("c2");
        assert_ne!(batch.staged_copies[2].src_buffer, ring_buf);
        assert_eq!(batch.overflow_buffers.len(), 1);
        assert_eq!(batch.staged_copies[2].src_buffer, batch.overflow_buffers[0].buffer);
        assert_eq!(batch.staged_copies[2].staging_offset, 64);

        // 4. Once timeline 2 retires and overflow clears, persistent StagingRing resumes cleanly.
        pool.last_reclaimed_timeline = 2;
        pool.staging_overflow_until_timeline = 0;
        let c3 = StagingChunk {
            src_offset: 0,
            staging_offset: 0,
            len: 64,
            requires_recycle_submit: false,
        };
        stage_slice_safe(&dev, &mut pool, c3, &[0x44u8; 64], vk::Buffer::null(), 192, 3, &mut batch)
            .expect("c3");
        assert_eq!(batch.staged_copies[3].src_buffer, ring_buf);
        assert_eq!(batch.overflow_buffers.len(), 1);

        for buf in batch.overflow_buffers.drain(..) {
            buf.destroy(&dev);
        }
        pool.destroy();
    }
}

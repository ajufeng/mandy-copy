//! `DeviceLocalStagedSparse`: strictly `DEVICE_LOCAL`-only sparse backing strategy
//! (e.g., GPUs whose `sparse_memory_type_bits` expose zero `HOST_VISIBLE` bits, §2.2.1, §3.3).
//!
//! Hard invariants:
//! - **NEVER calls `vkMapMemory` on sparse `BackingSlot` units** (`allows_host_map_sparse_units() == false`).
//! - All uploads flow through a dedicated non-sparse **128 MiB ReBAR `StagingRing`**
//!   (`<= 64 MiB` burst chunking recycling on timeline completion) -> `vkCmdCopyBuffer`.
//! - Dual-home filtered descriptor-heap aliases (§3.10 Quirk #2) maintain a host-RAM
//!   filtered shadow and upload changed 32 B slots / 4 B `dword 6` patches via
//!   `vkCmdUpdateBuffer` (`<= 64 KiB`) or `StagingRing -> vkCmdCopyBuffer`.
//! - GPU-to-CPU readbacks copy via GPU into a non-sparse `HOST_VISIBLE | HOST_CACHED`
//!   `ReadbackRing` (never CPU-reading unmapped VRAM or slow WC BAR).

use ash::vk;
use rustc_hash::FxHashMap;

use crate::backing::{
    BackingStats, DEFAULT_STAGING_RING_BYTES, DescriptorPatchPlan, EvictedSlot,
    MAX_INLINE_UPDATE_BUFFER_BYTES, MAX_STAGING_BURST_CHUNK_BYTES, MemoryBackingKind,
    MemoryBackingStrategy, MemoryCapabilities, ReadbackPlan, ReadbackRing, SPARSE_UNIT_BYTES,
    SlotResidencyState, SparseUnitPool, StagingRing, UploadPlan, select_memory_type,
};
use crate::error::MemoryError;
use crate::tlsf::MemoryBudgetTracker;
use crate::va_map::{BackingSlot, FrameHandle, MappingLease, PAGE_SIZE_USIZE, align_down_page};

/// Strictly `DEVICE_LOCAL`-only sparse backing strategy with 128 MiB ReBAR `StagingRing`,
/// host-RAM filtered descriptor shadow, and cached sysram `ReadbackRing`.
pub struct DeviceLocalStagedSparse {
    sparse_device_local_mem_type: u32,
    staging_mem_type: u32,
    readback_cached_mem_type: u32,
    pool: SparseUnitPool,
    staging_ring: StagingRing,
    readback_ring: ReadbackRing,
    /// Host-RAM shadow for dual-home filtered descriptor-heap alias pages (keyed by page VA).
    filtered_descriptor_shadow: FxHashMap<u64, Box<[u8; PAGE_SIZE_USIZE]>>,
    staged_chunks: u64,
    burst_recycles: u64,
}

impl DeviceLocalStagedSparse {
    /// Constructs `DeviceLocalStagedSparse` strictly from probed Vulkan capabilities.
    pub fn try_new(caps: &MemoryCapabilities) -> Result<Self, MemoryError> {
        let sparse_device_local_mem_type = select_memory_type(
            caps,
            caps.sparse_memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            SPARSE_UNIT_BYTES,
        )
        .ok_or_else(|| {
            MemoryError::IncompatibleCapabilities(
                "DeviceLocalStagedSparse requires a DEVICE_LOCAL sparse memory type >= 32 MiB"
                    .into(),
            )
        })?;

        let host_coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // Prefer ReBAR (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`) for the non-sparse
        // 128 MiB StagingRing, falling back to `HOST_VISIBLE | HOST_COHERENT` sysram.
        let staging_mem_type = select_memory_type(
            caps,
            caps.linear_memory_type_bits,
            host_coherent,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            DEFAULT_STAGING_RING_BYTES,
        )
        .or_else(|| {
            select_memory_type(
                caps,
                caps.linear_memory_type_bits,
                host_coherent,
                vk::MemoryPropertyFlags::empty(),
                SPARSE_UNIT_BYTES,
            )
        })
        .ok_or_else(|| {
            MemoryError::IncompatibleCapabilities(
                "DeviceLocalStagedSparse requires HOST_VISIBLE | HOST_COHERENT linear memory for StagingRing"
                    .into(),
            )
        })?;

        // Prefer `HOST_VISIBLE | HOST_CACHED` (with `HOST_COHERENT` preferred) for ReadbackRing.
        let readback_cached_mem_type = select_memory_type(
            caps,
            caps.linear_memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
            vk::MemoryPropertyFlags::HOST_COHERENT,
            16 * 1024 * 1024,
        )
        .or_else(|| {
            select_memory_type(
                caps,
                caps.linear_memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::HOST_CACHED,
                16 * 1024 * 1024,
            )
        })
        .ok_or_else(|| {
            MemoryError::IncompatibleCapabilities(
                "DeviceLocalStagedSparse requires HOST_VISIBLE linear memory for ReadbackRing"
                    .into(),
            )
        })?;

        Ok(Self {
            sparse_device_local_mem_type,
            staging_mem_type,
            readback_cached_mem_type,
            pool: SparseUnitPool::new(),
            staging_ring: StagingRing::new(
                DEFAULT_STAGING_RING_BYTES,
                MAX_STAGING_BURST_CHUNK_BYTES,
            ),
            readback_ring: ReadbackRing::new(16 * 1024 * 1024),
            filtered_descriptor_shadow: FxHashMap::default(),
            staged_chunks: 0,
            burst_recycles: 0,
        })
    }

    /// Returns the strictly `DEVICE_LOCAL` sparse unit memory type index.
    #[inline]
    pub fn sparse_memory_type_index(&self) -> u32 {
        self.sparse_device_local_mem_type
    }

    /// Returns the non-sparse ReBAR (or sysram) `StagingRing` memory type index.
    #[inline]
    pub fn staging_memory_type_index(&self) -> u32 {
        self.staging_mem_type
    }

    /// Returns the non-sparse cached sysram `ReadbackRing` memory type index.
    #[inline]
    pub fn readback_memory_type_index(&self) -> u32 {
        self.readback_cached_mem_type
    }

    /// Reads a slice from the host-RAM dual-home filtered descriptor shadow page.
    pub fn read_filtered_descriptor_shadow(&self, table_va: u64) -> Option<&[u8; PAGE_SIZE_USIZE]> {
        self.filtered_descriptor_shadow
            .get(&align_down_page(table_va))
            .map(|b| b.as_ref())
    }

    /// Removes a host-RAM filtered descriptor shadow page when the alias is destroyed.
    pub fn remove_filtered_descriptor_shadow(&mut self, table_va: u64) {
        self.filtered_descriptor_shadow
            .remove(&align_down_page(table_va));
    }
}

impl MemoryBackingStrategy for DeviceLocalStagedSparse {
    fn kind(&self) -> MemoryBackingKind {
        MemoryBackingKind::DeviceLocalStagedSparse
    }

    fn allows_host_map_sparse_units(&self) -> bool {
        false
    }

    fn allocate_slot(
        &mut self,
        budget: &mut MemoryBudgetTracker,
    ) -> Result<BackingSlot, MemoryError> {
        if let Some(slot) = self.pool.pop_free_slot() {
            return Ok(slot);
        }
        if budget.can_allocate_sparse(SPARSE_UNIT_BYTES) {
            // `host_mapped = false` strictly enforced!
            let slot = self
                .pool
                .add_unit(self.sparse_device_local_mem_type, false, false)?;
            budget.record_sparse_alloc(SPARSE_UNIT_BYTES);
            return Ok(slot);
        }
        // VRAM headroom exhausted: attempt single cold-slot eviction (unmapped -> LRU SharedClean;
        // never GpuDirty or pinned) before failing OOM.
        if self.pool.evict_cold_slot().is_some()
            && let Some(slot) = self.pool.pop_free_slot()
        {
            return Ok(slot);
        }
        self.pool.oom_failures += 1;
        Err(MemoryError::OutOfMemory(
            "DeviceLocalStagedSparse: VRAM headroom exhausted and no cold slot evictable (sparse units strictly DEVICE_LOCAL)",
        ))
    }

    fn free_slot(&mut self, slot: BackingSlot) {
        self.pool.free_slot(slot);
    }

    fn set_slot_residency(
        &mut self,
        slot: BackingSlot,
        frame: Option<FrameHandle>,
        state: SlotResidencyState,
        pinned: bool,
    ) {
        self.pool.set_slot_residency(slot, frame, state, pinned);
    }

    fn touch_slot(&mut self, slot: BackingSlot) {
        self.pool.touch_slot(slot);
    }

    fn evict_cold_slot(&mut self) -> Option<EvictedSlot> {
        self.pool.evict_cold_slot()
    }

    fn drain_evicted_slots(&mut self) -> Vec<EvictedSlot> {
        self.pool.drain_evicted_slots()
    }

    fn plan_upload(
        &mut self,
        _frame: FrameHandle,
        slot: BackingSlot,
        dst_offset: u64,
        byte_len: u64,
        _in_flight_on_any_queue: bool,
        timeline_val: u64,
    ) -> Result<UploadPlan, MemoryError> {
        // NEVER emits DirectHostWrite: always stages through the 128 MiB ReBAR StagingRing
        // with <= 64 MiB burst chunking and full WAR+WAW sync2 barrier!
        let chunks = self.staging_ring.alloc_chunked(byte_len, timeline_val);
        for c in &chunks {
            self.staged_chunks += 1;
            if c.requires_recycle_submit {
                self.burst_recycles += 1;
            }
        }
        Ok(UploadPlan::StagedCopy {
            slot,
            dst_offset,
            chunks,
            needs_war_waw_barrier: true,
        })
    }

    fn plan_descriptor_patch(
        &mut self,
        table_va: u64,
        _slot: BackingSlot,
        page_offset: u32,
        patch_bytes: &[u8],
        _in_flight_on_any_queue: bool,
        timeline_val: u64,
    ) -> Result<DescriptorPatchPlan, MemoryError> {
        if patch_bytes.is_empty() {
            return Ok(DescriptorPatchPlan::NoOp);
        }
        let start = page_offset as usize;
        let end = start
            .checked_add(patch_bytes.len())
            .ok_or(MemoryError::RangeOutOfBounds {
                offset: start,
                len: patch_bytes.len(),
                limit: PAGE_SIZE_USIZE,
            })?;
        if end > PAGE_SIZE_USIZE {
            return Err(MemoryError::RangeOutOfBounds {
                offset: start,
                len: patch_bytes.len(),
                limit: PAGE_SIZE_USIZE,
            });
        }

        // Update host-RAM filtered shadow first so subsequent slot diffs / refills stay exact.
        let page_va = align_down_page(table_va);
        let shadow = self
            .filtered_descriptor_shadow
            .entry(page_va)
            .or_insert_with(|| Box::new([0u8; PAGE_SIZE_USIZE]));
        shadow[start..end].copy_from_slice(patch_bytes);

        // Small non-empty 4-byte aligned patches (e.g., 4 B `dword 6` refills or 32 B slots)
        // can use inline `vkCmdUpdateBuffer` (<= 64 KiB) or `StagingRing -> vkCmdCopyBuffer`.
        if patch_bytes.len() <= MAX_INLINE_UPDATE_BUFFER_BYTES
            && patch_bytes.len().is_multiple_of(4)
            && page_offset.is_multiple_of(4)
            && patch_bytes.len() <= 4096
        {
            return Ok(DescriptorPatchPlan::InlineUpdateBuffer {
                table_va: page_va,
                page_offset,
                bytes: patch_bytes.to_vec(),
            });
        }

        let chunks = self
            .staging_ring
            .alloc_chunked(patch_bytes.len() as u64, timeline_val);
        let chunk = *chunks
            .first()
            .ok_or(MemoryError::OutOfMemory("empty descriptor staging chunk"))?;
        self.staged_chunks += 1;
        if chunk.requires_recycle_submit {
            self.burst_recycles += 1;
        }
        Ok(DescriptorPatchPlan::StagedDescriptorCopy {
            table_va: page_va,
            page_offset,
            chunk,
        })
    }

    fn plan_readback(
        &mut self,
        lease: MappingLease,
        slot: BackingSlot,
        src_offset: u32,
        len: u32,
        retire_timeline: u64,
    ) -> Result<ReadbackPlan, MemoryError> {
        let readback_ring_offset = self.readback_ring.reserve(lease, len, retire_timeline)?;
        Ok(ReadbackPlan {
            lease,
            slot,
            src_offset,
            readback_ring_offset,
            len,
        })
    }

    fn reclaim_completed(&mut self, completed_timeline: u64) {
        self.staging_ring.reclaim(completed_timeline);
        self.readback_ring.reclaim(completed_timeline);
    }

    fn stats(&self) -> BackingStats {
        let (vram_units, sysram_units, active_slots) = self.pool.counts();
        BackingStats {
            vram_units,
            sysram_units,
            active_slots,
            direct_writes: 0,
            staged_chunks: self.staged_chunks,
            burst_recycles: self.burst_recycles,
            evicted_slots: self.pool.evicted_slots,
            oom_failures: self.pool.oom_failures,
        }
    }

    fn unit_info(&self, unit_id: u16) -> Option<crate::backing::BackingUnitInfo> {
        self.pool.unit_info(unit_id)
    }
}

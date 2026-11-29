//! `HeadlessLavapipeSparse`: software/headless CI bring-up sparse backing strategy (§2.2.1, §3.3).
//!
//! Used strictly when `residencyNonResidentStrict == false` (e.g., Mesa llvmpipe CI).
//! Tracks explicit software backing and enables `--address-guard` verification.

use ash::vk;

use crate::backing::{
    BackingStats, DescriptorPatchPlan, EvictedSlot, MemoryBackingKind, MemoryBackingStrategy,
    MemoryCapabilities, ReadbackPlan, ReadbackRing, SPARSE_UNIT_BYTES, SlotResidencyState,
    SparseUnitPool, StagingRing, UploadPlan, select_memory_type,
};
use crate::error::MemoryError;
use crate::tlsf::MemoryBudgetTracker;
use crate::va_map::{BackingSlot, FrameHandle, MappingLease};

/// Software CI bring-up sparse backing strategy (`residencyNonResidentStrict == false`).
pub struct HeadlessLavapipeSparse {
    host_mem_type: u32,
    address_guard_enabled: bool,
    pool: SparseUnitPool,
    staging_ring: StagingRing,
    readback_ring: ReadbackRing,
    direct_writes: u64,
    staged_chunks: u64,
}

impl HeadlessLavapipeSparse {
    /// Constructs `HeadlessLavapipeSparse` from probed software-rasterizer capabilities.
    pub fn try_new(caps: &MemoryCapabilities, address_guard_enabled: bool) -> Result<Self, MemoryError> {
        let host_mem_type = select_memory_type(
            caps,
            caps.sparse_memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
            SPARSE_UNIT_BYTES,
        )
        .or_else(|| {
            select_memory_type(
                caps,
                caps.sparse_memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE,
                vk::MemoryPropertyFlags::empty(),
                SPARSE_UNIT_BYTES,
            )
        })
        .ok_or_else(|| {
            MemoryError::IncompatibleCapabilities(
                "HeadlessLavapipeSparse requires HOST_VISIBLE sparse memory type".into(),
            )
        })?;

        Ok(Self {
            host_mem_type,
            address_guard_enabled,
            pool: SparseUnitPool::new(),
            staging_ring: StagingRing::new(32 * 1024 * 1024, 16 * 1024 * 1024),
            readback_ring: ReadbackRing::new(8 * 1024 * 1024),
            direct_writes: 0,
            staged_chunks: 0,
        })
    }

    /// Returns whether `--address-guard` is enabled for non-strict residency safety.
    #[inline]
    pub fn address_guard_enabled(&self) -> bool {
        self.address_guard_enabled
    }

    /// Returns the selected host-visible memory type index.
    #[inline]
    pub fn memory_type_index(&self) -> u32 {
        self.host_mem_type
    }
}

impl MemoryBackingStrategy for HeadlessLavapipeSparse {
    fn kind(&self) -> MemoryBackingKind {
        MemoryBackingKind::HeadlessLavapipeSparse
    }

    fn allows_host_map_sparse_units(&self) -> bool {
        true
    }

    fn allocate_slot(
        &mut self,
        budget: &mut MemoryBudgetTracker,
    ) -> Result<BackingSlot, MemoryError> {
        if let Some(slot) = self.pool.pop_free_slot() {
            return Ok(slot);
        }
        if budget.can_allocate_sparse(SPARSE_UNIT_BYTES) {
            let slot = self.pool.add_unit(self.host_mem_type, false, true)?;
            budget.record_sparse_alloc(SPARSE_UNIT_BYTES);
            return Ok(slot);
        }
        if self.pool.evict_cold_slot().is_some()
            && let Some(slot) = self.pool.pop_free_slot()
        {
            return Ok(slot);
        }
        self.pool.oom_failures += 1;
        Err(MemoryError::OutOfMemory(
            "HeadlessLavapipeSparse budget exceeded",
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
        in_flight_on_any_queue: bool,
        timeline_val: u64,
    ) -> Result<UploadPlan, MemoryError> {
        if !in_flight_on_any_queue && byte_len <= u32::MAX as u64 && dst_offset <= u32::MAX as u64 {
            self.direct_writes += 1;
            return Ok(UploadPlan::DirectHostWrite {
                slot,
                page_offset: dst_offset as u32,
                len: byte_len as u32,
            });
        }
        let chunks = self.staging_ring.alloc_chunked(byte_len, timeline_val);
        self.staged_chunks += chunks.len() as u64;
        Ok(UploadPlan::StagedCopy {
            slot,
            dst_offset,
            chunks,
            needs_war_waw_barrier: true,
        })
    }

    fn plan_descriptor_patch(
        &mut self,
        _table_va: u64,
        slot: BackingSlot,
        page_offset: u32,
        patch_bytes: &[u8],
        _in_flight_on_any_queue: bool,
        _timeline_val: u64,
    ) -> Result<DescriptorPatchPlan, MemoryError> {
        if patch_bytes.is_empty() {
            return Ok(DescriptorPatchPlan::NoOp);
        }
        self.direct_writes += 1;
        Ok(DescriptorPatchPlan::DirectHostPatch {
            slot,
            page_offset,
            len: patch_bytes.len() as u32,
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
            direct_writes: self.direct_writes,
            staged_chunks: self.staged_chunks,
            burst_recycles: 0,
            evicted_slots: self.pool.evicted_slots,
            oom_failures: self.pool.oom_failures,
        }
    }

    fn unit_info(&self, unit_id: u16) -> Option<crate::backing::BackingUnitInfo> {
        self.pool.unit_info(unit_id)
    }
}

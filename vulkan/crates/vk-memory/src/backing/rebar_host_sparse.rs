//! `RebarHostSparse`: host-visible ReBAR / unified-APU sparse backing strategy (§2.2.1, §3.3).
//!
//! Allocates 32 MiB `BackingSlot` units in `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`
//! while within VRAM headroom (spilling cold units to `HOST_VISIBLE | HOST_COHERENT` sysram
//! only when VRAM budget tightens and `sparse_memory_type_bits` permits).
//!
//! Uncontended deltas write directly to the mapped ReBAR unit (fast zero-copy path);
//! any delta whose physical frame is currently in flight on ANY GPU queue routes cleanly
//! through the timeline-recycled `StagingRing` -> `vkCmdCopyBuffer` so the CPU never stalls.

use ash::vk;

use crate::backing::{
    BackingStats, DescriptorPatchPlan, EvictedSlot, MemoryBackingKind, MemoryBackingStrategy,
    MemoryCapabilities, ReadbackPlan, ReadbackRing, SPARSE_UNIT_BYTES, SlotResidencyState,
    SparseUnitPool, StagingRing, UploadPlan, select_memory_type,
};
use crate::error::MemoryError;
use crate::tlsf::MemoryBudgetTracker;
use crate::va_map::{BackingSlot, FrameHandle, MappingLease};

/// Host-visible ReBAR / unified-APU sparse memory backing strategy.
pub struct RebarHostSparse {
    vram_host_mem_type: u32,
    sysram_spill_mem_type: Option<u32>,
    pool: SparseUnitPool,
    conflict_staging: StagingRing,
    readback_ring: ReadbackRing,
    direct_writes: u64,
    staged_chunks: u64,
    burst_recycles: u64,
}

impl RebarHostSparse {
    /// Constructs `RebarHostSparse` from probed capabilities (zero vendor IDs!).
    pub fn try_new(caps: &MemoryCapabilities) -> Result<Self, MemoryError> {
        let host_coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let vram_host_mem_type = select_memory_type(
            caps,
            caps.sparse_memory_type_bits,
            host_coherent,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            SPARSE_UNIT_BYTES,
        )
        .ok_or_else(|| {
            MemoryError::IncompatibleCapabilities(
                "RebarHostSparse requires HOST_VISIBLE | HOST_COHERENT sparse memory type >= 32 MiB"
                    .into(),
            )
        })?;

        // Optional sysram spill type (HOST_VISIBLE | HOST_COHERENT without DEVICE_LOCAL).
        let sysram_spill_mem_type = caps.memory_types.iter().find_map(|mt| {
            let in_bits = (caps.sparse_memory_type_bits & (1u32 << mt.index)) != 0;
            let heap_ok = caps
                .memory_heaps
                .get(mt.heap_index as usize)
                .is_some_and(|h| h.size >= SPARSE_UNIT_BYTES);
            if in_bits
                && heap_ok
                && mt.property_flags.contains(host_coherent)
                && !mt.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            {
                Some(mt.index)
            } else {
                None
            }
        });

        Ok(Self {
            vram_host_mem_type,
            sysram_spill_mem_type,
            pool: SparseUnitPool::new(),
            conflict_staging: StagingRing::with_default_size(),
            readback_ring: ReadbackRing::new(16 * 1024 * 1024),
            direct_writes: 0,
            staged_chunks: 0,
            burst_recycles: 0,
        })
    }

    /// Returns the selected `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` memory type index.
    #[inline]
    pub fn vram_memory_type_index(&self) -> u32 {
        self.vram_host_mem_type
    }

    /// Returns the optional sysram spill memory type index if supported by `sparse_memory_type_bits`.
    #[inline]
    pub fn sysram_spill_memory_type_index(&self) -> Option<u32> {
        self.sysram_spill_mem_type
    }
}

impl MemoryBackingStrategy for RebarHostSparse {
    fn kind(&self) -> MemoryBackingKind {
        MemoryBackingKind::RebarHostSparse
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
            let slot = self.pool.add_unit(self.vram_host_mem_type, false, true)?;
            budget.record_sparse_alloc(SPARSE_UNIT_BYTES);
            return Ok(slot);
        }

        // VRAM headroom tightened: reclaim a cold slot (unmapped -> LRU SharedClean; never
        // GpuDirty or pinned) before spilling to sysram or returning OOM.
        if self.pool.evict_cold_slot().is_some()
            && let Some(slot) = self.pool.pop_free_slot()
        {
            return Ok(slot);
        }

        // No cold slot evictable: spill a cold unit to sysram only if sparse_memory_type_bits allows it.
        if let Some(sysram_mt) = self.sysram_spill_mem_type {
            return self.pool.add_unit(sysram_mt, true, true);
        }

        self.pool.oom_failures += 1;
        Err(MemoryError::OutOfMemory(
            "RebarHostSparse: VRAM headroom exhausted, no cold slot evictable, and no sysram sparse memory type available",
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

        // In-flight GPU conflict on at least one queue: route through StagingRing + vkCmdCopyBuffer
        // so the GPU serializes List 1 -> Copy -> List 2 with zero CPU wait!
        let chunks = self.conflict_staging.alloc_chunked(byte_len, timeline_val);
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
        slot: BackingSlot,
        page_offset: u32,
        patch_bytes: &[u8],
        in_flight_on_any_queue: bool,
        timeline_val: u64,
    ) -> Result<DescriptorPatchPlan, MemoryError> {
        if patch_bytes.is_empty() {
            return Ok(DescriptorPatchPlan::NoOp);
        }
        if !in_flight_on_any_queue {
            self.direct_writes += 1;
            return Ok(DescriptorPatchPlan::DirectHostPatch {
                slot,
                page_offset,
                len: patch_bytes.len() as u32,
            });
        }
        let chunks = self
            .conflict_staging
            .alloc_chunked(patch_bytes.len() as u64, timeline_val);
        let chunk = *chunks
            .first()
            .ok_or(MemoryError::OutOfMemory("empty descriptor staging chunk"))?;
        self.staged_chunks += 1;
        if chunk.requires_recycle_submit {
            self.burst_recycles += 1;
        }
        Ok(DescriptorPatchPlan::StagedDescriptorCopy {
            table_va,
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
        self.conflict_staging.reclaim(completed_timeline);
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
            burst_recycles: self.burst_recycles,
            evicted_slots: self.pool.evicted_slots,
            oom_failures: self.pool.oom_failures,
        }
    }

    fn unit_info(&self, unit_id: u16) -> Option<crate::backing::BackingUnitInfo> {
        self.pool.unit_info(unit_id)
    }
}

//! Capability-selected, vendor-isolated [`MemoryBackingStrategy`] trait and shared
//! staging/readback rings (§2.2.1, §3.3).
//!
//! Zero vendor IDs exist anywhere in this module or its implementations; strategies are
//! selected strictly from probed Vulkan memory type capabilities (`sparse_memory_type_bits`,
//! `HOST_VISIBLE | HOST_COHERENT`, and `residencyNonResidentStrict`).

pub mod device_local_staged;
pub mod headless_lavapipe;
pub mod rebar_host_sparse;

use std::collections::VecDeque;

use ash::vk;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::error::MemoryError;
use crate::tlsf::MemoryBudgetTracker;
use crate::va_map::{BackingSlot, FrameHandle, MappingLease, PAGE_SIZE};

/// Size of one physical sparse backing allocation unit (32 MiB).
pub const SPARSE_UNIT_BYTES: u64 = 32 * 1024 * 1024;
/// Number of 64 KiB slots inside a 32 MiB sparse unit (512 slots).
pub const SLOTS_PER_SPARSE_UNIT: u16 = (SPARSE_UNIT_BYTES / PAGE_SIZE) as u16;
/// Default size of the non-sparse ReBAR upload `StagingRing` (128 MiB).
pub const DEFAULT_STAGING_RING_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum size of one burst upload sub-batch (64 MiB), ensuring `> 128 MiB` initial
/// asset bursts recycle `StagingRing` cleanly on timeline completion.
pub const MAX_STAGING_BURST_CHUNK_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum byte length eligible for inline `vkCmdUpdateBuffer` outside dynamic rendering (64 KiB).
pub const MAX_INLINE_UPDATE_BUFFER_BYTES: usize = 65_536;

/// Capability-selected sparse backing strategy kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryBackingKind {
    /// Host-visible ReBAR/APU sparse units (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`),
    /// direct WC writes on uncontended frames, staged copies on in-flight GPU conflicts.
    RebarHostSparse,
    /// Strictly `DEVICE_LOCAL`-only sparse units (zero `vkMapMemory` on sparse units),
    /// 128 MiB non-sparse ReBAR `StagingRing`, host-RAM descriptor shadow, cached sysram readback.
    DeviceLocalStagedSparse,
    /// Software/headless CI bring-up tier (`residencyNonResidentStrict == false`).
    HeadlessLavapipeSparse,
}

/// Probed Vulkan memory type entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryTypeInfo {
    /// Vulkan memory type index (`0..32`).
    pub index: u32,
    /// `VkMemoryPropertyFlags` reported by the physical device.
    pub property_flags: vk::MemoryPropertyFlags,
    /// Owning heap index in `MemoryCapabilities::memory_heaps`.
    pub heap_index: u32,
}

/// Probed Vulkan memory heap entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryHeapInfo {
    /// Heap size in bytes.
    pub size: u64,
    /// `VkMemoryHeapFlags` (e.g., `DEVICE_LOCAL`).
    pub flags: vk::MemoryHeapFlags,
}

/// Pure capability probe snapshot consumed once at device init (zero vendor IDs!).
#[derive(Clone, Debug)]
pub struct MemoryCapabilities {
    /// `VkMemoryRequirements::memoryTypeBits` returned for the sparse arena `VkBuffer`.
    pub sparse_memory_type_bits: u32,
    /// `VkMemoryRequirements::memoryTypeBits` returned for non-sparse staging/readback buffers.
    pub linear_memory_type_bits: u32,
    /// Physical device memory types.
    pub memory_types: Vec<MemoryTypeInfo>,
    /// Physical device memory heaps.
    pub memory_heaps: Vec<MemoryHeapInfo>,
    /// `VkPhysicalDeviceSparseProperties::residencyNonResidentStrict`.
    pub residency_non_resident_strict: bool,
    /// Whether `VK_EXT_memory_budget` is enabled.
    pub has_memory_budget: bool,
    /// Sparse block alignment (must be `<= 64 KiB` and divide `64 KiB`).
    pub sparse_block_size: u64,
}

/// Selects a memory type matching `type_bits`, `required` flags, and `heap.size >= min_heap_size`
/// (enforcing `VUID-vkAllocateMemory-pAllocateInfo-01713`), preferring types that also satisfy
/// `preferred` flags.
pub fn select_memory_type(
    caps: &MemoryCapabilities,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
    preferred: vk::MemoryPropertyFlags,
    min_heap_size: u64,
) -> Option<u32> {
    let mut fallback: Option<u32> = None;
    for mt in &caps.memory_types {
        if mt.index >= 32 || (type_bits & (1u32 << mt.index)) == 0 {
            continue;
        }
        let Some(heap) = caps.memory_heaps.get(mt.heap_index as usize) else {
            continue;
        };
        if heap.size < min_heap_size {
            continue;
        }
        if !mt.property_flags.contains(required) {
            continue;
        }
        if mt.property_flags.contains(preferred) {
            return Some(mt.index);
        }
        if fallback.is_none() {
            fallback = Some(mt.index);
        }
    }
    fallback
}

/// Builds the `VkMemoryAllocateFlagsInfo` required for BDA sparse `BackingSlot` units.
#[inline]
pub fn vk_memory_allocate_flags_info(capture_replay: bool) -> vk::MemoryAllocateFlagsInfo<'static> {
    let mut flags = vk::MemoryAllocateFlags::DEVICE_ADDRESS;
    if capture_replay {
        flags |= vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
    }
    vk::MemoryAllocateFlagsInfo::default().flags(flags)
}

/// Capability-driven selection of [`MemoryBackingKind`] (with optional CLI/CI override
/// `--force-strategy`). Zero vendor IDs are inspected!
pub fn select_backing_kind(
    caps: &MemoryCapabilities,
    forced: Option<MemoryBackingKind>,
) -> Result<MemoryBackingKind, MemoryError> {
    let host_coherent =
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let has_host_sparse = select_memory_type(
        caps,
        caps.sparse_memory_type_bits,
        host_coherent,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        SPARSE_UNIT_BYTES,
    )
    .is_some();
    let has_device_local_sparse = select_memory_type(
        caps,
        caps.sparse_memory_type_bits,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        SPARSE_UNIT_BYTES,
    )
    .is_some();

    if let Some(kind) = forced {
        match kind {
            MemoryBackingKind::RebarHostSparse if !has_host_sparse => {
                return Err(MemoryError::IncompatibleCapabilities(
                    "forced RebarHostSparse but sparse_memory_type_bits has no HOST_VISIBLE|HOST_COHERENT type".into(),
                ));
            }
            MemoryBackingKind::DeviceLocalStagedSparse if !has_device_local_sparse => {
                return Err(MemoryError::IncompatibleCapabilities(
                    "forced DeviceLocalStagedSparse but sparse_memory_type_bits has no DEVICE_LOCAL type".into(),
                ));
            }
            _ => return Ok(kind),
        }
    }

    if !caps.residency_non_resident_strict {
        return Ok(MemoryBackingKind::HeadlessLavapipeSparse);
    }
    if has_host_sparse {
        Ok(MemoryBackingKind::RebarHostSparse)
    } else if has_device_local_sparse {
        Ok(MemoryBackingKind::DeviceLocalStagedSparse)
    } else {
        Err(MemoryError::IncompatibleCapabilities(
            "sparse_memory_type_bits provides neither HOST_VISIBLE|HOST_COHERENT nor DEVICE_LOCAL >= 32 MiB heap".into(),
        ))
    }
}

// ============================================================================
// Upload / Descriptor Patch / Readback Plan Types & Backing Unit Pool
// ============================================================================

/// One sub-chunk scheduled inside `StagingRing` for `vkCmdCopyBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingChunk {
    /// Byte offset inside the 128 MiB `StagingRing` buffer.
    pub staging_offset: u64,
    /// Offset relative to the source upload payload.
    pub src_offset: usize,
    /// Byte length of this copy chunk (`<= 64 MiB`).
    pub len: u64,
    /// `true` if a timeline submit + recycle barrier is required before this chunk
    /// because the burst exceeded immediately available `StagingRing` space.
    pub requires_recycle_submit: bool,
}

/// Upload action produced by [`MemoryBackingStrategy::plan_upload`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UploadPlan {
    /// Fast zero-copy direct write into a host-mapped ReBAR sparse `BackingSlot`
    /// (ONLY emitted when `allows_host_map_sparse_units()` and frame is NOT in flight).
    DirectHostWrite {
        /// Target sparse backing slot.
        slot: BackingSlot,
        /// Byte offset inside the 64 KiB slot.
        page_offset: u32,
        /// Byte length.
        len: u32,
    },
    /// GPU-timeline staged copy via `StagingRing -> vkCmdCopyBuffer` bracketed by full
    /// WAR+WAW `sync2` barrier (`ALL_COMMANDS/(READ|WRITE) -> COPY/TRANSFER_WRITE -> ALL_COMMANDS/(READ|WRITE)`).
    StagedCopy {
        /// Target sparse backing slot.
        slot: BackingSlot,
        /// Starting byte offset inside the 64 KiB slot (or burst base offset).
        dst_offset: u64,
        /// One or more `<= 64 MiB` chunks inside `StagingRing`.
        chunks: SmallVec<[StagingChunk; 4]>,
        /// Always `true`: caller must bracket copies with WAR+WAW `sync2` barrier.
        needs_war_waw_barrier: bool,
    },
}

/// Descriptor-heap filtered alias patch action (Dual-Home Aliasing, §3.10 Quirk #2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DescriptorPatchPlan {
    /// Empty patch (`patch_bytes.is_empty()`): emit zero Vulkan commands (avoids
    /// `vkCmdUpdateBuffer` `dataSize > 0` VUID violation).
    NoOp,
    /// Direct uncontended host write into mapped filtered alias `BackingSlot`.
    DirectHostPatch {
        /// Target filtered-alias sparse slot.
        slot: BackingSlot,
        /// Byte offset inside the 64 KiB filtered alias page.
        page_offset: u32,
        /// Byte length.
        len: u32,
    },
    /// Small (`<= 64 KiB`) inline `vkCmdUpdateBuffer` outside dynamic rendering.
    InlineUpdateBuffer {
        /// Target filtered-alias guest VA (`< 4 GiB`).
        table_va: u64,
        /// Byte offset inside the page.
        page_offset: u32,
        /// Exact patched bytes.
        bytes: Vec<u8>,
    },
    /// Staged copy via `StagingRing -> vkCmdCopyBuffer` with `COPY/TRANSFER_WRITE -> ALL_COMMANDS/SHADER_READ`.
    StagedDescriptorCopy {
        /// Target filtered-alias guest VA (`< 4 GiB`).
        table_va: u64,
        /// Byte offset inside the page.
        page_offset: u32,
        /// Staging chunk inside `StagingRing`.
        chunk: StagingChunk,
    },
}

/// GPU-to-CPU readback action produced by [`MemoryBackingStrategy::plan_readback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadbackPlan {
    /// Validated lease held until readback timeline retires.
    pub lease: MappingLease,
    /// Source sparse backing slot.
    pub slot: BackingSlot,
    /// Source byte offset inside the 64 KiB slot.
    pub src_offset: u32,
    /// Destination offset in the cached sysram `ReadbackRing`.
    pub readback_ring_offset: u64,
    /// Byte length to copy (`vkCmdCopyBuffer(sparse_arena -> readback_ring)`).
    pub len: u32,
}

/// Residency and eviction eligibility state for an allocated 64 KiB sparse [`BackingSlot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SlotResidencyState {
    /// Detached / unmapped physical frame with zero live guest VA references (highest eviction priority).
    UnmappedDetached,
    /// Clean GPU mirror matching the host `SectionView` (evictable in LRU order; re-uploadable).
    SharedClean,
    /// CPU-modified frame awaiting upload (not eligible for cold eviction).
    CpuDirty,
    /// GPU-modified frame with unlanded readbacks (**NEVER** eligible for eviction).
    GpuDirty,
}

/// Record describing a cold 64 KiB [`BackingSlot`] reclaimed by eviction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictedSlot {
    /// Evicted 64 KiB backing slot (now free or recycled).
    pub slot: BackingSlot,
    /// Physical frame previously backed by this slot, if associated.
    pub frame: Option<FrameHandle>,
    /// Residency state of the slot at the time of eviction (`UnmappedDetached` or `SharedClean`).
    pub previous_state: SlotResidencyState,
}

/// Backing pool telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BackingStats {
    /// Number of allocated 32 MiB sparse units in VRAM (`DEVICE_LOCAL`).
    pub vram_units: usize,
    /// Number of spilled 32 MiB sparse units in sysram (0 for `DeviceLocalStagedSparse`).
    pub sysram_units: usize,
    /// Total currently allocated 64 KiB `BackingSlot`s.
    pub active_slots: usize,
    /// Total direct uncontended host writes planned.
    pub direct_writes: u64,
    /// Total staged copy chunks planned.
    pub staged_chunks: u64,
    /// Total burst recycle splits (`> 64 MiB` or ring wrap).
    pub burst_recycles: u64,
    /// Total cold slots reclaimed via `evict_cold_slot` (unmapped -> LRU `SharedClean`).
    pub evicted_slots: u64,
    /// Total allocation attempts that failed with `OutOfMemory` even after eviction retry.
    pub oom_failures: u64,
}

/// Strategy trait strictly isolating hardware memory-backing implementations (§2.2.1, §3.3).
pub trait MemoryBackingStrategy: Send {
    /// Returns this strategy's kind.
    fn kind(&self) -> MemoryBackingKind;

    /// Returns whether sparse `BackingSlot` units may be host-mapped via `vkMapMemory`.
    /// Strictly `false` for `DeviceLocalStagedSparse` (non-host-visible sparse units).
    fn allows_host_map_sparse_units(&self) -> bool;

    /// Allocates one 64 KiB sparse [`BackingSlot`], creating a new 32 MiB unit if needed
    /// while respecting `budget`. On VRAM OOM, attempts cold-slot eviction once before failing.
    fn allocate_slot(&mut self, budget: &mut MemoryBudgetTracker) -> Result<BackingSlot, MemoryError>;

    /// Returns a 64 KiB [`BackingSlot`] to the free pool for zero-fragmentation recycling.
    fn free_slot(&mut self, slot: BackingSlot);

    /// Updates residency metadata (`frame`, `state`, `pinned`) and bumps LRU recency for `slot`.
    fn set_slot_residency(
        &mut self,
        slot: BackingSlot,
        frame: Option<FrameHandle>,
        state: SlotResidencyState,
        pinned: bool,
    );

    /// Marks `slot` as recently used in the cold-eviction LRU tracker.
    fn touch_slot(&mut self, slot: BackingSlot);

    /// Evicts one cold 64 KiB slot in strict priority order:
    /// 1. unpinned `SlotResidencyState::UnmappedDetached` (oldest first), then
    /// 2. unpinned `SlotResidencyState::SharedClean` (LRU).
    ///
    /// **NEVER** evicts `SlotResidencyState::GpuDirty`, `CpuDirty`, or any `pinned` slot.
    fn evict_cold_slot(&mut self) -> Option<EvictedSlot>;

    /// Drains all [`EvictedSlot`] records accumulated by explicit or OOM-triggered evictions
    /// so the caller can unbind sparse ranges and clear `FrameMeta::backing`.
    fn drain_evicted_slots(&mut self) -> Vec<EvictedSlot>;

    /// Plans uploading `byte_len` bytes to `slot` at `dst_offset` for `timeline_val`.
    fn plan_upload(
        &mut self,
        frame: FrameHandle,
        slot: BackingSlot,
        dst_offset: u64,
        byte_len: u64,
        in_flight_on_any_queue: bool,
        timeline_val: u64,
    ) -> Result<UploadPlan, MemoryError>;

    /// Plans a dual-home filtered descriptor-heap patch (§3.10 Quirk #2).
    fn plan_descriptor_patch(
        &mut self,
        table_va: u64,
        slot: BackingSlot,
        page_offset: u32,
        patch_bytes: &[u8],
        in_flight_on_any_queue: bool,
        timeline_val: u64,
    ) -> Result<DescriptorPatchPlan, MemoryError>;

    /// Plans a GPU-to-CPU readback into the cached sysram `ReadbackRing`.
    fn plan_readback(
        &mut self,
        lease: MappingLease,
        slot: BackingSlot,
        src_offset: u32,
        len: u32,
        retire_timeline: u64,
    ) -> Result<ReadbackPlan, MemoryError>;

    /// Reclaims `StagingRing` and `ReadbackRing` regions whose timeline `<= completed_timeline`.
    fn reclaim_completed(&mut self, completed_timeline: u64);

    /// Returns current allocation and upload statistics.
    fn stats(&self) -> BackingStats;

    /// Returns metadata for an allocated 32 MiB backing unit, if `unit_id` exists.
    fn unit_info(&self, unit_id: u16) -> Option<BackingUnitInfo>;
}

/// Public metadata for one allocated 32 MiB sparse backing unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackingUnitInfo {
    /// Vulkan memory type index used to allocate this 32 MiB unit.
    pub memory_type_index: u32,
    /// `true` if this unit spilled to sysram (always `false` on `DeviceLocalStagedSparse`).
    pub is_sysram_spill: bool,
    /// `true` if `vkMapMemory` is permitted on this unit (always `false` on `DeviceLocalStagedSparse`).
    pub host_mapped: bool,
    /// Number of currently allocated 64 KiB slots out of `512`.
    pub allocated_slots: u16,
}

// ============================================================================
// Reusable 128 MiB Timeline-Recycled StagingRing (<= 64 MiB Burst Chunker)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct PendingRingRegion {
    end_virt: u64,
    timeline_val: u64,
}

/// Non-sparse timeline-recycled circular ring allocator (default 128 MiB) supporting
/// automatic `<= 64 MiB` sub-batch chunking for large initial asset bursts.
pub struct StagingRing {
    capacity: u64,
    max_chunk_bytes: u64,
    write_pos: u64,
    read_pos: u64,
    pending: VecDeque<PendingRingRegion>,
}

impl StagingRing {
    /// Creates a new `StagingRing` with `capacity` bytes (default 128 MiB, aligned down to
    /// 256 bytes, min `PAGE_SIZE`) and `max_chunk_bytes` per burst chunk (default 64 MiB).
    pub fn new(capacity: u64, max_chunk_bytes: u64) -> Self {
        let cap = (capacity & !255).max(PAGE_SIZE);
        let chunk = (max_chunk_bytes & !255).clamp(PAGE_SIZE, cap);
        Self {
            capacity: cap,
            max_chunk_bytes: chunk,
            write_pos: 0,
            read_pos: 0,
            pending: VecDeque::new(),
        }
    }

    /// Creates a default 128 MiB `StagingRing` with 64 MiB burst chunk limit.
    pub fn with_default_size() -> Self {
        Self::new(DEFAULT_STAGING_RING_BYTES, MAX_STAGING_BURST_CHUNK_BYTES)
    }

    /// Returns total ring capacity in bytes.
    #[inline]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Returns currently occupied bytes.
    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.write_pos - self.read_pos
    }

    /// Reclaims all staged ranges with `timeline_val <= completed_timeline`.
    pub fn reclaim(&mut self, completed_timeline: u64) {
        while let Some(front) = self.pending.front() {
            if front.timeline_val <= completed_timeline {
                self.read_pos = front.end_virt;
                self.pending.pop_front();
            } else {
                break;
            }
        }
        if self.pending.is_empty() {
            self.write_pos = 0;
            self.read_pos = 0;
        }
    }

    /// Plans one or more `<= max_chunk_bytes` (default `<= 64 MiB`) ring slices covering
    /// `total_bytes`, marking `requires_recycle_submit = true` whenever a burst exceeds
    /// currently free ring capacity and must flush + recycle `StagingRing` mid-burst.
    pub fn alloc_chunked(
        &mut self,
        total_bytes: u64,
        timeline_val: u64,
    ) -> SmallVec<[StagingChunk; 4]> {
        let mut out = SmallVec::new();
        if total_bytes == 0 {
            return out;
        }

        let mut remaining = total_bytes;
        let mut src_offset = 0usize;
        while remaining > 0 {
            let chunk_len = remaining.min(self.max_chunk_bytes);
            let aligned_len = (chunk_len + 255) & !255;

            let phys_write = self.write_pos % self.capacity;
            let tail_contig = self.capacity - phys_write;
            let pad = if aligned_len > tail_contig {
                tail_contig
            } else {
                0
            };

            let mut requires_recycle_submit = false;
            if self.used_bytes() + pad + aligned_len > self.capacity {
                // Burst saturated the ring: caller flushes prior sub-batch and recycles
                // StagingRing on timeline completion before continuing at ring offset 0.
                requires_recycle_submit = true;
                self.pending.clear();
                self.read_pos = self.write_pos;
                let reset_phys = self.write_pos % self.capacity;
                if reset_phys != 0 {
                    self.write_pos += self.capacity - reset_phys;
                    self.read_pos = self.write_pos;
                }
            }

            let cur_phys = self.write_pos % self.capacity;
            let cur_tail = self.capacity - cur_phys;
            let cur_pad = if aligned_len > cur_tail { cur_tail } else { 0 };
            let start_virt = self.write_pos + cur_pad;
            let end_virt = start_virt + aligned_len;
            let staging_offset = start_virt % self.capacity;

            self.write_pos = end_virt;
            self.pending.push_back(PendingRingRegion {
                end_virt,
                timeline_val,
            });

            out.push(StagingChunk {
                staging_offset,
                src_offset,
                len: chunk_len,
                requires_recycle_submit,
            });

            src_offset += chunk_len as usize;
            remaining -= chunk_len;
        }
        out
    }

    /// Allocates one contiguous 256 B-aligned slice ONLY if free space exists without
    /// overwriting any in-flight region. Returns `None` if the ring is full.
    pub fn try_alloc_contiguous(&mut self, len: u64, timeline_val: u64) -> Option<u64> {
        if len == 0 {
            return Some(self.write_pos % self.capacity);
        }
        let aligned_len = len.checked_add(255)? & !255;
        if aligned_len > self.capacity {
            return None;
        }
        let phys_write = self.write_pos % self.capacity;
        let tail_contig = self.capacity - phys_write;
        let pad = if aligned_len > tail_contig {
            tail_contig
        } else {
            0
        };
        if self.used_bytes().checked_add(pad)?.checked_add(aligned_len)? > self.capacity {
            return None;
        }
        let start_virt = self.write_pos + pad;
        let end_virt = start_virt + aligned_len;
        let offset = start_virt % self.capacity;
        self.write_pos = end_virt;
        self.pending.push_back(PendingRingRegion {
            end_virt,
            timeline_val,
        });
        Some(offset)
    }
}

/// Non-sparse cached sysram `ReadbackRing` (`HOST_VISIBLE | HOST_CACHED`) holding active
/// `(MappingLease, ring_offset, len, retire_timeline)` readback entries.
pub struct ReadbackRing {
    ring: StagingRing,
    active_leases: VecDeque<(MappingLease, u64, u32, u64)>,
}

impl ReadbackRing {
    /// Creates a new cached sysram readback ring of `capacity` bytes (e.g., 16 MiB).
    pub fn new(capacity: u64) -> Self {
        Self {
            ring: StagingRing::new(capacity, capacity.min(MAX_STAGING_BURST_CHUNK_BYTES)),
            active_leases: VecDeque::new(),
        }
    }

    /// Reserves a slot in the cached readback ring for `lease`.
    /// Returns [`MemoryError::OutOfMemory`] if insufficient free space remains, ensuring
    /// active in-flight GPU readbacks are NEVER silently overwritten.
    pub fn reserve(
        &mut self,
        lease: MappingLease,
        len: u32,
        retire_timeline: u64,
    ) -> Result<u64, MemoryError> {
        let offset = self
            .ring
            .try_alloc_contiguous(len as u64, retire_timeline)
            .ok_or(MemoryError::OutOfMemory(
                "ReadbackRing full: wait for in-flight readbacks to retire",
            ))?;
        self.active_leases
            .push_back((lease, offset, len, retire_timeline));
        Ok(offset)
    }

    /// Reclaims completed readback entries whose timeline `<= completed_timeline`.
    pub fn reclaim(&mut self, completed_timeline: u64) {
        self.ring.reclaim(completed_timeline);
        while let Some(front) = self.active_leases.front() {
            if front.3 <= completed_timeline {
                self.active_leases.pop_front();
            } else {
                break;
            }
        }
    }

    /// Returns the number of currently pending readback leases.
    #[inline]
    pub fn pending_count(&self) -> usize {
        self.active_leases.len()
    }
}

// ============================================================================
// Shared 32 MiB Backing Unit Pool Helper
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct SlotResidencyRecord {
    frame: Option<FrameHandle>,
    state: SlotResidencyState,
    pinned: bool,
    last_used_seq: u64,
}

/// Manages 32 MiB sparse backing units and O(1) recycling + cold-slot eviction of 64 KiB
/// [`BackingSlot`]s.
pub(crate) struct SparseUnitPool {
    pub units: Vec<BackingUnitInfo>,
    free_slots: Vec<BackingSlot>,
    active_slots: usize,
    resident: FxHashMap<BackingSlot, SlotResidencyRecord>,
    lru_clock: u64,
    pending_evictions: Vec<EvictedSlot>,
    pub evicted_slots: u64,
    pub oom_failures: u64,
}

impl SparseUnitPool {
    pub fn new() -> Self {
        Self {
            units: Vec::new(),
            free_slots: Vec::new(),
            active_slots: 0,
            resident: FxHashMap::default(),
            lru_clock: 0,
            pending_evictions: Vec::new(),
            evicted_slots: 0,
            oom_failures: 0,
        }
    }

    pub fn unit_info(&self, unit_id: u16) -> Option<BackingUnitInfo> {
        self.units.get(unit_id as usize).copied()
    }

    fn next_lru_seq(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_clock
    }

    pub fn pop_free_slot(&mut self) -> Option<BackingSlot> {
        let slot = self.free_slots.pop()?;
        if let Some(u) = self.units.get_mut(slot.unit_id as usize) {
            u.allocated_slots += 1;
        }
        self.active_slots += 1;
        let seq = self.next_lru_seq();
        self.resident.insert(
            slot,
            SlotResidencyRecord {
                frame: None,
                state: SlotResidencyState::CpuDirty,
                pinned: false,
                last_used_seq: seq,
            },
        );
        Some(slot)
    }

    pub fn add_unit(
        &mut self,
        memory_type_index: u32,
        is_sysram_spill: bool,
        host_mapped: bool,
    ) -> Result<BackingSlot, MemoryError> {
        if self.units.len() >= u16::MAX as usize {
            return Err(MemoryError::CapacityExceeded {
                what: "SparseUnitPool::units",
                capacity: u16::MAX as usize,
            });
        }
        let unit_id = self.units.len() as u16;
        self.units.push(BackingUnitInfo {
            memory_type_index,
            is_sysram_spill,
            host_mapped,
            allocated_slots: 1,
        });
        // Push slots 1..512 onto the free list (slot 0 is returned immediately).
        for s in (1..SLOTS_PER_SPARSE_UNIT).rev() {
            self.free_slots.push(BackingSlot {
                unit_id,
                slot_in_unit: s,
            });
        }
        self.active_slots += 1;
        let slot = BackingSlot {
            unit_id,
            slot_in_unit: 0,
        };
        let seq = self.next_lru_seq();
        self.resident.insert(
            slot,
            SlotResidencyRecord {
                frame: None,
                state: SlotResidencyState::CpuDirty,
                pinned: false,
                last_used_seq: seq,
            },
        );
        Ok(slot)
    }

    pub fn free_slot(&mut self, slot: BackingSlot) {
        if self.resident.remove(&slot).is_some()
            && let Some(u) = self.units.get_mut(slot.unit_id as usize)
            && u.allocated_slots > 0
        {
            u.allocated_slots -= 1;
            self.active_slots = self.active_slots.saturating_sub(1);
            self.free_slots.push(slot);
        }
    }

    pub fn set_slot_residency(
        &mut self,
        slot: BackingSlot,
        frame: Option<FrameHandle>,
        state: SlotResidencyState,
        pinned: bool,
    ) {
        let seq = self.next_lru_seq();
        if let Some(rec) = self.resident.get_mut(&slot) {
            rec.frame = frame;
            rec.state = state;
            rec.pinned = pinned;
            rec.last_used_seq = seq;
        }
    }

    pub fn touch_slot(&mut self, slot: BackingSlot) {
        let seq = self.next_lru_seq();
        if let Some(rec) = self.resident.get_mut(&slot) {
            rec.last_used_seq = seq;
        }
    }

    /// Evicts one cold slot with strict priority:
    /// 1. unpinned `UnmappedDetached` (oldest `last_used_seq` first), then
    /// 2. unpinned `SharedClean` (LRU).
    ///
    /// Never evicts `GpuDirty`, `CpuDirty`, or any `pinned` slot.
    pub fn evict_cold_slot(&mut self) -> Option<EvictedSlot> {
        let mut best: Option<(u8, u64, BackingSlot, SlotResidencyRecord)> = None;
        for (&slot, &rec) in &self.resident {
            if rec.pinned {
                continue;
            }
            let tier = match rec.state {
                SlotResidencyState::UnmappedDetached => 0u8,
                SlotResidencyState::SharedClean => 1u8,
                SlotResidencyState::CpuDirty | SlotResidencyState::GpuDirty => continue,
            };
            let cand_key = (tier, rec.last_used_seq, slot.unit_id, slot.slot_in_unit);
            let is_better = match best {
                None => true,
                Some((bt, bseq, bslot, _)) => {
                    cand_key < (bt, bseq, bslot.unit_id, bslot.slot_in_unit)
                }
            };
            if is_better {
                best = Some((tier, rec.last_used_seq, slot, rec));
            }
        }

        let (_, _, victim_slot, victim_rec) = best?;
        self.free_slot(victim_slot);
        self.evicted_slots += 1;
        let evicted = EvictedSlot {
            slot: victim_slot,
            frame: victim_rec.frame,
            previous_state: victim_rec.state,
        };
        self.pending_evictions.push(evicted);
        Some(evicted)
    }

    pub fn drain_evicted_slots(&mut self) -> Vec<EvictedSlot> {
        std::mem::take(&mut self.pending_evictions)
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let mut vram = 0usize;
        let mut sysram = 0usize;
        for u in &self.units {
            if u.is_sysram_spill {
                sysram += 1;
            } else {
                vram += 1;
            }
        }
        (vram, sysram, self.active_slots)
    }
}

//! Live 32 MiB `VkDeviceMemory` sparse backing unit pool (`LiveBackingPool`) and non-sparse
//! `StagingRing` / `ReadbackRing` linear ring buffers (`LiveRingBuffer`).
//!
//! Hard invariants:
//! - Zero vendor IDs or vendor names; memory types are selected strictly from probed Vulkan facts.
//! - `DeviceLocalStagedSparse` NEVER calls `vkMapMemory` on 32 MiB sparse backing units.
//! - All ring buffers use `CONCURRENT` sharing across `device.queues().unique_family_indices()`.

use std::ptr::NonNull;
use std::sync::Arc;

use ash::vk;
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::{FilteredHeapSpan, SparseRange, VulkanDevice};
use vk_memory::backing::device_local_staged::DeviceLocalStagedSparse;
use vk_memory::backing::headless_lavapipe::HeadlessLavapipeSparse;
use vk_memory::backing::rebar_host_sparse::RebarHostSparse;
use vk_memory::{
    BackingSlot, DEFAULT_STAGING_RING_BYTES, FrameHandle, MappingDelta, MemoryBackingKind,
    MemoryBackingStrategy, MemoryBudgetTracker, MemoryError, PAGE_SIZE, PhysFrameId,
    SPARSE_UNIT_BYTES, SlotResidencyState, select_backing_kind, select_memory_type,
    vk_memory_allocate_flags_info,
};
use vk_scheduler::SparseBatch;

use crate::error::BridgeError;
use crate::sparse_bridge::arena::LiveSparseArena;
use crate::submitter::map_vk_err;

/// Default cached sysram `ReadbackRing` byte size matching `RebarHostSparse` / `DeviceLocalStagedSparse`.
pub const DEFAULT_READBACK_RING_BYTES: u64 = 16 * 1024 * 1024;
/// Default `HeadlessLavapipeSparse` staging ring byte size.
pub const LAVAPIPE_STAGING_RING_BYTES: u64 = 32 * 1024 * 1024;
/// Default `HeadlessLavapipeSparse` readback ring byte size.
pub const LAVAPIPE_READBACK_RING_BYTES: u64 = 8 * 1024 * 1024;

#[inline]
const fn slot_byte_offset(slot: BackingSlot) -> u64 {
    (slot.slot_in_unit as u64) * PAGE_SIZE
}

/// One live 32 MiB `VkDeviceMemory` backing unit allocated for sparse `BackingSlot`s.
pub struct LiveBackingUnit {
    pub unit_id: u16,
    pub memory: vk::DeviceMemory,
    pub memory_type_index: u32,
    pub mapped_ptr: Option<NonNull<u8>>,
    pub is_coherent: bool,
}

// SAFETY: `LiveBackingUnit` is strictly serialized inside `LiveSparseBridge`'s mutex; its
// persistently mapped pointer (when present) remains valid until `destroy()` unmaps and frees it.
unsafe impl Send for LiveBackingUnit {}

/// One live non-sparse linear host-mapped ring buffer (`StagingRing` or `ReadbackRing`).
pub struct LiveRingBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub mapped_ptr: NonNull<u8>,
    pub is_coherent: bool,
}

// SAFETY: `LiveRingBuffer` is strictly serialized inside `LiveSparseBridge`'s mutex; its mapped
// pointer remains valid until `destroy()` unmaps, destroys the buffer, and frees its memory.
unsafe impl Send for LiveRingBuffer {}

impl LiveRingBuffer {
    /// Allocates a non-sparse `CONCURRENT` linear buffer and maps it persistently.
    pub fn new(
        device: &VulkanDevice,
        size: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<Self, BridgeError> {
        let families = device.queues().unique_family_indices();
        let mut ci = vk::BufferCreateInfo::default().size(size).usage(usage);
        if families.len() > 1 {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families);
        } else {
            ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        // SAFETY: `ci` has valid size, usage, and queue-family slice on `device`.
        let buffer = unsafe { device.raw().create_buffer(&ci, None) }
            .map_err(|r| map_vk_err("vkCreateBuffer(ring)", r))?;
        // SAFETY: `buffer` is valid on `device`.
        let reqs = unsafe { device.raw().get_buffer_memory_requirements(buffer) };
        let facts = device.vulkan_memory_facts();
        let mem_type =
            select_memory_type(facts, reqs.memory_type_bits, required, preferred, reqs.size)
                .or_else(|| {
                    select_memory_type(
                        facts,
                        reqs.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE,
                        preferred,
                        reqs.size,
                    )
                })
                .ok_or_else(|| {
                    // SAFETY: Clean up `buffer` before returning error.
                    unsafe { device.raw().destroy_buffer(buffer, None) };
                    BridgeError::Memory(MemoryError::IncompatibleCapabilities(
                        "no suitable HOST_VISIBLE memory type for sparse bridge ring buffer".into(),
                    ))
                })?;
        let is_coherent = facts
            .memory_types
            .iter()
            .find(|mt| mt.index == mem_type)
            .is_some_and(|mt| {
                mt.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            });

        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_info` uses validated `mem_type` and `reqs.size`.
        let memory = match unsafe { device.raw().allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: Clean up `buffer` on allocation failure.
                unsafe { device.raw().destroy_buffer(buffer, None) };
                return Err(map_vk_err("vkAllocateMemory(ring)", r));
            }
        };
        // SAFETY: `buffer` and `memory` were just created with matching requirements.
        if let Err(r) = unsafe { device.raw().bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up `buffer` and `memory` on bind failure.
            unsafe {
                device.raw().destroy_buffer(buffer, None);
                device.raw().free_memory(memory, None);
            }
            return Err(map_vk_err("vkBindBufferMemory(ring)", r));
        }
        // SAFETY: `memory` is `HOST_VISIBLE` and has `reqs.size >= size` bytes.
        let raw_ptr = match unsafe {
            device
                .raw()
                .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
        } {
            Ok(p) => p as *mut u8,
            Err(r) => {
                // SAFETY: Clean up `buffer` and `memory` on map failure.
                unsafe {
                    device.raw().destroy_buffer(buffer, None);
                    device.raw().free_memory(memory, None);
                }
                return Err(map_vk_err("vkMapMemory(ring)", r));
            }
        };
        let mapped_ptr = NonNull::new(raw_ptr).ok_or_else(|| {
            // SAFETY: Clean up `buffer` and `memory` on null map pointer.
            unsafe {
                device.raw().unmap_memory(memory);
                device.raw().destroy_buffer(buffer, None);
                device.raw().free_memory(memory, None);
            }
            BridgeError::InvalidArgument("vkMapMemory(ring) returned null pointer".into())
        })?;
        Ok(Self {
            buffer,
            memory,
            size,
            mapped_ptr,
            is_coherent,
        })
    }

    /// Copies `bytes` into the ring at `offset` (flushing non-coherent memory if needed).
    pub fn write(&self, device: &VulkanDevice, offset: u64, bytes: &[u8]) -> Result<(), BridgeError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| BridgeError::InvalidArgument("ring write overflow".into()))?;
        if end > self.size {
            return Err(BridgeError::InvalidArgument(format!(
                "ring write [{offset}..{end}) exceeds ring size {}",
                self.size
            )));
        }
        // SAFETY: `offset..end` lies strictly within the `self.size`-byte mapped allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.mapped_ptr.as_ptr().add(offset as usize),
                bytes.len(),
            );
        }
        if !self.is_coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: `self.memory` is currently mapped.
            unsafe { device.raw().flush_mapped_memory_ranges(&range) }
                .map_err(|r| map_vk_err("vkFlushMappedMemoryRanges", r))?;
        }
        Ok(())
    }

    /// Reads `len` bytes from the ring at `offset` (invalidating non-coherent memory first).
    pub fn read(
        &self,
        device: &VulkanDevice,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, BridgeError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| BridgeError::InvalidArgument("ring read overflow".into()))?;
        if end > self.size {
            return Err(BridgeError::InvalidArgument(format!(
                "ring read [{offset}..{end}) exceeds ring size {}",
                self.size
            )));
        }
        if !self.is_coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(self.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: `self.memory` is currently mapped.
            unsafe { device.raw().invalidate_mapped_memory_ranges(&range) }
                .map_err(|r| map_vk_err("vkInvalidateMappedMemoryRanges", r))?;
        }
        let mut out = vec![0u8; len];
        // SAFETY: `offset..end` lies strictly within the `self.size`-byte mapped allocation.
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.mapped_ptr.as_ptr().add(offset as usize),
                out.as_mut_ptr(),
                len,
            );
        }
        Ok(out)
    }

    /// Unmaps, destroys the `VkBuffer`, and frees `VkDeviceMemory` (caller guarantees GPU idle).
    pub fn destroy(self, device: &VulkanDevice) {
        // SAFETY: Caller guarantees device is idle and no submissions reference this ring.
        unsafe {
            device.raw().unmap_memory(self.memory);
            device.raw().destroy_buffer(self.buffer, None);
            device.raw().free_memory(self.memory, None);
        }
    }
}

/// Constructed `vkQueueBindSparse` batch paired with exact touched frames and chronologically
/// ordered `(page_va, is_bound)` updates for `bound_pages`.
#[derive(Default)]
pub struct PreparedSparseBindBatch {
    pub batch: SparseBatch,
    pub touched_frames: Vec<PhysFrameId>,
    pub page_updates: Vec<(u64, bool)>,
}

/// Manages the capability-selected [`MemoryBackingStrategy`], live 32 MiB `VkDeviceMemory` units,
/// physical-frame-to-`BackingSlot` mapping, and lazy `StagingRing` / `ReadbackRing` buffers.
pub struct LiveBackingPool {
    device: Arc<VulkanDevice>,
    pub strategy: Box<dyn MemoryBackingStrategy>,
    pub budget: MemoryBudgetTracker,
    pub units: FxHashMap<u16, LiveBackingUnit>,
    pub frame_slots: FxHashMap<FrameHandle, BackingSlot>,
    /// Live VA -> `FrameHandle` table inside the arena (enables VA lookup for `vkCmdCopyBuffer`).
    pub va_to_frame: FxHashMap<u64, FrameHandle>,
    /// Live `FrameHandle` -> mapped guest VAs inside the arena.
    pub frame_to_vas: FxHashMap<FrameHandle, Vec<u64>>,
    /// Dedicated `< 4 GiB` filtered descriptor-heap page VA -> `BackingSlot`.
    pub filtered_page_slots: FxHashMap<u64, BackingSlot>,
    /// Slots that have been assigned to at least one frame; any subsequent assignment of a slot
    /// in this set is a recycled slot whose VRAM may contain stale non-zero bytes and must be
    /// zero-initialized before lazy zero-page elision can rely on it.
    pub ever_assigned_slots: FxHashSet<BackingSlot>,
    /// Newly bound frames whose `BackingSlot` must be zero-filled (either via direct host zero
    /// when host-mapped & GPU-idle, or via GPU `vkCmdFillBuffer` with 0 staging bytes) before any
    /// shader or staged copy touches the page.
    pub pending_gpu_zero_frames: FxHashSet<FrameHandle>,
    /// Filtered descriptor-heap page VAs whose recycled or unmapped `BackingSlot` must be
    /// zero-filled before first use.
    pub pending_gpu_zero_filtered_vas: FxHashSet<u64>,
    pub staging_ring: Option<LiveRingBuffer>,
    pub readback_ring: Option<LiveRingBuffer>,
    /// Highest `bridge_timeline` at which `StagingRing` overflowed/wrapped; while strictly greater
    /// than `last_reclaimed_timeline`, all staged uploads route to transient overflow buffers so
    /// pre-wrap live `StagingRing` bytes are never overwritten.
    pub staging_overflow_until_timeline: u64,
    /// Highest contiguous `bridge_timeline` already passed to `strategy.reclaim_completed()`.
    pub last_reclaimed_timeline: u64,
    capture_replay: bool,
    pub sparse_binds_submitted: u64,
    pub sparse_unbinds_submitted: u64,
}

impl LiveBackingPool {
    /// Builds a [`LiveBackingPool`] using the capability-selected (or forced) [`MemoryBackingKind`].
    pub fn new(
        device: Arc<VulkanDevice>,
        forced_strategy: Option<MemoryBackingKind>,
        capture_replay: bool,
    ) -> Result<Self, BridgeError> {
        let facts = device.vulkan_memory_facts();
        let kind = select_backing_kind(facts, forced_strategy)?;
        let strategy: Box<dyn MemoryBackingStrategy> = match kind {
            MemoryBackingKind::RebarHostSparse => Box::new(RebarHostSparse::try_new(facts)?),
            MemoryBackingKind::DeviceLocalStagedSparse => {
                Box::new(DeviceLocalStagedSparse::try_new(facts)?)
            }
            MemoryBackingKind::HeadlessLavapipeSparse => {
                Box::new(HeadlessLavapipeSparse::try_new(facts, true)?)
            }
        };
        let vram_heap_size = facts
            .memory_heaps
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .or_else(|| facts.memory_heaps.iter().map(|h| h.size).max())
            .unwrap_or(2 * 1024 * 1024 * 1024);
        let mut budget = MemoryBudgetTracker::new(vram_heap_size, facts.has_memory_budget);
        if let Some(snap) = device.query_memory_budget()
            && let Some(&(max_b, max_u)) = snap.heaps.iter().max_by_key(|h| h.0)
            && max_b > 0
        {
            budget.update_driver_budget(max_b, max_u);
        }
        Ok(Self {
            device,
            strategy,
            budget,
            units: FxHashMap::default(),
            frame_slots: FxHashMap::default(),
            va_to_frame: FxHashMap::default(),
            frame_to_vas: FxHashMap::default(),
            filtered_page_slots: FxHashMap::default(),
            ever_assigned_slots: FxHashSet::default(),
            pending_gpu_zero_frames: FxHashSet::default(),
            pending_gpu_zero_filtered_vas: FxHashSet::default(),
            staging_ring: None,
            readback_ring: None,
            staging_overflow_until_timeline: 0,
            last_reclaimed_timeline: 0,
            capture_replay,
            sparse_binds_submitted: 0,
            sparse_unbinds_submitted: 0,
        })
    }

    /// Ensures the 32 MiB `VkDeviceMemory` backing unit for `unit_id` exists in Vulkan.
    pub fn ensure_unit(&mut self, unit_id: u16) -> Result<&LiveBackingUnit, BridgeError> {
        if !self.units.contains_key(&unit_id) {
            let info = self.strategy.unit_info(unit_id).ok_or_else(|| {
                BridgeError::InvalidArgument(format!("unknown sparse backing unit_id {unit_id}"))
            })?;
            let mut flags_info = vk_memory_allocate_flags_info(self.capture_replay);
            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(SPARSE_UNIT_BYTES)
                .memory_type_index(info.memory_type_index)
                .push_next(&mut flags_info);
            // SAFETY: `alloc_info` uses a probed valid memory type and `SPARSE_UNIT_BYTES` (32 MiB).
            let memory = unsafe { self.device.raw().allocate_memory(&alloc_info, None) }
                .map_err(|r| map_vk_err("vkAllocateMemory(sparse_unit)", r))?;

            let facts = self.device.vulkan_memory_facts();
            let is_coherent = facts
                .memory_types
                .iter()
                .find(|mt| mt.index == info.memory_type_index)
                .is_some_and(|mt| {
                    mt.property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
                });

            // HARD INVARIANT: NEVER call `vkMapMemory` on `DeviceLocalStagedSparse` units!
            let mapped_ptr = if self.strategy.allows_host_map_sparse_units() && info.host_mapped {
                // SAFETY: Strategy guarantees `info.memory_type_index` is `HOST_VISIBLE`.
                let ptr = unsafe {
                    self.device
                        .raw()
                        .map_memory(memory, 0, SPARSE_UNIT_BYTES, vk::MemoryMapFlags::empty())
                }
                .map_err(|r| {
                    // SAFETY: Clean up `memory` on map failure.
                    unsafe { self.device.raw().free_memory(memory, None) };
                    map_vk_err("vkMapMemory(sparse_unit)", r)
                })?;
                let mapped = NonNull::new(ptr as *mut u8).ok_or_else(|| {
                    // SAFETY: Clean up `memory` on null pointer.
                    unsafe {
                        self.device.raw().unmap_memory(memory);
                        self.device.raw().free_memory(memory, None);
                    }
                    BridgeError::InvalidArgument("vkMapMemory(sparse unit) returned null".into())
                })?;
                // Guarantee freshly allocated host-mapped units start all-zero (portable across
                // drivers that do not zero `vkAllocateMemory`) before any slot is bound on GPU.
                // SAFETY: `mapped` points to `SPARSE_UNIT_BYTES` exclusively owned by this new unit.
                unsafe {
                    std::ptr::write_bytes(mapped.as_ptr(), 0, SPARSE_UNIT_BYTES as usize);
                }
                if !is_coherent {
                    let range = [vk::MappedMemoryRange::default()
                        .memory(memory)
                        .offset(0)
                        .size(vk::WHOLE_SIZE)];
                    // SAFETY: `memory` is currently mapped.
                    unsafe { self.device.raw().flush_mapped_memory_ranges(&range) }
                        .map_err(|r| map_vk_err("vkFlushMappedMemoryRanges(zero_unit)", r))?;
                }
                Some(mapped)
            } else {
                None
            };

            self.units.insert(
                unit_id,
                LiveBackingUnit {
                    unit_id,
                    memory,
                    memory_type_index: info.memory_type_index,
                    mapped_ptr,
                    is_coherent,
                },
            );
        }
        Ok(self.units.get(&unit_id).expect("unit just inserted"))
    }

    /// Lazily creates the non-sparse host-visible `StagingRing` `VkBuffer` on first staged upload.
    pub fn ensure_staging_ring(&mut self) -> Result<&LiveRingBuffer, BridgeError> {
        if self.staging_ring.is_none() {
            let size = match self.strategy.kind() {
                MemoryBackingKind::HeadlessLavapipeSparse => LAVAPIPE_STAGING_RING_BYTES,
                _ => DEFAULT_STAGING_RING_BYTES,
            };
            let buf = LiveRingBuffer::new(
                &self.device,
                size,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )?;
            self.staging_ring = Some(buf);
        }
        Ok(self.staging_ring.as_ref().expect("staging ring allocated"))
    }

    /// Lazily creates the non-sparse cached sysram `ReadbackRing` `VkBuffer` on first readback.
    pub fn ensure_readback_ring(&mut self) -> Result<&LiveRingBuffer, BridgeError> {
        if self.readback_ring.is_none() {
            let size = match self.strategy.kind() {
                MemoryBackingKind::HeadlessLavapipeSparse => LAVAPIPE_READBACK_RING_BYTES,
                _ => DEFAULT_READBACK_RING_BYTES,
            };
            let buf = LiveRingBuffer::new(
                &self.device,
                size,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_CACHED,
                vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            self.readback_ring = Some(buf);
        }
        Ok(self.readback_ring.as_ref().expect("readback ring allocated"))
    }

    /// Ensures `frame` has a 64 KiB `BackingSlot` and allocated 32 MiB Vulkan backing unit.
    pub fn ensure_frame_slot(
        &mut self,
        frame: FrameHandle,
    ) -> Result<(BackingSlot, vk::DeviceMemory), BridgeError> {
        let slot = if let Some(&existing) = self.frame_slots.get(&frame) {
            self.strategy.touch_slot(existing);
            existing
        } else {
            let slot = self.strategy.allocate_slot(&mut self.budget)?;
            let was_recycled = !self.ever_assigned_slots.insert(slot);
            if was_recycled || !self.strategy.allows_host_map_sparse_units() {
                self.pending_gpu_zero_frames.insert(frame);
            }
            self.strategy
                .set_slot_residency(slot, Some(frame), SlotResidencyState::CpuDirty, false);
            self.frame_slots.insert(frame, slot);
            slot
        };
        let memory = self.ensure_unit(slot.unit_id)?.memory;
        Ok((slot, memory))
    }

    /// Zero-fills an entire 64 KiB persistently mapped `RebarHostSparse` slot directly on CPU.
    pub fn direct_zero_slot(&mut self, slot: BackingSlot) -> Result<(), BridgeError> {
        let unit = self.ensure_unit(slot.unit_id)?;
        let base_ptr = unit.mapped_ptr.ok_or_else(|| {
            BridgeError::InvalidArgument(format!(
                "direct host zero attempted on unmapped sparse unit {}",
                slot.unit_id
            ))
        })?;
        let byte_off = slot_byte_offset(slot) as usize;
        // SAFETY: `slot_byte_offset(slot) + PAGE_SIZE <= SPARSE_UNIT_BYTES` and `base_ptr` is
        // the live persistent mapping of this 32 MiB unit.
        unsafe {
            std::ptr::write_bytes(base_ptr.as_ptr().add(byte_off), 0, PAGE_SIZE as usize);
        }
        if !unit.is_coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(unit.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: `unit.memory` is currently mapped.
            unsafe { self.device.raw().flush_mapped_memory_ranges(&range) }
                .map_err(|r| map_vk_err("vkFlushMappedMemoryRanges(zero_slot)", r))?;
        }
        Ok(())
    }

    /// Writes `bytes` directly into a persistently mapped `RebarHostSparse` slot at `page_offset`.
    pub fn direct_write_slot(
        &mut self,
        slot: BackingSlot,
        page_offset: u32,
        bytes: &[u8],
    ) -> Result<(), BridgeError> {
        if bytes.is_empty() {
            return Ok(());
        }
        let end = (page_offset as usize)
            .checked_add(bytes.len())
            .ok_or_else(|| BridgeError::InvalidArgument("direct slot write overflow".into()))?;
        if end > PAGE_SIZE as usize {
            return Err(BridgeError::InvalidArgument(format!(
                "direct slot write [{page_offset}..{end}) exceeds 64 KiB page"
            )));
        }
        let unit = self.ensure_unit(slot.unit_id)?;
        let base_ptr = unit.mapped_ptr.ok_or_else(|| {
            BridgeError::InvalidArgument(format!(
                "direct host write attempted on unmapped sparse unit {}",
                slot.unit_id
            ))
        })?;
        let byte_off = (slot_byte_offset(slot) as usize) + (page_offset as usize);
        // SAFETY: `slot_byte_offset(slot) + page_offset + bytes.len() <= SPARSE_UNIT_BYTES` and
        // `base_ptr` is the live persistent mapping of this 32 MiB unit.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                base_ptr.as_ptr().add(byte_off),
                bytes.len(),
            );
        }
        if !unit.is_coherent {
            let range = [vk::MappedMemoryRange::default()
                .memory(unit.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE)];
            // SAFETY: `unit.memory` is currently mapped.
            unsafe { self.device.raw().flush_mapped_memory_ranges(&range) }
                .map_err(|r| map_vk_err("vkFlushMappedMemoryRanges", r))?;
        }
        Ok(())
    }

    /// Unbinds any cold slots evicted during `allocate_slot` and appends chronological unbind records.
    fn drain_evicted_into_batch(
        &mut self,
        arena: &LiveSparseArena,
        batch: &mut SparseBatch,
        page_updates: &mut Vec<(u64, bool)>,
    ) {
        for evicted in self.strategy.drain_evicted_slots() {
            if let Some(frame) = evicted.frame {
                self.frame_slots.remove(&frame);
                self.pending_gpu_zero_frames.remove(&frame);
                if let Some(vas) = self.frame_to_vas.remove(&frame) {
                    for va in vas {
                        self.va_to_frame.remove(&va);
                        if let Some((buffer, tr, chunk_size)) = arena.translate(va) {
                            batch.push_unbind(
                                buffer,
                                SparseRange::new(tr.buffer_offset, PAGE_SIZE),
                                Some(chunk_size),
                                Some(frame.id),
                            );
                            page_updates.push((va, false));
                            self.sparse_unbinds_submitted += 1;
                        }
                    }
                }
            }
        }
    }

    /// Converts drained [`MappingDelta`] records into a [`PreparedSparseBindBatch`] ready for
    /// `SchedulerHandle::submit_sparse` and exact chronological `bound_pages` tracking.
    pub fn build_sparse_batch_for_deltas(
        &mut self,
        arena: &LiveSparseArena,
        deltas: &[MappingDelta],
    ) -> Result<PreparedSparseBindBatch, BridgeError> {
        let mut batch = SparseBatch::new();
        let mut touched: Vec<PhysFrameId> = Vec::new();
        let mut touched_set: FxHashSet<PhysFrameId> = FxHashSet::default();
        let mut page_updates: Vec<(u64, bool)> = Vec::new();

        for delta in deltas {
            let page_va = delta.va & !(PAGE_SIZE - 1);
            let Some((buffer, tr, chunk_size)) = arena.translate(page_va) else {
                continue;
            };

            if let Some(old_frame) = self.va_to_frame.remove(&page_va)
                && let Some(vas) = self.frame_to_vas.get_mut(&old_frame)
            {
                vas.retain(|&v| v != page_va);
                if vas.is_empty() {
                    self.frame_to_vas.remove(&old_frame);
                    if let Some(&slot) = self.frame_slots.get(&old_frame) {
                        self.strategy.set_slot_residency(
                            slot,
                            Some(old_frame),
                            SlotResidencyState::UnmappedDetached,
                            false,
                        );
                    }
                }
            }

            if let Some(new_frame) = delta.new_frame {
                let (slot, memory) = self.ensure_frame_slot(new_frame)?;
                self.va_to_frame.insert(page_va, new_frame);
                let vas = self.frame_to_vas.entry(new_frame).or_default();
                if !vas.contains(&page_va) {
                    vas.push(page_va);
                }
                batch.push_bind(
                    buffer,
                    tr.buffer_offset,
                    PAGE_SIZE,
                    memory,
                    slot_byte_offset(slot),
                    Some(new_frame.id),
                );
                if touched_set.insert(new_frame.id) {
                    touched.push(new_frame.id);
                }
                page_updates.push((page_va, true));
                self.sparse_binds_submitted += 1;
            } else {
                let old_id = delta.old_frame.map(|f| f.id);
                batch.push_unbind(
                    buffer,
                    SparseRange::new(tr.buffer_offset, PAGE_SIZE),
                    Some(chunk_size),
                    old_id,
                );
                if let Some(fid) = old_id
                    && touched_set.insert(fid)
                {
                    touched.push(fid);
                }
                page_updates.push((page_va, false));
                self.sparse_unbinds_submitted += 1;
            }
        }

        // Unbind any cold slots evicted under VRAM pressure during `allocate_slot`.
        self.drain_evicted_into_batch(arena, &mut batch, &mut page_updates);
        Ok(PreparedSparseBindBatch {
            batch,
            touched_frames: touched,
            page_updates,
        })
    }

    /// Allocates and builds a [`PreparedSparseBindBatch`] binding the `< 4 GiB` mapped pages of a
    /// dual-home filtered descriptor heap (leaving its 64 MiB guard tail strictly unbound),
    /// including any cold frames evicted under VRAM pressure.
    pub fn bind_filtered_heap_pages(
        &mut self,
        arena: &LiveSparseArena,
        span: FilteredHeapSpan,
    ) -> Result<PreparedSparseBindBatch, BridgeError> {
        let mut batch = SparseBatch::new();
        let mut page_updates = Vec::new();
        let mut page_va = span.filtered_va;
        while page_va < span.mapped_end_va() {
            if !self.filtered_page_slots.contains_key(&page_va) {
                let slot = self.strategy.allocate_slot(&mut self.budget)?;
                let newly_assigned = self.ever_assigned_slots.insert(slot);
                let needs_zero = !newly_assigned || !self.strategy.allows_host_map_sparse_units();
                self.strategy
                    .set_slot_residency(slot, None, SlotResidencyState::SharedClean, true);
                let memory = self.ensure_unit(slot.unit_id)?.memory;
                if let Some((buffer, tr, _)) = arena.translate(page_va) {
                    batch.push_bind(
                        buffer,
                        tr.buffer_offset,
                        PAGE_SIZE,
                        memory,
                        slot_byte_offset(slot),
                        None,
                    );
                    page_updates.push((page_va, true));
                    self.sparse_binds_submitted += 1;
                }
                self.filtered_page_slots.insert(page_va, slot);
                if needs_zero {
                    self.pending_gpu_zero_filtered_vas.insert(page_va);
                }
            }
            page_va = page_va.saturating_add(PAGE_SIZE);
        }
        self.drain_evicted_into_batch(arena, &mut batch, &mut page_updates);
        Ok(PreparedSparseBindBatch {
            batch,
            touched_frames: Vec::new(),
            page_updates,
        })
    }

    /// Unmaps and frees all allocated 32 MiB backing units and ring buffers (caller guarantees idle).
    pub fn destroy(&mut self) {
        if let Some(staging) = self.staging_ring.take() {
            staging.destroy(&self.device);
        }
        if let Some(readback) = self.readback_ring.take() {
            readback.destroy(&self.device);
        }
        for (_, unit) in self.units.drain() {
            // SAFETY: Caller guarantees device is idle and all sparse buffers are destroyed/idle.
            unsafe {
                if unit.mapped_ptr.is_some() {
                    self.device.raw().unmap_memory(unit.memory);
                }
                self.device.raw().free_memory(unit.memory, None);
            }
        }
        self.frame_slots.clear();
        self.va_to_frame.clear();
        self.frame_to_vas.clear();
        self.filtered_page_slots.clear();
        self.ever_assigned_slots.clear();
        self.pending_gpu_zero_frames.clear();
        self.pending_gpu_zero_filtered_vas.clear();
    }

    /// Re-queues GPU zero-fills for still-bound `frames` and `filtered_vas` after an aborted submit.
    pub fn restore_pending_zeros(&mut self, frames: Vec<FrameHandle>, filtered_vas: Vec<u64>) {
        for frame in frames {
            if self.frame_slots.contains_key(&frame) {
                self.pending_gpu_zero_frames.insert(frame);
            }
        }
        for va in filtered_vas {
            if self.filtered_page_slots.contains_key(&va) {
                self.pending_gpu_zero_filtered_vas.insert(va);
            }
        }
    }
}

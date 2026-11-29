//! Unified SoA 64 KiB `AddressSpace`, Level 5 `FrameMeta`, Level 0 `FrameQueueUseTable`,
//! `xmem` map/unmap/remap protocol, RAII `KernelWritePin`, and lock-free Level 6 VEH handler.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::error::MemoryError;
use crate::host_alloc::HostVec;
use crate::lock::{
    DEFAULT_SUBMIT_CREDITS, LEVEL_ADDRESS_SPACE, LEVEL_SUBMIT_SNAPSHOT, LeveledLock,
    LeveledRwLock, ProtectStripeLock, SubmitCredits,
};
use crate::protect::PageProtectOps;
use crate::radix::{
    AtomicDirtyBitset, FrameState, FrameWatchEntry, MAP_FLAG_IS_MEM_MAPPED, MAP_FLAG_ORIG_EXEC,
    VaLeaf, VaRadixTable,
};
use crate::section::SectionView;
use crate::snapshot::SnapshotState;
use crate::snapshot_ring::DEFAULT_SNAPSHOT_RING_BYTES;
use crate::va_map::{
    BackingSlot, FrameHandle, GuestPageNumber, MAX_GUEST_VA, MappingLease, NUM_PROTECT_STRIPES,
    PAGE_SIZE, PhysFrameId, TextureId, align_down_page, va_stripe_index,
};

/// Default fixed physical-frame capacity (262,144 frames = 16 GiB at 64 KiB/frame).
pub const DEFAULT_MAX_FRAMES: usize = 262_144;

/// Maximum active Vulkan queues tracked in Level 0 [`FrameQueueUseTable`].
pub const MAX_QUEUES: usize = 8;

/// Coarse ownership hint for mixed CPU/GPU pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WritePolicy {
    /// Primarily written by CPU (e.g., upload/staging/constants).
    CpuPreferred,
    /// Primarily written by GPU (`WriteValue`, UAV stores, render/copy destinations).
    GpuPreferred,
}

/// Outcome returned by [`AddressSpace::handle_veh_write_fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VehAction {
    /// Fault VA was untracked or not guarded; pass to next handler / crash reporter.
    ContinueSearch,
    /// Fault was handled cleanly by restoring write permissions; resume execution.
    ContinueExecution,
}

/// Level 5 cold structural metadata for a 64 KiB physical frame.
/// NEVER touched by VEH or while holding Level 6 stripes.
pub struct FrameMeta {
    /// Monotonic generation for this physical frame slot (prevents ABA on slot reuse).
    pub frame_gen: u32,
    /// Assigned sparse GPU backing slot, if backed.
    pub backing: Option<BackingSlot>,
    /// Always-readable internal section view (survives concurrent VA unmap).
    pub host_section: Option<Arc<SectionView>>,
    /// Readable host VA (`host_section.host_va()` or private VA).
    pub host_primary_va: usize,
    /// All guest VA aliases currently mapped to this physical frame: `(va, reservation_id)`.
    pub aliased_vas: SmallVec<[(u64, u32); 2]>,
    /// Dependent textures registered on this frame for zero-polling invalidation push.
    pub dependent_textures: SmallVec<[TextureId; 2]>,
    /// Coarse CPU vs GPU write ownership preference.
    pub write_policy: WritePolicy,
    /// Whether this frame is backed by a `MEM_MAPPED` section (`true`) or `MEM_PRIVATE` (`false`).
    pub is_mem_mapped: bool,
    /// Set to `true` when the owning guest page / physical allocation has been freed;
    /// once `detached && aliased_vas.is_empty() && kernel_pin_count == 0`, the internal
    /// slot is recycled safely.
    pub detached: bool,
    /// Set to `true` once pushed onto `pending_recycle_frames` (awaiting `kernel_pin_count == 0`).
    pub(crate) pending_recycle: bool,
}

/// Ordered virtual-mapping change logged under Level 5 so `QueueScheduler` replays sparse
/// binds strictly up to each submission's `submit_space_seq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingDelta {
    /// Monotonic address-space sequence number for this mutation.
    pub space_seq: u64,
    /// Guest virtual address (64 KiB aligned).
    pub va: u64,
    /// Previous physical frame handle, if any.
    pub old_frame: Option<FrameHandle>,
    /// New physical frame handle, or `None` for unmap.
    pub new_frame: Option<FrameHandle>,
}

/// Registered `MEM_PRIVATE` virtual region watched via `GetWriteWatch(RESET)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateRegion {
    /// Page-aligned base VA.
    pub base_va: u64,
    /// Page-aligned byte length.
    pub byte_len: u64,
    /// Owning reservation ID.
    pub reservation_id: u32,
}

/// Level 0 (`QueueScheduler`-private) per-frame GPU-use tracker.
/// Zero locks; tracks each active queue's independent Vulkan timeline value separately
/// (never conflating timeline numbers across queues).
pub struct FrameQueueUseTable {
    last_gpu_use: Vec<[u64; MAX_QUEUES]>,
}

impl FrameQueueUseTable {
    /// Creates a new tracker for `max_frames` physical frames.
    pub fn new(max_frames: usize) -> Self {
        Self {
            last_gpu_use: vec![[0u64; MAX_QUEUES]; max_frames],
        }
    }

    /// Records that `queue_idx` submitted GPU work touching `frame_id` at `timeline_val`.
    #[inline]
    pub fn record_use(&mut self, frame_id: PhysFrameId, queue_idx: usize, timeline_val: u64) {
        debug_assert!(queue_idx < MAX_QUEUES);
        if let Some(row) = self.last_gpu_use.get_mut(frame_id.index()) {
            row[queue_idx] = row[queue_idx].max(timeline_val);
        }
    }

    /// Returns `true` if ANY queue still has in-flight GPU work touching `frame_id`.
    #[inline]
    pub fn in_flight_on_any_queue(
        &self,
        frame_id: PhysFrameId,
        completed: &[u64; MAX_QUEUES],
    ) -> bool {
        let Some(row) = self.last_gpu_use.get(frame_id.index()) else {
            return false;
        };
        for q in 0..MAX_QUEUES {
            if row[q] > completed[q] {
                return true;
            }
        }
        false
    }

    /// Collects all `(queue_idx, required_timeline_val)` waits on OTHER queues (`q != target_queue`)
    /// that still have in-flight work on `frame_id` (§3.3 Step 5 cross-queue wait requirement).
    pub fn cross_queue_waits(
        &self,
        frame_id: PhysFrameId,
        target_queue: usize,
        completed: &[u64; MAX_QUEUES],
    ) -> SmallVec<[(usize, u64); MAX_QUEUES]> {
        let mut waits = SmallVec::new();
        let Some(row) = self.last_gpu_use.get(frame_id.index()) else {
            return waits;
        };
        for (q, (&used, &done)) in row.iter().zip(completed.iter()).enumerate() {
            if q != target_queue && used > done {
                waits.push((q, used));
            }
        }
        waits
    }
}

pub(crate) struct AddressSpaceMeta {
    pub frames: Vec<Option<FrameMeta>>,
    pub frame_gens: Vec<u32>,
    pub free_ids: Vec<PhysFrameId>,
    pub pending_recycle_frames: Vec<PhysFrameId>,
    pub guest_page_table: FxHashMap<GuestPageNumber, FrameHandle>,
    pub space_seq: u64,
    pub mapping_delta_log: VecDeque<MappingDelta>,
    pub private_regions: Vec<PrivateRegion>,
    pub hot_frames: FxHashSet<PhysFrameId>,
}

/// Configuration for [`AddressSpace`].
#[derive(Clone, Debug)]
pub struct AddressSpaceConfig {
    /// Fixed capacity for `FrameWatchTable` and `AtomicDirtyBitset`.
    pub max_frames: usize,
    /// Pre-lock `SubmitCredits` capacity (default 64).
    pub submit_credits: usize,
    /// `PieceHashStore` LRU cap in bytes (default 64 MiB).
    pub piece_hash_lru_cap_bytes: usize,
    /// `SnapshotRing` capacity in bytes (default 64 MiB).
    pub snapshot_ring_bytes: usize,
}

impl Default for AddressSpaceConfig {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_FRAMES,
            submit_credits: DEFAULT_SUBMIT_CREDITS,
            piece_hash_lru_cap_bytes: crate::piece_hash::DEFAULT_PIECE_HASH_LRU_CAP_BYTES,
            snapshot_ring_bytes: DEFAULT_SNAPSHOT_RING_BYTES,
        }
    }
}

/// Unified SoA 64 KiB physical-frame address space enforcing strict L3 -> L5 -> L6
/// lock hierarchy and zero-lock VEH lookup.
pub struct AddressSpace {
    pub(crate) radix: VaRadixTable,
    pub(crate) watch: HostVec<FrameWatchEntry>,
    pub(crate) dirty: AtomicDirtyBitset,
    pub(crate) protect_stripes: [ProtectStripeLock<()>; NUM_PROTECT_STRIPES],
    pub(crate) os_protect: Arc<dyn PageProtectOps>,
    pub(crate) meta: LeveledRwLock<LEVEL_ADDRESS_SPACE, AddressSpaceMeta>,
    pub(crate) snapshot: LeveledLock<LEVEL_SUBMIT_SNAPSHOT, SnapshotState>,
    pub(crate) submit_credits: SubmitCredits,
    pub(crate) veh_fault_count: AtomicU64,
    pub(crate) hot_frame_count_atomic: AtomicUsize,
    pub(crate) tracked_private_regions: AtomicUsize,
    pub(crate) published_space_seq: AtomicU64,
}

impl AddressSpace {
    /// Constructs a new `AddressSpace` with the given configuration and OS protection ops.
    pub fn try_new(
        config: AddressSpaceConfig,
        os_protect: Arc<dyn PageProtectOps>,
    ) -> Result<Self, MemoryError> {
        let max_frames = config.max_frames.max(1);
        let radix = VaRadixTable::try_new()?;
        let watch = HostVec::<FrameWatchEntry>::try_new_zeroed(max_frames)?;
        let dirty = AtomicDirtyBitset::try_new(max_frames)?;
        let protect_stripes = core::array::from_fn(|i| ProtectStripeLock::new(i as u8, ()));

        let mut free_ids = Vec::with_capacity(max_frames);
        for i in (0..max_frames).rev() {
            free_ids.push(PhysFrameId(i as u32));
        }

        let mut frames = Vec::with_capacity(max_frames);
        frames.resize_with(max_frames, || None);

        let meta = AddressSpaceMeta {
            frames,
            frame_gens: vec![0u32; max_frames],
            free_ids,
            pending_recycle_frames: Vec::new(),
            guest_page_table: FxHashMap::default(),
            space_seq: 0,
            mapping_delta_log: VecDeque::new(),
            private_regions: Vec::new(),
            hot_frames: FxHashSet::default(),
        };

        let snapshot = SnapshotState::try_new(
            config.piece_hash_lru_cap_bytes,
            config.snapshot_ring_bytes,
        )?;

        Ok(Self {
            radix,
            watch,
            dirty,
            protect_stripes,
            os_protect,
            meta: LeveledRwLock::new(meta),
            snapshot: LeveledLock::new(snapshot),
            submit_credits: SubmitCredits::new(config.submit_credits),
            veh_fault_count: AtomicU64::new(0),
            hot_frame_count_atomic: AtomicUsize::new(0),
            tracked_private_regions: AtomicUsize::new(0),
            published_space_seq: AtomicU64::new(0),
        })
    }

    /// Returns a reference to the pre-lock [`SubmitCredits`] semaphore.
    #[inline]
    pub fn submit_credits(&self) -> &SubmitCredits {
        &self.submit_credits
    }

    /// Returns a reference to the Level 6 [`VaRadixTable`] for read-only inspection / VEH.
    #[inline]
    pub fn radix(&self) -> &VaRadixTable {
        &self.radix
    }

    /// Returns a reference to the Level 6 [`FrameWatchEntry`] for `frame_id`.
    #[inline]
    pub fn watch_entry(&self, frame_id: PhysFrameId) -> Option<&FrameWatchEntry> {
        self.watch.get(frame_id.index())
    }

    /// Returns a reference to the Level 6 [`AtomicDirtyBitset`].
    #[inline]
    pub fn dirty_bitset(&self) -> &AtomicDirtyBitset {
        &self.dirty
    }

    /// Returns the total VEH write faults handled by this address space.
    #[inline]
    pub fn veh_fault_count(&self) -> u64 {
        self.veh_fault_count.load(Ordering::Relaxed)
    }

    /// Allocates a new physical 64 KiB frame with a fresh monotonic `frame_gen`.
    pub fn allocate_physical_frame(
        &self,
        section: Option<Arc<SectionView>>,
        is_mem_mapped: bool,
        write_policy: WritePolicy,
    ) -> Result<FrameHandle, MemoryError> {
        let mut meta = self.meta.write();
        self.allocate_physical_frame_locked(&mut meta, section, is_mem_mapped, write_policy)
    }

    fn allocate_physical_frame_locked(
        &self,
        meta: &mut AddressSpaceMeta,
        section: Option<Arc<SectionView>>,
        is_mem_mapped: bool,
        write_policy: WritePolicy,
    ) -> Result<FrameHandle, MemoryError> {
        self.reclaim_pending_recycles(meta);
        let id = meta
            .free_ids
            .pop()
            .ok_or(MemoryError::CapacityExceeded {
                what: "AddressSpace::frames",
                capacity: self.watch.len(),
            })?;
        let idx = id.index();
        let next_gen = meta.frame_gens[idx].wrapping_add(1).max(1);
        meta.frame_gens[idx] = next_gen;

        let host_primary_va = section.as_ref().map_or(0, |s| s.host_va());
        meta.frames[idx] = Some(FrameMeta {
            frame_gen: next_gen,
            backing: None,
            host_section: section,
            host_primary_va,
            aliased_vas: SmallVec::new(),
            dependent_textures: SmallVec::new(),
            write_policy,
            is_mem_mapped,
            detached: false,
            pending_recycle: false,
        });

        self.watch[idx].reset_for_new_frame();
        Ok(FrameHandle::new(id, next_gen))
    }

    /// Detaches an explicitly allocated physical frame; recycles immediately if unmapped
    /// and unpinned, or automatically once all remaining aliases unmap and pins release.
    pub fn free_physical_frame(&self, handle: FrameHandle) -> bool {
        let mut meta = self.meta.write();
        self.reclaim_pending_recycles(&mut meta);
        self.detach_or_recycle_frame(&mut meta, handle)
    }

    /// Allocates a guest physical page number (`XMemAllocatePhysicalPages`) backed by a
    /// decoupled internal `(PhysFrameId, frame_gen)` under a single Level 5 write lock (§3.10 #4).
    /// Any previously bound `FrameHandle` at `guest_page` is cleanly detached/recycled.
    pub fn allocate_guest_page(
        &self,
        guest_page: GuestPageNumber,
        section: Arc<SectionView>,
        write_policy: WritePolicy,
    ) -> Result<FrameHandle, MemoryError> {
        let mut meta = self.meta.write();
        let handle =
            self.allocate_physical_frame_locked(&mut meta, Some(section), true, write_policy)?;
        if let Some(prev) = meta.guest_page_table.insert(guest_page, handle) {
            self.detach_or_recycle_frame(&mut meta, prev);
        }
        Ok(handle)
    }

    /// Detaches ONLY the guest physical page number (`XMemFreePhysicalPages`, §3.10 Quirk #4).
    ///
    /// Any still-mapped virtual alias retains its existing `(PhysFrameId, frame_gen)` and
    /// `Arc<SectionView>` until unmapped; reallocating `guest_page` allocates a brand-new
    /// `(PhysFrameId, frame_gen)` with a bumped generation.
    pub fn free_guest_page(&self, guest_page: GuestPageNumber) -> Option<FrameHandle> {
        let mut meta = self.meta.write();
        self.reclaim_pending_recycles(&mut meta);
        let handle = meta.guest_page_table.remove(&guest_page)?;
        self.detach_or_recycle_frame(&mut meta, handle);
        Some(handle)
    }

    /// Sweeps previously detached, unmapped frames whose `kernel_pin_count` has now reached 0.
    fn reclaim_pending_recycles(&self, meta: &mut AddressSpaceMeta) {
        if meta.pending_recycle_frames.is_empty() {
            return;
        }
        let mut still_pinned = Vec::new();
        let pending = core::mem::take(&mut meta.pending_recycle_frames);
        for fid in pending {
            let idx = fid.index();
            let can_free = meta.frames[idx]
                .as_ref()
                .is_some_and(|f| f.detached && f.aliased_vas.is_empty())
                && self.watch[idx].kernel_pin_count.load(Ordering::Acquire) == 0;
            if can_free {
                self.finalize_recycle_slot(meta, fid);
            } else if meta.frames[idx].is_some() {
                still_pinned.push(fid);
            }
        }
        meta.pending_recycle_frames = still_pinned;
    }

    fn finalize_recycle_slot(&self, meta: &mut AddressSpaceMeta, fid: PhysFrameId) {
        let idx = fid.index();
        meta.frames[idx] = None;
        meta.hot_frames.remove(&fid);
        self.hot_frame_count_atomic
            .store(meta.hot_frames.len(), Ordering::Release);
        self.dirty.clear(fid);
        meta.free_ids.push(fid);
    }

    fn try_recycle_if_unmapped(&self, meta: &mut AddressSpaceMeta, fid: PhysFrameId) {
        let idx = fid.index();
        let should_consider = meta.frames[idx]
            .as_ref()
            .is_some_and(|f| f.detached && f.aliased_vas.is_empty());
        if !should_consider {
            return;
        }
        // Never recycle a physical slot while a `KernelWritePin` is still active on it!
        if self.watch[idx].kernel_pin_count.load(Ordering::Acquire) == 0 {
            self.finalize_recycle_slot(meta, fid);
        } else if let Some(frame) = meta.frames[idx].as_mut()
            && !frame.pending_recycle
        {
            frame.pending_recycle = true;
            meta.pending_recycle_frames.push(fid);
        }
    }

    fn detach_or_recycle_frame(&self, meta: &mut AddressSpaceMeta, handle: FrameHandle) -> bool {
        let idx = handle.id.index();
        let Some(frame) = meta.frames.get_mut(idx).and_then(|f| f.as_mut()) else {
            return false;
        };
        if frame.frame_gen != handle.frame_gen {
            return false;
        }
        frame.detached = true;
        self.try_recycle_if_unmapped(meta, handle.id);
        true
    }

    /// Looks up the current internal [`FrameHandle`] bound to `guest_page`.
    pub fn lookup_guest_page(&self, guest_page: GuestPageNumber) -> Option<FrameHandle> {
        self.meta.read().guest_page_table.get(&guest_page).copied()
    }

    /// Maps guest `va` (64 KiB aligned) to `handle` following the mandatory `xmem` protocol:
    /// L5 write -> L6 stripe -> bump `mapping_gen` BEFORE VM syscall -> bump `write_seq`
    /// and mark dirty when adding a writable alias -> log `MappingDelta` -> release L6.
    pub fn map_va(
        &self,
        va: u64,
        handle: FrameHandle,
        reservation_id: u32,
        map_flags: u8,
    ) -> Result<VaLeaf, MemoryError> {
        if !va.is_multiple_of(PAGE_SIZE) {
            return Err(MemoryError::Unaligned {
                value: va,
                alignment: PAGE_SIZE,
            });
        }
        if va >= MAX_GUEST_VA {
            return Err(MemoryError::VaOutOfBounds {
                va,
                limit: MAX_GUEST_VA,
            });
        }

        let mut meta = self.meta.write();
        self.reclaim_pending_recycles(&mut meta);
        let idx = handle.id.index();
        let Some(frame) = meta.frames.get(idx).and_then(|f| f.as_ref()) else {
            return Err(MemoryError::InvalidFrame {
                frame_id: handle.id.0,
                frame_gen: handle.frame_gen,
            });
        };
        if frame.frame_gen != handle.frame_gen || frame.detached {
            return Err(MemoryError::InvalidFrame {
                frame_id: handle.id.0,
                frame_gen: handle.frame_gen,
            });
        }

        let stripe = va_stripe_index(va);
        let (old_leaf, new_leaf) = {
            let _stripe_guard = self.protect_stripes[stripe].lock();
            let (old_leaf, new_leaf) = self.radix.map_page(va, handle.id, map_flags)?;

            // New writable alias (`!IS_GUARDED`): bump `write_seq`, mark `CpuDirty`, and set
            // dirty bit so a concurrent `arm_cold_mapped_frames` cannot mark the frame clean!
            if !new_leaf.is_guarded() {
                let watch = &self.watch[idx];
                watch.bump_write_seq();
                watch.set_state(FrameState::CpuDirty);
                self.dirty.set(handle.id);
            }
            (old_leaf, new_leaf)
        };

        let old_frame_handle = if old_leaf.is_mapped() {
            let old_idx = old_leaf.frame_id as usize;
            let old_gen = meta.frame_gens[old_idx];
            if old_idx != idx {
                if let Some(old_meta) = meta.frames[old_idx].as_mut() {
                    old_meta.aliased_vas.retain(|(v, _)| *v != va);
                }
                self.try_recycle_if_unmapped(&mut meta, PhysFrameId(old_leaf.frame_id));
            }
            Some(FrameHandle::new(PhysFrameId(old_leaf.frame_id), old_gen))
        } else {
            None
        };

        if let Some(new_meta) = meta.frames[idx].as_mut() {
            if let Some(slot) = new_meta.aliased_vas.iter_mut().find(|(v, _)| *v == va) {
                slot.1 = reservation_id;
            } else {
                new_meta.aliased_vas.push((va, reservation_id));
            }
        }

        meta.space_seq += 1;
        let seq = meta.space_seq;
        meta.mapping_delta_log.push_back(MappingDelta {
            space_seq: seq,
            va,
            old_frame: old_frame_handle,
            new_frame: Some(handle),
        });
        self.published_space_seq.store(seq, Ordering::Release);

        Ok(new_leaf)
    }

    /// Unmaps guest `va` following the mandatory `xmem` protocol:
    /// L5 write -> L6 stripe -> bump `mapping_gen`, clear `IS_GUARDED`, set `INVALID_FRAME`
    /// -> release L6 -> invoke `post_unmap_syscall` (before releasing L5).
    pub fn unmap_va_with<F>(
        &self,
        va: u64,
        post_unmap_syscall: F,
    ) -> Result<Option<VaLeaf>, MemoryError>
    where
        F: FnOnce(),
    {
        if !va.is_multiple_of(PAGE_SIZE) {
            return Err(MemoryError::Unaligned {
                value: va,
                alignment: PAGE_SIZE,
            });
        }
        if va >= MAX_GUEST_VA {
            return Err(MemoryError::VaOutOfBounds {
                va,
                limit: MAX_GUEST_VA,
            });
        }

        let mut meta = self.meta.write();
        self.reclaim_pending_recycles(&mut meta);
        let stripe = va_stripe_index(va);
        let unmapped = {
            let _stripe_guard = self.protect_stripes[stripe].lock();
            self.radix.unmap_page(va)
        };

        // Run the OS unmap / VirtualFree syscall strictly AFTER bumping `mapping_gen`
        // and releasing the L6 stripe!
        post_unmap_syscall();

        let Some((old_leaf, new_leaf)) = unmapped else {
            return Ok(None);
        };

        let old_frame_handle = if old_leaf.is_mapped() {
            let old_idx = old_leaf.frame_id as usize;
            let old_gen = meta.frame_gens[old_idx];
            if let Some(old_meta) = meta.frames[old_idx].as_mut() {
                old_meta.aliased_vas.retain(|(v, _)| *v != va);
            }
            self.try_recycle_if_unmapped(&mut meta, PhysFrameId(old_leaf.frame_id));
            Some(FrameHandle::new(PhysFrameId(old_leaf.frame_id), old_gen))
        } else {
            None
        };

        meta.space_seq += 1;
        let seq = meta.space_seq;
        meta.mapping_delta_log.push_back(MappingDelta {
            space_seq: seq,
            va,
            old_frame: old_frame_handle,
            new_frame: None,
        });
        self.published_space_seq.store(seq, Ordering::Release);

        Ok(Some(new_leaf))
    }

    /// Multi-page `xmem` unmap protocol (`VirtualFree` / `UnmapViewOfFile` / `munmap`):
    /// under Level 5 write lock, acquires all affected Level 6 stripes in strictly ascending
    /// order, bumps `mapping_gen` and clears `IS_GUARDED` across EVERY page in
    /// `[base_va, base_va + byte_len)` BEFORE releasing L6 stripes and invoking the single
    /// `post_unmap_syscall`.
    pub fn unmap_va_range_with<F>(
        &self,
        base_va: u64,
        byte_len: u64,
        post_unmap_syscall: F,
    ) -> Result<usize, MemoryError>
    where
        F: FnOnce(),
    {
        if byte_len == 0 {
            post_unmap_syscall();
            return Ok(0);
        }
        if !base_va.is_multiple_of(PAGE_SIZE) || !byte_len.is_multiple_of(PAGE_SIZE) {
            return Err(MemoryError::Unaligned {
                value: base_va | byte_len,
                alignment: PAGE_SIZE,
            });
        }
        let end_va = base_va
            .checked_add(byte_len)
            .ok_or(MemoryError::VaOutOfBounds {
                va: base_va,
                limit: MAX_GUEST_VA,
            })?;
        if end_va > MAX_GUEST_VA {
            return Err(MemoryError::VaOutOfBounds {
                va: end_va,
                limit: MAX_GUEST_VA,
            });
        }

        let num_pages = (byte_len / PAGE_SIZE) as usize;
        let mut meta = self.meta.write();
        self.reclaim_pending_recycles(&mut meta);

        // Acquire affected stripes in strictly ascending order (`0..64`, batched in chunks of
        // <= 8 stripes at a time to stay inside the debug lock-order stack limit of 16 while
        // still unmapping EVERY page in the range BEFORE invoking `post_unmap_syscall`!).
        let mut unmapped_pages: Vec<(u64, VaLeaf)> = Vec::new();
        let mut stripe_mask = 0u64;
        for i in 0..num_pages {
            let va = base_va + (i as u64) * PAGE_SIZE;
            stripe_mask |= 1u64 << va_stripe_index(va);
        }

        // Process stripes in ascending batches of 8 (each page's stripe is held exclusively
        // while bumping `mapping_gen` and clearing `IS_GUARDED`).
        let mut remaining_mask = stripe_mask;
        while remaining_mask != 0 {
            let mut batch_stripes = SmallVec::<[usize; 8]>::new();
            while remaining_mask != 0 && batch_stripes.len() < 8 {
                let s = remaining_mask.trailing_zeros() as usize;
                remaining_mask &= remaining_mask - 1;
                batch_stripes.push(s);
            }
            let mut guards = SmallVec::<[crate::lock::ProtectStripeGuard<'_, ()>; 8]>::new();
            for &s in &batch_stripes {
                guards.push(self.protect_stripes[s].lock());
            }
            for i in 0..num_pages {
                let va = base_va + (i as u64) * PAGE_SIZE;
                if batch_stripes.contains(&va_stripe_index(va))
                    && let Some((old_leaf, _)) = self.radix.unmap_page(va)
                    && old_leaf.is_mapped()
                {
                    unmapped_pages.push((va, old_leaf));
                }
            }
            drop(guards);
        }

        // All pages in `[base_va, end_va)` now have bumped `mapping_gen`, `IS_GUARDED = false`,
        // and `frame_id = INVALID_FRAME`, so neither VEH nor `arm_cold_mapped_frames` can touch
        // them while the OS unmap syscall runs!
        post_unmap_syscall();

        for &(va, old_leaf) in &unmapped_pages {
            let old_idx = old_leaf.frame_id as usize;
            let old_gen = meta.frame_gens[old_idx];
            if let Some(old_meta) = meta.frames[old_idx].as_mut() {
                old_meta.aliased_vas.retain(|(v, _)| *v != va);
            }
            self.try_recycle_if_unmapped(&mut meta, PhysFrameId(old_leaf.frame_id));
            meta.space_seq += 1;
            let seq = meta.space_seq;
            meta.mapping_delta_log.push_back(MappingDelta {
                space_seq: seq,
                va,
                old_frame: Some(FrameHandle::new(PhysFrameId(old_leaf.frame_id), old_gen)),
                new_frame: None,
            });
        }
        if !unmapped_pages.is_empty() {
            self.published_space_seq
                .store(meta.space_seq, Ordering::Release);
        }

        Ok(unmapped_pages.len())
    }

    /// Convenience wrapper around [`Self::unmap_va_with`] with a no-op syscall hook.
    pub fn unmap_va(&self, va: u64) -> Result<Option<VaLeaf>, MemoryError> {
        self.unmap_va_with(va, || {})
    }

    /// Registers a `MEM_PRIVATE` virtual region watched via `GetWriteWatch(RESET)`.
    pub fn register_private_region(&self, region: PrivateRegion) {
        let mut meta = self.meta.write();
        meta.private_regions.push(region);
        self.tracked_private_regions
            .store(meta.private_regions.len(), Ordering::Release);
    }

    /// Unregisters a `MEM_PRIVATE` virtual region.
    pub fn unregister_private_region(&self, base_va: u64) {
        let mut meta = self.meta.write();
        meta.private_regions.retain(|r| r.base_va != base_va);
        self.tracked_private_regions
            .store(meta.private_regions.len(), Ordering::Release);
    }

    /// Attaches a dependent texture ID to a physical frame for zero-polling invalidation push.
    pub fn attach_dependent_texture(&self, handle: FrameHandle, tex: TextureId) -> bool {
        let mut meta = self.meta.write();
        let Some(frame) = meta.frames.get_mut(handle.id.index()).and_then(|f| f.as_mut()) else {
            return false;
        };
        if frame.frame_gen != handle.frame_gen {
            return false;
        }
        if !frame.dependent_textures.contains(&tex) {
            frame.dependent_textures.push(tex);
        }
        true
    }

    /// Assigns a sparse GPU [`BackingSlot`] to `handle`.
    pub fn set_frame_backing(
        &self,
        handle: FrameHandle,
        backing: Option<BackingSlot>,
    ) -> Result<(), MemoryError> {
        let mut meta = self.meta.write();
        let Some(frame) = meta.frames.get_mut(handle.id.index()).and_then(|f| f.as_mut()) else {
            return Err(MemoryError::InvalidFrame {
                frame_id: handle.id.0,
                frame_gen: handle.frame_gen,
            });
        };
        if frame.frame_gen != handle.frame_gen {
            return Err(MemoryError::InvalidFrame {
                frame_id: handle.id.0,
                frame_gen: handle.frame_gen,
            });
        }
        frame.backing = backing;
        Ok(())
    }

    /// Creates a [`MappingLease`] for `va` validating that it is currently mapped.
    pub fn capture_lease(&self, va: u64) -> Option<MappingLease> {
        let page_va = align_down_page(va);
        let meta = self.meta.read();
        let leaf = self.radix.load(page_va)?;
        if !leaf.is_mapped() {
            return None;
        }
        let frame_meta = meta.frames.get(leaf.frame_id as usize)?.as_ref()?;
        Some(MappingLease {
            va: page_va,
            frame_id: PhysFrameId(leaf.frame_id),
            frame_gen: frame_meta.frame_gen,
            mapping_gen: leaf.mapping_gen,
        })
    }

    /// Validates that `lease` still points to the exact same `(frame_id, frame_gen, mapping_gen)`.
    pub fn validate_lease(&self, lease: MappingLease) -> bool {
        let meta = self.meta.read();
        let Some(leaf) = self.radix.load(lease.va) else {
            return false;
        };
        if leaf.frame_id != lease.frame_id.0 || leaf.mapping_gen != lease.mapping_gen {
            return false;
        }
        meta.frames
            .get(lease.frame_id.index())
            .and_then(|f| f.as_ref())
            .is_some_and(|f| f.frame_gen == lease.frame_gen)
    }

    /// Drains all logged [`MappingDelta`] entries with `space_seq <= submit_space_seq`
    /// in strict FIFO order (called by `QueueScheduler` on dequeue).
    pub fn drain_mapping_deltas_up_to(&self, submit_space_seq: u64) -> Vec<MappingDelta> {
        let mut meta = self.meta.write();
        let mut out = Vec::new();
        while let Some(front) = meta.mapping_delta_log.front() {
            if front.space_seq <= submit_space_seq {
                if let Some(d) = meta.mapping_delta_log.pop_front() {
                    out.push(d);
                }
            } else {
                break;
            }
        }
        out
    }

    /// Handles a Vectored Exception Handler / Linux `SIGSEGV` write fault at `fault_va`
    /// (Level 6 ONLY: strictly zero heap allocations, zero L0–L5 locks, zero Vulkan calls).
    pub fn handle_veh_write_fault(&self, fault_va: u64) -> VehAction {
        const MAX_VEH_CAS_RETRIES: usize = 8;

        let page_va = align_down_page(fault_va);
        let Some(initial) = self.radix.load(page_va) else {
            return VehAction::ContinueSearch;
        };
        if !initial.is_mapped() || !initial.is_guarded() {
            return VehAction::ContinueSearch;
        }

        let _veh_guard = crate::lock::VehContextGuard::enter();
        let stripe = va_stripe_index(page_va);
        let _stripe_guard = self.protect_stripes[stripe].lock();

        // Retry CAS under the stripe lock if a concurrent update changed the leaf:
        // - unmapped -> ContinueSearch
        // - already unprotected by a racing thread -> ContinueExecution
        // - remapped to a new guarded leaf -> retry unprotect + CAS cleanly
        for _ in 0..MAX_VEH_CAS_RETRIES {
            let Some(current) = self.radix.load(page_va) else {
                return VehAction::ContinueSearch;
            };
            if !current.is_mapped() {
                return VehAction::ContinueSearch;
            }
            if !current.is_guarded() {
                // Another thread already unprotected this live mapping cleanly.
                return VehAction::ContinueExecution;
            }

            if !self
                .os_protect
                .protect_read_write_in_fault(page_va, PAGE_SIZE, current.is_orig_exec())
            {
                return VehAction::ContinueSearch;
            }

            let unguarded = current.with_guarded(false);
            match self.radix.compare_exchange_leaf(page_va, current, unguarded) {
                Ok(_) => {
                    if let Some(watch) = self.watch.get(current.frame_id as usize) {
                        watch.bump_write_seq();
                        watch.set_state(FrameState::CpuDirty);
                        self.dirty.set(PhysFrameId(current.frame_id));
                    }
                    self.veh_fault_count.fetch_add(1, Ordering::Relaxed);
                    return VehAction::ContinueExecution;
                }
                Err(actual) => {
                    if !actual.is_mapped() {
                        return VehAction::ContinueSearch;
                    }
                    if !actual.is_guarded() {
                        // A racing thread already unprotected the live page cleanly.
                        return VehAction::ContinueExecution;
                    }
                    // Still mapped and guarded (concurrent remap): retry under the stripe.
                }
            }
        }

        // Bounded remap-storm fallback: if the VA is still tracked and mapped, resume execution
        // so the faulting instruction re-evaluates against the live mapping instead of crashing.
        if self.radix.load(page_va).is_some_and(|l| l.is_mapped()) {
            VehAction::ContinueExecution
        } else {
            VehAction::ContinueSearch
        }
    }

    /// Pins every mapped 64 KiB page in `[va_start, va_start + byte_len)` for host kernel
    /// writes (`ReadFile` / DirectStorage), bumping BOTH `kernel_pin_count` AND `write_seq`
    /// and unprotecting any guarded mapping under its Level 6 stripe.
    pub fn begin_kernel_write(
        &self,
        va_start: u64,
        byte_len: u64,
    ) -> Result<KernelWritePin<'_>, MemoryError> {
        if byte_len == 0 {
            return Ok(KernelWritePin {
                space: self,
                pinned: SmallVec::new(),
                finished: false,
            });
        }
        let first_page = align_down_page(va_start);
        let end_va = va_start
            .checked_add(byte_len)
            .ok_or(MemoryError::VaOutOfBounds {
                va: va_start,
                limit: MAX_GUEST_VA,
            })?;
        if end_va > MAX_GUEST_VA {
            return Err(MemoryError::VaOutOfBounds {
                va: end_va,
                limit: MAX_GUEST_VA,
            });
        }
        let last_page = align_down_page(end_va - 1);
        let mut pinned = SmallVec::<[PinnedPage; 8]>::new();

        let mut page_va = first_page;
        while page_va <= last_page {
            let stripe = va_stripe_index(page_va);
            let _stripe_guard = self.protect_stripes[stripe].lock();

            if let Some(leaf) = self.radix.load(page_va)
                && leaf.is_mapped()
                && let Some(watch) = self.watch.get(leaf.frame_id as usize)
            {
                watch.inc_kernel_pin();
                watch.bump_write_seq();

                if leaf.is_guarded() {
                    if let Err(err) = self.os_protect.protect_read_write(
                        page_va,
                        PAGE_SIZE,
                        leaf.is_orig_exec(),
                    ) {
                        watch.dec_kernel_pin();
                        drop(_stripe_guard);
                        let mut rollback = KernelWritePin {
                            space: self,
                            pinned,
                            finished: false,
                        };
                        rollback.finish_internal(false);
                        return Err(err);
                    }
                    let _ = self
                        .radix
                        .compare_exchange_leaf(page_va, leaf, leaf.with_guarded(false));
                }

                pinned.push(PinnedPage {
                    va: page_va,
                    frame_id: PhysFrameId(leaf.frame_id),
                });
            }

            if page_va == last_page {
                break;
            }
            page_va += PAGE_SIZE;
        }

        Ok(KernelWritePin {
            space: self,
            pinned,
            finished: false,
        })
    }

    /// Convenience helper for mapping `MAP_FLAG_IS_MEM_MAPPED | orig_exec`.
    #[inline]
    pub const fn mapped_flags(orig_exec: bool) -> u8 {
        if orig_exec {
            MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_ORIG_EXEC
        } else {
            MAP_FLAG_IS_MEM_MAPPED
        }
    }

    /// Returns whether `va` is currently mapped with `MAP_FLAG_IS_GUARDED`.
    #[inline]
    pub fn is_va_guarded(&self, va: u64) -> bool {
        self.radix
            .load(align_down_page(va))
            .is_some_and(|l| l.is_mapped() && l.is_guarded())
    }
}

#[derive(Clone, Copy, Debug)]
struct PinnedPage {
    va: u64,
    frame_id: PhysFrameId,
}

/// RAII guard for host kernel writes (`ReadFile` / DirectStorage) into tracked guest pages.
pub struct KernelWritePin<'a> {
    space: &'a AddressSpace,
    pinned: SmallVec<[PinnedPage; 8]>,
    finished: bool,
}

impl<'a> KernelWritePin<'a> {
    /// Returns the number of mapped 64 KiB pages pinned by this guard.
    #[inline]
    pub fn pinned_page_count(&self) -> usize {
        self.pinned.len()
    }

    /// Explicitly finishes the kernel write, releasing all pins and bumping `write_seq`.
    pub fn finish(mut self, written: bool) {
        self.finish_internal(written);
    }

    fn finish_internal(&mut self, written: bool) {
        if self.finished {
            return;
        }
        self.finished = true;

        for entry in &self.pinned {
            let stripe = va_stripe_index(entry.va);
            let _stripe_guard = self.space.protect_stripes[stripe].lock();

            if let Some(watch) = self.space.watch.get(entry.frame_id.index()) {
                watch.dec_kernel_pin();
                watch.bump_write_seq();
                if written {
                    watch.set_state(FrameState::CpuDirty);
                    self.space.dirty.set(entry.frame_id);
                }
            }
        }
    }
}

impl Drop for KernelWritePin<'_> {
    fn drop(&mut self) {
        self.finish_internal(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protect::VirtualPageProtectOps;
    use crate::radix::MAP_FLAG_IS_GUARDED;

    #[test]
    fn quirk4_guest_page_reuse_decoupled_from_live_view_and_leases() {
        let os = Arc::new(VirtualPageProtectOps::new());
        let space = AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                piece_hash_lru_cap_bytes: 1024 * 1024,
                snapshot_ring_bytes: 1024 * 1024,
                ..Default::default()
            },
            os,
        )
        .unwrap();

        let guest_pn = GuestPageNumber(16);
        let va_old = 0x2_0000_0000u64;
        let va_new = 0x2_0001_0000u64;

        let sec1 = SectionView::try_new_zeroed().unwrap();
        let h1 = space
            .allocate_guest_page(guest_pn, sec1, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(va_old, h1, 1, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        let lease1 = space.capture_lease(va_old).unwrap();
        assert!(space.validate_lease(lease1));

        // Free guest page number 16 while va_old is STILL mapped -> old view keeps h1!
        let freed = space.free_guest_page(guest_pn).unwrap();
        assert_eq!(freed, h1);
        assert!(space.validate_lease(lease1));

        // Reallocate guest page number 16 -> gets a brand-new (PhysFrameId, frame_gen)!
        let sec2 = SectionView::try_new_zeroed().unwrap();
        let h2 = space
            .allocate_guest_page(guest_pn, sec2, WritePolicy::CpuPreferred)
            .unwrap();
        assert_ne!(h1, h2);
        space
            .map_va(va_new, h2, 2, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();

        // Unmapping va_old recycles detached h1 and invalidates lease1.
        space.unmap_va(va_old).unwrap();
        assert!(!space.validate_lease(lease1));

        space
            .map_va(va_old, h2, 1, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        assert!(!space.validate_lease(lease1));
    }

    #[test]
    fn veh_and_kernel_write_pin_decouple_multi_alias_protection() {
        let os = Arc::new(VirtualPageProtectOps::new());
        let space = AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                piece_hash_lru_cap_bytes: 1024 * 1024,
                snapshot_ring_bytes: 1024 * 1024,
                ..Default::default()
            },
            Arc::clone(&os) as Arc<dyn PageProtectOps>,
        )
        .unwrap();

        let va_a = 0x2_0000_0000u64;
        let va_b = 0x2_0040_0000u64;
        os.register_page(va_a, 1, false);
        os.register_page(va_b, 2, true);
        os.protect_read_only(va_a, PAGE_SIZE, false).unwrap();
        os.protect_read_only(va_b, PAGE_SIZE, true).unwrap();

        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(va_a, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        space
            .map_va(
                va_b,
                h,
                2,
                MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED | MAP_FLAG_ORIG_EXEC,
            )
            .unwrap();

        let pin = space.begin_kernel_write(va_a, PAGE_SIZE).unwrap();
        assert_eq!(pin.pinned_page_count(), 1);
        assert!(!space.is_va_guarded(va_a));
        assert!(space.is_va_guarded(va_b));
        assert_eq!(
            space
                .watch_entry(h.id)
                .unwrap()
                .kernel_pin_count
                .load(Ordering::Acquire),
            1
        );

        assert_eq!(
            space.handle_veh_write_fault(va_b + 128),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va_b));
        assert_eq!(
            space
                .watch_entry(h.id)
                .unwrap()
                .kernel_pin_count
                .load(Ordering::Acquire),
            1
        );
        assert!(space.dirty_bitset().contains(h.id));

        pin.finish(true);
        assert_eq!(
            space
                .watch_entry(h.id)
                .unwrap()
                .kernel_pin_count
                .load(Ordering::Acquire),
            0
        );
        assert_eq!(
            space.handle_veh_write_fault(0x3_0000_0000),
            VehAction::ContinueSearch
        );
    }

    #[test]
    fn veh_cas_retry_returns_continue_execution_when_racing_thread_unprotects() {
        use std::sync::Mutex;

        type HookFn = Box<dyn FnMut(u64) + Send>;

        struct RacingProtectOps {
            inner: VirtualPageProtectOps,
            on_fault_protect: Mutex<Option<HookFn>>,
        }

        impl PageProtectOps for RacingProtectOps {
            fn protect_read_only(
                &self,
                va: u64,
                byte_len: u64,
                orig_exec: bool,
            ) -> Result<(), MemoryError> {
                self.inner.protect_read_only(va, byte_len, orig_exec)
            }
            fn protect_read_write(
                &self,
                va: u64,
                byte_len: u64,
                orig_exec: bool,
            ) -> Result<(), MemoryError> {
                self.inner.protect_read_write(va, byte_len, orig_exec)
            }
            fn protect_read_write_in_fault(&self, va: u64, byte_len: u64, orig_exec: bool) -> bool {
                let ok = self
                    .inner
                    .protect_read_write_in_fault(va, byte_len, orig_exec);
                if let Some(hook) = self.on_fault_protect.lock().unwrap().as_mut() {
                    hook(va);
                }
                ok
            }
            fn get_write_watch_reset(
                &self,
                base_va: u64,
                byte_len: u64,
                out_pages: &mut Vec<u64>,
            ) -> Result<(), MemoryError> {
                self.inner
                    .get_write_watch_reset(base_va, byte_len, out_pages)
            }
        }

        let ops = Arc::new(RacingProtectOps {
            inner: VirtualPageProtectOps::new(),
            on_fault_protect: Mutex::new(None),
        });
        let space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 16,
                    ..Default::default()
                },
                Arc::clone(&ops) as Arc<dyn PageProtectOps>,
            )
            .unwrap(),
        );

        let va = 0x2_0000_0000u64;
        ops.inner.register_page(va, 1, false);
        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();

        // Case 1: Racing thread clears IS_GUARDED right before CAS -> MUST return ContinueExecution!
        {
            let sp = Arc::clone(&space);
            *ops.on_fault_protect.lock().unwrap() = Some(Box::new(move |page_va| {
                if let Some(cur) = sp.radix().load(page_va) {
                    let _ = sp
                        .radix()
                        .compare_exchange_leaf(page_va, cur, cur.with_guarded(false));
                }
            }));
        }
        assert_eq!(
            space.handle_veh_write_fault(va + 64),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va));

        // Case 2: Racing thread remaps to a fresh guarded leaf once -> CAS retries and succeeds!
        space.unmap_va(va).unwrap();
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        {
            let sp = Arc::clone(&space);
            let mut fired = false;
            *ops.on_fault_protect.lock().unwrap() = Some(Box::new(move |page_va| {
                if !fired {
                    fired = true;
                    if let Some(cur) = sp.radix().load(page_va) {
                        let bumped = VaLeaf::new(
                            cur.frame_id,
                            cur.mapping_gen.wrapping_add(1),
                            cur.map_flags,
                        );
                        let _ = sp.radix().compare_exchange_leaf(page_va, cur, bumped);
                    }
                }
            }));
        }
        assert_eq!(
            space.handle_veh_write_fault(va + 128),
            VehAction::ContinueExecution
        );
        assert!(!space.is_va_guarded(va));

        // Case 3: Racing thread unmaps the page before CAS -> returns ContinueSearch.
        space.unmap_va(va).unwrap();
        space
            .map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        {
            let sp = Arc::clone(&space);
            *ops.on_fault_protect.lock().unwrap() = Some(Box::new(move |page_va| {
                if let Some(cur) = sp.radix().load(page_va) {
                    let _ = sp
                        .radix()
                        .compare_exchange_leaf(page_va, cur, VaLeaf::UNMAPPED);
                }
            }));
        }
        assert_eq!(
            space.handle_veh_write_fault(va + 256),
            VehAction::ContinueSearch
        );
    }
}

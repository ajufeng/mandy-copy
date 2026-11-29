//! Level 6 lock-free structures allocated exclusively on the private non-reallocating
//! host heap:
//! - [`VaRadixTable`]: 3-level (`L0[2048] -> L1[1024] -> L2[1024]`) atomic leaf table
//!   covering the 47-bit guest VA space (`va < 2^47`) at 64 KiB granularity.
//! - [`FrameWatchEntry`]: 8-byte `#[repr(C, align(8))]` per-physical-frame hot state
//!   strictly decoupling `kernel_pin_count` from `state` and carrying a 32-bit `write_seq`.
//! - [`AtomicDirtyBitset`]: fixed-capacity lock-free dirty physical-frame bitset.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};

use crate::error::MemoryError;
use crate::host_alloc::{HostBox, HostVec, Zeroable};
use crate::va_map::{INVALID_FRAME, MAX_GUEST_VA, PAGE_SHIFT, PhysFrameId};

// ============================================================================
// VaLeaf: Packed AtomicU64 Per-VA-Mapping Leaf
// ============================================================================

/// Per-mapping flag bit 0: page is currently `PAGE_READONLY` / `PAGE_EXECUTE_READ` guarded.
pub const MAP_FLAG_IS_GUARDED: u8 = 1 << 0;
/// Per-mapping flag bit 1: page is backed by a `MEM_MAPPED` section view.
pub const MAP_FLAG_IS_MEM_MAPPED: u8 = 1 << 1;
/// Per-mapping flag bit 2: original page protection included execute permission.
pub const MAP_FLAG_ORIG_EXEC: u8 = 1 << 2;
/// Per-mapping flag bit 3: page is marked GPU read-only.
pub const MAP_FLAG_GPU_READ_ONLY: u8 = 1 << 3;
/// Per-mapping flag bit 4: page is the first page of a virtual reservation.
pub const MAP_FLAG_RESERVATION_HEAD: u8 = 1 << 4;

/// 24-bit mask for `mapping_gen` inside [`VaLeaf`].
pub const MAPPING_GEN_MASK: u32 = 0x00FF_FFFF;

/// Unpacked value of a single Level 6 [`VaRadixTable`] leaf (`AtomicU64`).
///
/// Bit layout:
/// - `[0..32)`  `frame_id: u32` (`INVALID_FRAME = u32::MAX` if unmapped)
/// - `[32..56)` `mapping_gen: u24` (incremented on every map/unmap/remap at this VA)
/// - `[56..64)` `map_flags: u8` (`IS_GUARDED | IS_MEM_MAPPED | ORIG_EXEC | GPU_READ_ONLY | RESERVATION_HEAD`)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VaLeaf {
    /// Internal physical frame ID (`INVALID_FRAME` if unmapped).
    pub frame_id: u32,
    /// 24-bit monotonic per-VA mapping generation preventing ABA races.
    pub mapping_gen: u32,
    /// Per-VA protection and classification flags.
    pub map_flags: u8,
}

impl VaLeaf {
    /// Raw `u64` encoding of a fresh unmapped leaf (`frame_id = INVALID_FRAME`, gen = 0, flags = 0).
    pub const UNMAPPED_RAW: u64 = INVALID_FRAME as u64;

    /// Fresh unmapped leaf.
    pub const UNMAPPED: Self = Self {
        frame_id: INVALID_FRAME,
        mapping_gen: 0,
        map_flags: 0,
    };

    /// Constructs a [`VaLeaf`] masking `mapping_gen` to 24 bits.
    #[inline]
    pub const fn new(frame_id: u32, mapping_gen: u32, map_flags: u8) -> Self {
        Self {
            frame_id,
            mapping_gen: mapping_gen & MAPPING_GEN_MASK,
            map_flags,
        }
    }

    /// Packs this leaf into its canonical `u64` representation.
    #[inline]
    pub const fn to_raw(self) -> u64 {
        (self.frame_id as u64)
            | (((self.mapping_gen & MAPPING_GEN_MASK) as u64) << 32)
            | ((self.map_flags as u64) << 56)
    }

    /// Unpacks a raw `u64` loaded from [`VaRadixTable`].
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self {
            frame_id: raw as u32,
            mapping_gen: ((raw >> 32) as u32) & MAPPING_GEN_MASK,
            map_flags: (raw >> 56) as u8,
        }
    }

    /// Returns `true` if this VA leaf currently points to a valid physical frame.
    #[inline]
    pub const fn is_mapped(self) -> bool {
        self.frame_id != INVALID_FRAME
    }

    /// Returns the physical frame ID if mapped.
    #[inline]
    pub const fn frame(self) -> Option<PhysFrameId> {
        if self.is_mapped() {
            Some(PhysFrameId(self.frame_id))
        } else {
            None
        }
    }

    /// Returns `true` if `MAP_FLAG_IS_GUARDED` is set on this mapping.
    #[inline]
    pub const fn is_guarded(self) -> bool {
        (self.map_flags & MAP_FLAG_IS_GUARDED) != 0
    }

    /// Returns `true` if `MAP_FLAG_IS_MEM_MAPPED` is set on this mapping.
    #[inline]
    pub const fn is_mem_mapped(self) -> bool {
        (self.map_flags & MAP_FLAG_IS_MEM_MAPPED) != 0
    }

    /// Returns `true` if `MAP_FLAG_ORIG_EXEC` is set on this mapping.
    #[inline]
    pub const fn is_orig_exec(self) -> bool {
        (self.map_flags & MAP_FLAG_ORIG_EXEC) != 0
    }

    /// Returns a copy with `MAP_FLAG_IS_GUARDED` set or cleared.
    #[inline]
    pub const fn with_guarded(self, guarded: bool) -> Self {
        let map_flags = if guarded {
            self.map_flags | MAP_FLAG_IS_GUARDED
        } else {
            self.map_flags & !MAP_FLAG_IS_GUARDED
        };
        Self { map_flags, ..self }
    }

    /// Returns the next 24-bit `mapping_gen` wrapping cleanly within `[0, 2^24)`.
    #[inline]
    pub const fn next_gen(self) -> u32 {
        self.mapping_gen.wrapping_add(1) & MAPPING_GEN_MASK
    }
}

// ============================================================================
// VaRadixTable: Lock-Free 3-Level Radix Tree (L0[2048] -> L1[1024] -> L2[1024])
// ============================================================================

const L0_LEN: usize = 2048; // 11 bits: VA[36..47)
const L1_LEN: usize = 1024; // 10 bits: VA[26..36)
const L2_LEN: usize = 1024; // 10 bits: VA[16..26)

#[repr(transparent)]
struct VaL1Node {
    entries: [AtomicPtr<VaL2Node>; L1_LEN],
}

// SAFETY: Zero bytes initialize all 1024 `AtomicPtr` entries to null.
unsafe impl Zeroable for VaL1Node {}

#[repr(transparent)]
struct VaL2Node {
    entries: [AtomicU64; L2_LEN],
}

impl VaL2Node {
    /// Allocates a new L2 leaf node on the private host heap with every slot
    /// initialized to [`VaLeaf::UNMAPPED_RAW`] (`INVALID_FRAME`).
    fn try_new_unmapped() -> Result<HostBox<Self>, MemoryError> {
        // SAFETY: The closure writes every element `0..L2_LEN` of the transparent
        // `[AtomicU64; L2_LEN]` array before returning, fully initializing `VaL2Node`.
        unsafe {
            HostBox::<Self>::try_new_with(|slot| {
                let base = ptr::addr_of_mut!((*slot.as_mut_ptr()).entries) as *mut AtomicU64;
                for i in 0..L2_LEN {
                    base.add(i).write(AtomicU64::new(VaLeaf::UNMAPPED_RAW));
                }
            })
        }
    }
}

/// Lock-free 3-level radix tree (`L0[2048] -> L1[1024] -> L2[1024]`) mapping 64 KiB
/// 47-bit guest virtual pages to packed [`VaLeaf`] `AtomicU64` entries.
///
/// L1 and L2 nodes are allocated on demand from the private host heap via [`HostBox`]
/// and are **never reallocated or freed** while the table is alive, enabling ~10 ns
/// zero-lock VEH lookups with zero UAF hazard.
pub struct VaRadixTable {
    l0: HostBox<[AtomicPtr<VaL1Node>; L0_LEN]>,
}

// SAFETY: All internal pointers are published with `Release` and read with `Acquire`,
// and L1/L2 nodes live until `&mut self` in `Drop`.
unsafe impl Send for VaRadixTable {}
// SAFETY: Concurrent lookups and leaf atomic operations are strictly lock-free.
unsafe impl Sync for VaRadixTable {}

impl VaRadixTable {
    /// Allocates a fresh empty [`VaRadixTable`] on the private host heap.
    pub fn try_new() -> Result<Self, MemoryError> {
        let l0 = HostBox::<[AtomicPtr<VaL1Node>; L0_LEN]>::try_new_zeroed()?;
        Ok(Self { l0 })
    }

    /// Decomposes a 47-bit guest VA into `(l0_idx, l1_idx, l2_idx)`.
    /// Returns `None` if `va >= (1 << 47)`.
    #[inline]
    pub const fn split_va(va: u64) -> Option<(usize, usize, usize)> {
        if va >= MAX_GUEST_VA {
            return None;
        }
        let vpn = va >> PAGE_SHIFT;
        let i2 = (vpn & 0x3FF) as usize;
        let i1 = ((vpn >> 10) & 0x3FF) as usize;
        let i0 = ((vpn >> 20) & 0x7FF) as usize;
        Some((i0, i1, i2))
    }

    /// Lock-free VEH hot-path lookup (3 atomic loads, zero locks, zero allocations).
    ///
    /// Returns `None` if `va >= (1 << 47)`. For in-bounds unmapped addresses, returns
    /// `Some(VaLeaf::UNMAPPED)`.
    #[inline]
    pub fn load(&self, va: u64) -> Option<VaLeaf> {
        let (i0, i1, i2) = Self::split_va(va)?;
        let l1_ptr = self.l0[i0].load(Ordering::Acquire);
        if l1_ptr.is_null() {
            return Some(VaLeaf::UNMAPPED);
        }
        // SAFETY: `l1_ptr` was allocated via `HostBox` and published with `Release`;
        // nodes are never freed until `VaRadixTable::drop`.
        let l2_ptr = unsafe { (*l1_ptr).entries[i1].load(Ordering::Acquire) };
        if l2_ptr.is_null() {
            return Some(VaLeaf::UNMAPPED);
        }
        // SAFETY: `l2_ptr` was allocated via `HostBox` and published with `Release`;
        // nodes are never freed until `VaRadixTable::drop`.
        let raw = unsafe { (*l2_ptr).entries[i2].load(Ordering::Acquire) };
        Some(VaLeaf::from_raw(raw))
    }

    /// Returns a reference to the leaf `AtomicU64` if its L1/L2 path already exists
    /// (zero allocations, safe on VEH path).
    #[inline]
    pub fn leaf_slot(&self, va: u64) -> Option<&AtomicU64> {
        let (i0, i1, i2) = Self::split_va(va)?;
        let l1_ptr = self.l0[i0].load(Ordering::Acquire);
        if l1_ptr.is_null() {
            return None;
        }
        // SAFETY: `l1_ptr` is permanently live for the lifetime of `&self`.
        let l2_ptr = unsafe { (*l1_ptr).entries[i1].load(Ordering::Acquire) };
        if l2_ptr.is_null() {
            return None;
        }
        // SAFETY: `l2_ptr` is permanently live for the lifetime of `&self`.
        Some(unsafe { &(*l2_ptr).entries[i2] })
    }

    /// Returns a reference to the leaf `AtomicU64`, allocating L1/L2 nodes on demand
    /// from the private host heap. Never called from VEH!
    pub fn get_or_alloc_leaf(&self, va: u64) -> Result<&AtomicU64, MemoryError> {
        let (i0, i1, i2) = Self::split_va(va).ok_or(MemoryError::VaOutOfBounds {
            va,
            limit: MAX_GUEST_VA,
        })?;

        let l1_ptr = {
            let existing = self.l0[i0].load(Ordering::Acquire);
            if !existing.is_null() {
                existing
            } else {
                let fresh = HostBox::<VaL1Node>::try_new_zeroed()?;
                let raw = HostBox::into_raw(fresh);
                match self.l0[i0].compare_exchange(
                    ptr::null_mut(),
                    raw,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => raw,
                    Err(winner) => {
                        // SAFETY: `raw` was just allocated by `HostBox::into_raw` and never published.
                        unsafe {
                            drop(HostBox::from_raw(raw));
                        }
                        winner
                    }
                }
            }
        };

        // SAFETY: `l1_ptr` is non-null and permanently live for the lifetime of `&self`.
        let l1 = unsafe { &*l1_ptr };
        let l2_ptr = {
            let existing = l1.entries[i1].load(Ordering::Acquire);
            if !existing.is_null() {
                existing
            } else {
                let fresh = VaL2Node::try_new_unmapped()?;
                let raw = HostBox::into_raw(fresh);
                match l1.entries[i1].compare_exchange(
                    ptr::null_mut(),
                    raw,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => raw,
                    Err(winner) => {
                        // SAFETY: `raw` was just allocated by `HostBox::into_raw` and never published.
                        unsafe {
                            drop(HostBox::from_raw(raw));
                        }
                        winner
                    }
                }
            }
        };

        // SAFETY: `l2_ptr` is non-null and permanently live for the lifetime of `&self`.
        Ok(unsafe { &(*l2_ptr).entries[i2] })
    }

    /// Maps `va` to `frame_id` with `map_flags`, bumping `mapping_gen` atomically.
    /// Callers MUST hold L5 write lock + the page's L6 `protect_stripe`.
    pub fn map_page(
        &self,
        va: u64,
        frame_id: PhysFrameId,
        map_flags: u8,
    ) -> Result<(VaLeaf, VaLeaf), MemoryError> {
        let slot = self.get_or_alloc_leaf(va)?;
        loop {
            let old_raw = slot.load(Ordering::Acquire);
            let old = VaLeaf::from_raw(old_raw);
            let new = VaLeaf::new(frame_id.0, old.next_gen(), map_flags);
            if slot
                .compare_exchange_weak(old_raw, new.to_raw(), Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((old, new));
            }
        }
    }

    /// Unmaps `va` by bumping `mapping_gen`, clearing `IS_GUARDED`, and setting
    /// `frame_id = INVALID_FRAME`. Returns `(old_leaf, new_leaf)` if the slot existed.
    /// Callers MUST hold L5 write lock + the page's L6 `protect_stripe`.
    pub fn unmap_page(&self, va: u64) -> Option<(VaLeaf, VaLeaf)> {
        let slot = self.leaf_slot(va)?;
        loop {
            let old_raw = slot.load(Ordering::Acquire);
            let old = VaLeaf::from_raw(old_raw);
            let new = VaLeaf::new(INVALID_FRAME, old.next_gen(), 0);
            if slot
                .compare_exchange_weak(old_raw, new.to_raw(), Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some((old, new));
            }
        }
    }

    /// Atomically compares and swaps the leaf at `va` (zero allocations).
    /// Returns `Err(VaLeaf::UNMAPPED)` if the leaf does not exist or `va` is out of bounds.
    #[inline]
    pub fn compare_exchange_leaf(
        &self,
        va: u64,
        expected: VaLeaf,
        new: VaLeaf,
    ) -> Result<VaLeaf, VaLeaf> {
        let Some(slot) = self.leaf_slot(va) else {
            return Err(VaLeaf::UNMAPPED);
        };
        slot.compare_exchange(
            expected.to_raw(),
            new.to_raw(),
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .map(VaLeaf::from_raw)
        .map_err(VaLeaf::from_raw)
    }
}

impl Drop for VaRadixTable {
    fn drop(&mut self) {
        for l0_slot in self.l0.iter_mut() {
            let l1_ptr = *l0_slot.get_mut();
            if l1_ptr.is_null() {
                continue;
            }
            // SAFETY: `&mut self` in `Drop` guarantees exclusive ownership of the entire
            // radix tree with zero concurrent readers.
            unsafe {
                let mut l1_box = HostBox::from_raw(l1_ptr);
                for l1_slot in l1_box.entries.iter_mut() {
                    let l2_ptr = *l1_slot.get_mut();
                    if !l2_ptr.is_null() {
                        drop(HostBox::from_raw(l2_ptr));
                    }
                }
                drop(l1_box);
            }
        }
    }
}

// ============================================================================
// FrameWatchEntry: 8-Byte Per-Physical-Frame Hot State (Level 6)
// ============================================================================

/// Coherency ownership state stored in the low 2 bits of [`FrameWatchEntry::state`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FrameState {
    /// Physical frame has no sparse GPU backing yet.
    Unbacked = 0,
    /// CPU has modified bytes that have not yet been uploaded / snapshotted clean.
    CpuDirty = 1,
    /// CPU and GPU hold matching bytes and cold mapped aliases are guarded.
    SharedClean = 2,
    /// GPU has written to this frame and CPU has not yet mirrored it.
    GpuDirty = 3,
}

impl FrameState {
    /// Decodes the low 2 bits of `FrameWatchEntry::state`.
    #[inline]
    pub const fn from_raw(raw: u8) -> Self {
        match raw & FRAME_STATE_MASK {
            0 => Self::Unbacked,
            1 => Self::CpuDirty,
            2 => Self::SharedClean,
            _ => Self::GpuDirty,
        }
    }
}

const FRAME_STATE_MASK: u8 = 0x03;
/// High-bit flag in `FrameWatchEntry::state`: frame is promoted to intra-frame hot.
pub const WATCH_FLAG_IS_HOT: u8 = 1 << 4;
/// High-bit flag in `FrameWatchEntry::state`: frame is GPU read-only.
pub const WATCH_FLAG_GPU_READ_ONLY: u8 = 1 << 5;
/// High-bit flag in `FrameWatchEntry::state`: frame receives partial GPU `WriteValue` / mirrors.
pub const WATCH_FLAG_HAS_WRITE_VALUE: u8 = 1 << 6;

/// Level 6 per-physical-frame hot state (strictly 8 bytes, 8-byte aligned).
///
/// `kernel_pin_count` is stored in its own `AtomicU16`, strictly decoupled from `state`,
/// so a concurrent VEH fault on alias B marking `CpuDirty` can never clobber an active
/// kernel write pin on alias A. `write_seq` is a full 32-bit monotonic counter bumped on
/// VEH fault, `begin_kernel_write`, `end_kernel_write`, and `xmem` new-alias map.
#[repr(C, align(8))]
pub struct FrameWatchEntry {
    /// Low 2 bits: [`FrameState`]; upper bits (`4..7`): `WATCH_FLAG_*` bits.
    pub state: AtomicU8,
    /// 8-bit rolling submission write history (`popcount >= 6 => IS_HOT`).
    pub hot_history: AtomicU8,
    /// Overlapping async `ReadFile` / DirectStorage pin refcount (gates flush & arm).
    pub kernel_pin_count: AtomicU16,
    /// Monotonic write/pin/alias sequence preventing `arm_cold_mapped_frames` races.
    pub write_seq: AtomicU32,
}

const _: () = assert!(core::mem::size_of::<FrameWatchEntry>() == 8);
const _: () = assert!(core::mem::align_of::<FrameWatchEntry>() == 8);

// SAFETY: All-zero bytes initialize `Unbacked`, history 0, pin_count 0, write_seq 0.
unsafe impl Zeroable for FrameWatchEntry {}

impl FrameWatchEntry {
    /// Returns the current [`FrameState`].
    #[inline]
    pub fn load_state(&self, order: Ordering) -> FrameState {
        FrameState::from_raw(self.state.load(order))
    }

    /// Sets the [`FrameState`] while atomically preserving all `WATCH_FLAG_*` bits
    /// and never touching `kernel_pin_count`.
    #[inline]
    pub fn set_state(&self, new_state: FrameState) {
        let mut old = self.state.load(Ordering::Acquire);
        loop {
            let next = (old & !FRAME_STATE_MASK) | (new_state as u8);
            match self
                .state
                .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return,
                Err(actual) => old = actual,
            }
        }
    }

    /// Atomically transitions `expected -> new_state` while preserving `WATCH_FLAG_*` bits.
    /// Returns `Ok(())` if the transition succeeded, or `Err(actual_state)` otherwise.
    #[inline]
    pub fn compare_exchange_state(
        &self,
        expected: FrameState,
        new_state: FrameState,
    ) -> Result<(), FrameState> {
        let mut old = self.state.load(Ordering::Acquire);
        loop {
            let cur_state = FrameState::from_raw(old);
            if cur_state != expected {
                return Err(cur_state);
            }
            let next = (old & !FRAME_STATE_MASK) | (new_state as u8);
            match self
                .state
                .compare_exchange_weak(old, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Ok(()),
                Err(actual) => old = actual,
            }
        }
    }

    /// Returns whether `flag_bit` (`WATCH_FLAG_*`) is set.
    #[inline]
    pub fn has_flag(&self, flag_bit: u8, order: Ordering) -> bool {
        (self.state.load(order) & flag_bit) != 0
    }

    /// Atomically sets one or more `WATCH_FLAG_*` bits.
    #[inline]
    pub fn set_flags(&self, flag_bits: u8) {
        debug_assert_eq!(flag_bits & FRAME_STATE_MASK, 0);
        self.state.fetch_or(flag_bits, Ordering::AcqRel);
    }

    /// Atomically clears one or more `WATCH_FLAG_*` bits.
    #[inline]
    pub fn clear_flags(&self, flag_bits: u8) {
        debug_assert_eq!(flag_bits & FRAME_STATE_MASK, 0);
        self.state.fetch_and(!flag_bits, Ordering::AcqRel);
    }

    /// Returns `true` if `WATCH_FLAG_IS_HOT` is currently set.
    #[inline]
    pub fn is_hot(&self, order: Ordering) -> bool {
        self.has_flag(WATCH_FLAG_IS_HOT, order)
    }

    /// Returns `true` if `WATCH_FLAG_HAS_WRITE_VALUE` is currently set.
    #[inline]
    pub fn has_write_value(&self, order: Ordering) -> bool {
        self.has_flag(WATCH_FLAG_HAS_WRITE_VALUE, order)
    }

    /// Increments `write_seq` and returns the previous value.
    #[inline]
    pub fn bump_write_seq(&self) -> u32 {
        self.write_seq.fetch_add(1, Ordering::AcqRel)
    }

    /// Increments `kernel_pin_count` and returns the previous count.
    #[inline]
    pub fn inc_kernel_pin(&self) -> u16 {
        let prev = self.kernel_pin_count.fetch_add(1, Ordering::AcqRel);
        debug_assert!(prev < u16::MAX, "kernel_pin_count overflow");
        prev
    }

    /// Decrements `kernel_pin_count` and returns the previous count.
    #[inline]
    pub fn dec_kernel_pin(&self) -> u16 {
        let prev = self.kernel_pin_count.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "kernel_pin_count underflow");
        prev
    }

    /// Resets this entry when a physical frame slot is freshly allocated.
    #[inline]
    pub fn reset_for_new_frame(&self) {
        self.state.store(FrameState::Unbacked as u8, Ordering::Release);
        self.hot_history.store(0, Ordering::Release);
        self.kernel_pin_count.store(0, Ordering::Release);
        self.write_seq.fetch_add(1, Ordering::AcqRel);
    }
}

// ============================================================================
// AtomicDirtyBitset: Fixed-Capacity Lock-Free Dirty Frame Bitset (Level 6)
// ============================================================================

/// Fixed-capacity lock-free bitset of dirty [`PhysFrameId`]s allocated on the private
/// host heap (e.g., 262,144 frames = 32 KiB).
pub struct AtomicDirtyBitset {
    words: HostVec<AtomicU64>,
    max_frames: usize,
}

impl AtomicDirtyBitset {
    /// Allocates a zeroed dirty bitset capable of tracking `max_frames` physical frames.
    pub fn try_new(max_frames: usize) -> Result<Self, MemoryError> {
        let num_words = max_frames.div_ceil(64).max(1);
        let words = HostVec::<AtomicU64>::try_new_zeroed(num_words)?;
        Ok(Self { words, max_frames })
    }

    /// Returns the maximum number of frames tracked by this bitset.
    #[inline]
    pub fn capacity_frames(&self) -> usize {
        self.max_frames
    }

    /// Marks `frame_id` dirty. Returns `true` if the bit was already set.
    #[inline]
    pub fn set(&self, frame_id: PhysFrameId) -> bool {
        let idx = frame_id.index();
        debug_assert!(idx < self.max_frames);
        if idx >= self.max_frames {
            return false;
        }
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        (self.words[word].fetch_or(mask, Ordering::Release) & mask) != 0
    }

    /// Clears `frame_id`'s dirty bit. Returns `true` if the bit was previously set.
    #[inline]
    pub fn clear(&self, frame_id: PhysFrameId) -> bool {
        let idx = frame_id.index();
        debug_assert!(idx < self.max_frames);
        if idx >= self.max_frames {
            return false;
        }
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        (self.words[word].fetch_and(!mask, Ordering::AcqRel) & mask) != 0
    }

    /// Returns `true` if `frame_id`'s dirty bit is currently set.
    #[inline]
    pub fn contains(&self, frame_id: PhysFrameId) -> bool {
        let idx = frame_id.index();
        if idx >= self.max_frames {
            return false;
        }
        let word = idx >> 6;
        let mask = 1u64 << (idx & 63);
        (self.words[word].load(Ordering::Acquire) & mask) != 0
    }

    /// Returns `true` if no dirty bits are currently set.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|w| w.load(Ordering::Acquire) == 0)
    }

    /// Appends all currently set frame IDs into `out` without clearing them.
    pub fn collect_dirty(&self, out: &mut Vec<PhysFrameId>) {
        for (word_idx, atomic_word) in self.words.iter().enumerate() {
            let mut bits = atomic_word.load(Ordering::Acquire);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let frame_idx = (word_idx << 6) + tz;
                if frame_idx < self.max_frames {
                    out.push(PhysFrameId(frame_idx as u32));
                }
                bits &= bits - 1;
            }
        }
    }

    /// Atomically drains all dirty bits into `out`.
    pub fn drain_dirty(&self, out: &mut Vec<PhysFrameId>) {
        for (word_idx, atomic_word) in self.words.iter().enumerate() {
            if atomic_word.load(Ordering::Acquire) == 0 {
                continue;
            }
            let mut bits = atomic_word.swap(0, Ordering::AcqRel);
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let frame_idx = (word_idx << 6) + tz;
                if frame_idx < self.max_frames {
                    out.push(PhysFrameId(frame_idx as u32));
                }
                bits &= bits - 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_radix_bounds_and_two_alias_mapping() {
        let table = VaRadixTable::try_new().unwrap();

        // Out-of-bounds 47-bit check.
        assert_eq!(table.load(MAX_GUEST_VA), None);
        assert_eq!(table.load(u64::MAX), None);
        assert!(table.map_page(MAX_GUEST_VA, PhysFrameId(1), 0).is_err());

        // Highest valid 47-bit page is in bounds and initially UNMAPPED.
        let top_va = MAX_GUEST_VA - 65_536;
        assert_eq!(table.load(top_va), Some(VaLeaf::UNMAPPED));

        // Map two distinct VAs (alias A and alias B) to the same physical frame 7.
        let va_a = 0x2_0000_0000u64;
        let va_b = 0x2_4000_0000u64;
        let (_, leaf_a) = table
            .map_page(va_a, PhysFrameId(7), MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();
        let (_, leaf_b) = table
            .map_page(va_b, PhysFrameId(7), MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .unwrap();

        assert_eq!(leaf_a.frame_id, 7);
        assert_eq!(leaf_a.mapping_gen, 1);
        assert!(leaf_a.is_guarded());
        assert_eq!(leaf_b.frame_id, 7);
        assert_eq!(leaf_b.mapping_gen, 1);
        assert!(leaf_b.is_guarded());

        // Clearing IS_GUARDED on alias A leaves alias B guarded!
        let unguarded_a = leaf_a.with_guarded(false);
        assert!(table.compare_exchange_leaf(va_a, leaf_a, unguarded_a).is_ok());
        assert!(!table.load(va_a).unwrap().is_guarded());
        assert!(table.load(va_b).unwrap().is_guarded());
    }

    #[test]
    fn va_radix_mapping_gen_prevents_aba_on_unmap_remap() {
        let table = VaRadixTable::try_new().unwrap();
        let va = 0x2_0010_0000u64;

        let (_, first) = table
            .map_page(va, PhysFrameId(10), MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        assert_eq!(first.mapping_gen, 1);

        // Unmap bumps mapping_gen to 2 and sets INVALID_FRAME.
        let (_, unmapped) = table.unmap_page(va).unwrap();
        assert_eq!(unmapped.frame_id, INVALID_FRAME);
        assert_eq!(unmapped.mapping_gen, 2);

        // Remap to the SAME frame_id 10 bumps mapping_gen to 3 -> stale CAS with `first` fails!
        let (_, remapped) = table
            .map_page(va, PhysFrameId(10), MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        assert_eq!(remapped.frame_id, 10);
        assert_eq!(remapped.mapping_gen, 3);

        assert!(
            table
                .compare_exchange_leaf(va, first, first.with_guarded(true))
                .is_err()
        );
    }

    #[test]
    fn frame_watch_entry_decouples_pin_from_state_and_flags() {
        let table = HostVec::<FrameWatchEntry>::try_new_zeroed(4).unwrap();
        let entry = &table[0];
        entry.set_flags(WATCH_FLAG_HAS_WRITE_VALUE);
        entry.inc_kernel_pin();
        entry.set_state(FrameState::CpuDirty);

        assert_eq!(entry.load_state(Ordering::Acquire), FrameState::CpuDirty);
        assert!(entry.has_write_value(Ordering::Acquire));
        assert_eq!(entry.kernel_pin_count.load(Ordering::Acquire), 1);

        assert!(entry
            .compare_exchange_state(FrameState::CpuDirty, FrameState::SharedClean)
            .is_ok());
        assert!(entry.has_write_value(Ordering::Acquire));
        assert_eq!(entry.kernel_pin_count.load(Ordering::Acquire), 1);
    }

    #[test]
    fn dirty_bitset_set_collect_clear_drain() {
        let bs = AtomicDirtyBitset::try_new(200).unwrap();
        assert!(bs.is_empty());
        assert!(!bs.set(PhysFrameId(0)));
        assert!(!bs.set(PhysFrameId(63)));
        assert!(!bs.set(PhysFrameId(64)));
        assert!(!bs.set(PhysFrameId(199)));
        assert!(bs.set(PhysFrameId(64)));

        let mut list = Vec::new();
        bs.collect_dirty(&mut list);
        assert_eq!(
            list,
            vec![
                PhysFrameId(0),
                PhysFrameId(63),
                PhysFrameId(64),
                PhysFrameId(199)
            ]
        );

        assert!(bs.clear(PhysFrameId(63)));
        list.clear();
        bs.drain_dirty(&mut list);
        assert_eq!(list, vec![PhysFrameId(0), PhysFrameId(64), PhysFrameId(199)]);
        assert!(bs.is_empty());
    }
}

//! Reusable slab-allocated bump arena for zero-allocation steady-state command recording.
//!
//! [`CommandArena`] owns a list of 16-byte-aligned page-sized slabs backed by
//! `[MaybeUninit<u8>; 16]` chunks that are retained across [`CommandArena::reset`] calls. Once
//! warmed up to the high-water mark of a workload, recording, closing, resetting, and re-recording
//! command streams performs zero heap allocations.
//!
//! Variable-length command payloads (barriers, viewports, scissors, root constants, render
//! targets, indirect descriptors, debug marker strings, and segment state snapshots) are pushed
//! into the arena and referenced from [`crate::Command`] via compact, typed [`SliceRef<T>`] /
//! [`ArenaRef<T>`] handles so every `Command` variant stays small (`<= 64` bytes).

use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem::{MaybeUninit, align_of, size_of};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};

/// Default page-sized slab capacity in bytes (64 KiB, matching Xbox/Vulkan page granularity).
pub const DEFAULT_SLAB_BYTES: usize = 64 * 1024;

/// Maximum alignment supported by [`CommandArena`] slabs (16 bytes).
pub const MAX_SLAB_ALIGN: usize = 16;

/// Maximum capacity of any single slab (largest multiple of [`MAX_SLAB_ALIGN`] fitting in `u32`).
pub const MAX_SLAB_BYTES: usize = (u32::MAX as usize) & !(MAX_SLAB_ALIGN - 1);

/// Global monotonic counter assigning every `(CommandArena, reset_generation)` pair a unique
/// 64-bit epoch. Starts at 1 so epoch 0 is reserved exclusively for [`SliceRef::EMPTY`].
static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);

fn next_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, Ordering::Relaxed)
}

/// 16-byte-aligned backing unit storing `MaybeUninit<u8>` so copying structs/enums with padding
/// bytes into a slab never violates Rust's validity invariants for `u8`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AlignedChunk([MaybeUninit<u8>; MAX_SLAB_ALIGN]);

/// Raw byte-slab allocation owned by [`CommandArena`].
struct Slab {
    data: Box<[AlignedChunk]>,
    used: usize,
    is_oversized: bool,
}

impl Slab {
    fn new(min_bytes: usize, is_oversized: bool) -> Self {
        assert!(
            min_bytes <= MAX_SLAB_BYTES,
            "CommandArena slab capacity exceeds MAX_SLAB_BYTES"
        );
        let chunks = min_bytes.max(MAX_SLAB_ALIGN).div_ceil(MAX_SLAB_ALIGN);
        let data = vec![AlignedChunk([MaybeUninit::uninit(); MAX_SLAB_ALIGN]); chunks]
            .into_boxed_slice();
        Self {
            data,
            used: 0,
            is_oversized,
        }
    }

    #[inline]
    fn capacity_bytes(&self) -> usize {
        self.data.len() * MAX_SLAB_ALIGN
    }

    #[inline]
    fn as_ptr(&self) -> *const MaybeUninit<u8> {
        self.data.as_ptr().cast::<MaybeUninit<u8>>()
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut MaybeUninit<u8> {
        self.data.as_mut_ptr().cast::<MaybeUninit<u8>>()
    }

    #[inline]
    fn try_bump(&mut self, byte_len: usize, align: usize) -> Option<(usize, usize)> {
        let start = checked_align_up(self.used, align)?;
        let end = start.checked_add(byte_len)?;
        if end <= self.capacity_bytes() && start <= u32::MAX as usize {
            let delta = end - self.used;
            self.used = end;
            Some((start, delta))
        } else {
            None
        }
    }
}

/// Compact (20-byte, 4-byte-aligned), typed, generation-checked reference to a slice stored in a
/// [`CommandArena`].
///
/// Fields are private so a `SliceRef<T>` can only be constructed by [`CommandArena::push_slice`]
/// for the exact element type `T` written at `(slab, offset, len)` under `epoch`. Passing a stale
/// `SliceRef` after [`CommandArena::reset`] or to a different arena is deterministically detected
/// and never causes undefined behavior.
pub struct SliceRef<T> {
    epoch_lo: u32,
    epoch_hi: u32,
    slab: u32,
    offset: u32,
    len: u32,
    _marker: PhantomData<fn() -> T>,
}

/// Byte-slice handle alias for raw arena byte payloads (e.g., UTF-8 debug markers).
pub type ArenaSlice = SliceRef<u8>;

impl<T> SliceRef<T> {
    /// Empty slice reference valid against any [`CommandArena`].
    pub const EMPTY: Self = Self {
        epoch_lo: 0,
        epoch_hi: 0,
        slab: 0,
        offset: 0,
        len: 0,
        _marker: PhantomData,
    };

    #[inline]
    const fn from_parts(epoch: u64, slab: u32, offset: u32, len: u32) -> Self {
        Self {
            epoch_lo: epoch as u32,
            epoch_hi: (epoch >> 32) as u32,
            slab,
            offset,
            len,
            _marker: PhantomData,
        }
    }

    #[inline]
    const fn epoch(self) -> u64 {
        (self.epoch_lo as u64) | ((self.epoch_hi as u64) << 32)
    }

    /// Number of `T` elements in the referenced slice.
    #[inline]
    pub const fn len(self) -> usize {
        self.len as usize
    }

    /// Returns `true` if the referenced slice contains zero elements.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

impl<T> Clone for SliceRef<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SliceRef<T> {}

impl<T> Default for SliceRef<T> {
    #[inline]
    fn default() -> Self {
        Self::EMPTY
    }
}

impl<T> PartialEq for SliceRef<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.len == 0 && other.len == 0 {
            return true;
        }
        self.epoch_lo == other.epoch_lo
            && self.epoch_hi == other.epoch_hi
            && self.slab == other.slab
            && self.offset == other.offset
            && self.len == other.len
    }
}

impl<T> Eq for SliceRef<T> {}

impl<T> Hash for SliceRef<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.len == 0 {
            0u32.hash(state);
        } else {
            self.epoch_lo.hash(state);
            self.epoch_hi.hash(state);
            self.slab.hash(state);
            self.offset.hash(state);
            self.len.hash(state);
        }
    }
}

impl<T> fmt::Debug for SliceRef<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SliceRef")
            .field("slab", &self.slab)
            .field("offset", &self.offset)
            .field("len", &self.len)
            .finish()
    }
}

/// Typed handle to a single `T` value stored out-of-line in a [`CommandArena`].
///
/// Used by larger [`crate::Command`] variants (`CopyTextureRegion`, `ExecuteIndirect`,
/// `BuildRaytracingAs`, clears, render target bindings) to keep `size_of::<Command>() <= 64`.
pub struct ArenaRef<T>(SliceRef<T>);

impl<T> Clone for ArenaRef<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ArenaRef<T> {}

impl<T> PartialEq for ArenaRef<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl<T> Eq for ArenaRef<T> {}

impl<T> Hash for ArenaRef<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}

impl<T> fmt::Debug for ArenaRef<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ArenaRef").field(&self.0).finish()
    }
}

/// Diagnostic statistics for a [`CommandArena`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    /// Total number of backing slabs currently retained by the arena.
    pub slab_count: usize,
    /// Total retained byte capacity across all slabs.
    pub capacity_bytes: usize,
    /// Total bytes bumped in the current epoch (including alignment padding).
    pub used_bytes: usize,
    /// Cumulative count of heap slab allocations performed over the arena's lifetime.
    pub slab_growth_events: u64,
}

/// Bump-allocated, page-slab-backed payload arena that retains its slabs across [`Self::reset`].
pub struct CommandArena {
    slabs: Vec<Slab>,
    slab_bytes: usize,
    active_slab: usize,
    used_bytes: usize,
    epoch: u64,
    slab_growth_events: u64,
}

impl Default for CommandArena {
    fn default() -> Self {
        Self::new()
    }
}

impl CommandArena {
    /// Creates a new arena with the default [`DEFAULT_SLAB_BYTES`] (64 KiB) slab size.
    ///
    /// No slabs are allocated until the first non-empty push.
    pub fn new() -> Self {
        Self::with_slab_bytes(DEFAULT_SLAB_BYTES)
    }

    /// Creates a new arena with a custom minimum slab size in bytes, clamped to
    /// `MAX_SLAB_ALIGN..=MAX_SLAB_BYTES` and rounded up to 16 B.
    pub fn with_slab_bytes(slab_bytes: usize) -> Self {
        let clamped = slab_bytes.clamp(MAX_SLAB_ALIGN, MAX_SLAB_BYTES);
        let aligned = checked_align_up(clamped, MAX_SLAB_ALIGN).unwrap_or(MAX_SLAB_BYTES);
        Self {
            slabs: Vec::new(),
            slab_bytes: aligned,
            active_slab: 0,
            used_bytes: 0,
            epoch: next_epoch(),
            slab_growth_events: 0,
        }
    }

    /// Returns the configured regular slab size in bytes.
    #[inline]
    pub const fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Resets every retained slab's bump cursor to 0 without freeing any backing memory.
    ///
    /// Points `active_slab` to the first regular (non-oversized) slab so steady-state small
    /// allocations never fragment dedicated oversized slabs even if push order changes.
    /// Invalidates all prior [`SliceRef`] / [`ArenaRef`] handles. Performs **zero** heap allocs.
    pub fn reset(&mut self) {
        for slab in &mut self.slabs {
            slab.used = 0;
        }
        self.active_slab = self
            .slabs
            .iter()
            .position(|s| !s.is_oversized)
            .unwrap_or(0);
        self.used_bytes = 0;
        self.epoch = next_epoch();
    }

    /// Returns the current unique epoch of this arena.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Returns diagnostic capacity and growth statistics.
    pub fn stats(&self) -> ArenaStats {
        let capacity_bytes = self
            .slabs
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.capacity_bytes()));
        ArenaStats {
            slab_count: self.slabs.len(),
            capacity_bytes,
            used_bytes: self.used_bytes,
            slab_growth_events: self.slab_growth_events,
        }
    }

    /// Copies `values` into the arena and returns a typed [`SliceRef<T>`].
    ///
    /// # Panics
    ///
    /// Panics if `size_of::<T>() == 0`, `align_of::<T>() > MAX_SLAB_ALIGN` (16 bytes), or if the
    /// element count exceeds `u32::MAX` or byte size exceeds [`MAX_SLAB_BYTES`].
    pub fn push_slice<T: Copy + Send + Sync + 'static>(&mut self, values: &[T]) -> SliceRef<T> {
        const {
            assert!(
                size_of::<T>() > 0,
                "CommandArena does not store zero-sized types"
            );
            assert!(
                align_of::<T>() <= MAX_SLAB_ALIGN,
                "CommandArena supports types with alignment <= 16 bytes"
            );
        }
        if values.is_empty() {
            return SliceRef::EMPTY;
        }
        let len_u32 = u32::try_from(values.len()).expect("SliceRef element count exceeds u32::MAX");
        let elem_size = size_of::<T>();
        let elem_align = align_of::<T>();
        let byte_len = values
            .len()
            .checked_mul(elem_size)
            .expect("SliceRef byte size overflow");
        assert!(
            byte_len <= MAX_SLAB_BYTES,
            "SliceRef byte size exceeds MAX_SLAB_BYTES"
        );

        let (slab_idx, offset) = self.alloc_raw(byte_len, elem_align);

        let dst_base = self.slabs[slab_idx].as_mut_ptr();
        // SAFETY:
        // - `alloc_raw` guarantees `offset + byte_len <= self.slabs[slab_idx].capacity_bytes()`.
        // - `self.slabs[slab_idx].data` stores `[MaybeUninit<u8>; 16]` with alignment 16,
        //   `elem_align <= 16`, and `offset` is a multiple of `elem_align`, so `dst` is properly
        //   aligned for `T` and writing uninitialized padding bytes of `T` into `MaybeUninit<u8>`
        //   is sound.
        // - `dst` points into our uniquely borrowed `Slab` and cannot overlap `values`.
        // - `T: Copy`, so bitwise copy of `values.len()` elements initializes `dst` as valid `T`s.
        unsafe {
            let dst = dst_base.add(offset).cast::<T>();
            ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len());
        }

        let slab_u32 = u32::try_from(slab_idx).expect("slab index exceeds u32::MAX");
        let offset_u32 = offset as u32;
        SliceRef::from_parts(self.epoch, slab_u32, offset_u32, len_u32)
    }

    /// Copies a single value `value` into the arena and returns an [`ArenaRef<T>`].
    #[inline]
    pub fn push_one<T: Copy + Send + Sync + 'static>(&mut self, value: T) -> ArenaRef<T> {
        ArenaRef(self.push_slice(slice::from_ref(&value)))
    }

    /// Copies a UTF-8 string's bytes into the arena and returns an [`ArenaSlice`].
    #[inline]
    pub fn push_str(&mut self, text: &str) -> ArenaSlice {
        self.push_slice(text.as_bytes())
    }

    /// Copies a slice out of `source` arena into `self`, returning a handle valid for `self`.
    #[inline]
    pub fn copy_slice_from<T: Copy + Send + Sync + 'static>(
        &mut self,
        source: &CommandArena,
        handle: SliceRef<T>,
    ) -> Option<SliceRef<T>> {
        let data = source.try_get(handle)?;
        Some(self.push_slice(data))
    }

    /// Copies a single out-of-line item out of `source` arena into `self`.
    #[inline]
    pub fn copy_one_from<T: Copy + Send + Sync + 'static>(
        &mut self,
        source: &CommandArena,
        handle: ArenaRef<T>,
    ) -> Option<ArenaRef<T>> {
        let item = *source.try_get_one(handle)?;
        Some(self.push_one(item))
    }

    /// Resolves `handle` to an immutable slice `&[T]`, returning `None` if the handle belongs to
    /// a different arena or an outdated epoch.
    pub fn try_get<T: Copy + Send + Sync + 'static>(&self, handle: SliceRef<T>) -> Option<&[T]> {
        const {
            assert!(
                size_of::<T>() > 0,
                "CommandArena does not store zero-sized types"
            );
            assert!(
                align_of::<T>() <= MAX_SLAB_ALIGN,
                "CommandArena supports types with alignment <= 16 bytes"
            );
        }
        if handle.len == 0 {
            return Some(&[]);
        }
        if handle.epoch() != self.epoch {
            return None;
        }
        let slab = self.slabs.get(handle.slab as usize)?;
        let offset = handle.offset as usize;
        let len = handle.len as usize;
        let byte_len = len.checked_mul(size_of::<T>())?;
        let end = offset.checked_add(byte_len)?;
        if end > slab.used || !offset.is_multiple_of(align_of::<T>()) {
            return None;
        }

        // SAFETY:
        // - `SliceRef<T>` fields are private and can only be constructed by `CommandArena::push_slice::<T>`
        //   for this exact `self.epoch` (which is globally unique per arena + reset generation).
        // - Therefore `[offset..end]` in `slab` was initialized with `len` valid values of `T`
        //   and has not been mutated since (`&self` borrow prevents `push_slice`/`reset`).
        // - `slab.as_ptr()` is 16-byte aligned and `offset` is a multiple of `align_of::<T>() <= 16`,
        //   so `ptr` is non-null and properly aligned for `T`.
        // - `end <= slab.used <= slab.capacity_bytes()`, so the entire slice lies within one allocation.
        unsafe {
            let ptr = slab.as_ptr().add(offset).cast::<T>();
            Some(slice::from_raw_parts(ptr, len))
        }
    }

    /// Resolves `handle` to `&[T]`, panicking if `handle` does not match this arena epoch.
    #[inline]
    pub fn get<T: Copy + Send + Sync + 'static>(&self, handle: SliceRef<T>) -> &[T] {
        self.try_get(handle)
            .expect("SliceRef does not belong to this CommandArena epoch")
    }

    /// Resolves a single-element [`ArenaRef<T>`], returning `None` on epoch/arena mismatch.
    #[inline]
    pub fn try_get_one<T: Copy + Send + Sync + 'static>(&self, handle: ArenaRef<T>) -> Option<&T> {
        self.try_get(handle.0)?.first()
    }

    /// Resolves a single-element [`ArenaRef<T>`], panicking on epoch/arena mismatch.
    #[inline]
    pub fn get_one<T: Copy + Send + Sync + 'static>(&self, handle: ArenaRef<T>) -> &T {
        self.try_get_one(handle)
            .expect("ArenaRef does not belong to this CommandArena epoch")
    }

    /// Resolves an [`ArenaSlice`] as UTF-8 text.
    #[inline]
    pub fn try_get_str(&self, handle: ArenaSlice) -> Option<&str> {
        std::str::from_utf8(self.try_get(handle)?).ok()
    }

    /// Resolves an [`ArenaSlice`] as UTF-8 text, panicking on mismatch or invalid UTF-8.
    #[inline]
    pub fn get_str(&self, handle: ArenaSlice) -> &str {
        self.try_get_str(handle)
            .expect("ArenaSlice is not valid UTF-8 in this CommandArena epoch")
    }

    /// Allocates `byte_len` bytes aligned to `align`, keeping regular and oversized slabs
    /// cleanly separated so reordering allocations across frames never triggers new slab growth.
    fn alloc_raw(&mut self, byte_len: usize, align: usize) -> (usize, usize) {
        let want_oversized = byte_len > self.slab_bytes;

        if !want_oversized {
            // Fast path: bump inside the current regular slab.
            if let Some(slab) = self.slabs.get_mut(self.active_slab)
                && !slab.is_oversized
                && let Some((start, delta)) = slab.try_bump(byte_len, align)
            {
                self.used_bytes = self.used_bytes.saturating_add(delta);
                return (self.active_slab, start);
            }

            // Scan remaining regular slabs before allocating a new one.
            for idx in 0..self.slabs.len() {
                if idx == self.active_slab || self.slabs[idx].is_oversized {
                    continue;
                }
                if let Some((start, delta)) = self.slabs[idx].try_bump(byte_len, align) {
                    self.used_bytes = self.used_bytes.saturating_add(delta);
                    self.active_slab = idx;
                    return (idx, start);
                }
            }
        } else {
            // Dedicated oversized request: reuse an existing oversized slab if one fits.
            for idx in 0..self.slabs.len() {
                if !self.slabs[idx].is_oversized {
                    continue;
                }
                if let Some((start, delta)) = self.slabs[idx].try_bump(byte_len, align) {
                    self.used_bytes = self.used_bytes.saturating_add(delta);
                    return (idx, start);
                }
            }
        }

        // No retained slab of the right class fits: allocate a new slab.
        assert!(
            self.slabs.len() < u32::MAX as usize,
            "CommandArena slab count exceeds u32::MAX"
        );
        let new_cap = if want_oversized {
            checked_align_up(byte_len, MAX_SLAB_ALIGN)
                .expect("checked byte_len <= MAX_SLAB_BYTES always aligns")
        } else {
            self.slab_bytes
        };
        let mut slab = Slab::new(new_cap, want_oversized);
        let (start, delta) = slab
            .try_bump(byte_len, align)
            .expect("fresh slab must accommodate requested byte_len");
        self.slabs.push(slab);
        self.slab_growth_events += 1;
        let idx = self.slabs.len() - 1;
        self.used_bytes = self.used_bytes.saturating_add(delta);
        if !want_oversized {
            self.active_slab = idx;
        }
        (idx, start)
    }
}

impl fmt::Debug for CommandArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CommandArena")
            .field("epoch", &self.epoch)
            .field("stats", &self.stats())
            .finish()
    }
}

#[inline]
const fn checked_align_up(value: usize, align: usize) -> Option<usize> {
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_get_and_reset_retain_slabs() {
        let mut arena = CommandArena::with_slab_bytes(128);
        let a = arena.push_slice(&[1u32, 2, 3, 4]);
        let b = arena.push_one(0xDEAD_BEEF_CAFE_BABEu64);
        let s = arena.push_str("pass_gbuffer");

        assert_eq!(arena.get(a), &[1, 2, 3, 4]);
        assert_eq!(*arena.get_one(b), 0xDEAD_BEEF_CAFE_BABEu64);
        assert_eq!(arena.get_str(s), "pass_gbuffer");
        assert_eq!(arena.stats().slab_count, 1);
        assert_eq!(arena.stats().slab_growth_events, 1);

        arena.reset();
        assert_eq!(arena.try_get(a), None);
        assert_eq!(arena.try_get_one(b), None);
        assert_eq!(arena.try_get_str(s), None);
        assert_eq!(arena.stats().slab_count, 1);
        assert_eq!(arena.stats().used_bytes, 0);

        let a2 = arena.push_slice(&[9u32, 8, 7]);
        assert_eq!(arena.get(a2), &[9, 8, 7]);
        assert_eq!(arena.stats().slab_growth_events, 1);
    }

    #[test]
    fn cross_arena_handle_rejected() {
        let mut a1 = CommandArena::new();
        let mut a2 = CommandArena::new();
        let h1 = a1.push_slice(&[42u32, 43]);
        let _h2 = a2.push_slice(&[1u32, 2]);
        assert_eq!(a2.try_get(h1), None);
        assert_eq!(a1.get(h1), &[42, 43]);
        assert_eq!(a2.get(SliceRef::<u32>::EMPTY), &[]);
    }

    #[test]
    fn oversized_and_regular_slabs_survive_order_change_without_growth() {
        let mut arena = CommandArena::with_slab_bytes(64);

        // Cycle 0: oversized allocation FIRST (slab 0), then regular allocation (slab 1).
        let big = arena.push_slice(&[3u64; 20]); // 160 B oversized -> slab 0
        let r1 = arena.push_slice(&[1u64; 2]); // 16 B regular -> slab 1
        let r2 = arena.push_slice(&[2u64; 4]); // 32 B regular -> slab 1
        assert_eq!(arena.get(big), &[3u64; 20]);
        assert_eq!(arena.get(r1), &[1u64; 2]);
        assert_eq!(arena.get(r2), &[2u64; 4]);
        assert_eq!(arena.stats().slab_count, 2);
        assert_eq!(arena.stats().slab_growth_events, 2);

        // Cycle 1: flip order — small allocations FIRST, then oversized allocation!
        // Regular slabs must stay separate so the oversized slab is NOT fragmented.
        arena.reset();
        let r1b = arena.push_slice(&[10u64; 2]);
        let r2b = arena.push_slice(&[20u64; 4]);
        let big_b = arena.push_slice(&[30u64; 20]);
        assert_eq!(arena.get(r1b), &[10u64; 2]);
        assert_eq!(arena.get(r2b), &[20u64; 4]);
        assert_eq!(arena.get(big_b), &[30u64; 20]);
        assert_eq!(arena.stats().slab_count, 2);
        assert_eq!(arena.stats().slab_growth_events, 2);
    }

    #[test]
    fn with_slab_bytes_clamps_extreme_values_without_overflow() {
        let max_arena = CommandArena::with_slab_bytes(usize::MAX);
        assert_eq!(max_arena.slab_bytes(), MAX_SLAB_BYTES);

        let zero_arena = CommandArena::with_slab_bytes(0);
        assert_eq!(zero_arena.slab_bytes(), MAX_SLAB_ALIGN);
    }

    #[test]
    fn alignment_up_to_16_bytes_and_padded_structs() {
        #[repr(C, align(16))]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Padded16 {
            tag: u8,
            // 7 bytes of uninitialized padding here!
            val: u64,
        }

        let mut arena = CommandArena::new();
        let _pad = arena.push_slice(&[0xAAu8]);
        let v = arena.push_slice(&[
            Padded16 { tag: 1, val: 10 },
            Padded16 { tag: 2, val: 20 },
        ]);
        let got = arena.get(v);
        assert_eq!((got.as_ptr() as usize) % 16, 0);
        assert_eq!(got[0], Padded16 { tag: 1, val: 10 });
        assert_eq!(got[1], Padded16 { tag: 2, val: 20 });
    }
}

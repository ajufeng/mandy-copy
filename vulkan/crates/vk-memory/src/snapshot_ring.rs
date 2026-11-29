//! Pre-allocated 64 MiB host-RAM `SnapshotRing` with lock-free out-of-order consumer
//! slot release, plus immutable [`SnapshotDelta`] and [`SubmissionSnapshot`] types.

use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::MemoryError;
use crate::lock::SubmitCreditPermit;
use crate::va_map::{FrameHandle, PAGE_SIZE_USIZE};

/// Default pre-allocated host-RAM `SnapshotRing` size (64 MiB).
pub const DEFAULT_SNAPSHOT_RING_BYTES: usize = 64 * 1024 * 1024;

const MAX_RING_SLOTS: usize = 64;

struct RingSlot {
    start_virt: AtomicU64,
    end_virt: AtomicU64,
    released: AtomicBool,
}

struct SnapshotRingShared {
    buf: Box<[UnsafeCell<u8>]>,
    slots: [RingSlot; MAX_RING_SLOTS],
}

// SAFETY: Producer writes strictly to `[write_pos..write_pos+len)` outside all live
// unreleased slots (serialized under Level 3), and consumers only read immutable `&[u8]`
// slices within their own unreleased slot before setting `released = true` with `Release`.
unsafe impl Send for SnapshotRingShared {}
// SAFETY: Disjoint producer/consumer access is strictly synchronized by `slot.released`.
unsafe impl Sync for SnapshotRingShared {}

/// Producer-side handle to the pre-allocated host-RAM circular `SnapshotRing` (owned under L3).
pub struct SnapshotRing {
    shared: Arc<SnapshotRingShared>,
    capacity: usize,
    write_pos: u64,
    read_pos: u64,
    head_slot: u64,
    tail_slot: u64,
}

/// Immutable payload backing a [`SnapshotDelta`].
pub enum SnapshotPayload {
    /// Empty snapshot (zero changed bytes).
    Empty,
    /// Slice inside the pre-allocated 64 MiB `SnapshotRing` (lock-free release on drop).
    Ring(RingSlice),
    /// Counted one-shot heap fallback when `SnapshotRing` is saturated during an asset burst.
    Overflow(Vec<u8>),
}

/// Immutable slice into [`SnapshotRing`] that releases its ring slot lock-free on `Drop`.
pub struct RingSlice {
    shared: Arc<SnapshotRingShared>,
    slot_idx: usize,
    phys_offset: usize,
    len: usize,
}

impl RingSlice {
    /// Returns the immutable submission-time byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        let sub = &self.shared.buf[self.phys_offset..self.phys_offset + self.len];
        let base = sub.as_ptr() as *const u8;
        // SAFETY: `sub` spans all `self.len` contiguous `UnsafeCell<u8>` elements (giving
        // full `self.len`-byte provenance under Stacked/Tree Borrows). While `self` is alive,
        // `slots[slot_idx].released` is `false`, so the L3 producer cannot overwrite this range.
        unsafe { core::slice::from_raw_parts(base, self.len) }
    }
}

impl Drop for RingSlice {
    fn drop(&mut self) {
        self.shared.slots[self.slot_idx]
            .released
            .store(true, Ordering::Release);
    }
}

impl SnapshotPayload {
    /// Returns the immutable payload byte slice.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Ring(r) => r.as_slice(),
            Self::Overflow(v) => v.as_slice(),
        }
    }

    /// Returns `true` if this payload spilled to heap overflow instead of `SnapshotRing`.
    #[inline]
    pub fn is_overflow(&self) -> bool {
        matches!(self, Self::Overflow(_))
    }
}

impl SnapshotRing {
    /// Allocates a new `SnapshotRing` with `capacity` bytes (default 64 MiB).
    pub fn try_new(capacity: usize) -> Result<Self, MemoryError> {
        let cap = capacity.max(PAGE_SIZE_USIZE);
        let mut raw = Vec::new();
        raw.try_reserve_exact(cap)
            .map_err(|_| MemoryError::OutOfMemory("SnapshotRing"))?;
        raw.resize_with(cap, || UnsafeCell::new(0u8));

        let slots = core::array::from_fn(|_| RingSlot {
            start_virt: AtomicU64::new(0),
            end_virt: AtomicU64::new(0),
            released: AtomicBool::new(true),
        });

        Ok(Self {
            shared: Arc::new(SnapshotRingShared {
                buf: raw.into_boxed_slice(),
                slots,
            }),
            capacity: cap,
            write_pos: 0,
            read_pos: 0,
            head_slot: 0,
            tail_slot: 0,
        })
    }

    /// Reclaims all contiguous released slots from the tail without blocking.
    fn reclaim_released(&mut self) {
        while self.tail_slot < self.head_slot {
            let idx = (self.tail_slot as usize) % MAX_RING_SLOTS;
            if self.shared.slots[idx].released.load(Ordering::Acquire) {
                self.read_pos = self.shared.slots[idx].end_virt.load(Ordering::Relaxed);
                self.tail_slot += 1;
            } else {
                break;
            }
        }
        if self.tail_slot == self.head_slot {
            self.write_pos = 0;
            self.read_pos = 0;
        }
    }

    /// Copies `src` into the `SnapshotRing`, falling back cleanly to `SnapshotPayload::Overflow`
    /// if the ring or slot table is temporarily saturated.
    pub fn alloc_copy(&mut self, src: &[u8]) -> SnapshotPayload {
        if src.is_empty() {
            return SnapshotPayload::Empty;
        }
        self.reclaim_released();

        let len = src.len();
        if len > self.capacity || (self.head_slot - self.tail_slot) >= MAX_RING_SLOTS as u64 {
            return SnapshotPayload::Overflow(src.to_vec());
        }

        let cap_u64 = self.capacity as u64;
        let used = self.write_pos - self.read_pos;
        let phys_write = (self.write_pos % cap_u64) as usize;
        let tail_contiguous = self.capacity - phys_write;

        let pad = if len > tail_contiguous {
            tail_contiguous as u64
        } else {
            0
        };
        let total_needed = pad + (len as u64);
        if used + total_needed > cap_u64 {
            return SnapshotPayload::Overflow(src.to_vec());
        }

        let start_virt = self.write_pos + pad;
        let end_virt = start_virt + (len as u64);
        let phys_offset = (start_virt % cap_u64) as usize;

        let sub = &self.shared.buf[phys_offset..phys_offset + len];
        // SAFETY: `sub` covers all `len` contiguous `UnsafeCell<u8>` elements (full `len`-byte
        // provenance under Stacked/Tree Borrows); `[start_virt, end_virt)` is strictly disjoint
        // from all live unreleased slots (bounded by `read_pos..write_pos`), and L3 serializes
        // all producers.
        unsafe {
            let dst = sub.as_ptr() as *mut u8;
            core::ptr::copy_nonoverlapping(src.as_ptr(), dst, len);
        }

        let slot_idx = (self.head_slot as usize) % MAX_RING_SLOTS;
        self.shared.slots[slot_idx]
            .start_virt
            .store(start_virt, Ordering::Relaxed);
        self.shared.slots[slot_idx]
            .end_virt
            .store(end_virt, Ordering::Relaxed);
        self.shared.slots[slot_idx]
            .released
            .store(false, Ordering::Release);
        self.write_pos = end_virt;
        self.head_slot += 1;

        SnapshotPayload::Ring(RingSlice {
            shared: Arc::clone(&self.shared),
            slot_idx,
            phys_offset,
            len,
        })
    }

    /// Returns the number of currently used bytes in the ring (after reclaiming released slots).
    pub fn used_bytes(&mut self) -> usize {
        self.reclaim_released();
        (self.write_pos - self.read_pos) as usize
    }
}

/// One changed byte sub-range captured at submission time for a physical frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSpan {
    /// Physical frame identity `(PhysFrameId, frame_gen)`.
    pub frame: FrameHandle,
    /// Byte offset inside the 64 KiB physical frame.
    pub page_offset: u32,
    /// Non-zero byte length of the changed sub-range.
    pub len: u32,
    /// Byte offset of this span's data inside [`SnapshotDelta::payload`].
    pub payload_offset: usize,
}

/// Immutable host-RAM diff captured synchronously at `ExecuteCommandLists`.
pub struct SnapshotDelta {
    /// Exact changed sub-ranges (256-byte pieces or exact byte sub-ranges on mixed pages).
    pub spans: Vec<DeltaSpan>,
    /// Immutable payload bytes holding exact submission-time contents.
    pub payload: SnapshotPayload,
}

impl SnapshotDelta {
    /// Empty delta (clean submit).
    pub fn empty() -> Self {
        Self {
            spans: Vec::new(),
            payload: SnapshotPayload::Empty,
        }
    }

    /// Returns `true` if no bytes changed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }

    /// Returns the exact captured submission-time bytes for `span`.
    #[inline]
    pub fn span_bytes(&self, span: &DeltaSpan) -> &[u8] {
        let s = span.payload_offset;
        let e = s + (span.len as usize);
        &self.payload.as_slice()[s..e]
    }
}

/// Immutable submission-point snapshot handed to `QueueScheduler` over the non-blocking MPSC.
///
/// Dropping `SubmissionSnapshot` after dequeue releases BOTH its `SnapshotRing` slice
/// (lock-free) and its pre-lock [`SubmitCreditPermit`].
pub struct SubmissionSnapshot {
    /// Monotonic `AddressSpace` mapping epoch observed at submission time.
    pub submit_space_seq: u64,
    /// Exact changed sub-ranges captured at submission time.
    pub delta: SnapshotDelta,
    /// Pre-lock credit held until `QueueScheduler` dequeues and processes this batch.
    pub(crate) _credit: SubmitCreditPermit,
}

impl SubmissionSnapshot {
    /// Returns the submission-time `AddressSpace` mapping sequence number.
    #[inline]
    pub fn submit_space_seq(&self) -> u64 {
        self.submit_space_seq
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_ring_out_of_order_drop_and_reclaim() {
        let mut ring = SnapshotRing::try_new(128 * 1024).unwrap();
        let p1 = ring.alloc_copy(&[1u8; 40_000]);
        let p2 = ring.alloc_copy(&[2u8; 40_000]);
        assert!(!p1.is_overflow());
        assert!(!p2.is_overflow());
        assert_eq!(p1.as_slice()[0], 1);
        assert_eq!(p2.as_slice()[0], 2);

        // Drop p2 BEFORE p1 (out-of-order): p1 remains untouched and ring waits to reclaim.
        drop(p2);
        assert_eq!(ring.used_bytes(), 80_000);
        assert_eq!(p1.as_slice()[39_999], 1);

        // Dropping p1 reclaims BOTH p1 and p2 immediately!
        drop(p1);
        assert_eq!(ring.used_bytes(), 0);
    }
}

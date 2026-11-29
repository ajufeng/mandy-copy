//! Reusable [`CommandAllocator`] pool for zero-allocation steady-state command recording.
//!
//! Recycled `Arc<RecordedCommandList>` buffers are reclaimed in place via `Arc::get_mut` once all
//! external strong and weak references drop, preserving retained [`crate::CommandArena`] slabs
//! and vector capacities across record -> close -> reset -> re-record cycles.

use std::sync::Arc;

use crate::arena::DEFAULT_SLAB_BYTES;
use crate::stream::{IrError, RecordedCommandList};
use crate::types::CommandListType;

/// Diagnostic statistics for a [`CommandAllocator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocatorStats {
    /// Number of `Arc<RecordedCommandList>` buffers currently tracked in the pool.
    pub pooled_buffers: usize,
    /// Number of tracked buffers still referenced externally (strong or weak clones).
    pub in_flight_buffers: usize,
    /// Cumulative number of fresh `Arc<RecordedCommandList>` allocations performed.
    pub fresh_allocations: u64,
    /// Cumulative number of zero-allocation buffer reuses.
    pub recycled_reuses: u64,
}

/// Reusable pool of `Arc<RecordedCommandList>` backing buffers (analogous to D3D12's
/// `ID3D12CommandAllocator`).
#[derive(Debug)]
pub struct CommandAllocator {
    list_type: CommandListType,
    slab_bytes: usize,
    pool: Vec<Arc<RecordedCommandList>>,
    fresh_allocations: u64,
    recycled_reuses: u64,
}

impl CommandAllocator {
    /// Creates a new allocator using [`DEFAULT_SLAB_BYTES`] (64 KiB) arena slabs.
    pub fn new(list_type: CommandListType) -> Self {
        Self::with_slab_bytes(list_type, DEFAULT_SLAB_BYTES)
    }

    /// Creates a new allocator with a custom slab size in bytes.
    pub fn with_slab_bytes(list_type: CommandListType, slab_bytes: usize) -> Self {
        Self {
            list_type,
            slab_bytes,
            pool: Vec::new(),
            fresh_allocations: 0,
            recycled_reuses: 0,
        }
    }

    /// Returns the command list type served by this allocator.
    #[inline]
    pub const fn list_type(&self) -> CommandListType {
        self.list_type
    }

    /// Returns `true` if `arc` has external strong or weak references and cannot yet be reused.
    #[inline]
    fn is_non_reclaimable(arc: &Arc<RecordedCommandList>) -> bool {
        Arc::strong_count(arc) > 1 || Arc::weak_count(arc) > 0
    }

    /// Returns allocator pooling and reuse metrics.
    pub fn stats(&self) -> AllocatorStats {
        let in_flight_buffers = self
            .pool
            .iter()
            .filter(|arc| Self::is_non_reclaimable(arc))
            .count();
        AllocatorStats {
            pooled_buffers: self.pool.len(),
            in_flight_buffers,
            fresh_allocations: self.fresh_allocations,
            recycled_reuses: self.recycled_reuses,
        }
    }

    /// Verifies that every snapshot previously issued by this allocator has been retired
    /// (zero external strong or weak `Arc` references remain), mirroring
    /// `ID3D12CommandAllocator::Reset`.
    pub fn reset(&mut self) -> Result<(), IrError> {
        let in_flight = self
            .pool
            .iter()
            .filter(|arc| Self::is_non_reclaimable(arc))
            .count();
        if in_flight > 0 {
            return Err(IrError::AllocatorBusy { in_flight });
        }
        Ok(())
    }

    pub(crate) fn acquire(&mut self) -> Arc<RecordedCommandList> {
        // Probe uniqueness directly with `Arc::get_mut` so a concurrent `Weak::upgrade` or live
        // `Weak` reference can never race or trigger a panic.
        for idx in 0..self.pool.len() {
            if let Some(inner) = Arc::get_mut(&mut self.pool[idx]) {
                inner.clear_retaining_capacity(self.list_type);
                self.recycled_reuses += 1;
                return self.pool.swap_remove(idx);
            }
        }
        self.fresh_allocations += 1;
        Arc::new(RecordedCommandList::with_slab_bytes(
            self.list_type,
            self.slab_bytes,
        ))
    }

    pub(crate) fn return_closed(&mut self, list: Arc<RecordedCommandList>) {
        self.pool.push(list);
    }
}

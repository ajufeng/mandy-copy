//! Timeline-recycled device-local BDA scratch pool (`DeviceScratchPool`) and submission-scoped
//! bump sub-allocator (`ScratchBatch`), supporting both arena-backed positive-guest-VA slices
//! and dedicated `OwnedBdaBuffer` fallback chunks.

use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;
use vk_backend::VulkanDevice;

use crate::error::ReplayError;
use crate::gpu_alloc::{OwnedBdaBuffer, checked_align_up};

/// Sub-allocated BDA slice inside a [`DeviceScratchPool`] chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchSlice {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
}

enum ScratchChunk {
    Owned(OwnedBdaBuffer),
    Arena(ScratchSlice),
}

impl ScratchChunk {
    #[inline]
    fn buffer(&self) -> vk::Buffer {
        match self {
            Self::Owned(b) => b.raw(),
            Self::Arena(s) => s.buffer,
        }
    }

    #[inline]
    fn base_offset(&self) -> u64 {
        match self {
            Self::Owned(_) => 0,
            Self::Arena(s) => s.offset,
        }
    }

    #[inline]
    fn size(&self) -> u64 {
        match self {
            Self::Owned(b) => b.size(),
            Self::Arena(s) => s.size,
        }
    }

    #[inline]
    fn device_address(&self) -> u64 {
        match self {
            Self::Owned(b) => b.device_address(),
            Self::Arena(s) => s.device_address,
        }
    }
}

/// Timeline-recycled device-local BDA scratch pool shared across replay subsystems
/// (`indirect_clamp`, `quad_index_expand`, `rect_list_expand`, `predicate_reduce`,
/// `statistics_sum`, overlap-safe `CopyMemory`, inline VS `V#` tables).
pub struct DeviceScratchPool {
    device: Arc<VulkanDevice>,
    chunk_bytes: u64,
    usage: vk::BufferUsageFlags,
    arena_spare: Mutex<Vec<ScratchSlice>>,
    spare: Mutex<Vec<OwnedBdaBuffer>>,
}

impl DeviceScratchPool {
    /// Creates a reusable scratch pool with default chunk size (`2 MiB`).
    pub fn new(device: Arc<VulkanDevice>, chunk_bytes: u64) -> Self {
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if device.caps().conditional_rendering {
            usage |= vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
        }
        Self {
            device,
            chunk_bytes: chunk_bytes.max(64 * 1024),
            usage,
            arena_spare: Mutex::new(Vec::new()),
            spare: Mutex::new(Vec::new()),
        }
    }

    /// Registers arena-backed slices located inside `[heap_base, heap_base + aperture)` so
    /// sub-allocations carry positive guest-relative VAs usable by native shaders that mask
    /// upper address bits (e.g. `s_bfe_u32` on 48-bit pointers).
    pub fn register_arena_slices(&self, slices: Vec<ScratchSlice>) {
        if slices.is_empty() {
            return;
        }
        self.arena_spare.lock().extend(slices);
    }

    /// Acquires a new [`ScratchBatch`] whose chunks are recycled back to this pool on `Drop`
    /// (retain the [`ScratchBatch`] until the submission's timeline ticket completes).
    pub fn begin_batch(self: &Arc<Self>) -> ScratchBatch {
        ScratchBatch {
            pool: Arc::clone(self),
            chunks: Vec::new(),
            current_used: 0,
        }
    }

    fn acquire_chunk(&self, min_bytes: u64) -> Result<ScratchChunk, ReplayError> {
        {
            let mut arena = self.arena_spare.lock();
            if let Some(pos) = arena.iter().position(|c| c.size >= min_bytes) {
                return Ok(ScratchChunk::Arena(arena.swap_remove(pos)));
            }
        }
        {
            let mut spare = self.spare.lock();
            if let Some(pos) = spare.iter().position(|c| c.size() >= min_bytes) {
                return Ok(ScratchChunk::Owned(spare.swap_remove(pos)));
            }
        }
        let alloc_bytes = min_bytes.max(self.chunk_bytes);
        OwnedBdaBuffer::new(
            Arc::clone(&self.device),
            alloc_bytes,
            self.usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )
        .map(ScratchChunk::Owned)
    }

    fn return_chunks(&self, chunks: Vec<ScratchChunk>) {
        if chunks.is_empty() {
            return;
        }
        // Bound cached dedicated spare chunks so transient spikes don't retain unbounded VRAM.
        const MAX_SPARE_CHUNKS: usize = 32;
        let mut arena_back = Vec::new();
        let mut owned_back = Vec::new();
        for chunk in chunks {
            match chunk {
                ScratchChunk::Arena(s) => arena_back.push(s),
                ScratchChunk::Owned(b) => owned_back.push(b),
            }
        }
        if !arena_back.is_empty() {
            self.arena_spare.lock().extend(arena_back);
        }
        if !owned_back.is_empty() {
            let mut spare = self.spare.lock();
            for chunk in owned_back {
                if spare.len() < MAX_SPARE_CHUNKS {
                    spare.push(chunk);
                }
            }
        }
    }

    /// Number of currently idle pooled chunks ready for zero-alloc reuse.
    pub fn spare_chunk_count(&self) -> usize {
        self.spare.lock().len() + self.arena_spare.lock().len()
    }
}

/// Submission-scoped bump sub-allocator backed by [`DeviceScratchPool`].
///
/// Hold this value until the GPU timeline ticket for the submission completes; dropping it
/// recycles every allocated chunk back to [`DeviceScratchPool`] with zero `vkFreeMemory` churn.
pub struct ScratchBatch {
    pool: Arc<DeviceScratchPool>,
    chunks: Vec<ScratchChunk>,
    current_used: u64,
}

impl ScratchBatch {
    /// Sub-allocates `size` bytes whose GPU device address is aligned to `align` (power of two, >= 4).
    pub fn alloc(&mut self, size: u64, align: u64) -> Result<ScratchSlice, ReplayError> {
        let size = size.max(4);
        let align = align.max(4).next_power_of_two();
        if let Some(cur) = self.chunks.last() {
            let base_bda = cur.device_address();
            let cur_bda = base_bda
                .checked_add(self.current_used)
                .ok_or_else(|| ReplayError::OutOfMemory("scratch BDA overflow".into()))?;
            if let Some(aligned_bda) = checked_align_up(cur_bda, align) {
                let rel_offset = aligned_bda - base_bda;
                if let Some(end) = rel_offset.checked_add(size)
                    && end <= cur.size()
                {
                    self.current_used = end;
                    return Ok(ScratchSlice {
                        buffer: cur.buffer(),
                        offset: cur.base_offset() + rel_offset,
                        size,
                        device_address: aligned_bda,
                    });
                }
            }
        }
        // Request extra headroom when `align > 256` so we can align `chunk.device_address()`.
        let pad = align.saturating_sub(1);
        let req_bytes = size
            .checked_add(pad)
            .ok_or_else(|| ReplayError::OutOfMemory("scratch allocation size overflow".into()))?;
        let chunk = self.pool.acquire_chunk(req_bytes)?;
        let base_bda = chunk.device_address();
        let aligned_bda = checked_align_up(base_bda, align)
            .ok_or_else(|| ReplayError::OutOfMemory("fresh scratch BDA alignment overflow".into()))?;
        let rel_offset = aligned_bda - base_bda;
        let end = rel_offset
            .checked_add(size)
            .filter(|&e| e <= chunk.size())
            .ok_or_else(|| {
                ReplayError::OutOfMemory("fresh scratch chunk too small after alignment".into())
            })?;
        let slice = ScratchSlice {
            buffer: chunk.buffer(),
            offset: chunk.base_offset() + rel_offset,
            size,
            device_address: aligned_bda,
        };
        self.chunks.push(chunk);
        self.current_used = end;
        Ok(slice)
    }

    /// Number of device scratch chunks leased by this batch.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

impl Drop for ScratchBatch {
    fn drop(&mut self) {
        let chunks = std::mem::take(&mut self.chunks);
        self.pool.return_chunks(chunks);
    }
}

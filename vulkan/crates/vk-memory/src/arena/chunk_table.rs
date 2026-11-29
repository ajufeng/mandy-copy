//! `ChunkTableArena`: Stage A fallback for capped-`maxBufferSize` drivers that refuse
//! contiguous `opaqueCaptureAddress` placement (§2.2.1, §3.3).
//!
//! Stores arbitrary non-adjacent chunk BDAs in a flat GPU-uploadable `chunk_bases: Vec<u64>`
//! table indexed by `guest_va >> chunk_shift`, translating any in-aperture guest VA via
//! `chunk_bases[guest_va >> chunk_shift] + (guest_va & chunk_mask)`.

use ash::vk;

use crate::arena::{
    ArenaAddressingKind, ArenaAddressingStrategy, ArenaCapabilities, ArenaChunkDesc,
    ArenaTranslation, arena_buffer_create_flags, arena_buffer_usage_flags,
};
use crate::arena::chunked_capture_replay::ChunkedCaptureReplayArena;
use crate::error::MemoryError;
use crate::va_map::PAGE_SIZE;

/// Non-adjacent multi-chunk sparse BDA arena using a GPU-uploadable chunk base table.
pub struct ChunkTableArena {
    chunk_size: u64,
    chunk_shift: u32,
    chunk_mask: u64,
    aperture_bytes: u64,
    chunks: Vec<ArenaChunkDesc>,
    chunk_bases: Vec<u64>,
    usage_flags: vk::BufferUsageFlags,
    create_flags: vk::BufferCreateFlags,
}

impl ChunkTableArena {
    /// Creates non-adjacent sparse chunks covering the requested aperture without requiring
    /// `opaqueCaptureAddress`.
    pub fn try_create<F>(
        caps: &ArenaCapabilities,
        forced_chunk_size: Option<u64>,
        mut create_chunk_fn: F,
    ) -> Result<Self, MemoryError>
    where
        F: FnMut(u64, vk::BufferUsageFlags, vk::BufferCreateFlags) -> Result<u64, MemoryError>,
    {
        let chunk_size = match forced_chunk_size {
            Some(sz) => {
                if sz < PAGE_SIZE || !sz.is_power_of_two() || sz > caps.max_buffer_size {
                    return Err(MemoryError::IncompatibleCapabilities(format!(
                        "invalid forced chunk_size 0x{sz:x}"
                    )));
                }
                sz
            }
            None => ChunkedCaptureReplayArena::compute_chunk_size(caps.max_buffer_size)?,
        };

        let usable_sparse = caps
            .sparse_address_space_size
            .saturating_sub(caps.sparse_headroom_bytes);
        let desired = if caps.target_aperture_bytes > 0 {
            caps.target_aperture_bytes.min(usable_sparse)
        } else {
            usable_sparse
        };
        let num_chunks = (desired / chunk_size).max(1);
        let aperture_bytes = num_chunks * chunk_size;

        let usage_flags = arena_buffer_usage_flags(caps);
        let create_flags = arena_buffer_create_flags(false);
        let mut chunks = Vec::with_capacity(num_chunks as usize);
        let mut chunk_bases = Vec::with_capacity(num_chunks as usize);

        for i in 0..num_chunks {
            let bda = create_chunk_fn(chunk_size, usage_flags, create_flags)?;
            chunks.push(ArenaChunkDesc {
                chunk_index: i as u32,
                guest_va_start: i * chunk_size,
                size_bytes: chunk_size,
                device_address: bda,
                requested_capture_address: None,
            });
            chunk_bases.push(bda);
        }

        Ok(Self {
            chunk_size,
            chunk_shift: chunk_size.trailing_zeros(),
            chunk_mask: chunk_size - 1,
            aperture_bytes,
            chunks,
            chunk_bases,
            usage_flags,
            create_flags,
        })
    }

    /// Returns the flat GPU-uploadable chunk base table (`chunk_bases[chunk_idx] = bda`).
    #[inline]
    pub fn chunk_base_table(&self) -> &[u64] {
        &self.chunk_bases
    }

    /// Returns `log2(chunk_size)` for shader shift-based translation.
    #[inline]
    pub fn chunk_shift(&self) -> u32 {
        self.chunk_shift
    }

    /// Returns `chunk_size - 1` for shader mask-based offset extraction.
    #[inline]
    pub fn chunk_mask(&self) -> u64 {
        self.chunk_mask
    }

    /// Returns the uniform power-of-two chunk size in bytes.
    #[inline]
    pub fn chunk_size(&self) -> u64 {
        self.chunk_size
    }
}

impl ArenaAddressingStrategy for ChunkTableArena {
    fn kind(&self) -> ArenaAddressingKind {
        ArenaAddressingKind::ChunkTable
    }

    #[inline]
    fn aperture_bytes(&self) -> u64 {
        self.aperture_bytes
    }

    #[inline]
    fn heap_base(&self) -> u64 {
        0
    }

    #[inline]
    fn translate_va(&self, guest_va: u64) -> Option<ArenaTranslation> {
        if guest_va >= self.aperture_bytes {
            return None;
        }
        let idx = (guest_va >> self.chunk_shift) as usize;
        let offset = guest_va & self.chunk_mask;
        let base = *self.chunk_bases.get(idx)?;
        Some(ArenaTranslation {
            chunk_index: idx as u32,
            buffer_offset: offset,
            device_address: base + offset,
        })
    }

    #[inline]
    fn chunks(&self) -> &[ArenaChunkDesc] {
        &self.chunks
    }

    #[inline]
    fn usage_flags(&self) -> vk::BufferUsageFlags {
        self.usage_flags
    }

    #[inline]
    fn create_flags(&self) -> vk::BufferCreateFlags {
        self.create_flags
    }
}

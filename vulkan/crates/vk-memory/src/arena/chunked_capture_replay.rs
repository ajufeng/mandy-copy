//! `ChunkedCaptureReplayArena`: 2–4 GiB sparse `VkBuffer` chunks placed contiguously at
//! `heap_base + chunk_va` via probed `opaqueCaptureAddress`, verifying exact BDA equality
//! on every chunk so fallback to [`super::chunk_table::ChunkTableArena`] triggers cleanly
//! if a driver refuses capture-replay placement (§2.2.1, §3.3).

use ash::vk;

use crate::arena::{
    ArenaAddressingKind, ArenaAddressingStrategy, ArenaCapabilities, ArenaChunkDesc,
    ArenaTranslation, arena_buffer_create_flags, arena_buffer_usage_flags,
};
use crate::error::MemoryError;
use crate::va_map::PAGE_SIZE;

/// Maximum chunk size for capture-replay arenas (4 GiB).
pub const MAX_CAPTURE_REPLAY_CHUNK_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Standard 2 GiB chunk size for drivers reporting `maxBufferSize = 2 GiB`.
pub const MIN_PREFERRED_CHUNK_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Contiguous multi-chunk sparse BDA arena using probed `opaqueCaptureAddress`.
pub struct ChunkedCaptureReplayArena {
    heap_base: u64,
    chunk_size: u64,
    aperture_bytes: u64,
    chunks: Vec<ArenaChunkDesc>,
    usage_flags: vk::BufferUsageFlags,
    create_flags: vk::BufferCreateFlags,
}

impl ChunkedCaptureReplayArena {
    /// Computes the per-chunk size (power-of-two or 64 KiB aligned, `<= max_buffer_size` and
    /// `<= 4 GiB`, e.g., 2 GiB when `maxBufferSize == 2 GiB` or `0xffff_fffc`).
    pub fn compute_chunk_size(max_buffer_size: u64) -> Result<u64, MemoryError> {
        let capped = max_buffer_size.min(MAX_CAPTURE_REPLAY_CHUNK_BYTES);
        // Round down to largest power-of-two (or 64 KiB multiple) for fast shift/mask translation.
        let pow2 = if capped >= MIN_PREFERRED_CHUNK_BYTES {
            let mut p = MIN_PREFERRED_CHUNK_BYTES;
            while p.saturating_mul(2) <= capped {
                p *= 2;
            }
            p
        } else {
            let p = capped.next_power_of_two();
            if p <= capped { p } else { p >> 1 }
        };
        let chunk_size = pow2 & !(PAGE_SIZE - 1);
        if chunk_size < PAGE_SIZE {
            return Err(MemoryError::IncompatibleCapabilities(
                "ChunkedCaptureReplayArena chunk_size < 64 KiB".into(),
            ));
        }
        Ok(chunk_size)
    }

    /// Creates chunks covering `aperture_bytes` via `create_chunk_fn(size, usage, flags, capture_addr)`.
    ///
    /// Chunk 0 establishes `heap_base` (`capture_addr = None` or explicit); every subsequent
    /// chunk `i` requests `opaqueCaptureAddress = heap_base + i * chunk_size` and asserts
    /// `actual_bda == expected_bda`, returning [`MemoryError::CaptureReplayMismatch`] on mismatch!
    pub fn try_create<F>(
        caps: &ArenaCapabilities,
        forced_chunk_size: Option<u64>,
        mut create_chunk_fn: F,
    ) -> Result<Self, MemoryError>
    where
        F: FnMut(
            u64,
            vk::BufferUsageFlags,
            vk::BufferCreateFlags,
            Option<u64>,
        ) -> Result<u64, MemoryError>,
    {
        if !caps.supports_capture_replay {
            return Err(MemoryError::IncompatibleCapabilities(
                "ChunkedCaptureReplayArena requires bufferDeviceAddressCaptureReplay".into(),
            ));
        }

        let chunk_size = match forced_chunk_size {
            Some(sz) => {
                if sz < PAGE_SIZE || !sz.is_power_of_two() || sz > caps.max_buffer_size {
                    return Err(MemoryError::IncompatibleCapabilities(format!(
                        "invalid forced chunk_size 0x{sz:x} (max_buffer_size=0x{:x})",
                        caps.max_buffer_size
                    )));
                }
                sz
            }
            None => Self::compute_chunk_size(caps.max_buffer_size)?,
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
        let create_flags = arena_buffer_create_flags(true);
        let mut chunks = Vec::with_capacity(num_chunks as usize);

        let heap_base = create_chunk_fn(chunk_size, usage_flags, create_flags, None)?;
        chunks.push(ArenaChunkDesc {
            chunk_index: 0,
            guest_va_start: 0,
            size_bytes: chunk_size,
            device_address: heap_base,
            requested_capture_address: None,
        });

        for i in 1..num_chunks {
            let guest_va_start = i * chunk_size;
            let expected_bda = heap_base
                .checked_add(guest_va_start)
                .ok_or(MemoryError::OutOfMemory("ChunkedCaptureReplayArena BDA overflow"))?;
            let actual_bda = create_chunk_fn(
                chunk_size,
                usage_flags,
                create_flags,
                Some(expected_bda),
            )?;
            if actual_bda != expected_bda {
                return Err(MemoryError::CaptureReplayMismatch {
                    expected: expected_bda,
                    actual: actual_bda,
                });
            }
            chunks.push(ArenaChunkDesc {
                chunk_index: i as u32,
                guest_va_start,
                size_bytes: chunk_size,
                device_address: actual_bda,
                requested_capture_address: Some(expected_bda),
            });
        }

        Ok(Self {
            heap_base,
            chunk_size,
            aperture_bytes,
            chunks,
            usage_flags,
            create_flags,
        })
    }

    /// Returns the uniform power-of-two chunk size in bytes.
    #[inline]
    pub fn chunk_size(&self) -> u64 {
        self.chunk_size
    }
}

impl ArenaAddressingStrategy for ChunkedCaptureReplayArena {
    fn kind(&self) -> ArenaAddressingKind {
        ArenaAddressingKind::ChunkedCaptureReplay
    }

    #[inline]
    fn aperture_bytes(&self) -> u64 {
        self.aperture_bytes
    }

    #[inline]
    fn heap_base(&self) -> u64 {
        self.heap_base
    }

    #[inline]
    fn translate_va(&self, guest_va: u64) -> Option<ArenaTranslation> {
        if guest_va >= self.aperture_bytes {
            return None;
        }
        let chunk_idx = (guest_va / self.chunk_size) as usize;
        let buffer_offset = guest_va % self.chunk_size;
        let chunk = self.chunks.get(chunk_idx)?;
        Some(ArenaTranslation {
            chunk_index: chunk.chunk_index,
            buffer_offset,
            device_address: chunk.device_address + buffer_offset,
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

//! `SingleBufferArena`: single spec-pure sparse `VkBuffer` sized to
//! `min(maxBufferSize, sparseAddressSpaceSize - headroom)` (e.g., 512 GiB on 1 TiB GPUs),
//! zero `opaqueCaptureAddress`, with OOM halving probe (§2.2.1, §3.3).

use ash::vk;

use crate::arena::{
    ArenaAddressingKind, ArenaAddressingStrategy, ArenaCapabilities, ArenaChunkDesc,
    ArenaTranslation, arena_buffer_create_flags, arena_buffer_usage_flags,
};
use crate::error::MemoryError;
use crate::va_map::PAGE_SIZE;

/// Default minimum acceptable single-buffer aperture during OOM halving probe (1 GiB).
pub const MIN_SINGLE_BUFFER_APERTURE: u64 = 1024 * 1024 * 1024;

/// Single spec-pure sparse `VkBuffer` BDA arena (zero `opaqueCaptureAddress`).
pub struct SingleBufferArena {
    chunk: ArenaChunkDesc,
    usage_flags: vk::BufferUsageFlags,
    create_flags: vk::BufferCreateFlags,
}

impl SingleBufferArena {
    /// Computes the ideal single-buffer aperture:
    /// `min(max_buffer_size, sparse_address_space_size - sparse_headroom_bytes)`
    /// aligned down to 64 KiB (and capped to `target_aperture_bytes` if non-zero and smaller).
    pub fn compute_aperture(caps: &ArenaCapabilities) -> Result<u64, MemoryError> {
        let usable_sparse = caps
            .sparse_address_space_size
            .saturating_sub(caps.sparse_headroom_bytes);
        let mut aperture = caps.max_buffer_size.min(usable_sparse);
        if caps.target_aperture_bytes > 0 {
            aperture = aperture.min(caps.target_aperture_bytes);
        }
        aperture &= !(PAGE_SIZE - 1);
        if aperture < PAGE_SIZE {
            return Err(MemoryError::IncompatibleCapabilities(
                "SingleBufferArena computed aperture < 64 KiB".into(),
            ));
        }
        Ok(aperture)
    }

    /// Probes down by halving if buffer creation returns `OutOfMemory` until creation
    /// succeeds or falls below `min_aperture`.
    ///
    /// `try_create_fn(size_bytes, usage, create_flags)` creates the sparse `VkBuffer` and
    /// returns its `vkGetBufferDeviceAddress` (`heap_base`).
    pub fn try_create_with_probe<F>(
        caps: &ArenaCapabilities,
        min_aperture: u64,
        mut try_create_fn: F,
    ) -> Result<Self, MemoryError>
    where
        F: FnMut(u64, vk::BufferUsageFlags, vk::BufferCreateFlags) -> Result<u64, MemoryError>,
    {
        let usage_flags = arena_buffer_usage_flags(caps);
        // Zero `DEVICE_ADDRESS_CAPTURE_REPLAY` — strictly spec-pure single buffer!
        let create_flags = arena_buffer_create_flags(false);
        let mut size = Self::compute_aperture(caps)?;
        let floor = min_aperture.max(PAGE_SIZE).min(size);

        loop {
            match try_create_fn(size, usage_flags, create_flags) {
                Ok(heap_base) => {
                    return Ok(Self {
                        chunk: ArenaChunkDesc {
                            chunk_index: 0,
                            guest_va_start: 0,
                            size_bytes: size,
                            device_address: heap_base,
                            requested_capture_address: None,
                        },
                        usage_flags,
                        create_flags,
                    });
                }
                Err(MemoryError::OutOfMemory(_)) | Err(MemoryError::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)) => {
                    let halved = (size / 2) & !(PAGE_SIZE - 1);
                    if halved < floor || halved == size {
                        return Err(MemoryError::OutOfMemory(
                            "SingleBufferArena OOM even at minimum aperture floor",
                        ));
                    }
                    size = halved;
                }
                Err(other) => return Err(other),
            }
        }
    }

    /// Direct constructor for tests or when `heap_base` was already queried.
    pub fn from_probed(caps: &ArenaCapabilities, heap_base: u64) -> Result<Self, MemoryError> {
        Self::try_create_with_probe(caps, PAGE_SIZE, |_sz, _u, _c| Ok(heap_base))
    }
}

impl ArenaAddressingStrategy for SingleBufferArena {
    fn kind(&self) -> ArenaAddressingKind {
        ArenaAddressingKind::SingleBuffer
    }

    #[inline]
    fn aperture_bytes(&self) -> u64 {
        self.chunk.size_bytes
    }

    #[inline]
    fn heap_base(&self) -> u64 {
        self.chunk.device_address
    }

    #[inline]
    fn translate_va(&self, guest_va: u64) -> Option<ArenaTranslation> {
        if guest_va >= self.chunk.size_bytes {
            return None;
        }
        Some(ArenaTranslation {
            chunk_index: 0,
            buffer_offset: guest_va,
            device_address: self.chunk.device_address.checked_add(guest_va)?,
        })
    }

    #[inline]
    fn chunks(&self) -> &[ArenaChunkDesc] {
        core::slice::from_ref(&self.chunk)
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

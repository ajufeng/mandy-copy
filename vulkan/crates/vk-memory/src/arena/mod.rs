//! Capability-selected, vendor-isolated [`ArenaAddressingStrategy`] trait (§2.2.1, §3.3).
//!
//! Zero vendor IDs are inspected: selection depends purely on `maxBufferSize`,
//! `sparseAddressSpaceSize`, and `supports_capture_replay`.

pub mod chunk_table;
pub mod chunked_capture_replay;
pub mod single_buffer;

use ash::vk;

use crate::error::MemoryError;
use crate::va_map::PAGE_SIZE;

/// Arena BDA addressing strategy kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArenaAddressingKind {
    /// Single spec-pure sparse `VkBuffer` sized to `min(maxBufferSize, sparseAddressSpaceSize - headroom)`
    /// (e.g., 512 GiB on 1 TiB sparse VA GPUs, zero `opaqueCaptureAddress`).
    SingleBuffer,
    /// Contiguous 2–4 GiB sparse chunks placed via probed `opaqueCaptureAddress`
    /// (`vkGetBufferDeviceAddress(chunk) == heap_base + chunk_va`).
    ChunkedCaptureReplay,
    /// Non-adjacent chunk table fallback mapping `chunk_idx -> chunk_bda` when capture-replay
    /// placement is refused by a capped-`maxBufferSize` driver.
    ChunkTable,
}

/// Probed Vulkan buffer/sparse addressing limits consumed once at device init (zero vendor IDs!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaCapabilities {
    /// `VkPhysicalDeviceMaintenance4Properties::maxBufferSize`.
    pub max_buffer_size: u64,
    /// `VkPhysicalDeviceLimits::sparseAddressSpaceSize`.
    pub sparse_address_space_size: u64,
    /// Sparse VA headroom reserved for sparse images and driver internals.
    pub sparse_headroom_bytes: u64,
    /// Desired active guest VA aperture (e.g., 64 GiB or 512 GiB).
    pub target_aperture_bytes: u64,
    /// `VkPhysicalDeviceBufferDeviceAddressFeatures::bufferDeviceAddressCaptureReplay`.
    pub supports_capture_replay: bool,
    /// Whether `VK_EXT_conditional_rendering` is enabled.
    pub supports_conditional_rendering: bool,
    /// Whether `VK_KHR_acceleration_structure` is enabled.
    pub supports_acceleration_structure: bool,
}

/// Descriptor for one sparse `VkBuffer` chunk owned by an [`ArenaAddressingStrategy`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaChunkDesc {
    /// Chunk index (`0` for `SingleBufferArena`).
    pub chunk_index: u32,
    /// Guest VA start offset represented by byte 0 of this chunk.
    pub guest_va_start: u64,
    /// Size of this sparse `VkBuffer` in bytes (64 KiB aligned).
    pub size_bytes: u64,
    /// Actual GPU device address returned by `vkGetBufferDeviceAddress`.
    pub device_address: u64,
    /// Optional `opaqueCaptureAddress` requested when creating this chunk.
    pub requested_capture_address: Option<u64>,
}

/// Result of translating a guest virtual address into `(chunk_index, chunk_offset, device_address)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaTranslation {
    /// Index into [`ArenaAddressingStrategy::chunks`].
    pub chunk_index: u32,
    /// Byte offset inside that sparse `VkBuffer`.
    pub buffer_offset: u64,
    /// Exact GPU 64-bit Buffer Device Address (BDA).
    pub device_address: u64,
}

/// Builds the mandatory `VkBufferUsageFlags` for every sparse BDA arena `VkBuffer` (§3.3).
/// Always includes `TRANSFER_SRC | TRANSFER_DST | SHADER_DEVICE_ADDRESS | STORAGE_BUFFER |
/// UNIFORM_BUFFER | VERTEX_BUFFER | INDEX_BUFFER | INDIRECT_BUFFER`.
#[inline]
pub fn arena_buffer_usage_flags(caps: &ArenaCapabilities) -> vk::BufferUsageFlags {
    let mut flags = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER;
    if caps.supports_conditional_rendering {
        flags |= vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
    }
    if caps.supports_acceleration_structure {
        flags |= vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    }
    flags
}

/// Builds the mandatory `VkBufferCreateFlags` for sparse BDA arena chunks (§3.3).
#[inline]
pub fn arena_buffer_create_flags(capture_replay: bool) -> vk::BufferCreateFlags {
    let mut flags = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | vk::BufferCreateFlags::SPARSE_ALIASED;
    if capture_replay {
        flags |= vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
    }
    flags
}

/// Selects the optimal [`ArenaAddressingKind`] from probed limits (with optional CI override).
pub fn select_arena_kind(
    caps: &ArenaCapabilities,
    forced: Option<ArenaAddressingKind>,
) -> Result<ArenaAddressingKind, MemoryError> {
    let usable_sparse = caps
        .sparse_address_space_size
        .saturating_sub(caps.sparse_headroom_bytes);
    if usable_sparse < PAGE_SIZE || caps.max_buffer_size < PAGE_SIZE {
        return Err(MemoryError::IncompatibleCapabilities(
            "usable sparse address space or maxBufferSize is smaller than one 64 KiB page".into(),
        ));
    }

    if let Some(kind) = forced {
        if kind == ArenaAddressingKind::ChunkedCaptureReplay && !caps.supports_capture_replay {
            return Err(MemoryError::IncompatibleCapabilities(
                "forced ChunkedCaptureReplay but bufferDeviceAddressCaptureReplay is unsupported"
                    .into(),
            ));
        }
        return Ok(kind);
    }

    let wanted = caps.target_aperture_bytes.min(usable_sparse);
    if caps.max_buffer_size >= wanted {
        Ok(ArenaAddressingKind::SingleBuffer)
    } else if caps.supports_capture_replay {
        Ok(ArenaAddressingKind::ChunkedCaptureReplay)
    } else {
        Ok(ArenaAddressingKind::ChunkTable)
    }
}

/// Trait strictly isolating unified sparse BDA arena addressing strategies (§2.2.1, §3.3).
pub trait ArenaAddressingStrategy: Send + Sync {
    /// Returns this strategy's kind.
    fn kind(&self) -> ArenaAddressingKind;

    /// Returns total guest VA aperture covered by `[0, aperture_bytes)`.
    fn aperture_bytes(&self) -> u64;

    /// Returns `heap_base` (`chunks[0].device_address`) for flat-BDA arenas, or `0` for
    /// non-adjacent chunk-table addressing.
    fn heap_base(&self) -> u64;

    /// Returns whether `guest_va` falls strictly inside `[0, aperture_bytes)`.
    #[inline]
    fn contains_va(&self, guest_va: u64) -> bool {
        guest_va < self.aperture_bytes()
    }

    /// Translates `guest_va` into `(chunk_index, buffer_offset, device_address)`.
    fn translate_va(&self, guest_va: u64) -> Option<ArenaTranslation>;

    /// Returns the descriptors of all sparse `VkBuffer` chunks in guest-VA order.
    fn chunks(&self) -> &[ArenaChunkDesc];

    /// Returns the Vulkan `VkBufferUsageFlags` configured for this arena.
    fn usage_flags(&self) -> vk::BufferUsageFlags;

    /// Returns the Vulkan `VkBufferCreateFlags` configured for this arena.
    fn create_flags(&self) -> vk::BufferCreateFlags;
}

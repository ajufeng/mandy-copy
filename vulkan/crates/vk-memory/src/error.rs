//! Error types for `vk-memory`.

use thiserror::Error;

/// Errors returned by `vk-memory` operations.
#[derive(Debug, Error)]
pub enum MemoryError {
    /// Private host heap or backing memory allocation failed.
    #[error("out of memory: {0}")]
    OutOfMemory(&'static str),

    /// Device lost or runtime shutdown unblocked a waiting caller.
    #[error("device lost or shutting down")]
    DeviceLost,

    /// Guest virtual address is outside the supported 47-bit VA range or arena aperture.
    #[error("guest virtual address 0x{va:016x} is out of bounds (limit 0x{limit:016x})")]
    VaOutOfBounds {
        /// Offending virtual address.
        va: u64,
        /// Exclusive upper limit.
        limit: u64,
    },

    /// Address or size is not aligned to the required boundary.
    #[error("address or size 0x{value:x} is not aligned to 0x{alignment:x}")]
    Unaligned {
        /// Unaligned value.
        value: u64,
        /// Required power-of-two alignment.
        alignment: u64,
    },

    /// Physical frame identifier or generation does not refer to a live frame.
    #[error("invalid or stale physical frame id={frame_id} gen={frame_gen}")]
    InvalidFrame {
        /// Physical frame slot index.
        frame_id: u32,
        /// Generation attached to the handle.
        frame_gen: u32,
    },

    /// Fixed-capacity structure has no free slots remaining.
    #[error("fixed capacity exhausted in {what} (capacity={capacity})")]
    CapacityExceeded {
        /// Structure name.
        what: &'static str,
        /// Configured fixed capacity.
        capacity: usize,
    },

    /// OS page protection or write-watch syscall failed.
    #[error("page protection call failed at va=0x{va:016x} len=0x{len:x}: {detail}")]
    ProtectFailed {
        /// Base VA passed to the protection call.
        va: u64,
        /// Byte length passed to the protection call.
        len: u64,
        /// Human-readable error detail.
        detail: String,
    },

    /// Probed device capabilities cannot satisfy the requested strategy or aperture.
    #[error("incompatible capabilities: {0}")]
    IncompatibleCapabilities(String),

    /// Capture-replay BDA placement returned a mismatched address.
    #[error("capture-replay address mismatch: expected 0x{expected:016x}, got 0x{actual:016x}")]
    CaptureReplayMismatch {
        /// Requested opaque capture address.
        expected: u64,
        /// Address returned by the driver.
        actual: u64,
    },

    /// Offset/length range exceeded a 64 KiB page or buffer boundary.
    #[error("range {offset}..+{len} exceeds limit {limit}")]
    RangeOutOfBounds {
        /// Start byte offset.
        offset: usize,
        /// Byte length.
        len: usize,
        /// Exclusive upper bound.
        limit: usize,
    },

    /// Underlying Vulkan error code.
    #[error("vulkan error: {0:?}")]
    Vulkan(ash::vk::Result),
}

impl From<ash::vk::Result> for MemoryError {
    fn from(value: ash::vk::Result) -> Self {
        Self::Vulkan(value)
    }
}

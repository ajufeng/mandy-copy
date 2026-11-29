//! Error types for `vk-textures`.

use ash::vk;
use thiserror::Error;
use vk_backend::BackendError;
use vk_scheduler::SchedulerError;

use crate::layout::SwizzleMode;

/// Errors returned by `vk-textures` layout, registry, view, shadow, and upload operations.
#[derive(Debug, Error)]
pub enum TextureError {
    /// Underlying `vk-backend` device or descriptor error.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Underlying `vk-scheduler` submission or synchronization error.
    #[error("scheduler error: {0}")]
    Scheduler(#[from] SchedulerError),

    /// Invalid texture dimensions, mip count, element size, or swizzle combination.
    #[error("invalid texture layout: {0}")]
    InvalidLayout(String),

    /// Unknown or unsupported DXGI / GFX10 format code.
    #[error("unsupported format code: {0}")]
    UnsupportedFormat(u32),

    /// Swizzle mode has valid sizing but CPU/GPU element addressing is unsupported
    /// (for example, pipe/bank XOR modes awaiting independently verified test vectors).
    #[error("unsupported swizzle addressing mode: {0:?}")]
    UnsupportedSwizzle(SwizzleMode),

    /// Supplied byte slice is too small for the requested layout or subresource.
    #[error("buffer too small: need at least {required} bytes, got {actual}")]
    BufferTooSmall {
        /// Minimum required byte length.
        required: usize,
        /// Actual byte length provided.
        actual: usize,
    },

    /// Out-of-bounds mip level, array layer, or depth slice.
    #[error("invalid subresource: {0}")]
    InvalidSubresource(String),

    /// Invalid image view configuration or capability requirement not met.
    #[error("invalid image view: {0}")]
    InvalidView(String),

    /// Device memory allocation failed or no compatible memory type was found.
    #[error("texture memory allocation failed: {0}")]
    OutOfMemory(String),

    /// Direct Vulkan API failure.
    #[error("Vulkan call `{op}` failed with {result:?}")]
    Vulkan {
        /// Vulkan entry point name.
        op: &'static str,
        /// Raw Vulkan error code.
        result: vk::Result,
    },

    /// Shadow aliasing coherence or dimension/format mismatch.
    #[error("shadow aliasing mismatch: {0}")]
    ShadowMismatch(String),
}

/// Convenience extension trait for converting `ash::prelude::VkResult<T>` into [`TextureError`].
pub(crate) trait VkResultCtx<T> {
    fn vk_ctx(self, op: &'static str) -> Result<T, TextureError>;
}

impl<T> VkResultCtx<T> for ash::prelude::VkResult<T> {
    #[inline]
    fn vk_ctx(self, op: &'static str) -> Result<T, TextureError> {
        self.map_err(|result| TextureError::Vulkan { op, result })
    }
}

//! Error types for `vk-backend`.

use ash::vk;
use thiserror::Error;

/// Errors returned by Vulkan instance/device initialization, capability probing,
/// sparse zero-page setup, and bindless/pipeline layout management.
#[derive(Debug, Error)]
pub enum BackendError {
    /// Failed to dynamically load `libvulkan` (`vulkan-1.dll` / `libvulkan.so.1`).
    #[error("failed to load Vulkan loader: {0}")]
    Loader(String),

    /// Raw Vulkan API call failed.
    #[error("Vulkan call `{call}` failed: {result:?}")]
    Vk {
        /// Vulkan entry point name.
        call: &'static str,
        /// Returned `VkResult`.
        result: vk::Result,
    },

    /// Requested instance or device extension is unavailable.
    #[error("required Vulkan extension `{name}` is not available")]
    MissingExtension {
        /// Vulkan extension name.
        name: String,
    },

    /// Requested Vulkan layer is unavailable.
    #[error("required Vulkan layer `{name}` is not available")]
    MissingLayer {
        /// Vulkan layer name.
        name: String,
    },

    /// No physical device matched selection or minimum Vulkan 1.3 requirements.
    #[error("no suitable Vulkan physical device found: {0}")]
    NoSuitableDevice(String),

    /// Device lacks a required Vulkan capability or limit.
    #[error("device lacks required Vulkan capability: {0}")]
    UnsupportedCapability(String),

    /// Queue discovery failed (for example, no graphics+compute queue family).
    #[error("Vulkan queue setup failed: {0}")]
    QueueSetup(String),

    /// Sparse memory / zero-page allocation or bind-range validation failed.
    #[error("sparse memory operation failed: {0}")]
    Sparse(String),

    /// Descriptor set layout, pipeline layout, or view creation parameter error.
    #[error("bindless / pipeline layout error: {0}")]
    Layout(String),

    /// Bindless slot pool exhausted for a dimension or sampler array.
    #[error("bindless pool exhausted for {kind} (capacity {capacity})")]
    BindlessExhausted {
        /// Pool name (e.g. `"2D sampled"`, `"samplers"`).
        kind: &'static str,
        /// Configured slot capacity (including slot 0 fallback).
        capacity: u32,
    },

    /// Surface mode is unsupported on the compiled target OS.
    #[error("surface mode `{0}` is not supported on this platform")]
    UnsupportedSurfaceMode(&'static str),

    /// Error propagated from `vk-memory` capability validation.
    #[error("memory capability error: {0}")]
    Memory(#[from] vk_memory::MemoryError),
}

impl BackendError {
    /// Wraps a `Result<T, vk::Result>` with the originating Vulkan call name.
    #[inline]
    pub fn vk(call: &'static str, result: vk::Result) -> Self {
        Self::Vk { call, result }
    }
}

/// Extension trait for attaching a Vulkan call name to `ash::prelude::VkResult<T>`.
pub(crate) trait VkResultExt<T> {
    fn vk_ctx(self, call: &'static str) -> Result<T, BackendError>;
}

impl<T> VkResultExt<T> for Result<T, vk::Result> {
    #[inline]
    fn vk_ctx(self, call: &'static str) -> Result<T, BackendError> {
        self.map_err(|result| BackendError::Vk { call, result })
    }
}

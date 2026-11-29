//! Error types for `vk-replay`.

use ash::vk;
use thiserror::Error;
use vk_backend::BackendError;
use vk_cmd_ir::{GpuVa, PipelineId, QueryHeapId, ResourceId};

/// Errors produced during Vulkan command-IR replay or subsystem execution.
#[derive(Debug, Error)]
pub enum ReplayError {
    /// Underlying Vulkan API call returned a non-success result.
    #[error("{context} failed: {result:?}")]
    Vulkan {
        context: &'static str,
        result: vk::Result,
    },

    /// Error propagated from `vk-backend`.
    #[error(transparent)]
    Backend(#[from] BackendError),

    /// Required Vulkan feature or extension is unavailable on this device.
    #[error("unsupported Vulkan capability: {0}")]
    UnsupportedFeature(String),

    /// Referenced resource ID was not found in the replay resource table.
    #[error("unknown resource {0:?}")]
    MissingResource(ResourceId),

    /// Referenced pipeline ID was not found in the replay resource table.
    #[error("unknown pipeline {0:?}")]
    MissingPipeline(PipelineId),

    /// Referenced query heap ID was not found in the replay resource table.
    #[error("unknown query heap {0:?}")]
    MissingQueryHeap(QueryHeapId),

    /// Guest GPU VA could not be resolved to a live Vulkan buffer or device address.
    #[error("unresolvable GPU virtual address 0x{:016x}", .0.0)]
    UnresolvableVa(GpuVa),

    /// Invalid or unsupported command argument / layout overflow.
    #[error("invalid replay argument: {0}")]
    InvalidArgument(String),

    /// Internal SPIR-V synthesis or helper pipeline creation failure.
    #[error("shader error: {0}")]
    Shader(String),

    /// Scratch allocation or memory-type selection failed.
    #[error("scratch allocation failed: {0}")]
    OutOfMemory(String),
}

impl ReplayError {
    #[inline]
    pub(crate) fn vk(context: &'static str, result: vk::Result) -> Self {
        Self::Vulkan { context, result }
    }
}

/// Convenience extension mapping `ash::prelude::VkResult<T>` into `Result<T, ReplayError>`.
pub(crate) trait VkResultCtx<T> {
    fn vk_ctx(self, context: &'static str) -> Result<T, ReplayError>;
}

impl<T> VkResultCtx<T> for ash::prelude::VkResult<T> {
    #[inline]
    fn vk_ctx(self, context: &'static str) -> Result<T, ReplayError> {
        self.map_err(|result| ReplayError::vk(context, result))
    }
}

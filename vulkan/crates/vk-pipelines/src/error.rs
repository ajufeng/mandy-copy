//! Error types for `vk-pipelines`.

use ash::vk;
use thiserror::Error;

/// Errors produced by shader loading/compilation, pipeline cache I/O, GPL linking,
/// sample-mask patching, or off-scheduler pipeline worker execution.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum PipelineError {
    /// Vulkan API call returned a non-success `VkResult`.
    #[error("Vulkan call `{op}` failed with {result:?}")]
    Vulkan { op: &'static str, result: vk::Result },

    /// Underlying `vk-backend` error.
    #[error("backend error: {0}")]
    Backend(String),

    /// Online RDNA2 -> SPIR-V shader compilation failed.
    #[error("shader compile failed: {0}")]
    ShaderCompile(String),

    /// In-process SPIR-V structural/binary verification failed.
    #[error("SPIR-V verification failed: {0}")]
    ShaderVerify(String),

    /// Shader artifact manifest is malformed or missing mandatory fields.
    #[error("invalid shader manifest: {0}")]
    ManifestInvalid(String),

    /// Shader artifact manifest is stale or incompatible with the current device/ABI.
    #[error("incompatible shader manifest (expected {expected}, got {actual})")]
    ManifestIncompatible { expected: String, actual: String },

    /// Requested shader artifact was not found in the active provider(s).
    #[error("shader not found: {0}")]
    ShaderNotFound(String),

    /// Pipeline descriptor failed validation before Vulkan object creation.
    #[error("invalid pipeline descriptor: {0}")]
    InvalidDescriptor(String),

    /// Disk pipeline cache or journal I/O failed.
    #[error("pipeline cache I/O error at `{path}`: {detail}")]
    CacheIo { path: String, detail: String },

    /// Fragment shader cannot be patched for `OMSetSampleMaskX` masked twin rendering.
    #[error("sample-mask twin unsupported for fragment shader: {0}")]
    SampleMaskUnsupported(String),

    /// A worker thread in `PipelineCompilerPool` panicked (caught via `catch_unwind`).
    #[error("pipeline compiler worker panicked: {0}")]
    WorkerPanicked(String),

    /// The `PipelineCompilerPool` was shut down before the compile job ran.
    #[error("pipeline compiler pool has shut down")]
    PoolShutdown,

    /// Requested feature (e.g., GPL fast-linking or geometry shader) is unavailable on this device.
    #[error("unsupported device capability: {0}")]
    UnsupportedCapability(String),
}

impl PipelineError {
    /// Constructs a [`PipelineError::Vulkan`] error.
    #[inline]
    pub const fn vk(op: &'static str, result: vk::Result) -> Self {
        Self::Vulkan { op, result }
    }

    /// Constructs a [`PipelineError::CacheIo`] error from a path and `std::io::Error`.
    pub fn cache_io(path: impl Into<String>, err: &std::io::Error) -> Self {
        Self::CacheIo {
            path: path.into(),
            detail: err.to_string(),
        }
    }
}

impl From<vk_backend::BackendError> for PipelineError {
    fn from(err: vk_backend::BackendError) -> Self {
        Self::Backend(err.to_string())
    }
}

/// Extension trait turning `ash::prelude::VkResult<T>` into `Result<T, PipelineError>`.
pub(crate) trait VkResultExt<T> {
    fn vk_ctx(self, op: &'static str) -> Result<T, PipelineError>;
}

impl<T> VkResultExt<T> for ash::prelude::VkResult<T> {
    #[inline]
    fn vk_ctx(self, op: &'static str) -> Result<T, PipelineError> {
        self.map_err(|result| PipelineError::vk(op, result))
    }
}

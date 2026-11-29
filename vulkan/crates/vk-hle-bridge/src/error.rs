//! Unified error type for `vk-hle-bridge`.

use thiserror::Error;
use vk_backend::BackendError;
use vk_cmd_ir::PipelineId;
use vk_memory::MemoryError;
use vk_pipelines::PipelineError;
use vk_present::PresentError;
use vk_replay::ReplayError;
use vk_scheduler::SchedulerError;
use vk_shader_compiler::CompileError;
use vk_textures::TextureError;

/// Unified error returned across [`crate::VulkanRuntimeHost`], [`crate::LiveVulkanSubmitter`],
/// [`crate::PipelineSubmitGate`], [`crate::AotPipelineWarmer`], and diagnostics probes.
#[derive(Debug, Error)]
pub enum BridgeError {
    #[error("vulkan backend error: {0}")]
    Backend(#[from] BackendError),

    #[error("memory subsystem error: {0}")]
    Memory(#[from] MemoryError),

    #[error("queue scheduler error: {0}")]
    Scheduler(#[from] SchedulerError),

    #[error("pipeline compiler/cache error: {0}")]
    Pipeline(#[from] PipelineError),

    #[error("command-IR replay error: {0}")]
    Replay(#[from] ReplayError),

    #[error("presentation error: {0}")]
    Present(#[from] PresentError),

    #[error("texture subsystem error: {0}")]
    Texture(#[from] TextureError),

    #[error("shader compiler error: {0}")]
    ShaderCompile(#[from] CompileError),

    #[error("I/O error at `{path}`: {detail}")]
    Io { path: String, detail: String },

    #[error("JSON parse/serialize error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("pipeline {id:?} compilation failed or unavailable: {detail}")]
    PipelineNotReady { id: PipelineId, detail: String },

    #[error("device lost: {0}")]
    DeviceLost(String),
}

impl BridgeError {
    /// Constructs a contextual I/O error.
    pub fn io(path: impl Into<String>, err: &std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            detail: err.to_string(),
        }
    }

    /// Returns `true` if this error represents `VK_ERROR_DEVICE_LOST`.
    #[inline]
    pub fn is_device_lost(&self) -> bool {
        match self {
            Self::DeviceLost(_) => true,
            Self::Scheduler(e) => e.is_device_lost(),
            Self::Present(e) => e.is_device_lost(),
            _ => false,
        }
    }
}

//! Error types for `vk-present`.

use ash::vk;
use thiserror::Error;
use vk_backend::BackendError;
use vk_scheduler::SchedulerError;

/// Errors returned by presentation surfaces, swapchain lifecycle management,
/// the 3-slot timeline mailbox compose ring, the HDR10/SDR composer, and `PresentWorker`.
#[derive(Debug, Error)]
pub enum PresentError {
    /// Raw Vulkan API call failed.
    #[error("Vulkan call `{call}` failed: {result:?}")]
    Vk {
        /// Vulkan entry point name.
        call: &'static str,
        /// Returned `VkResult`.
        result: vk::Result,
    },

    /// Logical Vulkan device was lost (`VK_ERROR_DEVICE_LOST`) or injected.
    #[error("Vulkan device lost during presentation: {0}")]
    DeviceLost(String),

    /// Swapchain is out of date (`VK_ERROR_OUT_OF_DATE_KHR`) and must be recreated.
    #[error("swapchain out of date")]
    OutOfDate,

    /// Native display surface was lost (`VK_ERROR_SURFACE_LOST_KHR`) and must be recreated.
    #[error("presentation surface lost")]
    SurfaceLost,

    /// Exclusive fullscreen ownership was lost (`VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT`).
    #[error("full-screen exclusive mode lost")]
    FullScreenExclusiveModeLost,

    /// Surface client extent is `0x0` (window minimized); acquire/present is skipped cleanly.
    #[error("surface extent is 0x0 (minimized)")]
    Minimized,

    /// Requested surface mode is unsupported on the current target OS or `VulkanInstance`.
    #[error("unsupported surface mode: {0}")]
    UnsupportedSurfaceMode(&'static str),

    /// Image format or feature requirement is unsupported for composition or blitting.
    #[error("unsupported presentation format: {0}")]
    UnsupportedFormat(String),

    /// Invalid argument, plane description, or source/destination rectangle.
    #[error("invalid presentation argument: {0}")]
    InvalidArgument(String),

    /// Presentation worker is shutting down or has already stopped.
    #[error("presentation worker is shutting down")]
    Shutdown,

    /// Presentation worker panicked; caught cleanly via `catch_unwind` to prevent hangs.
    #[error("presentation worker panicked: {0}")]
    WorkerPanicked(String),

    /// Required Vulkan extension or feature is missing on the device/instance.
    #[error("missing required presentation capability: {0}")]
    MissingCapability(String),

    /// Error propagated from `vk-backend`.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Error propagated from `vk-scheduler`.
    #[error("scheduler error: {0}")]
    Scheduler(#[from] SchedulerError),
}

impl PresentError {
    /// Wraps a failing Vulkan call, promoting `VK_ERROR_DEVICE_LOST`, `VK_ERROR_OUT_OF_DATE_KHR`,
    /// `VK_ERROR_SURFACE_LOST_KHR`, and `VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT`
    /// to their dedicated variants.
    #[inline]
    pub fn vk(call: &'static str, result: vk::Result) -> Self {
        match result {
            vk::Result::ERROR_DEVICE_LOST => {
                Self::DeviceLost(format!("{call} returned VK_ERROR_DEVICE_LOST"))
            }
            vk::Result::ERROR_OUT_OF_DATE_KHR => Self::OutOfDate,
            vk::Result::ERROR_SURFACE_LOST_KHR => Self::SurfaceLost,
            vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT => {
                Self::FullScreenExclusiveModeLost
            }
            _ => Self::Vk { call, result },
        }
    }

    /// Returns `true` if this error represents device loss (`VK_ERROR_DEVICE_LOST`).
    #[inline]
    pub const fn is_device_lost(&self) -> bool {
        matches!(self, Self::DeviceLost(_))
    }

    /// Returns `true` if this error represents clean shutdown.
    #[inline]
    pub const fn is_shutdown(&self) -> bool {
        matches!(self, Self::Shutdown)
    }
}

/// Extension trait attaching Vulkan call context to `ash::prelude::VkResult<T>`.
pub(crate) trait VkResultExt<T> {
    fn vk_ctx(self, call: &'static str) -> Result<T, PresentError>;
}

impl<T> VkResultExt<T> for Result<T, vk::Result> {
    #[inline]
    fn vk_ctx(self, call: &'static str) -> Result<T, PresentError> {
        self.map_err(|result| PresentError::vk(call, result))
    }
}

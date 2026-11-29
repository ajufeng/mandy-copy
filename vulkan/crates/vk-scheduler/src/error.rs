//! Error types for `vk-scheduler`.

use ash::vk;
use thiserror::Error;
use vk_backend::{BackendError, DeviceFaultReport, QueueRole};
use vk_memory::MemoryError;

/// Errors returned by [`crate::QueueScheduler`], [`crate::SchedulerHandle`],
/// [`crate::TimelinePool`], [`crate::SparseCoordinator`], and [`crate::GateEngine`].
#[derive(Debug, Error)]
pub enum SchedulerError {
    /// Raw Vulkan API call failed.
    #[error("Vulkan call `{call}` failed: {result:?}")]
    Vk {
        /// Vulkan entry point name.
        call: &'static str,
        /// Returned `VkResult`.
        result: vk::Result,
    },

    /// Logical Vulkan device was lost (`VK_ERROR_DEVICE_LOST`) or device-loss was injected.
    #[error("Vulkan device lost: {detail}")]
    DeviceLost {
        /// Human-readable reason or failing Vulkan call.
        detail: String,
        /// Optional `VK_EXT_device_fault` diagnostic dump retrieved on loss.
        fault_report: Option<Box<DeviceFaultReport>>,
    },

    /// The scheduler actor is shutting down or has already been dropped.
    #[error("queue scheduler is shutting down")]
    Shutdown,

    /// Requested queue role is invalid or lacks required capability for the operation.
    #[error("invalid queue {role:?}: {reason}")]
    InvalidQueue {
        /// Offending logical queue role.
        role: QueueRole,
        /// Explanation of why the queue cannot perform the operation.
        reason: &'static str,
    },

    /// A `WaitValue` gate or bounded wait exceeded its timeout budget.
    #[error("gate wait timed out at va=0x{va:016x} (expected=0x{expected:016x}) after {waited_ms} ms")]
    GateTimeout {
        /// Guest virtual address of the wait predicate.
        va: u64,
        /// Expected comparison value.
        expected: u64,
        /// Elapsed wait duration in milliseconds.
        waited_ms: u64,
    },

    /// Invalid argument or invariant violation passed by caller.
    #[error("invalid scheduler argument: {0}")]
    InvalidArgument(String),

    /// Error propagated from `vk-backend`.
    #[error("backend error: {0}")]
    Backend(#[from] BackendError),

    /// Error propagated from `vk-memory`.
    #[error("memory error: {0}")]
    Memory(#[from] MemoryError),
}

impl SchedulerError {
    /// Constructs a Vulkan error, promoting `VK_ERROR_DEVICE_LOST` directly to [`Self::DeviceLost`].
    #[inline]
    pub fn vk(call: &'static str, result: vk::Result) -> Self {
        if result == vk::Result::ERROR_DEVICE_LOST {
            Self::DeviceLost {
                detail: format!("{call} returned VK_ERROR_DEVICE_LOST"),
                fault_report: None,
            }
        } else {
            Self::Vk { call, result }
        }
    }

    /// Constructs a [`Self::DeviceLost`] error with optional `VK_EXT_device_fault` diagnostics.
    #[inline]
    pub fn device_lost(detail: impl Into<String>, fault_report: Option<DeviceFaultReport>) -> Self {
        Self::DeviceLost {
            detail: detail.into(),
            fault_report: fault_report.map(Box::new),
        }
    }

    /// Returns `true` if this error represents device loss (`VK_ERROR_DEVICE_LOST`).
    #[inline]
    pub const fn is_device_lost(&self) -> bool {
        matches!(self, Self::DeviceLost { .. })
    }

    /// Returns `true` if this error represents clean scheduler shutdown.
    #[inline]
    pub const fn is_shutdown(&self) -> bool {
        matches!(self, Self::Shutdown)
    }
}

/// Extension trait attaching Vulkan call names to `ash::prelude::VkResult<T>`.
pub(crate) trait VkResultExt<T> {
    fn vk_ctx(self, call: &'static str) -> Result<T, SchedulerError>;
}

impl<T> VkResultExt<T> for Result<T, vk::Result> {
    #[inline]
    fn vk_ctx(self, call: &'static str) -> Result<T, SchedulerError> {
        self.map_err(|result| SchedulerError::vk(call, result))
    }
}

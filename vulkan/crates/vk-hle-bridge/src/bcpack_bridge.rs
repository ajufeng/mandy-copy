//! GPU Async-Compute BCPack decompression bridge on [`VulkanRuntimeHost`].
//!
//! Dispatches block-parallel BC1/BC3/BC4/BC5/BC6H/BC7 decompression onto `QueueRole::AsyncCompute`
//! via [`vk_textures::GpuBcpackHelper`] with bounded reusable BDA staging buffers and automatic
//! CPU fallback when below threshold or outside GPU staging limits.

use std::sync::Arc;

use vk_textures::{GpuBcpackHelper, GpuBcpackMetrics, GpuBcpackOutcome};

use crate::error::BridgeError;
use crate::runtime_host::VulkanRuntimeHost;

impl VulkanRuntimeHost {
    /// Returns `true` when the GPU Async-Compute BCPack compute pipeline is initialized and ready.
    #[inline]
    pub fn is_gpu_bcpack_ready(&self) -> bool {
        self.bcpack_helper.is_some()
    }

    /// Returns the shared [`GpuBcpackHelper`], if supported and initialized on this device.
    #[inline]
    pub fn bcpack_helper(&self) -> Option<&Arc<GpuBcpackHelper>> {
        self.bcpack_helper.as_ref()
    }

    /// Returns cumulative GPU Async-Compute BCPack dispatch and CPU fallback metrics.
    pub fn bcpack_metrics(&self) -> GpuBcpackMetrics {
        self.bcpack_helper
            .as_ref()
            .map_or_else(GpuBcpackMetrics::default, |h| h.metrics())
    }

    /// Attempts GPU Async-Compute BCPack decompression (`bc_mode` in `{1, 3, 4, 5, 6, 7}`) using
    /// this host's `QueueRole::AsyncCompute` scheduler queue and reusable BDA staging buffers.
    ///
    /// Returns:
    /// - `Ok(Some(outcome))` when decompressed on GPU Async-Compute.
    /// - `Ok(None)` when GPU BCPack is unavailable or the request falls outside GPU dispatch
    ///   thresholds (caller should fall back to CPU `bcpack`).
    /// - `Err(_)` if the stream/arguments are malformed or a Vulkan error occurs.
    pub fn decompress_bcpack_gpu(
        &self,
        bc_mode: u8,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<Option<GpuBcpackOutcome>, BridgeError> {
        let Some(helper) = self.bcpack_helper.as_ref() else {
            return Ok(None);
        };
        let sched = self.scheduler_handle();
        Ok(helper.try_decompress_gpu(&sched, bc_mode, src, dst)?)
    }

    /// Forces GPU Async-Compute BCPack decompression even for small block counts below the
    /// default CPU-fallback threshold (useful for bit-exact GPU validation and benchmarking).
    pub fn decompress_bcpack_gpu_force(
        &self,
        bc_mode: u8,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<GpuBcpackOutcome, BridgeError> {
        let helper = self.bcpack_helper.as_ref().ok_or_else(|| {
            BridgeError::InvalidArgument("GPU Async-Compute BCPack pipeline unavailable".into())
        })?;
        let sched = self.scheduler_handle();
        Ok(helper.decompress_gpu_force(&sched, bc_mode, src, dst)?)
    }
}

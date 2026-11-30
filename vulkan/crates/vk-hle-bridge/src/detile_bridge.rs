//! GPU Async-Compute Xbox texture detile auto-dispatch bridge (`vk-textures` [`GpuDetilePipeline`]
//! + `vk-scheduler` timeline synchronization) with automatic CPU fallback and bisection override.
//!
//! Strictly capability-driven (zero PCI vendor IDs or vendor names): GPU detiling activates when
//! `bufferDeviceAddress`, sufficient compute push-constant capacity (`>= 112 B`), a compute-capable
//! `QueueRole::AsyncCompute` queue, and an eligible Xbox tiled swizzle mode are available.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use serde::{Deserialize, Serialize};
use vk_backend::{QueueRole, VulkanDevice};
use vk_scheduler::SchedulerHandle;
use vk_textures::{
    GPU_DETILE_PUSH_CONSTANT_BYTES, GpuDetileHelper, GpuDetilePipeline, GpuDetileSubresource,
    GpuTexture, SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode, TextureError,
    upload_tiled_mip,
};

use crate::error::BridgeError;

/// Environment variable that forces CPU detiling for bisection (`1`, `true`, `yes`).
pub const ENV_FORCE_CPU_DETILE: &str = "LEONIDA_VK_FORCE_CPU_DETILE";

/// Policy controlling GPU Async-Compute vs CPU Xbox texture detiling in [`BridgeDetileDispatcher`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DetileDispatchPolicy {
    /// Dispatch GPU Async-Compute detile via [`GpuDetilePipeline`] when BDA +
    /// `QueueRole::AsyncCompute` + eligible Xbox tiled swizzle are available; otherwise fall back
    /// cleanly to CPU [`SurfaceLayout::detile_subresource`].
    #[default]
    Auto,
    /// Always detile on the CPU via [`SurfaceLayout::detile_subresource`] (bisection override).
    ForceCpu,
    /// Require GPU Async-Compute detiling via [`GpuDetilePipeline`], returning an error instead
    /// of falling back to CPU when prerequisites are unsatisfied.
    ForceGpu,
}

impl DetileDispatchPolicy {
    /// Reads [`ENV_FORCE_CPU_DETILE`] from the process environment (`1`/`true`/`yes` =>
    /// [`Self::ForceCpu`]; unset or any other value => [`Self::Auto`]).
    pub fn from_env() -> Self {
        let raw = std::env::var(ENV_FORCE_CPU_DETILE).ok();
        Self::from_env_value(raw.as_deref())
    }

    /// Parses an optional [`ENV_FORCE_CPU_DETILE`] value without touching global process state
    /// (safe for parallel unit tests).
    pub fn from_env_value(raw: Option<&str>) -> Self {
        match raw.map(str::trim) {
            Some(v)
                if v.eq_ignore_ascii_case("1")
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("yes") =>
            {
                Self::ForceCpu
            }
            _ => Self::Auto,
        }
    }
}

/// Concrete execution path chosen by [`BridgeDetileDispatcher`] for a detile operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DetilePath {
    /// Dispatched on `QueueRole::AsyncCompute` via [`GpuDetilePipeline`] + timeline sync.
    GpuAsyncCompute,
    /// Executed on the CPU via [`SurfaceLayout::detile_subresource`].
    CpuFallback,
}

/// Snapshot of cumulative detile dispatch counters on [`BridgeDetileDispatcher`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetileMetricsSnapshot {
    /// Total subresources detiled on GPU `QueueRole::AsyncCompute`.
    pub gpu_detile_dispatches: u64,
    /// Total subresources detiled on CPU fallback.
    pub cpu_detile_fallbacks: u64,
    /// Cumulative tightly-packed linear bytes detiled across GPU and CPU paths.
    pub bytes_detiled: u64,
}

/// Result returned by [`BridgeDetileDispatcher::detile_subresource`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DetileOutcome {
    /// Execution path that produced [`Self::linear_bytes`].
    pub path: DetilePath,
    /// Tightly-packed linear row-major subresource bytes.
    pub linear_bytes: Vec<u8>,
}

/// Result returned by [`BridgeDetileDispatcher::upload_tiled_subresource`] and
/// [`BridgeDetileDispatcher::upload_tiled_subresource_from_bda`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DetileUploadOutcome {
    /// Execution path used to detile and upload the subresource.
    pub path: DetilePath,
    /// Tightly-packed linear byte length of the uploaded subresource.
    pub bytes_detiled: u64,
}

/// Summary returned by [`run_detile_self_test`] verifying bit-exact GPU vs CPU detiling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetileSelfTestSummary {
    /// `true` iff both GPU `Auto` and CPU `ForceCpu` paths succeeded with bit-exact outputs.
    pub passed: bool,
    /// Number of GPU Async-Compute detile dispatches recorded on the `Auto` dispatcher.
    pub gpu_detile_dispatches: u64,
    /// Number of CPU fallback detiles recorded on the `ForceCpu` dispatcher.
    pub cpu_detile_fallbacks: u64,
    /// Total tightly-packed linear bytes verified bit-exact across GPU and CPU.
    pub bytes_detiled: u64,
    /// Diagnostic failure messages (empty on pass).
    pub details: Vec<String>,
}

/// Returns `true` when `device` exposes Vulkan 1.2 `bufferDeviceAddress`, at least 112 bytes of
/// compute push constants, and a valid compute-capable `QueueRole::AsyncCompute` queue.
pub fn device_supports_gpu_detile(device: &VulkanDevice) -> bool {
    let caps = device.caps();
    let compute_q = device.queues().by_role(QueueRole::AsyncCompute);
    caps.buffer_device_address
        && caps.max_push_constants_size >= GPU_DETILE_PUSH_CONSTANT_BYTES
        && compute_q.queue != vk::Queue::null()
        && compute_q.queue_flags.contains(vk::QueueFlags::COMPUTE)
}

/// Returns `true` for non-XOR Xbox tiled swizzle modes eligible for automatic GPU Async-Compute
/// detiling (`Sw256BS`, `Sw256BD`, `Sw4KbS`, `Sw4KbD`, `Sw64KbS`, `Sw64KbD`).
#[inline]
pub const fn is_swizzle_gpu_eligible(swizzle: SwizzleMode) -> bool {
    matches!(
        swizzle,
        SwizzleMode::Sw256BS
            | SwizzleMode::Sw256BD
            | SwizzleMode::Sw4KbS
            | SwizzleMode::Sw4KbD
            | SwizzleMode::Sw64KbS
            | SwizzleMode::Sw64KbD
    )
}

/// Returns `true` when `err` represents an invalid caller input/layout, scheduler failure,
/// timeout, or non-OOM Vulkan error (including device loss) that must be surfaced directly rather
/// than falling back to CPU with potentially mutated GPU image layouts.
fn is_non_fallback_texture_error(err: &TextureError) -> bool {
    match err {
        TextureError::UnsupportedFormat(_)
        | TextureError::UnsupportedSwizzle(_)
        | TextureError::InvalidLayout(_)
        | TextureError::InvalidSubresource(_)
        | TextureError::InvalidView(_)
        | TextureError::ShadowMismatch(_)
        | TextureError::BufferTooSmall { .. }
        | TextureError::Scheduler(_) => true,
        TextureError::Vulkan { result, .. } => !matches!(
            *result,
            vk::Result::ERROR_OUT_OF_HOST_MEMORY
                | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                | vk::Result::ERROR_OUT_OF_POOL_MEMORY
        ),
        TextureError::Backend(_) | TextureError::OutOfMemory(_) => false,
    }
}

/// Auto-dispatching Xbox texture detiler wiring [`GpuDetilePipeline`] (via [`GpuDetileHelper`])
/// and [`SchedulerHandle`] timeline synchronization with automatic CPU
/// [`SurfaceLayout::detile_subresource`] fallback and atomic dispatch metrics.
pub struct BridgeDetileDispatcher {
    device: Arc<VulkanDevice>,
    policy: DetileDispatchPolicy,
    gpu_helper: Option<GpuDetileHelper>,
    gpu_detile_dispatches: AtomicU64,
    cpu_detile_fallbacks: AtomicU64,
    bytes_detiled: AtomicU64,
}

impl BridgeDetileDispatcher {
    /// Creates a [`BridgeDetileDispatcher`] with an explicit [`DetileDispatchPolicy`] override.
    pub fn new(
        device: Arc<VulkanDevice>,
        policy: DetileDispatchPolicy,
    ) -> Result<Self, BridgeError> {
        let gpu_capable = device_supports_gpu_detile(&device);
        let gpu_helper = match policy {
            DetileDispatchPolicy::ForceCpu => None,
            DetileDispatchPolicy::Auto => {
                if gpu_capable {
                    match GpuDetileHelper::new(Arc::clone(&device)) {
                        Ok(helper) => Some(helper),
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                "GpuDetilePipeline initialization failed under Auto policy; falling back to CPU detile"
                            );
                            None
                        }
                    }
                } else {
                    None
                }
            }
            DetileDispatchPolicy::ForceGpu => {
                if !gpu_capable {
                    return Err(BridgeError::InvalidArgument(
                        "ForceGpu detile policy requires bufferDeviceAddress, >= 112 B push constants, and compute-capable QueueRole::AsyncCompute"
                            .to_owned(),
                    ));
                }
                Some(GpuDetileHelper::new(Arc::clone(&device))?)
            }
        };

        Ok(Self {
            device,
            policy,
            gpu_helper,
            gpu_detile_dispatches: AtomicU64::new(0),
            cpu_detile_fallbacks: AtomicU64::new(0),
            bytes_detiled: AtomicU64::new(0),
        })
    }

    /// Creates a [`BridgeDetileDispatcher`] whose policy is resolved from [`ENV_FORCE_CPU_DETILE`].
    pub fn from_env(device: Arc<VulkanDevice>) -> Result<Self, BridgeError> {
        Self::new(device, DetileDispatchPolicy::from_env())
    }

    /// Returns the active [`DetileDispatchPolicy`].
    #[inline]
    pub const fn policy(&self) -> DetileDispatchPolicy {
        self.policy
    }

    /// Returns `true` when the underlying [`GpuDetilePipeline`] is compiled and ready.
    #[inline]
    pub fn is_gpu_pipeline_ready(&self) -> bool {
        self.gpu_helper.is_some()
    }

    /// Returns a shared reference to the compiled [`GpuDetilePipeline`], if active.
    #[inline]
    pub fn gpu_pipeline(&self) -> Option<&GpuDetilePipeline> {
        self.gpu_helper.as_ref().map(GpuDetileHelper::pipeline)
    }

    /// Returns an atomic snapshot of GPU dispatch, CPU fallback, and byte volume counters.
    pub fn metrics(&self) -> DetileMetricsSnapshot {
        DetileMetricsSnapshot {
            gpu_detile_dispatches: self.gpu_detile_dispatches.load(Ordering::Relaxed),
            cpu_detile_fallbacks: self.cpu_detile_fallbacks.load(Ordering::Relaxed),
            bytes_detiled: self.bytes_detiled.load(Ordering::Relaxed),
        }
    }

    /// Returns `true` if `layout` will be dispatched through [`GpuDetilePipeline`] under the
    /// current policy and device capabilities.
    pub fn can_dispatch_gpu(&self, layout: &SurfaceLayout) -> bool {
        if self.gpu_helper.is_none() || self.policy == DetileDispatchPolicy::ForceCpu {
            return false;
        }
        let layout_ok = layout.is_addressable()
            && layout.desc.samples == 1
            && matches!(layout.desc.element_bytes, 1 | 2 | 4 | 8 | 16);
        if !layout_ok {
            return false;
        }
        match self.policy {
            DetileDispatchPolicy::Auto => is_swizzle_gpu_eligible(layout.desc.swizzle),
            DetileDispatchPolicy::ForceGpu => true,
            DetileDispatchPolicy::ForceCpu => false,
        }
    }

    /// Detiles `subresource` from XG-tiled `tiled_surface` bytes into tightly-packed linear bytes,
    /// dispatching on `QueueRole::AsyncCompute` when eligible or falling back to CPU
    /// [`SurfaceLayout::detile_subresource`].
    pub fn detile_subresource(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        tiled_surface: &[u8],
        subresource: GpuDetileSubresource,
    ) -> Result<DetileOutcome, BridgeError> {
        match self.policy {
            DetileDispatchPolicy::ForceCpu => {
                let linear = Self::detile_cpu(layout, tiled_surface, subresource)?;
                self.record_cpu(linear.len() as u64);
                Ok(DetileOutcome {
                    path: DetilePath::CpuFallback,
                    linear_bytes: linear,
                })
            }
            DetileDispatchPolicy::ForceGpu => {
                let helper = self.gpu_helper.as_ref().ok_or_else(|| {
                    BridgeError::InvalidArgument(
                        "GpuDetilePipeline unavailable under ForceGpu policy".to_owned(),
                    )
                })?;
                let linear =
                    helper.detile_subresource_gpu(scheduler, layout, tiled_surface, subresource)?;
                self.record_gpu(linear.len() as u64);
                Ok(DetileOutcome {
                    path: DetilePath::GpuAsyncCompute,
                    linear_bytes: linear,
                })
            }
            DetileDispatchPolicy::Auto => {
                if self.can_dispatch_gpu(layout)
                    && let Some(helper) = self.gpu_helper.as_ref()
                {
                    match helper.detile_subresource_gpu(
                        scheduler,
                        layout,
                        tiled_surface,
                        subresource,
                    ) {
                        Ok(linear) => {
                            self.record_gpu(linear.len() as u64);
                            return Ok(DetileOutcome {
                                path: DetilePath::GpuAsyncCompute,
                                linear_bytes: linear,
                            });
                        }
                        Err(err) if is_non_fallback_texture_error(&err) => {
                            return Err(BridgeError::Texture(err));
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                mip = subresource.mip,
                                layer = subresource.array_layer,
                                "GPU Async-Compute detile failed; falling back to CPU detile"
                            );
                        }
                    }
                }
                let linear = Self::detile_cpu(layout, tiled_surface, subresource)?;
                self.record_cpu(linear.len() as u64);
                Ok(DetileOutcome {
                    path: DetilePath::CpuFallback,
                    linear_bytes: linear,
                })
            }
        }
    }

    /// Detiles `subresource` from host `tiled_surface` bytes and uploads it into `texture`
    /// transitioning into `target_layout`, using GPU `AsyncCompute` -> timeline semaphore ->
    /// `Direct` `vkCmdCopyBufferToImage` when eligible or CPU [`upload_tiled_mip`] fallback.
    pub fn upload_tiled_subresource(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        tiled_surface: &[u8],
        texture: &mut GpuTexture,
        subresource: GpuDetileSubresource,
        target_layout: vk::ImageLayout,
    ) -> Result<DetileUploadOutcome, BridgeError> {
        let linear_bytes = layout
            .mips
            .get(subresource.mip as usize)
            .ok_or_else(|| {
                BridgeError::Texture(TextureError::InvalidSubresource(format!(
                    "mip {} out of range",
                    subresource.mip
                )))
            })?
            .linear_total_bytes(layout.desc.element_bytes) as u64;

        match self.policy {
            DetileDispatchPolicy::ForceCpu => {
                upload_tiled_mip(
                    &self.device,
                    scheduler,
                    layout,
                    tiled_surface,
                    texture,
                    subresource.mip,
                    subresource.array_layer,
                    target_layout,
                )?;
                self.record_cpu(linear_bytes);
                Ok(DetileUploadOutcome {
                    path: DetilePath::CpuFallback,
                    bytes_detiled: linear_bytes,
                })
            }
            DetileDispatchPolicy::ForceGpu => {
                let helper = self.gpu_helper.as_ref().ok_or_else(|| {
                    BridgeError::InvalidArgument(
                        "GpuDetilePipeline unavailable under ForceGpu policy".to_owned(),
                    )
                })?;
                helper.upload_tiled_subresource_gpu(
                    scheduler,
                    layout,
                    tiled_surface,
                    texture,
                    subresource,
                    target_layout,
                )?;
                self.record_gpu(linear_bytes);
                Ok(DetileUploadOutcome {
                    path: DetilePath::GpuAsyncCompute,
                    bytes_detiled: linear_bytes,
                })
            }
            DetileDispatchPolicy::Auto => {
                if self.can_dispatch_gpu(layout)
                    && let Some(helper) = self.gpu_helper.as_ref()
                {
                    match helper.upload_tiled_subresource_gpu(
                        scheduler,
                        layout,
                        tiled_surface,
                        texture,
                        subresource,
                        target_layout,
                    ) {
                        Ok(()) => {
                            self.record_gpu(linear_bytes);
                            return Ok(DetileUploadOutcome {
                                path: DetilePath::GpuAsyncCompute,
                                bytes_detiled: linear_bytes,
                            });
                        }
                        Err(err) if is_non_fallback_texture_error(&err) => {
                            return Err(BridgeError::Texture(err));
                        }
                        Err(err) => {
                            tracing::warn!(
                                error = %err,
                                mip = subresource.mip,
                                layer = subresource.array_layer,
                                "GPU Async-Compute detile upload failed; falling back to CPU upload"
                            );
                        }
                    }
                }
                upload_tiled_mip(
                    &self.device,
                    scheduler,
                    layout,
                    tiled_surface,
                    texture,
                    subresource.mip,
                    subresource.array_layer,
                    target_layout,
                )?;
                self.record_cpu(linear_bytes);
                Ok(DetileUploadOutcome {
                    path: DetilePath::CpuFallback,
                    bytes_detiled: linear_bytes,
                })
            }
        }
    }

    /// Detiles `subresource` directly from a live GPU tiled surface BDA (`src_bda`) on
    /// `QueueRole::AsyncCompute` and uploads into `texture` via timeline-synced `Direct` copy.
    ///
    /// Because `src_bda` is device-only, this entrypoint requires [`GpuDetilePipeline`] and
    /// rejects [`DetileDispatchPolicy::ForceCpu`].
    #[allow(clippy::too_many_arguments)]
    pub fn upload_tiled_subresource_from_bda(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        src_bda: u64,
        src_size_bytes: u64,
        texture: &mut GpuTexture,
        subresource: GpuDetileSubresource,
        target_layout: vk::ImageLayout,
    ) -> Result<DetileUploadOutcome, BridgeError> {
        if self.policy == DetileDispatchPolicy::ForceCpu {
            return Err(BridgeError::InvalidArgument(
                "upload_tiled_subresource_from_bda cannot run under ForceCpu policy".to_owned(),
            ));
        }
        let helper = self.gpu_helper.as_ref().ok_or_else(|| {
            BridgeError::InvalidArgument(
                "GpuDetilePipeline unavailable for direct BDA detile upload".to_owned(),
            )
        })?;
        let linear_bytes = layout
            .mips
            .get(subresource.mip as usize)
            .ok_or_else(|| {
                BridgeError::Texture(TextureError::InvalidSubresource(format!(
                    "mip {} out of range",
                    subresource.mip
                )))
            })?
            .linear_total_bytes(layout.desc.element_bytes) as u64;

        helper.upload_tiled_subresource_gpu_from_bda(
            scheduler,
            layout,
            src_bda,
            src_size_bytes,
            texture,
            subresource,
            target_layout,
        )?;
        self.record_gpu(linear_bytes);
        Ok(DetileUploadOutcome {
            path: DetilePath::GpuAsyncCompute,
            bytes_detiled: linear_bytes,
        })
    }

    fn detile_cpu(
        layout: &SurfaceLayout,
        tiled_surface: &[u8],
        subresource: GpuDetileSubresource,
    ) -> Result<Vec<u8>, BridgeError> {
        let m = layout.mips.get(subresource.mip as usize).ok_or_else(|| {
            BridgeError::Texture(TextureError::InvalidSubresource(format!(
                "mip {} out of range",
                subresource.mip
            )))
        })?;
        if !layout.is_addressable() {
            return Err(BridgeError::Texture(TextureError::UnsupportedSwizzle(
                layout.desc.swizzle,
            )));
        }
        if layout.desc.dimension == SurfaceDimension::Tex3d {
            if subresource.array_layer != 0 {
                return Err(BridgeError::Texture(TextureError::InvalidSubresource(
                    "3D textures only have array_layer == 0".into(),
                )));
            }
        } else if subresource.array_layer >= layout.slices {
            return Err(BridgeError::Texture(TextureError::InvalidSubresource(
                format!(
                    "array_layer {} >= {}",
                    subresource.array_layer, layout.slices
                ),
            )));
        }
        let required_surface = layout.bytes_from(subresource.mip) as usize;
        if tiled_surface.len() < required_surface {
            return Err(BridgeError::Texture(TextureError::BufferTooSmall {
                required: required_surface,
                actual: tiled_surface.len(),
            }));
        }
        let mut linear = vec![0u8; m.linear_total_bytes(layout.desc.element_bytes)];
        layout.detile_subresource(
            tiled_surface,
            subresource.mip,
            subresource.array_layer,
            &mut linear,
        )?;
        Ok(linear)
    }

    #[inline]
    fn record_gpu(&self, bytes: u64) {
        self.gpu_detile_dispatches.fetch_add(1, Ordering::Relaxed);
        self.bytes_detiled.fetch_add(bytes, Ordering::Relaxed);
    }

    #[inline]
    fn record_cpu(&self, bytes: u64) {
        self.cpu_detile_fallbacks.fetch_add(1, Ordering::Relaxed);
        self.bytes_detiled.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Runs a deterministic live GPU Async-Compute vs CPU detile verification across `Sw64KbS` and
/// `Sw64KbD` subresources using explicit [`DetileDispatchPolicy::Auto`] and
/// [`DetileDispatchPolicy::ForceCpu`] dispatchers (zero env-var races).
pub fn run_detile_self_test(
    device: Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
) -> Result<DetileSelfTestSummary, BridgeError> {
    let gpu_dispatcher =
        BridgeDetileDispatcher::new(Arc::clone(&device), DetileDispatchPolicy::Auto)?;
    let cpu_dispatcher =
        BridgeDetileDispatcher::new(Arc::clone(&device), DetileDispatchPolicy::ForceCpu)?;

    let mut details = Vec::new();
    let mut passed = true;

    let expect_gpu = device_supports_gpu_detile(&device);
    if expect_gpu && !gpu_dispatcher.is_gpu_pipeline_ready() {
        passed = false;
        details.push(
            "device supports GPU detiling but GpuDetilePipeline failed to initialize under Auto"
                .to_owned(),
        );
    }

    for (idx, swizzle) in [SwizzleMode::Sw64KbS, SwizzleMode::Sw64KbD]
        .into_iter()
        .enumerate()
    {
        let layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: 64,
            height: 64,
            depth_or_layers: 1,
            mip_levels: 2,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle,
        })?;

        let mip0_bytes = layout.mips[0].linear_total_bytes(layout.desc.element_bytes);
        let expected: Vec<u8> = (0..mip0_bytes)
            .map(|i| (((i.wrapping_mul(37)).wrapping_add(idx * 53 + 11) % 255) + 1) as u8)
            .collect();
        let mut tiled = vec![0xA5u8; layout.total_bytes as usize];
        layout.tile_subresource(&expected, 0, 0, &mut tiled)?;

        let sub = GpuDetileSubresource::new(0, 0);
        let auto_out = gpu_dispatcher.detile_subresource(scheduler, &layout, &tiled, sub)?;
        let cpu_out = cpu_dispatcher.detile_subresource(scheduler, &layout, &tiled, sub)?;

        if expect_gpu && auto_out.path != DetilePath::GpuAsyncCompute {
            passed = false;
            details.push(format!(
                "Auto detile for {swizzle:?} used {:?} instead of GpuAsyncCompute",
                auto_out.path
            ));
        }
        if cpu_out.path != DetilePath::CpuFallback {
            passed = false;
            details.push(format!(
                "ForceCpu detile for {swizzle:?} used {:?} instead of CpuFallback",
                cpu_out.path
            ));
        }
        if auto_out.linear_bytes != expected {
            passed = false;
            details.push(format!(
                "Auto detile output for {swizzle:?} did not match reference linear bytes"
            ));
        }
        if cpu_out.linear_bytes != auto_out.linear_bytes {
            passed = false;
            details.push(format!(
                "ForceCpu detile output for {swizzle:?} did not match GPU detile output"
            ));
        }
    }

    let auto_metrics = gpu_dispatcher.metrics();
    let cpu_metrics = cpu_dispatcher.metrics();
    if expect_gpu && auto_metrics.gpu_detile_dispatches < 2 {
        passed = false;
        details.push(format!(
            "expected >= 2 GPU detile dispatches, got {}",
            auto_metrics.gpu_detile_dispatches
        ));
    }
    if cpu_metrics.cpu_detile_fallbacks < 2 {
        passed = false;
        details.push(format!(
            "expected >= 2 CPU detile fallbacks, got {}",
            cpu_metrics.cpu_detile_fallbacks
        ));
    }
    if auto_metrics.bytes_detiled != cpu_metrics.bytes_detiled || auto_metrics.bytes_detiled == 0 {
        passed = false;
        details.push(format!(
            "detile byte counter mismatch: auto={} cpu={}",
            auto_metrics.bytes_detiled, cpu_metrics.bytes_detiled
        ));
    }

    Ok(DetileSelfTestSummary {
        passed,
        gpu_detile_dispatches: auto_metrics.gpu_detile_dispatches,
        cpu_detile_fallbacks: cpu_metrics.cpu_detile_fallbacks,
        bytes_detiled: auto_metrics.bytes_detiled,
        details,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_force_cpu_detile_env_values_deterministically() {
        assert_eq!(
            DetileDispatchPolicy::from_env_value(None),
            DetileDispatchPolicy::Auto
        );
        for non_truthy in ["", "0", "false", "no", "garbage", "2", "on", "true1", "yes!", "t"] {
            assert_eq!(
                DetileDispatchPolicy::from_env_value(Some(non_truthy)),
                DetileDispatchPolicy::Auto,
                "expected Auto for {non_truthy:?}"
            );
        }
        for truthy in ["1", "true", "TRUE", "True", "yes", "YES", "  yes  ", " 1\n"] {
            assert_eq!(
                DetileDispatchPolicy::from_env_value(Some(truthy)),
                DetileDispatchPolicy::ForceCpu,
                "expected ForceCpu for {truthy:?}"
            );
        }
    }

    #[test]
    fn classifies_xbox_swizzle_gpu_eligibility() {
        for eligible in [
            SwizzleMode::Sw256BS,
            SwizzleMode::Sw256BD,
            SwizzleMode::Sw4KbS,
            SwizzleMode::Sw4KbD,
            SwizzleMode::Sw64KbS,
            SwizzleMode::Sw64KbD,
        ] {
            assert!(is_swizzle_gpu_eligible(eligible), "{eligible:?}");
        }
        for ineligible in [
            SwizzleMode::Linear,
            SwizzleMode::Sw64KbRX,
            SwizzleMode::Sw64KbZX,
            SwizzleMode::OtherXor(25),
        ] {
            assert!(!is_swizzle_gpu_eligible(ineligible), "{ineligible:?}");
        }
    }
}

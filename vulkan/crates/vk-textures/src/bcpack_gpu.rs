//! Clean-room GPU Async-Compute BCPack decompressor (`BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, `BC7`)
//! via pure-BDA Vulkan 1.3 / SPIR-V 1.5 compute shader with zero descriptor sets, reusable
//! staging buffers, `synchronization2` barriers, and automatic CPU fallback thresholds.
//!
//! Strictly capability-driven (zero PCI vendor IDs or vendor names): activates when
//! `bufferDeviceAddress`, `maxPushConstantsSize >= 48`, and a compute-capable
//! `QueueRole::AsyncCompute` queue are available.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use ash::vk;
use parking_lot::Mutex;
use vk_backend::{QueueRole, VulkanDevice};
use vk_scheduler::{SchedulerHandle, SubmitWork};

pub use crate::bcpack_stream::{BCPACK_TABLES_SIZE, BcPackFormat};
use crate::bcpack_gpu_spv::{
    GPU_BCPACK_PUSH_CONSTANT_BYTES, GPU_BCPACK_SPIRV, GPU_BCPACK_WORKGROUP_SIZE_X,
};
use crate::bcpack_stream::resolve_stream_to_gpu_words;
use crate::error::{TextureError, VkResultCtx};
use crate::gpu_detile_helper::BdaStagingBuffer;

/// Minimum BC block count above which [`GpuBcpackHelper::try_decompress_gpu`] dispatches to GPU
/// Async-Compute by default (tiny streams below this threshold fall back to CPU to avoid GPU
/// submission round-trip latency).
pub const DEFAULT_MIN_GPU_BCPACK_BLOCKS: usize = 64;

/// Maximum BC blocks dispatched in a single GPU BCPack request (`512 Ki` blocks = `<= 64 MiB`
/// resolved descriptor staging for BC7); larger streams fall back cleanly to CPU.
pub const MAX_GPU_BCPACK_BLOCKS: usize = 512 * 1024;

/// Maximum retained CPU rANS record scratch capacity (`8 MiB`) after oversized bursts.
const MAX_RETAINED_CPU_SCRATCH_BYTES: usize = 8 * 1024 * 1024;
/// Maximum retained GPU source descriptor staging buffer size (`16 MiB`).
const MAX_RETAINED_SRC_STAGING_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum retained GPU output staging buffer size (`8 MiB`).
const MAX_RETAINED_DST_STAGING_BYTES: u64 = 8 * 1024 * 1024;
/// Default GPU Async-Compute BCPack wait timeout.
const DEFAULT_BCPACK_WAIT: Duration = Duration::from_secs(10);

/// Exact 48-byte `std430` push-constant block consumed by [`GPU_BCPACK_SPIRV`].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuBcpackPushConstants {
    /// Source resolved-block descriptor buffer BDA (4-byte aligned).
    pub src_bda: u64,
    /// Destination packed BC block buffer BDA (4-byte aligned).
    pub dst_bda: u64,
    /// Valid byte size of the source descriptor buffer.
    pub src_size_bytes: u64,
    /// Valid byte size of the destination BC output buffer.
    pub dst_size_bytes: u64,
    /// BCPack format code (`1, 3, 4, 5, 6, 7`).
    pub bc_format: u32,
    /// Starting block index for `maxComputeWorkGroupCount[0]` chunking.
    pub block_offset: u32,
    /// Number of blocks processed in this dispatch chunk.
    pub block_count: u32,
    /// Total number of blocks in the stream.
    pub total_blocks: u32,
}

const _: () = assert!(
    std::mem::size_of::<GpuBcpackPushConstants>() == GPU_BCPACK_PUSH_CONSTANT_BYTES as usize
);

/// Outcome returned when GPU Async-Compute BCPack decompression succeeds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuBcpackOutcome {
    /// Decoded BCPack format.
    pub format: BcPackFormat,
    /// Number of BC blocks packed on the GPU compute queue.
    pub blocks: usize,
    /// Total output bytes written to destination.
    pub bytes_decompressed: usize,
    /// Number of `vkCmdDispatch` chunks recorded.
    pub dispatch_chunks: u32,
}

/// Snapshot of cumulative GPU BCPack dispatch telemetry on [`GpuBcpackHelper`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuBcpackMetrics {
    /// Total requests decompressed on GPU `QueueRole::AsyncCompute`.
    pub gpu_dispatches: u64,
    /// Total requests deferred to CPU fallback (too small or above GPU staging limit).
    pub cpu_fallbacks: u64,
    /// Cumulative BC output bytes written by GPU dispatches.
    pub bytes_decompressed: u64,
}

/// Returns `true` when `device` supports Vulkan 1.2 `bufferDeviceAddress`, at least 48 bytes
/// of compute push constants, and a compute-capable `QueueRole::AsyncCompute` queue.
pub fn device_supports_gpu_bcpack(device: &VulkanDevice) -> bool {
    let caps = device.caps();
    let compute_q = device.queues().by_role(QueueRole::AsyncCompute);
    caps.buffer_device_address
        && caps.max_push_constants_size >= GPU_BCPACK_PUSH_CONSTANT_BYTES
        && compute_q.queue != vk::Queue::null()
        && compute_q.queue_flags.contains(vk::QueueFlags::COMPUTE)
}

/// Push-constant-only pure-BDA Vulkan compute pipeline for GPU Async-Compute BCPack block packing.
pub struct GpuBcpackPipeline {
    device: Arc<VulkanDevice>,
    shader_module: vk::ShaderModule,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    max_workgroup_count_x: u32,
}

impl GpuBcpackPipeline {
    /// Creates the push-constant-only pure-BDA BCPack compute pipeline on `device`.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, TextureError> {
        if !device_supports_gpu_bcpack(&device) {
            return Err(TextureError::InvalidLayout(
                "GpuBcpackPipeline requires bufferDeviceAddress, >= 48 B push constants, and compute-capable AsyncCompute queue"
                    .into(),
            ));
        }

        let raw = device.raw();
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(GPU_BCPACK_PUSH_CONSTANT_BYTES)];
        let layout_ci = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range);
        // SAFETY: `layout_ci` specifies a valid compute push-constant range within device limits.
        let pipeline_layout = unsafe {
            raw.create_pipeline_layout(&layout_ci, None)
                .vk_ctx("vkCreatePipelineLayout(gpu_bcpack)")?
        };

        let module_ci = vk::ShaderModuleCreateInfo::default().code(GPU_BCPACK_SPIRV);
        // SAFETY: `GPU_BCPACK_SPIRV` is a validated Vulkan 1.3 / SPIR-V 1.5 compute shader.
        let shader_module = match unsafe { raw.create_shader_module(&module_ci, None) } {
            Ok(m) => m,
            Err(result) => {
                // SAFETY: Clean up `pipeline_layout` on failure to avoid VVL leaks.
                unsafe { raw.destroy_pipeline_layout(pipeline_layout, None) };
                return Err(TextureError::Vulkan {
                    op: "vkCreateShaderModule(gpu_bcpack)",
                    result,
                });
            }
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(c"main");
        let pipe_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)];
        // SAFETY: `shader_module` and `pipeline_layout` are valid and match `main`'s interface.
        let pipeline = match unsafe {
            raw.create_compute_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
        } {
            Ok(mut pipes) => match pipes.pop() {
                Some(p) => p,
                None => {
                    // SAFETY: Clean up created handles on empty pipeline vec.
                    unsafe {
                        raw.destroy_shader_module(shader_module, None);
                        raw.destroy_pipeline_layout(pipeline_layout, None);
                    }
                    return Err(TextureError::Vulkan {
                        op: "vkCreateComputePipelines(gpu_bcpack)",
                        result: vk::Result::ERROR_UNKNOWN,
                    });
                }
            },
            Err((_, result)) => {
                // SAFETY: Clean up created handles on pipeline compile failure.
                unsafe {
                    raw.destroy_shader_module(shader_module, None);
                    raw.destroy_pipeline_layout(pipeline_layout, None);
                }
                return Err(TextureError::Vulkan {
                    op: "vkCreateComputePipelines(gpu_bcpack)",
                    result,
                });
            }
        };

        // SAFETY: `device.physical_device()` belongs to `device.instance()`.
        let props = unsafe {
            device
                .instance()
                .raw()
                .get_physical_device_properties(device.physical_device())
        };
        let max_workgroup_count_x = props.limits.max_compute_work_group_count[0].max(1);

        Ok(Self {
            device,
            shader_module,
            pipeline_layout,
            pipeline,
            max_workgroup_count_x,
        })
    }

    /// Records chunked GPU BCPack compute dispatch(es) and a `COMPUTE_SHADER -> HOST_READ`
    /// `synchronization2` memory barrier onto `cmd`, returning the number of dispatch chunks.
    ///
    /// # Safety
    /// - `cmd` must be a valid primary or secondary command buffer in the recording state on a
    ///   compute-capable queue family of the same `VulkanDevice`.
    /// - `pc.src_bda` and `pc.dst_bda` must remain valid GPU allocations until execution retires.
    pub unsafe fn record_pack(
        &self,
        cmd: vk::CommandBuffer,
        mut pc: GpuBcpackPushConstants,
    ) -> Result<u32, TextureError> {
        if self.pipeline == vk::Pipeline::null() || self.pipeline_layout == vk::PipelineLayout::null()
        {
            return Err(TextureError::InvalidLayout(
                "GpuBcpackPipeline has already been destroyed".into(),
            ));
        }
        let total_blocks = u64::from(pc.total_blocks);
        if total_blocks == 0 {
            return Ok(0);
        }

        let raw = self.device.raw();
        // SAFETY: `cmd` is recording and `self.pipeline` is valid on `raw`.
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
        }

        let max_blocks_per_chunk =
            u64::from(self.max_workgroup_count_x) * u64::from(GPU_BCPACK_WORKGROUP_SIZE_X);
        let mut offset = 0u64;
        let mut chunks = 0u32;

        while offset < total_blocks {
            let chunk_blocks = (total_blocks - offset).min(max_blocks_per_chunk) as u32;
            let groups_x = chunk_blocks.div_ceil(GPU_BCPACK_WORKGROUP_SIZE_X);
            pc.block_offset = offset as u32;
            pc.block_count = chunk_blocks;

            // SAFETY: `pc` is a 48-byte `#[repr(C)]` POD struct matching `self.pipeline_layout`.
            unsafe {
                raw.cmd_push_constants(
                    cmd,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants_as_bytes(&pc),
                );
                raw.cmd_dispatch(cmd, groups_x, 1, 1);
            }
            offset += u64::from(chunk_blocks);
            chunks += 1;
        }

        let mem_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&mem_barrier);
        // SAFETY: `cmd` is recording and `synchronization2` is enabled on `VulkanDevice`.
        unsafe {
            raw.cmd_pipeline_barrier2(cmd, &dep);
        }

        Ok(chunks)
    }

    /// Destroys owned Vulkan handles idempotently (also invoked on [`Drop`]).
    pub fn destroy(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Handles belong to `self.device` and are nulled immediately after destruction.
        unsafe {
            if self.pipeline != vk::Pipeline::null() {
                raw.destroy_pipeline(self.pipeline, None);
                self.pipeline = vk::Pipeline::null();
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                raw.destroy_pipeline_layout(self.pipeline_layout, None);
                self.pipeline_layout = vk::PipelineLayout::null();
            }
            if self.shader_module != vk::ShaderModule::null() {
                raw.destroy_shader_module(self.shader_module, None);
                self.shader_module = vk::ShaderModule::null();
            }
        }
    }
}

impl Drop for GpuBcpackPipeline {
    fn drop(&mut self) {
        self.destroy();
    }
}

struct GpuBcpackScratch {
    records_scratch: Vec<u8>,
    src_staging: Option<BdaStagingBuffer>,
    dst_staging: Option<BdaStagingBuffer>,
    cmd_pool: vk::CommandPool,
    cmd_buf: vk::CommandBuffer,
}

impl GpuBcpackScratch {
    fn new(device: &VulkanDevice) -> Result<Self, TextureError> {
        let compute_fam = device.queues().by_role(QueueRole::AsyncCompute).family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(compute_fam);
        // SAFETY: `compute_fam` is the validated `AsyncCompute` queue family index on `device`.
        let cmd_pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .vk_ctx("vkCreateCommandPool(gpu_bcpack)")?
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `cmd_pool` is valid and owned exclusively by `Self`.
        let cmd_buf = match unsafe { device.raw().allocate_command_buffers(&alloc_ci) } {
            Ok(mut bufs) => match bufs.pop() {
                Some(b) => b,
                None => {
                    // SAFETY: Clean up `cmd_pool` on empty alloc.
                    unsafe { device.raw().destroy_command_pool(cmd_pool, None) };
                    return Err(TextureError::Vulkan {
                        op: "vkAllocateCommandBuffers(gpu_bcpack)",
                        result: vk::Result::ERROR_UNKNOWN,
                    });
                }
            },
            Err(result) => {
                // SAFETY: Clean up `cmd_pool` on allocation failure.
                unsafe { device.raw().destroy_command_pool(cmd_pool, None) };
                return Err(TextureError::Vulkan {
                    op: "vkAllocateCommandBuffers(gpu_bcpack)",
                    result,
                });
            }
        };
        Ok(Self {
            records_scratch: Vec::new(),
            src_staging: None,
            dst_staging: None,
            cmd_pool,
            cmd_buf,
        })
    }

    fn ensure_src_staging(
        &mut self,
        device: &Arc<VulkanDevice>,
        min_bytes: u64,
    ) -> Result<&mut BdaStagingBuffer, TextureError> {
        let needs_alloc = self
            .src_staging
            .as_ref()
            .is_none_or(|b| b.size() < min_bytes);
        if needs_alloc {
            self.src_staging = None;
            let alloc = min_bytes.next_power_of_two().max(64 * 1024);
            let buf = BdaStagingBuffer::new_upload(
                Arc::clone(device),
                alloc,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.src_staging = Some(buf);
        }
        Ok(self.src_staging.as_mut().expect("src_staging initialized"))
    }

    fn ensure_dst_staging(
        &mut self,
        device: &Arc<VulkanDevice>,
        min_bytes: u64,
    ) -> Result<&mut BdaStagingBuffer, TextureError> {
        let needs_alloc = self
            .dst_staging
            .as_ref()
            .is_none_or(|b| b.size() < min_bytes);
        if needs_alloc {
            self.dst_staging = None;
            let alloc = min_bytes.next_power_of_two().max(64 * 1024);
            let buf = BdaStagingBuffer::new_readback(
                Arc::clone(device),
                alloc,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )?;
            self.dst_staging = Some(buf);
        }
        Ok(self.dst_staging.as_mut().expect("dst_staging initialized"))
    }

    fn trim_oversized(&mut self) {
        if self.records_scratch.capacity() > MAX_RETAINED_CPU_SCRATCH_BYTES {
            self.records_scratch.clear();
            self.records_scratch.shrink_to(MAX_RETAINED_CPU_SCRATCH_BYTES);
        }
        if self
            .src_staging
            .as_ref()
            .is_some_and(|b| b.size() > MAX_RETAINED_SRC_STAGING_BYTES)
        {
            self.src_staging = None;
        }
        if self
            .dst_staging
            .as_ref()
            .is_some_and(|b| b.size() > MAX_RETAINED_DST_STAGING_BYTES)
        {
            self.dst_staging = None;
        }
    }

    fn destroy(&mut self, device: &VulkanDevice) {
        self.src_staging = None;
        self.dst_staging = None;
        if self.cmd_pool != vk::CommandPool::null() {
            // SAFETY: No GPU work is in flight using `self.cmd_buf` when `GpuBcpackHelper` drops.
            unsafe { device.raw().destroy_command_pool(self.cmd_pool, None) };
            self.cmd_pool = vk::CommandPool::null();
            self.cmd_buf = vk::CommandBuffer::null();
        }
    }
}

/// High-level GPU Async-Compute BCPack decompressor owning [`GpuBcpackPipeline`], a reusable
/// `AsyncCompute` command buffer, and bounded reusable BDA staging buffers.
pub struct GpuBcpackHelper {
    device: Arc<VulkanDevice>,
    pipeline: GpuBcpackPipeline,
    scratch: Mutex<GpuBcpackScratch>,
    min_gpu_blocks: usize,
    gpu_dispatches: AtomicU64,
    cpu_fallbacks: AtomicU64,
    bytes_decompressed: AtomicU64,
}

impl GpuBcpackHelper {
    /// Creates a [`GpuBcpackHelper`] with [`DEFAULT_MIN_GPU_BCPACK_BLOCKS`] fallback threshold.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, TextureError> {
        Self::with_min_blocks(device, DEFAULT_MIN_GPU_BCPACK_BLOCKS)
    }

    /// Creates a [`GpuBcpackHelper`] with an explicit minimum block threshold for GPU dispatch.
    pub fn with_min_blocks(
        device: Arc<VulkanDevice>,
        min_gpu_blocks: usize,
    ) -> Result<Self, TextureError> {
        let pipeline = GpuBcpackPipeline::new(Arc::clone(&device))?;
        let scratch = GpuBcpackScratch::new(&device)?;
        Ok(Self {
            device,
            pipeline,
            scratch: Mutex::new(scratch),
            min_gpu_blocks,
            gpu_dispatches: AtomicU64::new(0),
            cpu_fallbacks: AtomicU64::new(0),
            bytes_decompressed: AtomicU64::new(0),
        })
    }

    /// Returns a snapshot of cumulative GPU BCPack dispatch metrics.
    pub fn metrics(&self) -> GpuBcpackMetrics {
        GpuBcpackMetrics {
            gpu_dispatches: self.gpu_dispatches.load(Ordering::Relaxed),
            cpu_fallbacks: self.cpu_fallbacks.load(Ordering::Relaxed),
            bytes_decompressed: self.bytes_decompressed.load(Ordering::Relaxed),
        }
    }

    /// Attempts GPU Async-Compute BCPack decompression of `src` into `dst`.
    ///
    /// Returns:
    /// - `Ok(Some(outcome))` when GPU Async-Compute decoded the full stream into `dst`.
    /// - `Ok(None)` when the request is below `min_gpu_blocks` or exceeds [`MAX_GPU_BCPACK_BLOCKS`]
    ///   (caller should fall back cleanly to CPU `bcpack`).
    /// - `Err(_)` if `bc_mode`, `dst.len()`, or the BCPack stream itself is invalid, or on a GPU
    ///   submission/wait error.
    pub fn try_decompress_gpu(
        &self,
        scheduler: &SchedulerHandle,
        bc_mode: u8,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<Option<GpuBcpackOutcome>, TextureError> {
        self.decompress_internal(scheduler, bc_mode, src, dst, false)
    }

    /// Forces GPU Async-Compute BCPack decompression even for tiny streams (`< min_gpu_blocks`),
    /// still rejecting streams exceeding [`MAX_GPU_BCPACK_BLOCKS`] or invalid inputs.
    pub fn decompress_gpu_force(
        &self,
        scheduler: &SchedulerHandle,
        bc_mode: u8,
        src: &[u8],
        dst: &mut [u8],
    ) -> Result<GpuBcpackOutcome, TextureError> {
        self.decompress_internal(scheduler, bc_mode, src, dst, true)?
            .ok_or_else(|| {
                TextureError::InvalidLayout(format!(
                    "BCPack block count exceeds GPU staging limit ({MAX_GPU_BCPACK_BLOCKS} blocks)"
                ))
            })
    }

    fn decompress_internal(
        &self,
        scheduler: &SchedulerHandle,
        bc_mode: u8,
        src: &[u8],
        dst: &mut [u8],
        ignore_min_threshold: bool,
    ) -> Result<Option<GpuBcpackOutcome>, TextureError> {
        let fmt = BcPackFormat::from_mode(bc_mode).ok_or_else(|| {
            TextureError::InvalidLayout(format!("unsupported BCPack mode {bc_mode}"))
        })?;
        let blk_bytes = fmt.block_bytes();
        if dst.is_empty() || !dst.len().is_multiple_of(blk_bytes) {
            return Err(TextureError::InvalidLayout(format!(
                "BCPack destination length {} is not a positive multiple of {blk_bytes}",
                dst.len()
            )));
        }
        let blocks = dst.len() / blk_bytes;
        if (!ignore_min_threshold && blocks < self.min_gpu_blocks) || blocks > MAX_GPU_BCPACK_BLOCKS
        {
            self.cpu_fallbacks.fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }

        let src_desc_bytes = (blocks * fmt.gpu_descriptor_bytes()) as u64;
        let dst_out_bytes = dst.len() as u64;

        let mut guard = self.scratch.lock();
        let src_bda = {
            let src_buf = guard.ensure_src_staging(&self.device, src_desc_bytes)?;
            src_buf.device_address()
        };
        let dst_bda = {
            let dst_buf = guard.ensure_dst_staging(&self.device, dst_out_bytes)?;
            dst_buf.device_address()
        };

        // Stage 1: Resolve rANS lanes + 256-block sliding-window history directly into mapped BDA
        // descriptor memory (zero extra intermediate heap allocation).
        {
            let guard_ref = &mut *guard;
            let src_buf = guard_ref.src_staging.as_mut().expect("src_staging ready");
            let word_count = (src_desc_bytes as usize) / 4;
            let raw_bytes = src_buf.as_mut_slice(src_desc_bytes as usize);
            // SAFETY: `BdaStagingBuffer` maps page-aligned `VkDeviceMemory` (alignment >= 4096 >= 4)
            // and `src_desc_bytes == word_count * 4` is within `raw_bytes.len()`.
            let out_words = unsafe {
                std::slice::from_raw_parts_mut(raw_bytes.as_mut_ptr().cast::<u32>(), word_count)
            };
            resolve_stream_to_gpu_words(
                fmt,
                src,
                blocks,
                &mut guard_ref.records_scratch,
                out_words,
            )?;
        }

        // Stage 2: Record & submit block-parallel bit-packing compute shader on `AsyncCompute`.
        let cmd = guard.cmd_buf;
        let raw = self.device.raw();
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: Previous submission using `cmd` completed before `guard` was released.
        unsafe {
            raw.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .vk_ctx("vkResetCommandBuffer(gpu_bcpack)")?;
            raw.begin_command_buffer(cmd, &begin_ci)
                .vk_ctx("vkBeginCommandBuffer(gpu_bcpack)")?;
        }

        let pc = GpuBcpackPushConstants {
            src_bda,
            dst_bda,
            src_size_bytes: src_desc_bytes,
            dst_size_bytes: dst_out_bytes,
            bc_format: u32::from(bc_mode),
            block_offset: 0,
            block_count: blocks as u32,
            total_blocks: blocks as u32,
        };
        // SAFETY: `cmd` is recording on `AsyncCompute` and both staging buffers stay alive until
        // timeline completion below.
        let dispatch_chunks = match unsafe { self.pipeline.record_pack(cmd, pc) } {
            Ok(c) => c,
            Err(err) => {
                // SAFETY: End/reset unsubmitted command buffer cleanly on error.
                let _ = unsafe { raw.end_command_buffer(cmd) };
                guard.trim_oversized();
                return Err(err);
            }
        };
        // SAFETY: Matching `begin_command_buffer` succeeded.
        unsafe {
            raw.end_command_buffer(cmd)
                .vk_ctx("vkEndCommandBuffer(gpu_bcpack)")?;
        }

        let work = SubmitWork::from_command_buffer(cmd);
        // SAFETY: `cmd` is executable on `AsyncCompute` and staging buffers remain pinned under
        // `guard` until `wait_ticket` returns `true` (or `device.wait_idle()` on timeout).
        let receipt = unsafe { scheduler.submit(QueueRole::AsyncCompute, work)? };
        let dispatch = match receipt.wait_timeout(DEFAULT_BCPACK_WAIT) {
            Ok(Some(d)) => d,
            Ok(None) => {
                let _ = self.device.wait_idle();
                guard.trim_oversized();
                return Err(TextureError::InvalidLayout(
                    "GPU Async-Compute BCPack dispatch timed out".into(),
                ));
            }
            Err(err) => {
                let _ = self.device.wait_idle();
                guard.trim_oversized();
                return Err(err.into());
            }
        };
        match scheduler.wait_ticket(dispatch.ticket, DEFAULT_BCPACK_WAIT) {
            Ok(true) => {}
            Ok(false) => {
                let _ = self.device.wait_idle();
                guard.trim_oversized();
                return Err(TextureError::InvalidLayout(
                    "GPU Async-Compute BCPack execution timed out".into(),
                ));
            }
            Err(err) => {
                let _ = self.device.wait_idle();
                guard.trim_oversized();
                return Err(err.into());
            }
        }

        // Copy packed BC blocks out of host-coherent `dst_staging`.
        {
            let dst_buf = guard.dst_staging.as_ref().expect("dst_staging ready");
            dst.copy_from_slice(dst_buf.as_slice(dst.len()));
        }
        guard.trim_oversized();

        self.gpu_dispatches.fetch_add(1, Ordering::Relaxed);
        self.bytes_decompressed
            .fetch_add(dst.len() as u64, Ordering::Relaxed);

        Ok(Some(GpuBcpackOutcome {
            format: fmt,
            blocks,
            bytes_decompressed: dst.len(),
            dispatch_chunks,
        }))
    }
}

impl Drop for GpuBcpackHelper {
    fn drop(&mut self) {
        self.scratch.get_mut().destroy(&self.device);
    }
}

#[inline]
fn push_constants_as_bytes(val: &GpuBcpackPushConstants) -> &[u8] {
    // SAFETY: `GpuBcpackPushConstants` is `#[repr(C)]` with exclusively `u64`/`u32` fields
    // explicitly packed to 48 bytes with zero uninitialized padding bytes.
    unsafe {
        std::slice::from_raw_parts(
            (val as *const GpuBcpackPushConstants)
                .cast::<c_void>()
                .cast::<u8>(),
            std::mem::size_of::<GpuBcpackPushConstants>(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_constant_layout_matches_std430() {
        assert_eq!(std::mem::size_of::<GpuBcpackPushConstants>(), 48);
        assert_eq!(std::mem::offset_of!(GpuBcpackPushConstants, src_bda), 0);
        assert_eq!(std::mem::offset_of!(GpuBcpackPushConstants, dst_bda), 8);
        assert_eq!(
            std::mem::offset_of!(GpuBcpackPushConstants, src_size_bytes),
            16
        );
        assert_eq!(
            std::mem::offset_of!(GpuBcpackPushConstants, dst_size_bytes),
            24
        );
        assert_eq!(std::mem::offset_of!(GpuBcpackPushConstants, bc_format), 32);
        assert_eq!(
            std::mem::offset_of!(GpuBcpackPushConstants, block_offset),
            36
        );
        assert_eq!(
            std::mem::offset_of!(GpuBcpackPushConstants, block_count),
            40
        );
        assert_eq!(
            std::mem::offset_of!(GpuBcpackPushConstants, total_blocks),
            44
        );
    }

    #[test]
    fn format_metadata_matches_bc_spec() {
        assert_eq!(BcPackFormat::from_mode(1), Some(BcPackFormat::Bc1));
        assert_eq!(BcPackFormat::from_mode(2), None);
        assert_eq!(BcPackFormat::from_mode(3), Some(BcPackFormat::Bc3));
        assert_eq!(BcPackFormat::from_mode(4), Some(BcPackFormat::Bc4));
        assert_eq!(BcPackFormat::from_mode(5), Some(BcPackFormat::Bc5));
        assert_eq!(BcPackFormat::from_mode(6), Some(BcPackFormat::Bc6H));
        assert_eq!(BcPackFormat::from_mode(7), Some(BcPackFormat::Bc7));
        assert_eq!(BcPackFormat::Bc1.block_bytes(), 8);
        assert_eq!(BcPackFormat::Bc4.block_bytes(), 8);
        assert_eq!(BcPackFormat::Bc3.block_bytes(), 16);
        assert_eq!(BcPackFormat::Bc5.block_bytes(), 16);
        assert_eq!(BcPackFormat::Bc6H.block_bytes(), 16);
        assert_eq!(BcPackFormat::Bc7.block_bytes(), 16);
    }
}

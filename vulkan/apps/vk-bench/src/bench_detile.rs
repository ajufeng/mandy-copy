//! Wave 4A GPU Async-Compute Detile vs CPU Detile Benchmark Suite (`detile`).
//!
//! Head-to-head comparison of `vk_textures::GpuDetilePipeline` (live Vulkan `QueueRole::AsyncCompute`
//! pure-BDA compute dispatch + timeline semaphore retire with reusable staging buffers and command
//! buffer) against CPU `vk_textures::SurfaceLayout::detile_subresource` across realistic Xbox Series
//! textures:
//! - `1024x1024` `R8G8B8A8` (4 BPP, `SW_64KB_S`, 4.0 MiB linear)
//! - `2048x2048` `R8G8B8A8` (4 BPP, `SW_64KB_D`, 16.0 MiB linear)
//! - `1024x1024` `BC7` (16 BPP `4x4`, `SW_64KB_S`, 1.0 MiB linear)
//! - `2048x2048` `BC7` (16 BPP `4x4`, `SW_64KB_D`, 4.0 MiB linear)
//!
//! Pre-verifies bit-exact GPU == CPU output before every timed GPU benchmark.

use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{QueueRole, VulkanDevice};
use vk_scheduler::{QueueScheduler, SchedulerConfig, SchedulerHandle, SubmitWork};
use vk_textures::{
    BdaStagingBuffer, GpuDetileBarrier, GpuDetileDispatch, GpuDetileParams, GpuDetilePipeline,
    GpuDetileSubresource, SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode,
};

use crate::stats::{
    BenchConfig, BenchResult, GpuContext, TargetSpec, binary_bandwidth, measure_samples,
};

pub const SUITE_DETILE: &str = "detile";

const DETILE_WAIT_TIMEOUT: Duration = Duration::from_secs(10);

struct DetileCase {
    cpu_name: &'static str,
    gpu_name: &'static str,
    label: &'static str,
    width: u32,
    height: u32,
    element_bytes: u32,
    block_dim: u32,
    swizzle: SwizzleMode,
    cpu_iters: usize,
    gpu_iters: usize,
}

const CASES: [DetileCase; 4] = [
    DetileCase {
        cpu_name: "cpu_rgba8_1024_sw64kb_s",
        gpu_name: "gpu_rgba8_1024_sw64kb_s",
        label: "1024x1024 RGBA8 Sw64KbS",
        width: 1024,
        height: 1024,
        element_bytes: 4,
        block_dim: 1,
        swizzle: SwizzleMode::Sw64KbS,
        cpu_iters: 20,
        gpu_iters: 40,
    },
    DetileCase {
        cpu_name: "cpu_rgba8_2048_sw64kb_d",
        gpu_name: "gpu_rgba8_2048_sw64kb_d",
        label: "2048x2048 RGBA8 Sw64KbD",
        width: 2048,
        height: 2048,
        element_bytes: 4,
        block_dim: 1,
        swizzle: SwizzleMode::Sw64KbD,
        cpu_iters: 10,
        gpu_iters: 30,
    },
    DetileCase {
        cpu_name: "cpu_bc7_1024_sw64kb_s",
        gpu_name: "gpu_bc7_1024_sw64kb_s",
        label: "1024x1024 BC7 Sw64KbS",
        width: 1024,
        height: 1024,
        element_bytes: 16,
        block_dim: 4,
        swizzle: SwizzleMode::Sw64KbS,
        cpu_iters: 40,
        gpu_iters: 50,
    },
    DetileCase {
        cpu_name: "cpu_bc7_2048_sw64kb_d",
        gpu_name: "gpu_bc7_2048_sw64kb_d",
        label: "2048x2048 BC7 Sw64KbD",
        width: 2048,
        height: 2048,
        element_bytes: 16,
        block_dim: 4,
        swizzle: SwizzleMode::Sw64KbD,
        cpu_iters: 20,
        gpu_iters: 40,
    },
];

/// Returns `true` if any GPU detile benchmark matches `cfg`.
pub fn needs_gpu(cfg: &BenchConfig) -> bool {
    CASES
        .iter()
        .any(|c| cfg.matches(SUITE_DETILE, c.gpu_name))
}

/// Deterministic clean-room synthetic texture payload covering every byte position uniquely.
fn make_synthetic_linear(seed: u32, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut state = seed.wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A;
    for (i, dst) in out.iter_mut().enumerate() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *dst = ((state >> 24) as u8) ^ ((i as u32).wrapping_mul(31) as u8);
    }
    out
}

/// Reusable `QueueRole::AsyncCompute` command pool and primary command buffer for steady-state
/// GPU detile timing without per-iteration pool/buffer creation overhead.
struct AsyncComputeRunner {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl AsyncComputeRunner {
    fn new(device: Arc<VulkanDevice>) -> Self {
        let family = device.queues().async_compute.family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(family);
        // SAFETY: `device` is live and `family` is the validated `AsyncCompute` queue family.
        let pool = unsafe {
            device
                .raw()
                .create_command_pool(&pool_ci, None)
                .expect("create async-compute detile command pool")
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was just created on `device`.
        let cmd = unsafe {
            device
                .raw()
                .allocate_command_buffers(&alloc_ci)
                .expect("allocate async-compute detile command buffer")[0]
        };
        Self { device, pool, cmd }
    }

    fn execute_detile(
        &self,
        scheduler: &SchedulerHandle,
        pipeline: &GpuDetilePipeline,
        dispatch: &GpuDetileDispatch,
    ) -> u64 {
        let raw = self.device.raw();
        // SAFETY: Previous ticket retired via `wait_ticket` before re-entering this helper, so
        // `self.cmd` is idle and safe to reset, record, and submit on `QueueRole::AsyncCompute`.
        unsafe {
            raw.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .expect("reset detile cmd");
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            raw.begin_command_buffer(self.cmd, &begin)
                .expect("begin detile cmd");
            pipeline
                .record_detile(self.cmd, dispatch)
                .expect("record_detile");
            raw.end_command_buffer(self.cmd).expect("end detile cmd");
        }
        let mut work = SubmitWork::from_command_buffer(self.cmd);
        work.signal_stage_mask = vk::PipelineStageFlags2::COMPUTE_SHADER;
        // SAFETY: `self.cmd` is an executable primary command buffer allocated for
        // `QueueRole::AsyncCompute`, and we wait for ticket retirement before returning.
        let receipt = unsafe {
            scheduler
                .submit(QueueRole::AsyncCompute, work)
                .expect("submit async-compute detile")
        };
        let outcome = receipt.wait().expect("detile submit receipt");
        let done = scheduler
            .wait_ticket(outcome.ticket, DETILE_WAIT_TIMEOUT)
            .expect("wait_ticket detile");
        assert!(done, "GPU async-compute detile timed out");
        outcome.ticket.value
    }
}

impl Drop for AsyncComputeRunner {
    fn drop(&mut self) {
        let _ = self.device.wait_idle();
        // SAFETY: `device.wait_idle()` completed above so no command buffer in `self.pool` is pending.
        unsafe {
            self.device.raw().destroy_command_pool(self.pool, None);
        }
    }
}

pub fn run(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    let any_case_enabled = CASES
        .iter()
        .any(|c| cfg.matches(SUITE_DETILE, c.cpu_name) || cfg.matches(SUITE_DETILE, c.gpu_name));
    if !any_case_enabled {
        return;
    }

    let any_gpu_enabled = needs_gpu(cfg);
    let gpu_state = if any_gpu_enabled {
        gpu.map(|ctx| {
            let device = Arc::clone(&ctx.device);
            let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
                .expect("spawn QueueScheduler for detile suite");
            let pipeline = GpuDetilePipeline::new(Arc::clone(&device))
                .expect("create GpuDetilePipeline");
            let runner = AsyncComputeRunner::new(Arc::clone(&device));
            (device, scheduler, pipeline, runner)
        })
    } else {
        None
    };

    for (idx, case) in CASES.iter().enumerate() {
        let run_cpu = cfg.matches(SUITE_DETILE, case.cpu_name);
        let run_gpu = cfg.matches(SUITE_DETILE, case.gpu_name);
        if !run_cpu && !run_gpu {
            continue;
        }

        if run_gpu && !run_cpu && gpu_state.is_none() {
            results.push(BenchResult::skipped(
                SUITE_DETILE,
                case.gpu_name,
                "GPU disabled (--no-gpu)",
            ));
            continue;
        }

        let layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: case.width,
            height: case.height,
            depth_or_layers: 1,
            mip_levels: 1,
            element_bytes: case.element_bytes,
            block_dim: case.block_dim,
            samples: 1,
            swizzle: case.swizzle,
        })
        .expect("SurfaceLayout::compute");

        let linear_bytes = layout.mips[0].linear_total_bytes(case.element_bytes);
        let size_mib = linear_bytes as f64 / (1024.0 * 1024.0);
        let src_linear = make_synthetic_linear((idx as u32) + 1, linear_bytes);
        let mut tiled = vec![0u8; layout.total_bytes as usize];
        layout
            .tile_subresource(&src_linear, 0, 0, &mut tiled)
            .expect("tile_subresource setup");

        // Compute CPU reference once outside timing to verify round-trip and GPU bit-exactness.
        let mut cpu_dst = vec![0u8; linear_bytes];
        layout
            .detile_subresource(&tiled, 0, 0, &mut cpu_dst)
            .expect("CPU reference detile_subresource");
        assert_eq!(
            cpu_dst, src_linear,
            "{}: CPU tile/detile round-trip mismatch",
            case.label
        );

        let mut cpu_mean_ns: Option<f64> = None;

        if run_cpu {
            let (warmup, iters) = cfg.resolve_counts(2, case.cpu_iters);
            let stats = measure_samples(warmup, iters, 1.0, || {
                let n = layout
                    .detile_subresource(black_box(&tiled), 0, 0, &mut cpu_dst)
                    .expect("CPU detile_subresource");
                let _ = black_box(&cpu_dst);
                n ^ usize::from(cpu_dst[0])
            });
            cpu_mean_ns = Some(stats.mean_ns);
            results.push(BenchResult::from_stats(
                SUITE_DETILE,
                case.cpu_name,
                stats,
                binary_bandwidth(linear_bytes, stats.mean_ns),
                TargetSpec::Info,
                format!("{} ({size_mib:.1} MiB, CPU scalar detile)", case.label),
            ));
        }

        if run_gpu {
            let Some((device, scheduler, pipeline, runner)) = gpu_state.as_ref() else {
                results.push(BenchResult::skipped(
                    SUITE_DETILE,
                    case.gpu_name,
                    "GPU disabled (--no-gpu)",
                ));
                continue;
            };

            let subresource = GpuDetileSubresource::new(0, 0);
            let req_dst =
                GpuDetileParams::required_dst_bytes(&layout, 0).expect("required_dst_bytes");
            let mut src_buf = BdaStagingBuffer::new(
                Arc::clone(device),
                tiled.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .expect("allocate GPU detile src BdaStagingBuffer");
            src_buf
                .write_bytes(&tiled)
                .expect("upload tiled surface into src BdaStagingBuffer");
            let mut dst_buf = BdaStagingBuffer::new(
                Arc::clone(device),
                req_dst,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            )
            .expect("allocate GPU detile dst BdaStagingBuffer");

            // Poison the entire destination buffer before pre-verification so any unwritten byte
            // (including 0x00 or stale recycled device memory) is caught deterministically.
            let poison = vec![0xA5u8; req_dst as usize];
            dst_buf
                .write_bytes(&poison)
                .expect("poison GPU detile dst BdaStagingBuffer");
            drop(poison);

            let params = GpuDetileParams::from_subresource(
                &layout,
                subresource,
                src_buf.device_address(),
                tiled.len() as u64,
                dst_buf.device_address(),
                dst_buf.size(),
            )
            .expect("GpuDetileParams::from_subresource");
            let dispatch = GpuDetileDispatch::with_barrier(params, GpuDetileBarrier::HostRead);
            let handle = scheduler.handle();

            // Pre-verify bit-exact GPU output against immutable `src_linear` BEFORE timing.
            let _ = runner.execute_detile(&handle, pipeline, &dispatch);
            let gpu_verify = dst_buf
                .read_bytes(linear_bytes)
                .expect("read back GPU detile output");
            assert_eq!(
                gpu_verify, src_linear,
                "{}: GPU AsyncCompute detile output diverged from reference",
                case.label
            );
            drop(gpu_verify);

            let (warmup, iters) = cfg.resolve_counts(3, case.gpu_iters);
            let stats = measure_samples(warmup, iters, 1.0, || {
                runner.execute_detile(&handle, pipeline, black_box(&dispatch))
            });

            drop(dst_buf);
            drop(src_buf);

            let speedup_note = match cpu_mean_ns {
                Some(cpu_ns) if stats.mean_ns > 0.0 => {
                    format!(", {:.2}x vs CPU", cpu_ns / stats.mean_ns)
                }
                _ => String::new(),
            };
            results.push(BenchResult::from_stats(
                SUITE_DETILE,
                case.gpu_name,
                stats,
                binary_bandwidth(linear_bytes, stats.mean_ns),
                TargetSpec::Info,
                format!(
                    "{} ({size_mib:.1} MiB, AsyncCompute BDA bit-exact{speedup_note})",
                    case.label
                ),
            ));
        }
    }

    if let Some((device, scheduler, mut pipeline, runner)) = gpu_state {
        scheduler.shutdown();
        let _ = device.wait_idle();
        drop(runner);
        pipeline.destroy();
        drop(pipeline);
    }
}

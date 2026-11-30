//! Wave 8B Benchmarks:
//! - Head-to-head CPU vs GPU Async-Compute BCPack (`BC7`, 4,096 blocks = 64 KiB output)
//! - Serial vs Parallel 3-queue (`Direct` + `AsyncCompute` + `AsyncCopy`) `LiveVulkanSubmitter`
//!   concurrent command-buffer recording throughput.

use std::hint::black_box;
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use ash::vk;
use vk_backend::QueueRole;
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, RenderTargetView, ResourceId,
};
use vk_hle_bridge::{VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel};
use vk_linux_hle::bcpack::{decode_builtin_with_scratch, encode_synthetic_stream_builtin};
use vk_pipelines::CompilePriority;
use vk_scheduler::WaitSet;

use crate::stats::{
    BenchConfig, BenchResult, TargetSpec, Throughput, binary_bandwidth, measure_samples,
};

pub const SUITE_BRIDGE: &str = "bridge";
pub const BENCH_CPU_BCPACK: &str = "cpu_bcpack_bc7_4k_blocks";
pub const BENCH_GPU_BCPACK: &str = "gpu_bcpack_bc7_4k_blocks";
pub const BENCH_SERIAL_3Q: &str = "gpu_submitter_serial_3queue";
pub const BENCH_PARALLEL_3Q: &str = "gpu_submitter_parallel_3queue";

const BCPACK_BENCH_BLOCKS: usize = 4_096;

/// Returns `true` if any GPU benchmark in Wave 8B matches `cfg`.
pub fn needs_gpu(cfg: &BenchConfig) -> bool {
    cfg.matches(SUITE_BRIDGE, BENCH_GPU_BCPACK)
        || cfg.matches(SUITE_BRIDGE, BENCH_SERIAL_3Q)
        || cfg.matches(SUITE_BRIDGE, BENCH_PARALLEL_3Q)
}

fn build_synthetic_bc7_stream(blocks: usize) -> (Vec<u8>, Vec<u8>) {
    let mut seed = 0x517C_C1B7_2722_0A95u64;
    let mut next_byte = || -> u8 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed & 0xFF) as u8
    };
    let mut valid_ctrls = Vec::new();
    for code in 0..512u16 {
        let mut probe = vec![0u8; 32];
        probe[30] = (code & 31) as u8;
        probe[31] = ((code >> 5) & 15) as u8;
        if let Ok(s) = encode_synthetic_stream_builtin(7, &[probe]) {
            let mut out = [0u8; 16];
            let mut sc = Vec::new();
            if decode_builtin_with_scratch(7, &s, &mut out, &mut sc).is_ok() {
                valid_ctrls.push(((code & 31) as u8, ((code >> 5) & 15) as u8));
                if valid_ctrls.len() >= 16 {
                    break;
                }
            }
        }
    }
    let mut records = Vec::with_capacity(blocks);
    for i in 0..blocks {
        let mut rec = vec![0u8; 32];
        for b in &mut rec {
            *b = next_byte();
        }
        rec[0] &= 0x0F;
        rec[1] &= 0x0F;
        rec[2] &= 0x0F;
        rec[3] &= 0x0F;
        for b in &mut rec[14..18] {
            *b &= 0x7F;
        }
        rec[18] &= 0x1F;
        rec[19] &= 0x1F;
        rec[20] &= 0x3F;
        rec[21] &= 0x3F;
        let (c30, c31) = valid_ctrls[i % valid_ctrls.len()];
        rec[30] = c30;
        rec[31] = c31;
        records.push(rec);
    }
    let stream = encode_synthetic_stream_builtin(7, &records).expect("encode synthetic BC7");
    let mut expected = vec![0u8; blocks * 16];
    let mut scratch = Vec::new();
    decode_builtin_with_scratch(7, &stream, &mut expected, &mut scratch)
        .expect("decode reference BC7");
    (stream, expected)
}

pub fn run_cpu_only(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_BRIDGE, BENCH_CPU_BCPACK) {
        return;
    }
    let (stream, expected) = build_synthetic_bc7_stream(BCPACK_BENCH_BLOCKS);
    let mut dst = vec![0u8; expected.len()];
    let mut scratch = Vec::new();
    let (warmup, iters) = cfg.resolve_counts(2, 20);
    let stats = measure_samples(warmup, iters, 1.0, || {
        decode_builtin_with_scratch(7, black_box(&stream), &mut dst, &mut scratch)
            .expect("CPU BC7 decode");
        black_box(dst[0])
    });
    assert_eq!(dst, expected, "CPU BC7 output mismatch");
    results.push(BenchResult::from_stats(
        SUITE_BRIDGE,
        BENCH_CPU_BCPACK,
        stats,
        binary_bandwidth(expected.len(), stats.mean_ns),
        TargetSpec::Info,
        "CPU parallel BCPack BC7 decode (4,096 blocks = 64 KiB output, reusable scratch)",
    ));
}

pub fn run_gpu(cfg: &BenchConfig, host: &VulkanRuntimeHost, results: &mut Vec<BenchResult>) {
    if cfg.matches(SUITE_BRIDGE, BENCH_GPU_BCPACK) {
        bench_gpu_bcpack(cfg, host, results);
    }
    if cfg.matches(SUITE_BRIDGE, BENCH_SERIAL_3Q) || cfg.matches(SUITE_BRIDGE, BENCH_PARALLEL_3Q) {
        bench_submitter_3queue(cfg, host, results);
    }
}

pub fn push_gpu_skipped(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    for name in [BENCH_GPU_BCPACK, BENCH_SERIAL_3Q, BENCH_PARALLEL_3Q] {
        if cfg.matches(SUITE_BRIDGE, name) {
            results.push(BenchResult::skipped(
                SUITE_BRIDGE,
                name,
                "GPU disabled (--no-gpu or unavailable)",
            ));
        }
    }
}

fn bench_gpu_bcpack(cfg: &BenchConfig, host: &VulkanRuntimeHost, results: &mut Vec<BenchResult>) {
    if !host.is_gpu_bcpack_ready() {
        results.push(BenchResult::skipped(
            SUITE_BRIDGE,
            BENCH_GPU_BCPACK,
            "GPU Async-Compute BCPack unavailable on device",
        ));
        return;
    }
    let (stream, expected) = build_synthetic_bc7_stream(BCPACK_BENCH_BLOCKS);
    let mut dst = vec![0u8; expected.len()];
    let check = host
        .decompress_bcpack_gpu(7, &stream, &mut dst)
        .expect("pre-verify GPU BC7")
        .expect("GPU BC7 must dispatch");
    assert_eq!(check.blocks, BCPACK_BENCH_BLOCKS);
    assert_eq!(dst, expected, "GPU Async-Compute BC7 diverged from CPU");

    let (warmup, iters) = cfg.resolve_counts(2, 20);
    let stats = measure_samples(warmup, iters, 1.0, || {
        let out = host
            .decompress_bcpack_gpu(7, black_box(&stream), &mut dst)
            .expect("GPU BC7 decode")
            .expect("GPU dispatch");
        black_box(out.bytes_decompressed)
    });
    results.push(BenchResult::from_stats(
        SUITE_BRIDGE,
        BENCH_GPU_BCPACK,
        stats,
        binary_bandwidth(expected.len(), stats.mean_ns),
        TargetSpec::Info,
        "GPU Async-Compute BCPack BC7 decode (4,096 blocks = 64 KiB output, bit-exact verified)",
    ));
}

fn bench_submitter_3queue(
    cfg: &BenchConfig,
    host: &VulkanRuntimeHost,
    results: &mut Vec<BenchResult>,
) {
    let sub = Arc::clone(host.submitter());
    let (cs_pso_id, _pso) = host
        .compile_online_rdna2_compute(
            "vk_bench_w8b_parallel_cs",
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile bench compute PSO");

    let rt_id = ResourceId(80_001);
    sub.create_render_target_texture(rt_id, 64, 64, vk::Format::R8G8B8A8_UNORM, 28)
        .expect("create bench RT");
    let d_src = sub
        .create_host_bda_buffer(ResourceId(80_002), 256, GpuVa(0x80_0000_0000))
        .expect("d_src");
    let d_dst = sub
        .create_host_bda_buffer(ResourceId(80_003), 256, GpuVa(0x80_0001_0000))
        .expect("d_dst");
    let c_out = sub
        .create_host_bda_buffer(ResourceId(80_004), 256, GpuVa(0x80_0002_0000))
        .expect("c_out");
    let x_src = sub
        .create_host_bda_buffer(ResourceId(80_005), 512, GpuVa(0x80_0003_0000))
        .expect("x_src");
    let x_dst = sub
        .create_host_bda_buffer(ResourceId(80_006), 512, GpuVa(0x80_0004_0000))
        .expect("x_dst");

    // Build moderately rich command lists (64 commands each) so Vulkan recording work is substantial.
    let direct_list = {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        for _ in 0..32 {
            rec.clear_render_target(
                RenderTargetView {
                    resource: rt_id,
                    base_va: GpuVa::NULL,
                    dxgi_format: 28,
                    mip_slice: 0,
                    first_array_slice: 0,
                    array_size: 1,
                },
                [0.1, 0.2, 0.3, 1.0],
                &[],
            )
            .expect("clear");
            rec.copy_buffer_region(d_dst.guest_va, d_src.guest_va, 256)
                .expect("copy");
        }
        Arc::new(rec.close().expect("close direct"))
    };
    let compute_list = {
        let mut rec = CommandRecorder::new(CommandListType::Compute);
        rec.set_compute_pipeline(cs_pso_id).expect("set pso");
        let lo = c_out.device_address as u32;
        let hi = (c_out.device_address >> 32) as u32;
        for step in 0..64u32 {
            rec.set_root_data(PipelineBindPoint::Compute, 0, &[lo, hi, 0x2000 + step])
                .expect("root");
            rec.dispatch(1, 1, 1).expect("dispatch");
        }
        Arc::new(rec.close().expect("close compute"))
    };
    let copy_list = {
        let mut rec = CommandRecorder::new(CommandListType::Copy);
        for _ in 0..64 {
            rec.copy_buffer_region(x_dst.guest_va, x_src.guest_va, 512)
                .expect("copy");
        }
        Arc::new(rec.close().expect("close copy"))
    };

    const BATCH_PER_QUEUE: usize = 8;
    let (warmup, iters) = cfg.resolve_counts(2, 16);

    if cfg.matches(SUITE_BRIDGE, BENCH_SERIAL_3Q) {
        let stats = measure_samples(warmup, iters, 1.0, || {
            for _ in 0..BATCH_PER_QUEUE {
                let _ = sub
                    .enqueue_recorded_list(
                        QueueRole::Direct,
                        Arc::clone(&direct_list),
                        WaitSet::new(),
                        &[],
                        None,
                    )
                    .expect("serial direct");
                let _ = sub
                    .enqueue_recorded_list(
                        QueueRole::AsyncCompute,
                        Arc::clone(&compute_list),
                        WaitSet::new(),
                        &[],
                        None,
                    )
                    .expect("serial compute");
                let _ = sub
                    .enqueue_recorded_list(
                        QueueRole::AsyncCopy,
                        Arc::clone(&copy_list),
                        WaitSet::new(),
                        &[],
                        None,
                    )
                    .expect("serial copy");
            }
            assert!(
                host.wait_idle(Duration::from_secs(10))
                    .expect("serial wait_idle")
            );
            BATCH_PER_QUEUE * 3
        });
        let segs_per_sec = if stats.mean_ns > 0.0 {
            ((BATCH_PER_QUEUE * 3) as f64) * 1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_BRIDGE,
            BENCH_SERIAL_3Q,
            stats,
            Throughput::OpsPerSec(segs_per_sec),
            TargetSpec::Info,
            "serial 1-thread LiveVulkanSubmitter recording (8x Direct + 8x AsyncCompute + 8x AsyncCopy, 64 cmds/list)",
        ));
    }

    if cfg.matches(SUITE_BRIDGE, BENCH_PARALLEL_3Q) {
        // Persistent 3-queue worker threads (mirroring real `QueueScheduler` queue-owner threads)
        // so timed samples measure pure concurrent recording + submission without OS thread-spawn noise.
        let total_rounds = warmup + iters;
        let start_barrier = Arc::new(Barrier::new(4));
        let done_barrier = Arc::new(Barrier::new(4));
        let stats = thread::scope(|scope| {
            let spawn_lane = |role: QueueRole, list: Arc<vk_cmd_ir::RecordedCommandList>| {
                let s = Arc::clone(&sub);
                let sb = Arc::clone(&start_barrier);
                let db = Arc::clone(&done_barrier);
                scope.spawn(move || {
                    for _ in 0..total_rounds {
                        sb.wait();
                        for _ in 0..BATCH_PER_QUEUE {
                            let _ = s
                                .enqueue_recorded_list(
                                    role,
                                    Arc::clone(&list),
                                    WaitSet::new(),
                                    &[],
                                    None,
                                )
                                .expect("parallel queue record");
                        }
                        db.wait();
                    }
                });
            };
            spawn_lane(QueueRole::Direct, Arc::clone(&direct_list));
            spawn_lane(QueueRole::AsyncCompute, Arc::clone(&compute_list));
            spawn_lane(QueueRole::AsyncCopy, Arc::clone(&copy_list));

            measure_samples(warmup, iters, 1.0, || {
                start_barrier.wait();
                done_barrier.wait();
                assert!(
                    host.wait_idle(Duration::from_secs(10))
                        .expect("parallel wait_idle")
                );
                BATCH_PER_QUEUE * 3
            })
        });
        let segs_per_sec = if stats.mean_ns > 0.0 {
            ((BATCH_PER_QUEUE * 3) as f64) * 1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_BRIDGE,
            BENCH_PARALLEL_3Q,
            stats,
            Throughput::OpsPerSec(segs_per_sec),
            TargetSpec::Info,
            "parallel 3-thread LiveVulkanSubmitter recording (8x Direct || 8x AsyncCompute || 8x AsyncCopy, 64 cmds/list)",
        ));
    }
}

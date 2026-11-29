//! Suite 1: Command Recording & Zero-Alloc Benchmarks (`vk-cmd-ir`).
//!
//! Measures:
//! - 10,000-draw synthetic complex frame recording (state binds, root constants, barriers,
//!   `OMSetSampleMaskX`, `CopyTextureRegion` with `LEONIDA_COPY_CLIP`, `WaitValue` segment splits)
//! - `CommandArena` (`BumpSlab`) reset latency after a 10k-draw workload
//! - Steady-state 0 heap allocation verification via [`AllocTracker`]

use std::hint::black_box;

use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, CommandArena, CommandListType, CommandRecorder,
    CompareOp, CopyTextureRegionDesc, DepthStencilView, DepthStencilViewFlags,
    DescriptorHeapBinding, DescriptorHeapId, DescriptorHeapKind, DescriptorHeapsBinding, GpuVa,
    IndexBufferView, IndexFormat, PipelineBindPoint, PipelineId, PrimitiveTopology,
    RenderTargetView, ResourceBarrier, ResourceId, ResourceStates, ScissorRect,
    TextureCopyLocation, TextureShape, ValueSize, VertexBufferView, Viewport, WriteValueFlags,
};

use crate::stats::{
    AllocTracker, BenchConfig, BenchResult, SampleStats, TargetSpec, TargetStatus, Throughput,
    measure_samples,
};

const SUITE: &str = "cmd-ir";
const DRAWS_PER_FRAME: usize = 10_000;

/// Records a realistic 10,000-draw complex frame exercising pipelines, dynamic state, root
/// constants, barriers, `OMSetSampleMaskX`, clipped `CopyTextureRegion`, and mid-list `WaitValue`
/// segment splits.
fn record_complex_10k_frame(rec: &mut CommandRecorder, frame_idx: u32) {
    let heaps = DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(1),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x0010_0000),
            num_descriptors: 8192,
            stride_bytes: 32,
        }),
        sampler: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(2),
            kind: DescriptorHeapKind::Sampler,
            gpu_va: GpuVa(0x0020_0000),
            num_descriptors: 256,
            stride_bytes: 16,
        }),
    };
    let viewports = [Viewport {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let scissors = [ScissorRect {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1080,
    }];
    let rtvs = [
        RenderTargetView {
            resource: ResourceId(10),
            base_va: GpuVa(0x2_0000_0000),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        },
        RenderTargetView {
            resource: ResourceId(11),
            base_va: GpuVa(0x2_0100_0000),
            dxgi_format: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        },
    ];
    let dsv = DepthStencilView {
        resource: ResourceId(12),
        base_va: GpuVa(0x2_0200_0000),
        dxgi_format: 118,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags::default(),
    };
    let vbs = [VertexBufferView {
        va: GpuVa(0x2_1000_0000),
        size_bytes: 65536,
        stride_bytes: 32,
    }];
    let ib = IndexBufferView {
        va: GpuVa(0x2_2000_0000),
        size_bytes: 32768,
        format: IndexFormat::U32,
    };
    let barriers = [
        ResourceBarrier::Transition {
            resource: ResourceId(10),
            subresource: 0,
            before: ResourceStates::COMMON,
            after: ResourceStates::RENDER_TARGET,
        },
        ResourceBarrier::EnhancedTexture {
            resource: ResourceId(11),
            first_mip: 0,
            mip_count: 1,
            first_array_slice: 0,
            array_size: 1,
            sync_before: BarrierSync(1),
            sync_after: BarrierSync(2),
            access_before: BarrierAccess(1),
            access_after: BarrierAccess(2),
            layout_before: BarrierLayout::Common,
            layout_after: BarrierLayout::RenderTarget,
        },
    ];
    let copy_desc = CopyTextureRegionDesc {
        dst: TextureCopyLocation::Subresource {
            resource: ResourceId(30),
            subresource_index: 2,
            shape: TextureShape::flat_2d(98, 128, 128, 8),
        },
        dst_origin: [0, 0, 0],
        src: TextureCopyLocation::Subresource {
            resource: ResourceId(31),
            subresource_index: 0,
            shape: TextureShape::flat_2d(3, 32, 32, 1),
        },
        src_box: None,
    };

    rec.set_descriptor_heaps(heaps).unwrap();
    rec.set_render_targets(&rtvs, Some(dsv)).unwrap();
    rec.set_viewports(&viewports).unwrap();
    rec.set_scissors(&scissors).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList)
        .unwrap();
    rec.set_vertex_buffers(0, &vbs).unwrap();
    rec.set_index_buffer(ib).unwrap();

    for d in 0..DRAWS_PER_FRAME {
        if d % 50 == 0 {
            let pso_id = PipelineId(100 + ((d / 50) as u64 % 32));
            rec.set_graphics_pipeline(pso_id).unwrap();
        }
        if d % 100 == 0 {
            // Alternate full quad vs checkerboard OMSetSampleMaskX sample mask.
            let mask64 = if (d / 100) % 2 == 0 {
                u64::MAX
            } else {
                (1u64 << 0) | (1u64 << 48)
            };
            rec.set_sample_mask_raw(mask64).unwrap();
        }
        if d % 250 == 0 {
            rec.resource_barriers(&barriers).unwrap();
        }
        if d % 500 == 0 {
            let _ = rec.copy_texture_region_clipped(copy_desc).unwrap();
        }
        if d > 0 && d % 2500 == 0 {
            // Mid-list WriteValue + WaitValue -> triggers Segment split + state snapshot!
            let val = u64::from(frame_idx) * 16 + (d as u64);
            rec.write_value(
                GpuVa(0x2_6000_0000),
                val,
                ValueSize::U64,
                WriteValueFlags::Immediate,
            )
            .unwrap();
            rec.wait_value(
                GpuVa(0x2_6000_0000),
                val,
                u64::MAX,
                CompareOp::Ge,
                ValueSize::U64,
            )
            .unwrap();
        }
        rec.set_root_data(
            PipelineBindPoint::Graphics,
            0,
            &[frame_idx, d as u32, 0x3F80_0000, 1],
        )
        .unwrap();
        if d % 2 == 0 {
            rec.draw_indexed(36, 1, 0, 0, 0).unwrap();
        } else {
            rec.draw(12, 1, 0, 0).unwrap();
        }
    }
}

pub fn run(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    // 1. 10,000-draw complex frame recording + steady-state zero-alloc check.
    if cfg.matches(SUITE, "record_10k_draws") {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        // Warm up slab high-water mark and Arc pool before measurement.
        record_complex_10k_frame(&mut rec, 0);
        let warm = rec.close().unwrap();
        let cmd_count = warm.commands().len();
        let seg_count = warm.segments().len();
        drop(warm);
        rec.reset().unwrap();

        let (warmup, iters) = cfg.resolve_counts(3, 30);
        let mut frame_no = 1u32;
        let stats = measure_samples(warmup, iters, 1.0, || {
            frame_no = frame_no.wrapping_add(1);
            record_complex_10k_frame(&mut rec, frame_no);
            let snap = rec.close().unwrap();
            let n = snap.commands().len();
            drop(snap);
            rec.reset().unwrap();
            n
        });

        let ns_per_draw = stats.mean_ns / (DRAWS_PER_FRAME as f64);
        let draws_per_sec = if stats.mean_ns > 0.0 {
            (DRAWS_PER_FRAME as f64) * 1e9 / stats.mean_ns
        } else {
            0.0
        };

        // Dedicated steady-state 0-heap-alloc verification across a complete 10k-draw cycle.
        let alloc_counts = {
            let tracker = AllocTracker::start();
            record_complex_10k_frame(&mut rec, 999);
            let snap = rec.close().unwrap();
            black_box(snap.commands().len());
            drop(snap);
            rec.reset().unwrap();
            tracker.counts()
        };

        let status = if alloc_counts.is_zero() {
            TargetStatus::Pass
        } else {
            TargetStatus::Warn
        };
        results.push(BenchResult::from_stats(
            SUITE,
            "record_10k_draws",
            stats,
            Throughput::DrawsPerSec(draws_per_sec),
            TargetSpec::Explicit {
                label: "0 steady-state allocs".to_owned(),
                status,
            },
            format!(
                "{ns_per_draw:.1} ns/draw, {cmd_count} cmds, {seg_count} segs, {} heap allocs",
                alloc_counts.allocs + alloc_counts.reallocs
            ),
        ));
    }

    // 2. BumpSlab (`CommandArena::reset`) latency after a 10k-draw payload fill.
    if cfg.matches(SUITE, "bump_slab_reset") {
        let mut arena = CommandArena::new();
        let root_payload = [1u32, 2, 3, 4];
        let fill_arena = |a: &mut CommandArena| {
            for _ in 0..DRAWS_PER_FRAME {
                let _ = black_box(a.push_slice(&root_payload));
            }
        };
        // Warm up slab capacity.
        fill_arena(&mut arena);
        let arena_stats = arena.stats();
        arena.reset();

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        for _ in 0..warmup {
            fill_arena(&mut arena);
            arena.reset();
            black_box(arena.epoch());
        }
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            fill_arena(&mut arena);
            let t0 = std::time::Instant::now();
            arena.reset();
            let epoch = black_box(arena.epoch());
            let ns = t0.elapsed().as_nanos() as f64;
            let _ = epoch;
            samples.push(ns);
        }
        let stats = SampleStats::from_samples(samples, 1.0);
        let ops_per_sec = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE,
            "bump_slab_reset",
            stats,
            Throughput::OpsPerSec(ops_per_sec),
            TargetSpec::max_p50_ns(500.0),
            format!(
                "{} retained slabs ({} KiB)",
                arena_stats.slab_count,
                arena_stats.capacity_bytes / 1024
            ),
        ));
    }

    // 3. Dedicated 10-cycle steady-state zero-alloc stress verification.
    if cfg.matches(SUITE, "zero_alloc_10_cycles") {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        record_complex_10k_frame(&mut rec, 0);
        let warm = rec.close().unwrap();
        drop(warm);
        rec.reset().unwrap();

        let cycles = match cfg.iters_override {
            Some(n) => n.max(1),
            None if cfg.quick => 3,
            None => 10,
        };
        let mut samples = Vec::with_capacity(cycles);
        let counts = {
            let tracker = AllocTracker::start();
            for c in 0..cycles {
                let t0 = std::time::Instant::now();
                record_complex_10k_frame(&mut rec, 100 + c as u32);
                let snap = rec.close().unwrap();
                let n = black_box(snap.commands().len());
                drop(snap);
                rec.reset().unwrap();
                let elapsed = t0.elapsed().as_nanos() as f64;
                let _ = n;
                samples.push(elapsed);
            }
            tracker.counts()
        };
        let stats = SampleStats::from_samples(samples, 1.0);
        let status = if counts.is_zero() {
            TargetStatus::Pass
        } else {
            TargetStatus::Warn
        };
        results.push(BenchResult::from_stats(
            SUITE,
            "zero_alloc_10_cycles",
            stats,
            Throughput::DrawsPerSec(if stats.mean_ns > 0.0 {
                (DRAWS_PER_FRAME as f64) * 1e9 / stats.mean_ns
            } else {
                0.0
            }),
            TargetSpec::Explicit {
                label: "0 allocs / 0 B".to_owned(),
                status,
            },
            format!(
                "allocs={}, reallocs={}, bytes={}",
                counts.allocs, counts.reallocs, counts.bytes
            ),
        ));
    }
}

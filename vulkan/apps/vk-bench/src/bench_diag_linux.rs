//! Wave 3 CPU Benchmark Suites: Diagnostics (`vk-diag`) and Native Linux Win64 Execution
//! (`vk-linux-loader` + `vk-linux-hle`).
//!
//! - `diag/api_ring_push`: Lock-free seqlock `ApiTraceRing::push` throughput (`< 50 ns` + 0
//!   steady-state heap allocations verified via per-thread `AllocTracker`).
//! - `diag/telemetry_record_and_snapshot`: `TelemetryRecorder::record_frame_time_us` +
//!   256-sample rolling percentile `snapshot()` latency (`< 2.0 us`).
//! - `diag/frame_capture_roundtrip_bisect`: 500-draw `capture_command_list` -> `to_bytes` ->
//!   `from_bytes` (BLAKE3 verified) -> `slice_draw_range` bisect latency (`MiB/s`).
//! - `linux-native/pe32_parse_and_map_relocate`: Pure-Rust `PeImage::parse` + Linux x86-64 W^X
//!   `MappedPeModule::load` with forced `DIR64` relocation (`munmap` drop outside timing;
//!   portable `PeImage::parse` on non-Linux targets).
//! - `linux-native/win64_guest_iat_qpc_roundtrip`: Live zero-Wine native Linux x86-64 guest
//!   Win64 PE32+ entry-point invocation calling imported `kernelbase!QueryPerformanceCounter`
//!   via IAT under `ScopedGuestGs` (`FSGSBASE`).
//! - `linux-native/xmem_memfd_alias_roundtrip`: `XMemAllocatePhysicalPages` + two-VA 64 KiB
//!   `memfd_create` aliasing via `XMemMapPhysicalPages` (cross-VA write/read check) +
//!   `XMemUnmapPhysicalPages` + `XMemFreePhysicalPages`.

use std::hint::black_box;
use std::ptr;

use vk_backend::QueueRole;
use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, CommandListType, CommandRecorder,
    DescriptorHeapBinding, DescriptorHeapId, DescriptorHeapKind, DescriptorHeapsBinding, GpuVa,
    PipelineBindPoint, PipelineId, PrimitiveTopology, RecordedCommandList, RenderTargetView,
    ResourceBarrier, ResourceId, ResourceStates, ScissorRect, Viewport,
};
use vk_diag::{
    ApiEventKind, ApiTraceRing, FrameCapture, TelemetryRecorder, capture_command_list,
    slice_draw_range,
};
use vk_linux_hle::{
    HleHostState, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, TRUE, xmem,
};
use vk_linux_loader::{BuiltPe, PeImage, SyntheticPeBuilder};
use vk_os_pal::PAGE_GRANULARITY;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_hle::LinuxHleResolver;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use vk_linux_loader::{GuestThreadContext, MapOptions, MappedPeModule, active_gs_mechanism};

use crate::stats::{
    AllocTracker, BenchConfig, BenchResult, TargetSpec, TargetStatus, Throughput, measure_samples,
};

const SUITE_DIAG: &str = "diag";
const SUITE_LINUX_NATIVE: &str = "linux-native";

const API_RING_BATCH: usize = 1_024;
const CAPTURE_DRAWS: usize = 500;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const GUEST_QPC_BATCH: usize = 64;

// ============================================================================
// Suite: `diag` (`vk-diag` — CPU)
// ============================================================================

fn bench_diag_api_ring_push(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_DIAG, "api_ring_push") {
        return;
    }

    let ring = ApiTraceRing::new();
    // Warm the ring across all slots once before measuring steady-state zero-alloc behavior.
    for i in 0..ring.capacity() as u64 {
        let _ = ring.push(
            ApiEventKind::ExecuteCommandLists,
            Some(QueueRole::Direct),
            i,
            [i, 1],
        );
    }

    // Verify strictly 0 steady-state heap allocations on the current thread via TLS `AllocTracker`.
    let tracker = AllocTracker::start();
    let mut check_seq = 0u64;
    for i in 0..API_RING_BATCH as u64 {
        check_seq = ring.push(
            ApiEventKind::ExecuteCommandLists,
            Some(QueueRole::Direct),
            black_box(i),
            [i, 0x42],
        );
    }
    let steady_allocs = tracker.counts();
    drop(tracker);
    assert!(check_seq >= API_RING_BATCH as u64);

    let (warmup, iters) = cfg.resolve_counts(5, 200);
    let mut cursor = 0u64;
    let stats = measure_samples(warmup, iters, API_RING_BATCH as f64, || {
        let mut last = 0u64;
        for _ in 0..API_RING_BATCH {
            cursor = cursor.wrapping_add(1);
            last = ring.push(
                ApiEventKind::ExecuteCommandLists,
                Some(QueueRole::Direct),
                black_box(cursor),
                [cursor, 1],
            );
        }
        last
    });

    let ops = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    let target = if steady_allocs.is_zero() {
        TargetSpec::MaxP50Ns {
            label: "< 50 ns & 0 allocs".to_owned(),
            limit_ns: 50.0,
        }
    } else {
        TargetSpec::Explicit {
            label: "< 50 ns & 0 allocs".to_owned(),
            status: TargetStatus::Warn,
        }
    };
    results.push(BenchResult::from_stats(
        SUITE_DIAG,
        "api_ring_push",
        stats,
        Throughput::OpsPerSec(ops),
        target,
        format!(
            "seqlock {}-slot ring, batch={API_RING_BATCH}, steady_allocs={} ({}B)",
            ring.capacity(),
            steady_allocs.allocs + steady_allocs.reallocs,
            steady_allocs.bytes
        ),
    ));
}

fn bench_diag_telemetry_record_and_snapshot(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_DIAG, "telemetry_record_and_snapshot") {
        return;
    }

    let recorder = TelemetryRecorder::new();
    let window = recorder.frame_window_capacity();
    // Pre-fill all 256 rolling frame-time slots so `snapshot()` sorts a full steady-state window.
    for i in 0..window as u64 {
        recorder.record_frame_time_us(15_800 + ((i.wrapping_mul(37)) & 0x3FF));
        recorder.inc_frames_presented();
        recorder.inc_submits(4);
        recorder.inc_draws(500);
        recorder.inc_pso_hits(12);
    }

    let (warmup, iters) = cfg.resolve_counts(5, 200);
    let mut frame_idx = 0u64;
    let stats = measure_samples(warmup, iters, 1.0, || {
        frame_idx = frame_idx.wrapping_add(1);
        let sample_us = 15_500 + ((frame_idx.wrapping_mul(53)) & 0x3FF);
        recorder.record_frame_time_us(black_box(sample_us));
        recorder.snapshot()
    });

    let snap = recorder.snapshot();
    assert_eq!(snap.frame_times.sample_count as usize, window);

    let ops = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_DIAG,
        "telemetry_record_and_snapshot",
        stats,
        Throughput::OpsPerSec(ops),
        TargetSpec::MaxP50Ns {
            label: "< 2.0 us".to_owned(),
            limit_ns: 2_000.0,
        },
        format!(
            "{window}-slot rolling window (p50={}us p99={}us)",
            snap.frame_times.p50_us, snap.frame_times.p99_us
        ),
    ));
}

fn build_500_draw_recorded_list() -> RecordedCommandList {
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    let heaps = DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(1),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x0010_0000),
            num_descriptors: 4096,
            stride_bytes: 32,
        }),
        sampler: None,
    };
    let rtv = [RenderTargetView {
        resource: ResourceId(10),
        base_va: GpuVa(0x2_0000_0000),
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    }];
    let vp = [Viewport {
        x: 0.0,
        y: 0.0,
        width: 1920.0,
        height: 1080.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }];
    let sc = [ScissorRect {
        left: 0,
        top: 0,
        right: 1920,
        bottom: 1080,
    }];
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

    rec.set_descriptor_heaps(heaps).unwrap();
    rec.set_render_targets(&rtv, None).unwrap();
    rec.set_viewports(&vp).unwrap();
    rec.set_scissors(&sc).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList)
        .unwrap();

    for d in 0..CAPTURE_DRAWS {
        if d % 25 == 0 {
            rec.set_graphics_pipeline(PipelineId(100 + ((d / 25) as u64 % 16)))
                .unwrap();
        }
        if d % 50 == 0 {
            rec.resource_barriers(&barriers).unwrap();
        }
        let root_consts = [d as u32, (d as u32).wrapping_mul(3), 0x3F80_0000, 1];
        rec.set_root_data(PipelineBindPoint::Graphics, 0, &root_consts)
            .unwrap();
        rec.draw(3, 1, (d as u32) * 3, 0).unwrap();
    }

    let arc = rec.close().expect("close 500-draw command list");
    drop(rec);
    std::sync::Arc::try_unwrap(arc).expect("unique RecordedCommandList")
}

fn bench_diag_frame_capture_roundtrip_bisect(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_DIAG, "frame_capture_roundtrip_bisect") {
        return;
    }

    let recorded = build_500_draw_recorded_list();
    let half_hi = (CAPTURE_DRAWS as u32 / 2) - 1;

    // Dry-run validation outside timing to record exact wire size and verify bisect invariants.
    let dry_cap = capture_command_list(&recorded);
    let dry_wire = dry_cap.to_bytes().expect("encode dry capture");
    let wire_bytes = dry_wire.len();
    let dry_dec = FrameCapture::from_bytes(&dry_wire).expect("decode dry capture");
    assert_eq!(dry_dec.draw_dispatch_count(), CAPTURE_DRAWS as u32);
    let dry_sliced = slice_draw_range(&dry_dec, 0..=half_hi).expect("dry slice_draw_range");
    assert_eq!(dry_sliced.draw_dispatch_count(), half_hi + 1);
    drop((dry_cap, dry_wire, dry_dec, dry_sliced));

    let (warmup, iters) = cfg.resolve_counts(3, 40);
    let stats = measure_samples(warmup, iters, 1.0, || {
        let cap = capture_command_list(black_box(&recorded));
        let wire = cap.to_bytes().expect("encode FrameCapture");
        let decoded = FrameCapture::from_bytes(&wire).expect("decode + BLAKE3 verify FrameCapture");
        let sliced = slice_draw_range(&decoded, 0..=half_hi).expect("slice_draw_range bisect");
        // Return all owned outputs so drops occur strictly after `start.elapsed()`.
        (cap, wire, decoded, sliced)
    });

    let mib_s = if stats.mean_ns > 0.0 {
        (wire_bytes as f64 / (1024.0 * 1024.0)) / (stats.mean_ns * 1e-9)
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_DIAG,
        "frame_capture_roundtrip_bisect",
        stats,
        Throughput::MiBPerSec(mib_s),
        TargetSpec::Info,
        format!(
            "{CAPTURE_DRAWS} draws -> LVKC {:.1} KiB (BLAKE3 roundtrip + slice 0..={half_hi})",
            wire_bytes as f64 / 1024.0
        ),
    ));
}

// ============================================================================
// Suite: `linux-native` (`vk-linux-loader` + `vk-linux-hle` — CPU)
// ============================================================================

/// Builds a clean-room synthetic x86-64 PE32+ executable with `.reloc` `DIR64` pointers,
/// imports from `kernelbase.dll` and `xmem.dll`, and a Win64 entry point that verifies
/// `gs:[0x30]` (live guest TEB) and calls imported `kernelbase!QueryPerformanceCounter` via IAT.
fn build_synthetic_qpc_pe() -> BuiltPe {
    const MAGIC_A: u64 = 0x1122_3344_5566_7788;
    const MAGIC_B: u64 = 0x99AA_BBCC_DDEE_FF01;

    let mut builder = SyntheticPeBuilder::new();
    builder
        .add_import("kernelbase.dll", "QueryPerformanceCounter")
        .add_import("kernelbase.dll", "GetLastError")
        .add_import("xmem.dll", "XMemAlloc")
        .add_import("xmem.dll", "XMemFree");

    builder.add_rodata("magic_a", 8, &MAGIC_A.to_le_bytes());
    builder.add_rodata("magic_b", 8, &MAGIC_B.to_le_bytes());

    // Register multiple DIR64 base relocations in `.data` referencing `.rdata` targets.
    let initial = builder.plan_layout();
    let rva_a = initial.rodata_rvas["magic_a"];
    let rva_b = initial.rodata_rvas["magic_b"];
    let _ = builder.add_relocated_data_ptr("reloc_ptr_a", rva_a);
    let _ = builder.add_relocated_data_ptr("reloc_ptr_b", rva_b);

    let plan = builder.plan_layout();
    let qpc_iat_rva = plan.iat_rvas[&(
        "kernelbase.dll".to_owned(),
        "QueryPerformanceCounter".to_owned(),
    )];

    // Assemble clean-room Win64 x86-64 entry point (`extern "win64" fn(usize, u32, usize) -> i32`).
    let text_rva = plan.text_rva;
    let mut code: Vec<u8> = Vec::with_capacity(96);

    // sub rsp, 0x38 (16-byte stack align + 32B Win64 shadow space + 8B local LARGE_INTEGER at [rsp+0x20])
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x38]);

    // Verify guest TEB self-pointer at gs:[0x30] is non-null:
    // mov rax, gs:[0x30]; test rax, rax; jz fail
    code.extend_from_slice(&[0x65, 0x48, 0x8B, 0x04, 0x25, 0x30, 0x00, 0x00, 0x00]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let jz_fail_1 = code.len() - 4;

    // lea rcx, [rsp+0x20]
    code.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x20]);
    // call qword ptr [rip + disp32]  (kernelbase!QueryPerformanceCounter via IAT)
    code.extend_from_slice(&[0xFF, 0x15]);
    let next_rip = text_rva + code.len() as u32 + 4;
    let iat_disp = (i64::from(qpc_iat_rva) - i64::from(next_rip)) as i32;
    code.extend_from_slice(&iat_disp.to_le_bytes());

    // test eax, eax; jz fail
    code.extend_from_slice(&[0x85, 0xC0]);
    code.extend_from_slice(&[0x0F, 0x84, 0, 0, 0, 0]);
    let jz_fail_2 = code.len() - 4;

    // mov rax, qword ptr [rsp+0x20]; test rax, rax; jle fail
    code.extend_from_slice(&[0x48, 0x8B, 0x44, 0x24, 0x20]);
    code.extend_from_slice(&[0x48, 0x85, 0xC0]);
    code.extend_from_slice(&[0x0F, 0x8E, 0, 0, 0, 0]);
    let jle_fail_3 = code.len() - 4;

    // Return positive non-zero QPC low-31 bits: and eax, 0x7FFF_FFFF; or eax, 1; add rsp, 0x38; ret
    code.extend_from_slice(&[0x25, 0xFF, 0xFF, 0xFF, 0x7F]);
    code.extend_from_slice(&[0x83, 0xC8, 0x01]);
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x38, 0xC3]);

    // fail: xor eax, eax; add rsp, 0x38; ret
    let fail_off = code.len() as isize;
    code.extend_from_slice(&[0x31, 0xC0, 0x48, 0x83, 0xC4, 0x38, 0xC3]);

    for patch_off in [jz_fail_1, jz_fail_2, jle_fail_3] {
        let disp = (fail_off - (patch_off as isize + 4)) as i32;
        code[patch_off..patch_off + 4].copy_from_slice(&disp.to_le_bytes());
    }

    builder.set_text(code, 0);
    builder.build()
}

fn bench_linux_pe32_parse_and_map_relocate(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_LINUX_NATIVE, "pe32_parse_and_map_relocate") {
        return;
    }

    let built = build_synthetic_qpc_pe();
    let img_bytes = built.bytes.len();
    let pe_check = PeImage::parse(&built.bytes).expect("synthetic PE32+ must parse");
    assert_eq!(pe_check.imports.len(), 2);

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let resolver = LinuxHleResolver::new();
        let opts = MapOptions {
            force_relocate: true,
            ..MapOptions::default()
        };
        let dry = MappedPeModule::load(&built.bytes, &resolver, opts)
            .expect("native Linux x86-64 PE32+ map + DIR64 reloc");
        assert!(dry.is_relocated(), "force_relocate must relocate PE image");
        let mapped_kib = dry.mapped_len() / 1024;
        drop(dry);

        let (warmup, iters) = cfg.resolve_counts(5, 100);
        // `measure_samples` drops the returned `MappedPeModule` (`munmap`) strictly after `start.elapsed()`.
        let stats = measure_samples(warmup, iters, 1.0, || {
            MappedPeModule::load(black_box(&built.bytes), &resolver, opts)
                .expect("MappedPeModule::load")
        });

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_LINUX_NATIVE,
            "pe32_parse_and_map_relocate",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!(
                "PeImage::parse + mmap + DIR64 reloc + IAT + W^X mprotect (munmap outside timing; {}B file, {mapped_kib} KiB mapped)",
                img_bytes
            ),
        ));
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_samples(warmup, iters, 1.0, || {
            PeImage::parse(black_box(&built.bytes)).expect("PeImage::parse")
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_LINUX_NATIVE,
            "pe32_parse_and_map_relocate",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!(
                "portable PeImage::parse only ({img_bytes}B image; native W^X mmap/reloc is Linux x86-64 only)"
            ),
        ));
    }
}

fn bench_linux_win64_guest_iat_qpc_roundtrip(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_LINUX_NATIVE, "win64_guest_iat_qpc_roundtrip") {
        return;
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let built = build_synthetic_qpc_pe();
        let resolver = LinuxHleResolver::new();
        let module = MappedPeModule::load(
            &built.bytes,
            &resolver,
            MapOptions {
                force_relocate: true,
                ..MapOptions::default()
            },
        )
        .expect("map synthetic Win64 PE32+ for guest QPC bench");
        assert!(module.is_relocated());

        let host = HleHostState::new();
        let _guard = host.activate();
        let mut thread_ctx = GuestThreadContext::new(
            module.mapped_base() as u64,
            u64::from(std::process::id()),
            1,
            module.tls_template(),
            module.tls_zero_fill(),
        );

        // Dry run verifying gs:[0x30] + IAT QueryPerformanceCounter returns > 0.
        // SAFETY: `module` was assembled in-process from our verified Win64 instruction sequence
        // and mapped with strict W^X protections; `thread_ctx` owns a pinned `GuestTeb`.
        let dry_rc = unsafe { module.call_entry_point(thread_ctx.teb_mut(), 1) }
            .expect("native Win64 guest entry point");
        assert!(
            dry_rc > 0,
            "guest gs:[0x30] + IAT QPC must succeed (got {dry_rc})"
        );

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_samples(warmup, iters, GUEST_QPC_BATCH as f64, || {
            let mut acc = 0i32;
            for _ in 0..GUEST_QPC_BATCH {
                // SAFETY: Same verified W^X guest entry point and pinned `GuestTeb` as dry run.
                let rc = unsafe { module.call_entry_point(thread_ctx.teb_mut(), 1) }
                    .expect("call_entry_point");
                acc ^= rc;
            }
            acc
        });

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_LINUX_NATIVE,
            "win64_guest_iat_qpc_roundtrip",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!(
                "zero-Wine Win64 PE32+ -> gs:[0x30] + IAT kernelbase!QPC ({:?}, batch={GUEST_QPC_BATCH})",
                active_gs_mechanism()
            ),
        ));
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    {
        results.push(BenchResult::skipped(
            SUITE_LINUX_NATIVE,
            "win64_guest_iat_qpc_roundtrip",
            "requires Linux x86-64 native Win64 guest execution",
        ));
    }
}

fn bench_linux_xmem_memfd_alias_roundtrip(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_LINUX_NATIVE, "xmem_memfd_alias_roundtrip") {
        return;
    }

    let host = HleHostState::new();
    let _guard = host.activate();

    // Reserve two disjoint 64 KiB guest VA placeholders once outside timing; `XMemUnmapPhysicalPages`
    // restores each slot back to a `NoAccess` placeholder so both VAs are reused cleanly per iteration.
    // SAFETY: Reserving two disjoint 64 KiB-aligned placeholders owned by `host`.
    let va1 = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
    // SAFETY: Reserving second disjoint 64 KiB-aligned placeholder owned by `host`.
    let va2 = unsafe { xmem::XMemVirtualAlloc(ptr::null_mut(), PAGE_GRANULARITY, MEM_RESERVE, PAGE_NOACCESS) };
    assert!(!va1.is_null() && !va2.is_null() && va1 != va2);

    let (warmup, iters) = cfg.resolve_counts(3, 80);
    let mut seq = 0u64;
    let stats = measure_samples(warmup, iters, 1.0, || {
        seq = seq.wrapping_add(1);
        let sentinel = 0xDEAD_BEEF_0000_0000u64 ^ black_box(seq);
        let mut page_ids = [0u64; 1];

        // SAFETY: `page_ids` has capacity for 1 `u64`, and `va1`/`va2` are live 64 KiB placeholders
        // owned by `host`. Mapping the same physical page RW at `va1` and RO at `va2` provides
        // kernel-coherent aliasing across the 64 KiB `memfd_create` backing.
        unsafe {
            assert_eq!(xmem::XMemAllocatePhysicalPages(1, page_ids.as_mut_ptr()), TRUE);
            assert_eq!(
                xmem::XMemMapPhysicalPages(va1, 1, page_ids.as_ptr(), PAGE_READWRITE),
                TRUE
            );
            assert_eq!(
                xmem::XMemMapPhysicalPages(va2, 1, page_ids.as_ptr(), PAGE_READONLY),
                TRUE
            );

            let p1 = va1.cast::<u64>();
            let p2 = va2.cast::<u64>();
            p1.write_volatile(sentinel);
            let read_back = p2.read_volatile();
            assert_eq!(read_back, sentinel, "cross-VA alias read must match write");

            assert_eq!(xmem::XMemUnmapPhysicalPages(va1, 1), TRUE);
            assert_eq!(xmem::XMemUnmapPhysicalPages(va2, 1), TRUE);
            assert_eq!(xmem::XMemFreePhysicalPages(1, page_ids.as_ptr()), TRUE);
            read_back
        }
    });

    let ops = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    let backing = if cfg!(target_os = "linux") {
        "memfd"
    } else {
        "section"
    };
    results.push(BenchResult::from_stats(
        SUITE_LINUX_NATIVE,
        "xmem_memfd_alias_roundtrip",
        stats,
        Throughput::OpsPerSec(ops),
        TargetSpec::Info,
        format!(
            "XMemAllocPhys + 2-VA {} KiB {backing} alias RW/RO cross-check + unmap + free",
            PAGE_GRANULARITY / 1024
        ),
    ));
}

pub fn run(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    bench_diag_api_ring_push(cfg, results);
    bench_diag_telemetry_record_and_snapshot(cfg, results);
    bench_diag_frame_capture_roundtrip_bisect(cfg, results);
    bench_linux_pe32_parse_and_map_relocate(cfg, results);
    bench_linux_win64_guest_iat_qpc_roundtrip(cfg, results);
    bench_linux_xmem_memfd_alias_roundtrip(cfg, results);
}

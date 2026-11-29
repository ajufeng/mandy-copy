//! Suite 5: Scheduler & Pipelines CPU/GPU Benchmarks (`vk-scheduler`, `vk-pipelines`).
//!
//! Measures:
//! - `vk-scheduler`: L0-to-queue-owner handoff (us & submits/sec), Console Fence Slot 12 CPU
//!   signal/rewind (ns), and Queue B latency under an actively blocked Queue A `SubmitGate`.
//! - `vk-pipelines`: O(1) `PipelineCompilerPool` hot lookup (ns), cold monolithic vs GPL 4-part
//!   fast-link vs warm per-pipeline disk cache (`VkPipelineCreationFeedback` hit rate) on live GPU.

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::Duration;

use ash::vk;
use vk_backend::{BindlessConfig, PipelineLayoutMode, QueueRole, UnifiedPipelineLayout};
use vk_pipelines::{
    AdaptiveCompileGate, BlobAPsoState, CompileGateConfig, CompilerPoolConfig, GraphicsPsoDesc,
    LargeModuleGate, LargeModuleGateConfig, LookupResult, MonotonicClock, PipelineBuildMode,
    PipelineCompilerPool, PipelineKey, PipelineLibrary, PipelineLibraryConfig, ShaderStageInput,
};
use vk_rdna_decode::blob_a::STATE_A_TAG;
use vk_scheduler::{
    FenceId, FenceRegistry, QueueScheduler, SchedulerConfig, SubmitGate, SubmitGateGuard,
    SubmitWork,
};
use vk_spv_emit::emit_module;
use vk_spv_ir::{
    AddressingModel, BuiltIn, ExecutionMode, IrBuilder, MemoryAccess, MemoryModel, ShaderStage,
    SpecKeyDigest, StorageClass, VarDecorations,
};

use crate::stats::{
    BenchConfig, BenchResult, GpuContext, TargetSpec, TargetStatus, Throughput, measure_samples,
};

const SUITE_SCHED: &str = "scheduler";
const SUITE_PIPE: &str = "pipelines";

/// Deterministic latch `SubmitGate` that holds Queue A's physical owner thread while Queue B
/// submissions are timed, guaranteeing zero timing flakiness.
struct BenchLatchGate {
    target_tid: Mutex<Option<ThreadId>>,
    state: Mutex<(bool, bool)>, // (entered, released)
    cv: Condvar,
}

impl BenchLatchGate {
    fn new() -> Self {
        Self {
            target_tid: Mutex::new(None),
            state: Mutex::new((false, false)),
            cv: Condvar::new(),
        }
    }

    fn set_target(&self, tid: ThreadId) {
        *self.target_tid.lock().unwrap() = Some(tid);
    }

    fn wait_entered(&self, timeout: Duration) -> bool {
        let mut guard = self.state.lock().unwrap();
        if guard.0 {
            return true;
        }
        let (g, _) = self.cv.wait_timeout(guard, timeout).unwrap();
        guard = g;
        guard.0
    }

    fn release(&self) {
        let mut guard = self.state.lock().unwrap();
        guard.1 = true;
        self.cv.notify_all();
    }
}

impl SubmitGate for BenchLatchGate {
    fn enter_submit(&self) -> SubmitGateGuard<'_> {
        let is_target = *self.target_tid.lock().unwrap() == Some(thread::current().id());
        if is_target {
            let mut guard = self.state.lock().unwrap();
            if !guard.1 {
                guard.0 = true;
                self.cv.notify_all();
                while !guard.1 {
                    guard = self.cv.wait(guard).unwrap();
                }
            }
        }
        SubmitGateGuard::noop()
    }
}

fn bench_scheduler(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    // 1. L0-to-queue-owner handoff latency (us) & submits/sec.
    if cfg.matches(SUITE_SCHED, "l0_handoff_submits") {
        let sched = QueueScheduler::spawn_mock(SchedulerConfig {
            max_frames: 64,
            mock_auto_retire: true,
            ..SchedulerConfig::default()
        })
        .expect("spawn mock QueueScheduler");
        let handle = sched.handle();

        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, 1.0, || {
            // SAFETY: Mock scheduler carries zero raw Vulkan handles.
            let receipt = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }
                .expect("submit mock work");
            let out = receipt
                .wait_timeout(Duration::from_secs(2))
                .expect("receipt wait")
                .expect("dispatch outcome");
            out.ticket.value
        });

        sched.shutdown();

        let submits_per_sec = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_SCHED,
            "l0_handoff_submits",
            stats,
            Throughput::SubmitsPerSec(submits_per_sec),
            TargetSpec::max_p50_us(100.0),
            "L0 actor -> bounded depth-2 handoff -> owner round-trip",
        ));
    }

    // 2. Console Fence Slot 12 CPU signal + virtual rewind latency (ns).
    if cfg.matches(SUITE_SCHED, "fence_slot12_signal_rewind") {
        const BATCH: usize = 256;
        let registry = FenceRegistry::new();
        let fid = FenceId(12);
        let word = registry.register(fid, 0);

        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let mut seq = 1u64;
        let stats = measure_samples(warmup, iters, (BATCH * 2) as f64, || {
            let mut acc = 0u64;
            for _ in 0..BATCH {
                seq = seq.wrapping_add(10);
                registry.store(fid, seq);
                acc = acc.wrapping_add(word.load(Ordering::Acquire));
                // Virtual CPU rewind (strictly smaller value without monotonic clamping).
                registry.store(fid, seq.wrapping_sub(5));
                acc = acc.wrapping_add(word.load(Ordering::Acquire));
            }
            acc
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_SCHED,
            "fence_slot12_signal_rewind",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::max_p50_ns(100.0),
            "FenceRegistry::store (signal+rewind) + AtomicU64 load",
        ));
    }

    // 3. Queue B latency while Queue A is actively blocked inside a SubmitGate.
    if cfg.matches(SUITE_SCHED, "queue_b_under_blocked_queue_a") {
        let gate = Arc::new(BenchLatchGate::new());
        let sched_cfg = SchedulerConfig {
            max_frames: 64,
            mock_auto_retire: true,
            ..SchedulerConfig::default()
        }
        .with_submit_gate(gate.clone());
        let sched = QueueScheduler::spawn_mock(sched_cfg).expect("spawn gated scheduler");
        let handle = sched.handle();

        let direct_tid = handle
            .queue_owner_thread_id(QueueRole::Direct)
            .expect("Direct owner thread");
        let compute_tid = handle
            .queue_owner_thread_id(QueueRole::AsyncCompute)
            .expect("AsyncCompute owner thread");
        assert_ne!(direct_tid, compute_tid, "distinct physical queue owners required");
        gate.set_target(direct_tid);

        // Block Queue A (`Direct`) inside `SubmitGate`.
        // SAFETY: Mock scheduler carries zero raw Vulkan handles.
        let r_a = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }.expect("submit A");
        assert!(
            gate.wait_entered(Duration::from_secs(2)),
            "Queue A owner must enter SubmitGate"
        );

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_samples(warmup, iters, 1.0, || {
            // SAFETY: Mock scheduler carries zero raw Vulkan handles.
            let r_b = unsafe { handle.submit(QueueRole::AsyncCompute, SubmitWork::new()) }
                .expect("submit Queue B");
            let out = r_b
                .wait_timeout(Duration::from_millis(500))
                .expect("Queue B receipt")
                .expect("Queue B must complete while Queue A is blocked");
            out.ticket.value
        });

        // Confirm Queue A was STILL held throughout the entire Queue B benchmark!
        let still_blocked = r_a.try_recv().expect("poll A").is_none();
        gate.release();
        let _ = r_a.wait_timeout(Duration::from_secs(2)).expect("drain A");
        sched.shutdown();

        let submits_per_sec = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        let status = if still_blocked && stats.p50_ns < 500_000.0 {
            TargetStatus::Pass
        } else {
            TargetStatus::Warn
        };
        results.push(BenchResult::from_stats(
            SUITE_SCHED,
            "queue_b_under_blocked_queue_a",
            stats,
            Throughput::SubmitsPerSec(submits_per_sec),
            TargetSpec::Explicit {
                label: "unblocked < 500 us".to_owned(),
                status,
            },
            format!("Queue A held in SubmitGate={still_blocked}"),
        ));
    }
}

fn unique_temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("vk_bench_{tag}_{}_{id}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn make_vertex_spv(tag: f32) -> Vec<u32> {
    let mut b = IrBuilder::new(ShaderStage::Vertex, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);
    let (_, pos_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            builtin: Some(BuiltIn::Position),
            ..Default::default()
        },
        Some("gl_Position"),
    );
    let z = b.const_f32(tag);
    let zero = b.const_f32(0.0);
    let one = b.const_f32(1.0);
    let pos = b.composite_construct(vec4_ty, &[zero, zero, z, one]);
    b.store(pos_var, pos, MemoryAccess::NONE);
    b.ret();
    emit_module(&b.finish()).expect("emit bench vertex SPIR-V")
}

fn make_fragment_spv(r: f32, g: f32) -> Vec<u32> {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);
    let (_, out_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            location: Some(0),
            ..Default::default()
        },
        Some("out_color"),
    );
    let c0 = b.const_f32(r);
    let c1 = b.const_f32(g);
    let c2 = b.const_f32(0.25);
    let c3 = b.const_f32(1.0);
    let col = b.composite_construct(vec4_ty, &[c0, c1, c2, c3]);
    b.store(out_var, col, MemoryAccess::NONE);
    b.ret();
    emit_module(&b.finish()).expect("emit bench fragment SPIR-V")
}

fn make_graphics_desc(vs: Vec<u32>, fs: Vec<u32>, blob_a_mask: u32, salt: u8) -> GraphicsPsoDesc {
    let mut raw_blob = vec![0u8; 380];
    raw_blob[0..4].copy_from_slice(&STATE_A_TAG.to_le_bytes());
    raw_blob[0x78..0x7C].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
    raw_blob[0x7C..0x80].copy_from_slice(&0x00CC_0010u32.to_le_bytes());
    raw_blob[0xCC..0xD0].copy_from_slice(&blob_a_mask.to_le_bytes());
    let blob_a = BlobAPsoState::from_raw_blob_a(&raw_blob).expect("decode blob A");

    let mut desc = GraphicsPsoDesc {
        vertex_shader: Some(ShaderStageInput::new(
            vs,
            SpecKeyDigest::from_bytes([salt; 32]),
            false,
        )),
        fragment_shader: Some(ShaderStageInput::new(
            fs,
            SpecKeyDigest::from_bytes([salt.wrapping_add(1); 32]),
            false,
        )),
        ..GraphicsPsoDesc::default()
    };
    desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    desc.rendering.depth_format = vk::Format::D32_SFLOAT;
    desc.rendering.read_only_dsv = true;
    desc.apply_blob_a(&blob_a);
    desc
}

fn bench_pipelines_cpu(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    // O(1) `PipelineCompilerPool` hot lookup latency (ns).
    if !cfg.matches(SUITE_PIPE, "pool_hot_lookup") {
        return;
    }
    let compile_gate = Arc::new(AdaptiveCompileGate::<MonotonicClock>::new(
        CompileGateConfig::default(),
    ));
    let large_gate = Arc::new(LargeModuleGate::new(LargeModuleGateConfig::default()));
    let pool = PipelineCompilerPool::<u64, MonotonicClock>::new(
        CompilerPoolConfig {
            worker_count: 1,
            ..CompilerPoolConfig::default()
        },
        compile_gate,
        large_gate,
    )
    .expect("create PipelineCompilerPool");

    const KEY_COUNT: usize = 512;
    let mut keys: Vec<PipelineKey> = Vec::with_capacity(KEY_COUNT);
    for i in 0..KEY_COUNT {
        let mut k = [0u8; 32];
        k[0..8].copy_from_slice(&(i as u64).to_le_bytes());
        k[8..16].copy_from_slice(&0xDEAD_BEEF_CAFE_0000u64.to_le_bytes());
        pool.upsert_ready(k, (i as u64) + 1);
        keys.push(k);
    }

    let (warmup, iters) = cfg.resolve_counts(10, 500);
    let stats = measure_samples(warmup, iters, KEY_COUNT as f64, || {
        let mut acc = 0u64;
        for k in &keys {
            if let Some(LookupResult::Ready(v)) = pool.lookup(black_box(k)) {
                acc = acc.wrapping_add(v);
            }
        }
        acc
    });
    pool.shutdown();

    let ops = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_PIPE,
        "pool_hot_lookup",
        stats,
        Throughput::OpsPerSec(ops),
        TargetSpec::max_p50_ns(100.0),
        "O(1) RwLock FxHashMap hit across 512 PSO keys",
    ));
}

fn bench_pipelines_gpu(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    let want_mono = cfg.matches(SUITE_PIPE, "gpu_cold_monolithic");
    let want_gpl = cfg.matches(SUITE_PIPE, "gpu_gpl_4part_fast_link");
    let want_warm = cfg.matches(SUITE_PIPE, "gpu_warm_disk_cache");
    if !want_mono && !want_gpl && !want_warm {
        return;
    }

    let Some(gpu) = gpu else {
        for (want, name) in [
            (want_mono, "gpu_cold_monolithic"),
            (want_gpl, "gpu_gpl_4part_fast_link"),
            (want_warm, "gpu_warm_disk_cache"),
        ] {
            if want {
                results.push(BenchResult::skipped(SUITE_PIPE, name, "GPU disabled (--no-gpu)"));
            }
        }
        return;
    };

    let device = Arc::clone(&gpu.device);
    let bindless = BindlessConfig::from_capabilities(device.caps());
    let layout = Arc::new(
        UnifiedPipelineLayout::new(Arc::clone(&device), bindless, PipelineLayoutMode::Auto)
            .expect("create UnifiedPipelineLayout"),
    );

    let variant_count = match cfg.iters_override {
        Some(n) => n.max(1),
        None if cfg.quick => 4,
        None => 8,
    };
    let descs: Vec<GraphicsPsoDesc> = if want_mono || want_warm {
        (0..variant_count)
            .map(|i| {
                let vs = make_vertex_spv((i as f32) * 0.01);
                let fs = make_fragment_spv(0.1 + (i as f32) * 0.05, 0.2 + (i as f32) * 0.03);
                make_graphics_desc(vs, fs, 0x0F, ((i * 2) & 0xFF) as u8 + 1)
            })
            .collect()
    } else {
        Vec::new()
    };

    // Only create temp cache directory when cold monolithic or warm disk-cache runs are requested.
    let cache_dir = if want_mono || want_warm {
        Some(unique_temp_dir("pipe_cache"))
    } else {
        None
    };

    // 1. Cold monolithic graphics PSO compile latency (ms) + populate per-pipeline disk cache.
    if want_mono || want_warm {
        let lib = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: cache_dir.clone(),
                enable_gpl_fast_link: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("create cold PipelineLibrary");

        let mut idx = 0usize;
        let stats = measure_samples(0, descs.len(), 1.0, || {
            let d = &descs[idx];
            idx += 1;
            let pso = lib.compile_graphics_sync(black_box(d)).expect("cold monolithic PSO");
            let mode = pso.build_mode();
            drop(pso);
            mode
        });
        drop(lib);

        if want_mono {
            let ops = if stats.mean_ns > 0.0 {
                1e9 / stats.mean_ns
            } else {
                0.0
            };
            results.push(BenchResult::from_stats(
                SUITE_PIPE,
                "gpu_cold_monolithic",
                stats,
                Throughput::OpsPerSec(ops),
                TargetSpec::Info,
                format!("{} unique graphics PSOs (cold empty disk cache)", descs.len()),
            ));
        }
    }

    // 2. GPL 4-part fast-link graphics PSO latency (ms).
    if want_gpl {
        let lib = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                enable_gpl_fast_link: true,
                enable_background_lto_upgrade: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("create GPL PipelineLibrary");

        let vs = make_vertex_spv(0.5);
        let fs = make_fragment_spv(0.8, 0.4);
        // Pre-warm shared VertexInput, PreRasterization, and FragmentShader libraries once!
        let seed_desc = make_graphics_desc(vs.clone(), fs.clone(), 0x0F, 99);
        let seed_pso = lib.compile_graphics_sync(&seed_desc).expect("seed GPL PSO");
        let gpl_active = lib.is_gpl_fast_link_active();
        drop(seed_pso);

        // Pre-build distinct FragmentOutput variants outside the timed loop so only linking is timed!
        let link_count = match cfg.iters_override {
            Some(n) => n.max(1),
            None if cfg.quick => 4,
            None => 14,
        };
        let color_formats = [
            vk::Format::R8G8B8A8_UNORM,
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::R8G8B8A8_SRGB,
        ];
        let gpl_descs: Vec<GraphicsPsoDesc> = (0..link_count)
            .map(|i| {
                let mask = ((i % 14) as u32) + 1; // 0x01..=0x0E (distinct from seed 0x0F)
                let fmt = color_formats[(i / 14) % color_formats.len()];
                let mut d = make_graphics_desc(vs.clone(), fs.clone(), mask, 99);
                d.rendering.color_formats[0] = fmt;
                if (i / (14 * color_formats.len())) % 2 == 1
                    && let Some(att) = d.blend_attachments.first_mut()
                {
                    att.blend_enable = !att.blend_enable;
                }
                d
            })
            .collect();

        let mut idx = 0usize;
        let mut all_fast_link = true;
        let mut last_mode = PipelineBuildMode::Monolithic;
        let stats = measure_samples(0, gpl_descs.len(), 1.0, || {
            let d = &gpl_descs[idx];
            idx += 1;
            let pso = lib.compile_graphics_sync(black_box(d)).expect("GPL link PSO");
            let mode = pso.build_mode();
            last_mode = mode;
            if mode != PipelineBuildMode::GplFastLink {
                all_fast_link = false;
            }
            drop(pso);
            mode
        });
        let gpl_stats = lib.stats().gpl;
        drop(lib);

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        let status = if !gpl_active || all_fast_link {
            TargetStatus::Pass
        } else {
            TargetStatus::Warn
        };
        results.push(BenchResult::from_stats(
            SUITE_PIPE,
            "gpu_gpl_4part_fast_link",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Explicit {
                label: "GPL fast-link".to_owned(),
                status,
            },
            format!(
                "gpl_active={gpl_active}, all_fast_link={all_fast_link}, mode={last_mode:?}, reused VI={} PreRast={} FS={} FO={}",
                gpl_stats.vertex_input_parts,
                gpl_stats.pre_raster_parts,
                gpl_stats.fragment_shader_parts,
                gpl_stats.fragment_output_parts
            ),
        ));
    }

    // 3. Warm per-pipeline disk cache reload + `VkPipelineCreationFeedback` hit rate.
    if want_warm {
        let lib = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: cache_dir.clone(),
                enable_gpl_fast_link: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("create warm PipelineLibrary");

        let mut idx = 0usize;
        let mut hits = 0usize;
        let stats = measure_samples(0, descs.len(), 1.0, || {
            let d = &descs[idx];
            idx += 1;
            let pso = lib.compile_graphics_sync(black_box(d)).expect("warm cached PSO");
            if pso.feedback().cache_hit {
                hits += 1;
            }
            let hit = pso.feedback().cache_hit;
            drop(pso);
            hit
        });
        let snap = lib.telemetry().snapshot();
        drop(lib);

        let hit_pct = if descs.is_empty() {
            0.0
        } else {
            (hits as f64) * 100.0 / (descs.len() as f64)
        };
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        let status = if hits > 0 {
            TargetStatus::Pass
        } else {
            TargetStatus::Warn
        };
        results.push(BenchResult::from_stats(
            SUITE_PIPE,
            "gpu_warm_disk_cache",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Explicit {
                label: "cache feedback hit".to_owned(),
                status,
            },
            format!(
                "hit_rate={hit_pct:.0}% ({hits}/{}), loaded={} KiB",
                descs.len(),
                snap.disk_bytes_loaded / 1024
            ),
        ));
    }

    drop(layout);
    if let Some(dir) = cache_dir {
        let _ = fs::remove_dir_all(&dir);
    }
}

pub fn run(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    bench_scheduler(cfg, results);
    bench_pipelines_cpu(cfg, results);
    bench_pipelines_gpu(cfg, gpu, results);
}

//! Pure Layer 1 deterministic unit tests for `vk-pipelines` (no GPU required).
//!
//! Covers:
//! - Calibrated per-kind `AdaptiveCompileGate` (fairness, bounded waits 15s/2.5s/60s,
//!   per-kind verdicts, held-probe re-arm, unrelated-stall rejection) using `FakeClock`.
//! - `LargeModuleGate` host-RAM concurrency cap, progress guarantee, and foreground demand scope.
//! - `PipelineCompilerPool` worker count/stack size, O(1) dedup, priority ordering, and
//!   `catch_unwind` panic isolation.
//! - Crash-safe per-pipeline disk cache, journal append/truncated-tail recovery/compaction,
//!   and `VkPipelineCreationFeedback`-strict telemetry.
//! - `ShaderArtifactManifest` validation, `OfflineSpirvProvider`, and `OnlineRustSpirvProvider`
//!   (real RDNA2 compile + `ValidatedDigestTable` gate + verifier-error offline fallback).
//! - `BlobAPsoState` `effective_mask` decoding, `PsoSideEffects::is_cosmetic_stub_safe()`,
//!   capability-gated `dynamic_states_for_caps()`, and `OMSetSampleMaskX` twin patching.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Duration;

use ash::vk;
use vk_backend::{DeviceCapabilities, DeviceIdentity, DeviceTier, PNextChainPlan};
use vk_pipelines::{
    AdaptiveCompileGate, BlobAPsoState, CURRENT_MANIFEST_VERSION, ColorBlendAttachment,
    CompileCreateInfo, CompileGateConfig, CompileGateMode, CompilePriority, CompilerPoolConfig,
    DigestGatePolicy, FakeClock, GateVerdict, GraphicsPsoDesc, JournalEntry, LargeModuleGate,
    LargeModuleGateConfig, LookupResult, ManifestCompatibility, OfflineShaderIndex,
    OfflineSpirvProvider, OnlineRustSpirvProvider, PipelineCacheKey, PipelineCacheStore,
    PipelineCacheTelemetry, PipelineCompilerPool, PipelineCreationFeedbackInfo, PipelineError,
    PipelineKind, PsoSideEffects, SampleMaskSource, SampleMaskTwinCache, ShaderArtifactManifest,
    ShaderOrigin, ShaderProvider, ShaderRequest, ShaderStageInput, ShaderStageKind,
    ValidatedDigestTable, WORKER_STACK_SIZE_BYTES, WaveMode, default_worker_count,
    dynamic_states_for_caps, is_integer_vk_format, patch_fragment_sample_mask, quad_pixels,
    validate_graphics_pso_desc,
};
use vk_rdna_decode::blob_a::{BlendRegisters, DepthRasterRegisters, STATE_A_TAG, effective_cb_target_mask};
use vk_spv_emit::constants::{cap, exec_mode, op};
use vk_spv_emit::{emit_module, verify_spirv_words};
use vk_spv_ir::{
    AddressingModel, COMPILER_ABI_VERSION, ExecutionMode, InstFlags, IrBuilder, MemoryAccess,
    MemoryModel, PsoSpecParams, SelectionControl, ShaderStage, SpecKeyDigest, StorageClass,
    StructMember, TargetCaps, VarDecorations, WaveSize,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "vk_pipelines_unit_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Builds a minimal valid SPIR-V 1.5 fragment shader (optionally with `EarlyFragmentTests` or
/// `PostDepthCoverage`).
fn make_fragment_spv(early_depth: bool, post_depth_coverage: bool) -> Vec<u32> {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);
    if early_depth {
        b.add_execution_mode(ExecutionMode::EarlyFragmentTests);
    }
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
    let one = b.const_f32(1.0);
    let zero = b.const_f32(0.0);
    let col = b.composite_construct(vec4_ty, &[one, zero, zero, one]);
    b.store(out_var, col, MemoryAccess::NONE);
    b.ret();
    let module = b.finish();
    let mut words = emit_module(&module).expect("emit fragment spv");

    if post_depth_coverage {
        // Inject OpCapability SampleMaskPostDepthCoverage (4447) + OpExecutionMode PostDepthCoverage (4446).
        let mut entry_id = 0u32;
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xFFFF) as u16;
            if opc == op::ENTRY_POINT {
                entry_id = words[i + 2];
                break;
            }
            i += wc;
        }
        assert_ne!(entry_id, 0);
        // Find insertion point after ExecutionMode instructions.
        let mut insert_em = 5usize;
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let opc = (words[pos] & 0xFFFF) as u16;
            if matches!(
                opc,
                op::CAPABILITY
                    | op::EXTENSION
                    | op::EXT_INST_IMPORT
                    | op::MEMORY_MODEL
                    | op::ENTRY_POINT
                    | op::EXECUTION_MODE
            ) {
                insert_em = pos + wc;
            }
            pos += wc;
        }
        let em_inst = [(3u32 << 16) | (op::EXECUTION_MODE as u32), entry_id, 4446];
        words.splice(insert_em..insert_em, em_inst);
        let cap_inst = [
            (2u32 << 16) | (op::CAPABILITY as u32),
            cap::SAMPLE_MASK_POST_DEPTH_COVERAGE,
        ];
        words.splice(5..5, cap_inst);
    }

    words
}

/// Real RDNA2 machine code: `v_mov_b32_e32 v0, 1; s_endpgm` (8 bytes, Wave32/Wave64 valid).
fn minimal_rdna2_compute_bytes() -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x7E00_0281u32.to_le_bytes()); // v_mov_b32_e32 v0, 1
    bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
    bytes
}

#[test]
fn adaptive_compile_gate_fairness_and_bounded_waits_fake_clock() {
    let clock = Arc::new(FakeClock::new(1_000));
    let cfg = CompileGateConfig {
        mode: CompileGateMode::Adaptive,
        max_create_wait_ms: 15_000,
        window_ms: 10_000,
        window_budget_ms: 2_500,
        max_holding_create_ms: 60_000,
        ..CompileGateConfig::default()
    };
    let gate = Arc::new(AdaptiveCompileGate::with_clock(cfg, Arc::clone(&clock)));

    // 1. Fairness: an active submit causes an incoming compile to yield until submit drops.
    let sub_guard = gate.enter_submit(true);
    let compile_entered = Arc::new(AtomicUsize::new(0));
    let g_c = Arc::clone(&gate);
    let ce = Arc::clone(&compile_entered);
    let t_compile = thread::spawn(move || {
        let _cg = g_c.enter_compile(CompileCreateInfo::new(
            PipelineKind::Compute,
            "fair-test",
            4096,
        ));
        ce.store(1, Ordering::SeqCst);
    });
    thread::sleep(Duration::from_millis(15));
    assert_eq!(
        compile_entered.load(Ordering::SeqCst),
        0,
        "incoming compile must yield while queue-owner submit is active"
    );
    drop(sub_guard);
    t_compile.join().expect("compile thread join");
    assert_eq!(compile_entered.load(Ordering::SeqCst), 1);

    // 2. Rolling window probe budget (2,500 ms in 10 s) frees pending submit instantly with FakeClock!
    let c_guard = gate.enter_compile(CompileCreateInfo::new(
        PipelineKind::Compute,
        "long-compute",
        8192,
    ));
    let g_s = Arc::clone(&gate);
    let t_sub = thread::spawn(move || {
        let sg = g_s.enter_submit(true);
        assert!(sg.went_ahead(), "submit should go ahead at 2,500 ms probe budget");
        assert_eq!(sg.waited_ms(), 2_500);
        // Simulate quick concurrent probe (< 250 ms) while create is still in driver.
        g_s.clock().advance_ms(10);
        drop(sg);
    });
    while gate.waiting_submits() == 0 {
        thread::yield_now();
    }
    clock.advance_ms(2_500);
    gate.notify_clock_advanced();
    t_sub.join().expect("submit 1 join");
    assert_eq!(
        gate.verdict(PipelineKind::Compute),
        GateVerdict::Pending,
        "single quick probe must not disarm yet"
    );

    // Second quick probe >= 1,000 ms later while compute create is STILL in driver disarms Compute ONLY.
    clock.advance_ms(1_100);
    {
        let sg2 = gate.enter_submit(true);
        assert_eq!(sg2.waited_ms(), 0, "overdue create must not block again");
        clock.advance_ms(8);
    }
    assert_eq!(
        gate.verdict(PipelineKind::Compute),
        GateVerdict::DriverDoesNotHold
    );
    assert_eq!(
        gate.verdict(PipelineKind::GraphicsOrMesh),
        GateVerdict::Pending,
        "compute verdict must remain strictly independent of graphics/mesh verdict"
    );
    drop(c_guard);

    // 3. Non-probe submit (e.g., present/semaphore wait) ignores probe budget and hits 15,000 ms max_create_wait.
    let gfx_guard = gate.enter_compile(CompileCreateInfo::new(
        PipelineKind::GraphicsOrMesh,
        "slow-gfx",
        16384,
    ));
    let g_s2 = Arc::clone(&gate);
    let t_sub2 = thread::spawn(move || {
        let sg = g_s2.enter_submit(false);
        assert!(sg.went_ahead());
        assert_eq!(sg.waited_ms(), 15_000);
    });
    while gate.waiting_submits() == 0 {
        thread::yield_now();
    }
    clock.advance_ms(3_000);
    gate.notify_clock_advanced();
    thread::sleep(Duration::from_millis(5));
    assert_eq!(
        gate.waiting_submits(),
        1,
        "non-probe submit must NOT release at 2,500 ms probe budget"
    );
    clock.advance_ms(12_000);
    gate.notify_clock_advanced();
    t_sub2.join().expect("non-probe submit join");
    drop(gfx_guard);

    // 4. Held probe re-arms a previously disarmed kind and subsequent submit honors 60,000 ms held limit!
    let c_hold = gate.enter_compile(CompileCreateInfo::new(
        PipelineKind::Compute,
        "rearm-compute",
        4096,
    ));
    let sg_held = gate.enter_submit(true);
    clock.advance_ms(2_200);
    drop(c_hold); // create leaves just before submit returns
    clock.advance_ms(100); // within 500 ms held_return_ms window
    drop(sg_held);
    assert_eq!(
        gate.verdict(PipelineKind::Compute),
        GateVerdict::DriverHolds,
        "held submit returning right after create leaves must re-arm Compute kind"
    );
    assert!(gate.stats().rearmed[PipelineKind::Compute.index()]);

    // Confirm DriverHolds kind waits up to max_holding_create_ms = 60,000 ms!
    let c_hold2 = gate.enter_compile(CompileCreateInfo::new(
        PipelineKind::Compute,
        "long-holding-compute",
        4096,
    ));
    let g_s3 = Arc::clone(&gate);
    let t_sub3 = thread::spawn(move || {
        let sg = g_s3.enter_submit(true);
        assert!(sg.went_ahead());
        assert_eq!(sg.waited_ms(), 60_000);
    });
    while gate.waiting_submits() == 0 {
        thread::yield_now();
    }
    clock.advance_ms(15_000);
    gate.notify_clock_advanced();
    thread::sleep(Duration::from_millis(5));
    assert_eq!(
        gate.waiting_submits(),
        1,
        "DriverHolds kind must NOT release at 15,000 ms plain limit"
    );
    clock.advance_ms(45_000);
    gate.notify_clock_advanced();
    t_sub3.join().expect("held-limit submit join");
    drop(c_hold2);
}

#[test]
fn large_module_gate_caps_concurrency_and_guarantees_progress() {
    // 1 MiB SPIR-V -> 512 MiB estimated RAM. Budget = 1,024 MiB -> at most 2 concurrent!
    let gate = Arc::new(LargeModuleGate::new(LargeModuleGateConfig {
        threshold_bytes: 256 * 1024,
        ram_budget_bytes: Some(1024 * 1024 * 1024),
        max_inflight: 4,
    }));

    // Small module bypasses gate without touching inflight.
    {
        let _small = gate.enter(64 * 1024, CompilePriority::Foreground);
        assert_eq!(gate.stats().inflight, 0);
    }

    // 4 threads concurrently compile 1 MiB modules; at most 2 may run simultaneously.
    let active = Arc::new(AtomicUsize::new(0));
    let max_active = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for _ in 0..4 {
        let g = Arc::clone(&gate);
        let act = Arc::clone(&active);
        let max_a = Arc::clone(&max_active);
        let bar = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            bar.wait();
            let _t = g.enter(1024 * 1024, CompilePriority::Foreground);
            let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
            max_a.fetch_max(cur, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(20));
            act.fetch_sub(1, Ordering::SeqCst);
        }));
    }
    for h in handles {
        h.join().expect("large gate worker");
    }
    assert!(
        max_active.load(Ordering::SeqCst) <= 2,
        "concurrency exceeded RAM budget: observed {}",
        max_active.load(Ordering::SeqCst)
    );
    assert_eq!(gate.stats().inflight, 0);
    assert_eq!(gate.stats().total_admitted, 4);

    // Oversized single module (estimate > entire budget) must still make progress alone!
    {
        let _giant = gate.enter(8 * 1024 * 1024, CompilePriority::Foreground);
        assert_eq!(gate.stats().inflight, 1);
    }
    assert_eq!(gate.stats().inflight, 0);
}

#[test]
fn compiler_pool_priority_stack_size_dedup_and_panic_isolation() {
    assert!((2..=8).contains(&default_worker_count()));
    assert_eq!(WORKER_STACK_SIZE_BYTES, 8 * 1024 * 1024);

    let gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
        mode: CompileGateMode::Off,
        ..CompileGateConfig::default()
    }));
    let large = Arc::new(LargeModuleGate::new(LargeModuleGateConfig::default()));
    let pool: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 1,
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        gate,
        large,
    )
    .expect("create pool");

    // 1. Panic in a worker task is caught by catch_unwind and never hangs or poisons callers!
    let k_panic = [1u8; 32];
    let res = pool.lookup_or_enqueue(
        k_panic,
        PipelineKind::Compute,
        "panic-job",
        1024,
        CompilePriority::Foreground,
        || panic!("simulated driver panic"),
    );
    let ticket = match res {
        LookupResult::Pending(t) => t,
        other => panic!("expected Pending, got {other:?}"),
    };
    let err = ticket.wait().expect_err("panicking job must return Err");
    assert!(matches!(err, PipelineError::WorkerPanicked(ref m) if m.contains("simulated driver panic")));
    assert_eq!(pool.stats().panics_caught, 1);
    assert!(matches!(pool.lookup(&k_panic), Some(LookupResult::Failed(_))));

    // 2. Subsequent normal job succeeds cleanly and deduplicates concurrent lookups!
    let k_ok = [2u8; 32];
    let ran = Arc::new(AtomicUsize::new(0));
    let ran_c = Arc::clone(&ran);
    let r1 = pool.lookup_or_enqueue(
        k_ok,
        PipelineKind::GraphicsOrMesh,
        "ok-job",
        2048,
        CompilePriority::Foreground,
        move || {
            ran_c.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(10));
            Ok(42u32)
        },
    );
    let r2 = pool.lookup_or_enqueue(
        k_ok,
        PipelineKind::GraphicsOrMesh,
        "dup-job",
        2048,
        CompilePriority::Prewarm,
        || Ok(999u32),
    );
    let v1 = match r1 {
        LookupResult::Pending(t) => t.wait().expect("ok job"),
        LookupResult::Ready(v) => v,
        LookupResult::Failed(e) => panic!("unexpected failure: {e}"),
    };
    let v2 = match r2 {
        LookupResult::Pending(t) => t.wait().expect("dup job"),
        LookupResult::Ready(v) => v,
        LookupResult::Failed(e) => panic!("unexpected failure: {e}"),
    };
    assert_eq!(v1, 42);
    assert_eq!(v2, 42);
    assert_eq!(ran.load(Ordering::SeqCst), 1, "dedup must run build_fn once");
    assert!(matches!(pool.lookup(&k_ok), Some(LookupResult::Ready(42))));
}

#[test]
fn cache_store_atomic_persistence_crash_safe_journal_and_strict_feedback_telemetry() {
    let root = unique_temp_dir("cache_journal");
    let telemetry = Arc::new(PipelineCacheTelemetry::new());
    let dev_id_a = [0xAA; 32];
    let dev_id_b = [0xBB; 32];

    let store_a = PipelineCacheStore::open(&root, dev_id_a, Arc::clone(&telemetry)).expect("open a");
    let store_b = PipelineCacheStore::open(&root, dev_id_b, Arc::clone(&telemetry)).expect("open b");
    assert_ne!(store_a.namespace_dir(), store_b.namespace_dir());

    let key = PipelineCacheKey::compute(
        dev_id_a,
        PipelineKind::Compute,
        &[SpecKeyDigest::from_bytes([0x11; 32])],
        [0x22; 32],
    );
    store_a.save_pipeline_bytes(key, b"FAKE_PIPELINE_BLOB_V1").expect("save");
    let loaded = store_a.load_pipeline_bytes(key).expect("load").expect("present");
    assert_eq!(loaded, b"FAKE_PIPELINE_BLOB_V1");

    // Loading a file from disk MUST NOT count as a cache hit!
    let snap = telemetry.snapshot();
    assert_eq!(snap.cache_hits, 0);
    assert_eq!(snap.total_creates, 0);
    assert!(snap.disk_bytes_loaded >= 21);

    // Only VkPipelineCreationFeedback with VALID + APPLICATION_PIPELINE_CACHE_HIT counts as hit!
    telemetry.record_feedback(PipelineCreationFeedbackInfo::from_vk(
        vk::PipelineCreationFeedback {
            flags: vk::PipelineCreationFeedbackFlags::VALID,
            duration: 500_000,
        },
    ));
    telemetry.record_feedback(PipelineCreationFeedbackInfo::from_vk(
        vk::PipelineCreationFeedback {
            flags: vk::PipelineCreationFeedbackFlags::VALID
                | vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT,
            duration: 12_000,
        },
    ));
    let snap2 = telemetry.snapshot();
    assert_eq!(snap2.cache_misses, 1);
    assert_eq!(snap2.cache_hits, 1);
    assert!((snap2.hit_rate() - 0.5).abs() < 1e-6);

    // Journal append + simulated crash-truncated trailing line + recovery + compaction!
    let e1 = JournalEntry::new(key, PipelineKind::Compute, vec!["s1".into()], [0x22; 32], false, false);
    store_a.append_journal_entry(&e1).expect("append 1");
    store_a.append_journal_entry(&e1).expect("append dup");
    // Append a torn/truncated JSON line simulating mid-write crash.
    {
        use std::io::Write;
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(store_a.journal_path())
            .expect("open journal");
        f.write_all(b"{\"schema_version\":1,\"key_hex\":\"torn").expect("write torn");
    }
    let recovered = store_a.load_journal().expect("recover journal");
    assert_eq!(recovered.len(), 2, "must recover both valid lines and ignore torn tail");
    let compacted_count = store_a.compact_journal().expect("compact journal");
    assert_eq!(compacted_count, 1, "compaction must deduplicate identical keys");
    let after_compact = store_a.load_journal().expect("reload compacted");
    assert_eq!(after_compact.len(), 1);
    assert_eq!(after_compact[0].key_hex, key.to_hex());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn shader_providers_manifest_validation_online_compile_and_fallback() {
    let dir = unique_temp_dir("offline_provider");
    let frag_spv = make_fragment_spv(true, false);
    let mut spv_bytes = Vec::with_capacity(frag_spv.len() * 4);
    for &w in &frag_spv {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    fs::write(dir.join("test_ps.spv"), &spv_bytes).expect("write spv");

    let valid_manifest = ShaderArtifactManifest {
        manifest_version: CURRENT_MANIFEST_VERSION,
        src_sha256: "a".repeat(64),
        fssm_sha256: None, // optional sidecar absent
        translator_rev: "rev-test-1".to_owned(),
        shader_abi_version: COMPILER_ABI_VERSION,
        stage: ShaderStageKind::Fragment,
        root_window: None,
        push_constant_bytes: 152,
        pc_tail_ubo: false,
        mesh_compute: false,
        bary_fallback: false,
        wave_mode: WaveMode::NativeWave64,
        int64_addresses: false,
        writes_buffer: false,
        integer_dot_fallback: false,
        f16_interp_fallback: false,
        texel_offset_fallback: false,
        address_guard: false,
        descriptor_hash: "Fnv1a".to_owned(),
        descriptor_table: "Tagged".to_owned(),
        required_set0_bindings: vec![0, 2],
        required_features: vec![],
        stage_link_hash: 0,
        exports_depth_or_stencil: false,
        uses_post_depth_coverage: false,
        early_fragment_tests: true,
        literal_samplers: Vec::new(),
        spirv_path: Some("test_ps.spv".to_owned()),
    };

    let mut entries = rustc_hash::FxHashMap::default();
    entries.insert("ps_valid".to_owned(), valid_manifest.clone());
    let mut stale_manifest = valid_manifest.clone();
    stale_manifest.shader_abi_version = COMPILER_ABI_VERSION + 99;
    entries.insert("ps_stale".to_owned(), stale_manifest);

    let index = OfflineShaderIndex {
        manifest_version: CURRENT_MANIFEST_VERSION,
        entries,
    };
    fs::write(
        dir.join("index.json"),
        serde_json::to_string_pretty(&index).expect("serialize index"),
    )
    .expect("write index.json");

    let compat = ManifestCompatibility {
        expected_abi_version: COMPILER_ABI_VERSION,
        expected_pc_tail_ubo: false,
        max_push_constant_bytes: 160,
        allow_int64_addresses: false,
        require_mesh_compute: false,
        require_bary_fallback: false,
        pinned_translator_rev: None,
    };
    let offline = Arc::new(OfflineSpirvProvider::from_dir(&dir, compat).expect("load offline dir"));
    let caps = TargetCaps::default();
    let ps_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave64);

    // Valid offline manifest loads cleanly.
    let loaded = offline
        .resolve(&ShaderRequest {
            shader_id: "ps_valid".into(),
            raw_rdna_bytes: None,
            spec_key: ps_key.clone(),
        })
        .expect("resolve valid offline shader");
    assert_eq!(loaded.origin, ShaderOrigin::OfflineProvider);
    assert_eq!(loaded.spirv, frag_spv);

    // Stale ABI manifest is explicitly rejected.
    let err = offline
        .resolve(&ShaderRequest {
            shader_id: "ps_stale".into(),
            raw_rdna_bytes: None,
            spec_key: ps_key,
        })
        .expect_err("stale manifest must fail");
    assert!(matches!(err, PipelineError::ManifestIncompatible { .. }));

    // OnlineRustSpirvProvider compiles real RDNA2 compute shader -> verified SPIR-V 1.5.
    let rdna_code = minimal_rdna2_compute_bytes();
    let rdna_digest = *blake3::hash(&rdna_code).as_bytes();
    let cs_key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let online = OnlineRustSpirvProvider::new(
        caps,
        ValidatedDigestTable::require_validated([rdna_digest]),
        Some(Arc::clone(&offline)),
    )
    .expect("create online provider");
    let compiled = online
        .resolve(&ShaderRequest {
            shader_id: "cs_rdna".into(),
            raw_rdna_bytes: Some(rdna_code.clone()),
            spec_key: cs_key.clone(),
        })
        .expect("online RDNA2 compile");
    assert_eq!(compiled.origin, ShaderOrigin::OnlineRustCompiler);
    verify_spirv_words(&compiled.spirv).expect("valid emitted SPIR-V 1.5");

    // Verifier error on online provider cleanly falls back to OfflineSpirvProvider!
    let mut cs_manifest = valid_manifest;
    cs_manifest.stage = ShaderStageKind::Compute;
    let offline_fallback = Arc::new(OfflineSpirvProvider::in_memory(ManifestCompatibility {
        expected_abi_version: COMPILER_ABI_VERSION,
        expected_pc_tail_ubo: false,
        max_push_constant_bytes: 160,
        allow_int64_addresses: true,
        require_mesh_compute: false,
        require_bary_fallback: false,
        pinned_translator_rev: None,
    }));
    offline_fallback.register_memory("cs_fallback", cs_manifest, compiled.spirv.clone());

    let online_failing_verify = OnlineRustSpirvProvider::new(
        caps,
        ValidatedDigestTable::allow_all(),
        Some(offline_fallback),
    )
    .expect("create online provider")
    .with_extra_verifier(|_| Err("injected verifier rejection".into()));

    let fb = online_failing_verify
        .resolve(&ShaderRequest {
            shader_id: "cs_fallback".into(),
            raw_rdna_bytes: Some(rdna_code),
            spec_key: cs_key,
        })
        .expect("verifier failure must fall back cleanly to offline provider");
    assert_eq!(fb.origin, ShaderOrigin::OnlineFallbackToOffline);
    assert_eq!(fb.spirv, compiled.spirv);

    // Digest table policy check.
    let strict_table = ValidatedDigestTable::require_validated([]);
    assert!(!strict_table.is_allowed(&rdna_digest));
    assert_eq!(DigestGatePolicy::default(), DigestGatePolicy::AllowAll);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn blob_a_effective_mask_stub_safety_dynamic_states_and_sample_mask_twin() {
    // 1. Blob A effective_mask integration (CB_DISABLE vs CB_SHADER_MASK & CB_TARGET_MASK).
    let mut raw_blob = vec![0u8; 380];
    raw_blob[0..4].copy_from_slice(&STATE_A_TAG.to_le_bytes());
    raw_blob[0x78..0x7C].copy_from_slice(&0x0000_00F3u32.to_le_bytes()); // CB_SHADER_MASK: MRT0=0x3(RG), MRT1=0xF
    raw_blob[0x7C..0x80].copy_from_slice(&0x00CC_0010u32.to_le_bytes()); // MODE=1 (normal)
    raw_blob[0xCC..0xD0].copy_from_slice(&0x0000_005Fu32.to_le_bytes()); // CB_TARGET_MASK: MRT0=0xF, MRT1=0x5(RB)
    let blob_a = BlobAPsoState::from_raw_blob_a(&raw_blob).expect("decode blob A");
    assert_eq!(blob_a.spi_ps_input_addr, None);
    raw_blob[0x58..0x5C].copy_from_slice(&0x8002u32.to_le_bytes()); // PERSP_CENTER | POS_FIXED_PT
    let blob_a_spi = BlobAPsoState::from_raw_blob_a(&raw_blob).expect("decode blob A with spi");
    assert_eq!(blob_a_spi.spi_ps_input_addr, Some(0x8002));
    let mut gfx = GraphicsPsoDesc::default();
    gfx.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    gfx.rendering.color_formats.push(vk::Format::R32_UINT); // integer target disables blend!
    gfx.apply_blob_a(&blob_a);
    assert_eq!(
        gfx.blend_attachments[0].color_write_mask,
        vk::ColorComponentFlags::R | vk::ColorComponentFlags::G
    );
    assert_eq!(
        gfx.blend_attachments[1].color_write_mask,
        vk::ColorComponentFlags::R | vk::ColorComponentFlags::B
    );
    assert!(!gfx.blend_attachments[1].blend_enable);

    // CB_COLOR_CONTROL.MODE == 0 (CB_DISABLE) zeroes all color write masks!
    let disabled = BlobAPsoState::from_registers(
        Some(BlendRegisters {
            target_mask: effective_cb_target_mask(0xFFFF_FFFF, 0x0, 0xFFFF_FFFF),
            shader_mask: 0xFFFF_FFFF,
            color_control: 0x0,
            cb_target_mask: 0xFFFF_FFFF,
            blend: [0; 8],
        }),
        None,
    );
    let atts = disabled.to_color_blend_attachments(&[vk::Format::R8G8B8A8_UNORM]);
    assert_eq!(atts[0].color_write_mask, vk::ColorComponentFlags::empty());

    // 2. Strict cosmetic stub safety classifier.
    assert!(PsoSideEffects::default().is_cosmetic_stub_safe());
    assert!(!PsoSideEffects { writes_depth: true, ..Default::default() }.is_cosmetic_stub_safe());
    assert!(!PsoSideEffects { writes_stencil: true, ..Default::default() }.is_cosmetic_stub_safe());
    assert!(!PsoSideEffects { writes_uav_or_bda: true, ..Default::default() }.is_cosmetic_stub_safe());
    assert!(!PsoSideEffects { writes_indirect_args: true, ..Default::default() }.is_cosmetic_stub_safe());
    assert!(!PsoSideEffects { has_query_or_sync_dependency: true, ..Default::default() }.is_cosmetic_stub_safe());

    // 3. Capability-gated EDS1/EDS2/EDS3 dynamic states.
    let minimal_caps = DeviceCapabilities {
        identity: DeviceIdentity {
            device_name: "synthetic".into(),
            api_version: vk::API_VERSION_1_3,
            driver_version: 1,
            vendor_id: 0,
            device_id: 0,
            device_type: vk::PhysicalDeviceType::OTHER,
            pipeline_cache_uuid: [0; 16],
            driver_id: vk::DriverId::default(),
            driver_name: String::new(),
            driver_info: String::new(),
        },
        chain_plan: PNextChainPlan::default(),
        tier: DeviceTier::HeadlessBringUp,
        sparse_binding: true,
        sparse_residency_buffer: true,
        sparse_residency_image2_d: false,
        sparse_residency_aliased: true,
        robust_buffer_access: false,
        residency_non_resident_strict: false,
        geometry_shader: false,
        shader_int64: false,
        shader_int16: false,
        shader_float64: false,
        shader_storage_image_read_without_format: false,
        shader_storage_image_write_without_format: false,
        shader_clip_distance: false,
        shader_cull_distance: false,
        sample_rate_shading: false,
        shader_image_gather_extended: false,
        dual_src_blend: false,
        sampler_anisotropy: false,
        depth_bounds: false,
        independent_blend: false,
        fragment_stores_and_atomics: false,
        vertex_pipeline_stores_and_atomics: false,
        image_cube_array: false,
        multi_draw_indirect: false,
        texture_compression_bc: false,
        shader_sampled_image_array_dynamic_indexing: false,
        shader_storage_image_array_dynamic_indexing: false,
        shader_storage_image_extended_formats: false,
        shader_resource_min_lod: false,
        depth_clamp: false,
        depth_bias_clamp: false,
        fill_mode_non_solid: false,
        multi_viewport: false,
        logic_op: false,
        occlusion_query_precise: false,
        pipeline_statistics_query: false,
        draw_indirect_first_instance: false,
        storage_buffer16_bit_access: false,
        uniform_and_storage_buffer16_bit_access: false,
        shader_draw_parameters: false,
        shader_float16: false,
        shader_int8: false,
        storage_buffer8_bit_access: false,
        uniform_and_storage_buffer8_bit_access: false,
        shader_buffer_int64_atomics: false,
        shader_shared_int64_atomics: false,
        shader_output_layer: false,
        shader_output_viewport_index: false,
        timeline_semaphore: true,
        max_timeline_semaphore_value_difference: 1 << 20,
        buffer_device_address: true,
        buffer_device_address_capture_replay: false,
        descriptor_indexing: true,
        descriptor_update_after_bind: false,
        descriptor_partially_bound: false,
        descriptor_variable_count: false,
        runtime_descriptor_array: false,
        sampler_mirror_clamp_to_edge: false,
        sampler_filter_minmax: false,
        scalar_block_layout: true,
        separate_depth_stencil_layouts: true,
        subgroup_extended_types: false,
        vulkan_memory_model: false,
        vulkan_memory_model_device_scope: false,
        host_query_reset: false,
        draw_indirect_count: false,
        denorm_flush_to_zero_f32: false,
        dynamic_rendering: true,
        synchronization2: true,
        maintenance4: false,
        robust_image_access: false,
        shader_demote_to_helper_invocation: true,
        shader_integer_dot_product: false,
        pipeline_creation_cache_control: false,
        subgroup_size_control: false,
        compute_full_subgroups: false,
        subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 32,
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        supported_subgroup_stages: vk::ShaderStageFlags::empty(),
        supported_subgroup_ops: vk::SubgroupFeatureFlags::empty(),
        mesh_shader: false,
        task_shader: false,
        mesh_shader_queries: false,
        image_view_min_lod: false,
        shader_image_atomic_int64: false,
        barycentric: false,
        device_fault: false,
        memory_budget: false,
        ext_external_memory_host: false,
        min_imported_host_pointer_alignment: 4096,
        null_descriptor: false,
        robust_buffer_access2: false,
        conditional_rendering: false,
        dynamic_rendering_unused_attachments: false,
        graphics_pipeline_library: false,
        graphics_pipeline_library_fast_linking: false,
        vertex_input_dynamic_state: false,
        shader_object: false,
        pipeline_binary: false,
        memory_priority: false,
        pageable_device_local_memory: false,
        extended_dynamic_state: true,
        extended_dynamic_state2: true,
        extended_dynamic_state3: true,
        eds3_polygon_mode: true,
        eds3_color_write_mask: false,
        eds3_sample_mask: false,
        eds3_color_blend_enable: true,
        eds3_color_blend_equation: false,
        eds3_depth_clamp_enable: false,
        eds3_depth_clip_enable: false,
        host_image_copy: false,
        host_image_copy_via_vulkan14: false,
        maintenance7: false,
        separate_depth_stencil_attachment_access: false,
        custom_border_color: false,
        custom_border_color_without_format: false,
        max_custom_border_color_samplers: 0,
        vertex_attribute_divisor: false,
        vertex_attribute_zero_divisor: false,
        vertex_attribute_divisor_khr: false,
        vertex_attribute_divisor_via_vulkan14: false,
        max_vertex_attrib_divisor: 1,
        fragment_shader_pixel_interlock: false,
        conservative_rasterization: false,
        image_sliced_view_of_3d: false,
        maintenance5: false,
        maintenance5_via_vulkan14: false,
        a8_unorm_supported: false,
        swapchain: false,
        depth_range_unrestricted: false,
        swapchain_maintenance1: false,
        swapchain_maintenance1_khr: false,
        calibrated_timestamps: false,
        calibrated_timestamps_khr: false,
        transform_feedback: false,
        geometry_streams: false,
        shader_fma_float32: false,
        shader_subgroup_clock: false,
        shader_device_clock: false,
        maintenance8: false,
        maintenance10: false,
        d16_unorm_s8_uint_supported: false,
        ms_fallback_samples: [vk::SampleCountFlags::TYPE_1; 3],
        max_push_constants_size: 160,
        min_uniform_buffer_offset_alignment: 64,
        timestamp_period: 1.0,
        max_buffer_size: 1 << 30,
        sparse_address_space_size: 1 << 32,
        descriptor_limits: Default::default(),
        memory_types: Vec::new(),
        memory_heaps: Vec::new(),
        rebar_heap_bytes: 0,
        is_unified_memory: false,
        total_device_local_bytes: 0,
    };
    let dyn_states = dynamic_states_for_caps(&minimal_caps, true, false);
    assert!(dyn_states.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT));
    assert!(dyn_states.contains(&vk::DynamicState::SCISSOR_WITH_COUNT));
    assert!(dyn_states.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
    assert!(dyn_states.contains(&vk::DynamicState::PRIMITIVE_RESTART_ENABLE));
    assert!(dyn_states.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE));
    assert!(dyn_states.contains(&vk::DynamicState::BLEND_CONSTANTS));
    assert!(dyn_states.contains(&vk::DynamicState::STENCIL_REFERENCE));
    // Static PSO fixed-function states MUST NOT be marked dynamic (so Vulkan honors PSO create info).
    assert!(!dyn_states.contains(&vk::DynamicState::POLYGON_MODE_EXT));
    assert!(!dyn_states.contains(&vk::DynamicState::COLOR_BLEND_ENABLE_EXT));
    assert!(!dyn_states.contains(&vk::DynamicState::COLOR_WRITE_MASK_EXT));
    assert!(!dyn_states.contains(&vk::DynamicState::CULL_MODE));
    assert!(!dyn_states.contains(&vk::DynamicState::DEPTH_TEST_ENABLE));
    assert!(!dyn_states.contains(&vk::DynamicState::DEPTH_WRITE_ENABLE));
    assert!(!dyn_states.contains(&vk::DynamicState::VERTEX_INPUT_EXT));
    assert!(!dyn_states.contains(&vk::DynamicState::DEPTH_BOUNDS));
    let mesh_dyn = dynamic_states_for_caps(&minimal_caps, false, true);
    assert!(mesh_dyn.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT));
    assert!(!mesh_dyn.contains(&vk::DynamicState::PRIMITIVE_TOPOLOGY));
    assert!(!mesh_dyn.contains(&vk::DynamicState::PRIMITIVE_RESTART_ENABLE));
    assert!(!mesh_dyn.contains(&vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE));

    // 4. OMSetSampleMaskX quad mask & SPIR-V patching (Full160 + TailUbo128 + PostDepthCoverage failure cache).
    assert_eq!(quad_pixels(0x0001_0001_0001_0001), 0x0F);
    assert_eq!(quad_pixels(0x0000_0001_0000_0001), 0x05);
    assert_eq!(quad_pixels(0x0001_0000_0001_0000), 0x0A);

    let ps_early = make_fragment_spv(true, false);
    let patched_pc =
        patch_fragment_sample_mask(&ps_early, SampleMaskSource::PushConstantOffset(152))
            .expect("patch Full160 PS");
    verify_spirv_words(&patched_pc).expect("verified Full160 masked twin");
    // EarlyFragmentTests must be stripped and DemoteToHelperInvocationEXT added.
    let mut has_early = false;
    let mut has_demote = false;
    let mut pos = 5;
    while pos < patched_pc.len() {
        let wc = (patched_pc[pos] >> 16) as usize;
        let opc = (patched_pc[pos] & 0xFFFF) as u16;
        if opc == op::EXECUTION_MODE && patched_pc[pos + 2] == exec_mode::EARLY_FRAGMENT_TESTS {
            has_early = true;
        }
        if opc == op::CAPABILITY && patched_pc[pos + 1] == cap::DEMOTE_TO_HELPER_INVOCATION_EXT {
            has_demote = true;
        }
        pos += wc;
    }
    assert!(!has_early, "EarlyFragmentTests must be stripped");
    assert!(has_demote, "DemoteToHelperInvocationEXT capability must be present");

    let patched_ubo = patch_fragment_sample_mask(
        &ps_early,
        SampleMaskSource::TailUboBinding {
            set: 1,
            binding: 0,
            offset: 24,
        },
    )
    .expect("patch TailUbo128 PS");
    verify_spirv_words(&patched_ubo).expect("verified TailUbo128 masked twin");

    // PostDepthCoverage shader must be rejected and cached in SampleMaskTwinCache per-source!
    let ps_pdc = make_fragment_spv(false, true);
    let twin_cache = SampleMaskTwinCache::new();
    let pdc_digest = [0x99; 32];
    let pc_src = SampleMaskSource::PushConstantOffset(152);
    let ubo_src = SampleMaskSource::TailUboBinding {
        set: 1,
        binding: 0,
        offset: 24,
    };
    let res = twin_cache
        .get_or_patch(pdc_digest, &ps_pdc, pc_src)
        .expect("PostDepthCoverage returns Ok(None) fallback");
    assert!(res.is_none());
    assert!(twin_cache.is_failed_for(&pdc_digest, pc_src));
    assert!(!twin_cache.is_failed_for(&pdc_digest, ubo_src));
    assert!(twin_cache.is_failed(&pdc_digest));
}

/// Regression tests for Round 1 review MUST-FIX #1–#6 & SHOULD-FIX #1–#7.
#[test]
fn round2_regression_path_traversal_digests_phi_hoist_journal_vuid_priority_lto() {
    // --- MUST-FIX #1: Path traversal & symlink escape rejection ---
    let dir = unique_temp_dir("path_traversal");
    let outside = unique_temp_dir("path_traversal_outside");
    let frag_spv = make_fragment_spv(false, false);
    let mut spv_bytes = Vec::with_capacity(frag_spv.len() * 4);
    for &w in &frag_spv {
        spv_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let outside_spv = outside.join("secret.spv");
    fs::write(&outside_spv, &spv_bytes).expect("write outside spv");
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&outside_spv, dir.join("escape_link.spv"));
    }

    let make_manifest = |spirv_path: &str, stage: ShaderStageKind| ShaderArtifactManifest {
        manifest_version: CURRENT_MANIFEST_VERSION,
        src_sha256: "b".repeat(64),
        fssm_sha256: None,
        translator_rev: "rev-1".to_owned(),
        shader_abi_version: COMPILER_ABI_VERSION,
        stage,
        root_window: None,
        push_constant_bytes: 160,
        pc_tail_ubo: false,
        mesh_compute: false,
        bary_fallback: false,
        wave_mode: WaveMode::NativeWave64,
        int64_addresses: false,
        writes_buffer: false,
        integer_dot_fallback: false,
        f16_interp_fallback: false,
        texel_offset_fallback: false,
        address_guard: false,
        descriptor_hash: "Fnv1a".to_owned(),
        descriptor_table: "Tagged".to_owned(),
        required_set0_bindings: vec![],
        required_features: vec![],
        stage_link_hash: 0,
        exports_depth_or_stencil: false,
        uses_post_depth_coverage: false,
        early_fragment_tests: false,
        literal_samplers: Vec::new(),
        spirv_path: Some(spirv_path.to_owned()),
    };

    let mut entries = rustc_hash::FxHashMap::default();
    entries.insert("parent".into(), make_manifest("../escape.spv", ShaderStageKind::Fragment));
    entries.insert("abs".into(), make_manifest(&outside_spv.display().to_string(), ShaderStageKind::Fragment));
    entries.insert("symlink".into(), make_manifest("escape_link.spv", ShaderStageKind::Fragment));
    entries.insert("wrong_stage".into(), make_manifest("escape_link.spv", ShaderStageKind::Compute));
    fs::write(
        dir.join("index.json"),
        serde_json::to_string(&OfflineShaderIndex {
            manifest_version: CURRENT_MANIFEST_VERSION,
            entries,
        })
        .expect("ser"),
    )
    .expect("write index");

    let provider = OfflineSpirvProvider::from_dir(
        &dir,
        ManifestCompatibility {
            expected_abi_version: COMPILER_ABI_VERSION,
            expected_pc_tail_ubo: false,
            max_push_constant_bytes: 160,
            allow_int64_addresses: true,
            require_mesh_compute: false,
            require_bary_fallback: false,
            pinned_translator_rev: None,
        },
    )
    .expect("open provider");
    let caps = TargetCaps::default();
    let ps_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave64);

    for bad_id in ["parent", "abs"] {
        let err = provider
            .resolve(&ShaderRequest {
                shader_id: bad_id.into(),
                raw_rdna_bytes: None,
                spec_key: ps_key.clone(),
            })
            .expect_err("path traversal must fail");
        assert!(matches!(err, PipelineError::ManifestInvalid(_)), "bad_id={bad_id}, err={err:?}");
    }
    #[cfg(unix)]
    {
        let err = provider
            .resolve(&ShaderRequest {
                shader_id: "symlink".into(),
                raw_rdna_bytes: None,
                spec_key: ps_key.clone(),
            })
            .expect_err("symlink escape must fail");
        assert!(matches!(err, PipelineError::ManifestInvalid(_)));
    }
    let stage_err = provider
        .resolve(&ShaderRequest {
            shader_id: "wrong_stage".into(),
            raw_rdna_bytes: None,
            spec_key: ps_key,
        })
        .expect_err("stage mismatch must fail");
    assert!(matches!(stage_err, PipelineError::ManifestIncompatible { .. }));

    // --- MUST-FIX #2: GraphicsPsoDesc::state_digest sensitivity ---
    let mut g1 = GraphicsPsoDesc::default();
    let g2 = GraphicsPsoDesc {
        spec_params: Some(PsoSpecParams::default()),
        ..GraphicsPsoDesc::default()
    };
    assert_ne!(g1.state_digest(), g2.state_digest(), "Some vs None spec_params must differ");
    g1.vertex_input.bindings.push(vk::VertexInputBindingDescription::default());
    assert_ne!(
        g1.state_digest(),
        GraphicsPsoDesc::default().state_digest(),
        "binding length must affect digest"
    );

    // --- MUST-FIX #3 + NIT #4: OpPhi rewrite + hoisted u32_ty on existing f32-only PC struct + Branch (no early OpReturn) ---
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);
    let bool_ty = b.ty_bool();
    // Existing PushConstant struct containing ONLY f32 at offset 0 (no u32 type declared yet!).
    let pc_struct = b.ty_struct(Some("PcF32"), vec![StructMember::with_offset(f32_ty, 0)], true);
    let (_, pc_var) = b.add_global(
        StorageClass::PushConstant,
        pc_struct,
        VarDecorations::default(),
        Some("pc"),
    );
    let (_, out_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            location: Some(0),
            ..Default::default()
        },
        Some("out_color"),
    );
    let c_zero_u32 = b.const_u32(0);
    let ptr_pc_f32 = b.ty_ptr(StorageClass::PushConstant, f32_ty);
    let f0_ptr = b.access_chain(ptr_pc_f32, pc_var, &[c_zero_u32], InstFlags::NONE);
    let f0 = b.load(f32_ty, f0_ptr, MemoryAccess::NONE, InstFlags::NONE);
    let entry_blk = b.current_block();
    let then_blk = b.create_block(Some("then"));
    let merge_blk = b.create_block(Some("merge"));
    let c_true = b.const_bool(true);
    let c_one_f = b.const_f32(1.0);
    b.selection_merge(merge_blk, SelectionControl::None);
    b.branch_cond(c_true, then_blk, merge_blk);
    b.switch_to_block(then_blk);
    b.branch(merge_blk);
    b.switch_to_block(merge_blk);
    // OpPhi directly referencing `entry_blk` as incoming predecessor!
    let phi_val = b.phi(f32_ty, &[(f0, entry_blk), (c_one_f, then_blk)]);
    let col = b.composite_construct(vec4_ty, &[phi_val, c_one_f, c_one_f, c_one_f]);
    b.store(out_var, col, MemoryAccess::NONE);
    b.ret();
    let _ = bool_ty;
    let spv_phi = emit_module(&b.finish()).expect("emit phi fragment shader");

    let patched = patch_fragment_sample_mask(&spv_phi, SampleMaskSource::PushConstantOffset(152))
        .expect("patch phi + existing PC struct");
    verify_spirv_words(&patched).expect("patched phi shader must pass verify_spirv_words");
    // Confirm OpDemoteToHelperInvocation is followed by OpBranch (NOT OpReturn) and OpPhi was rewritten.
    let mut inst_stream: Vec<(u16, Vec<u32>)> = Vec::new();
    let mut p = 5usize;
    while p < patched.len() {
        let wc = (patched[p] >> 16) as usize;
        let opc = (patched[p] & 0xFFFF) as u16;
        inst_stream.push((opc, patched[p..p + wc].to_vec()));
        p += wc;
    }
    let demote_idx = inst_stream
        .iter()
        .position(|(opc, _)| *opc == op::DEMOTE_TO_HELPER_INVOCATION)
        .expect("OpDemoteToHelperInvocation present");
    assert_eq!(
        inst_stream[demote_idx + 1].0,
        op::BRANCH,
        "demoted pixels must OpBranch to continue as helper lanes (preserving 2x2 quad derivatives)"
    );
    let cont_lbl = inst_stream[demote_idx + 1].1[1];
    let phi_inst = inst_stream
        .iter()
        .find(|(opc, _)| *opc == op::PHI)
        .expect("OpPhi present");
    assert!(
        phi_inst.1[4..].chunks(2).any(|pair| pair[0] == cont_lbl)
            || phi_inst.1[3..].chunks(2).any(|pair| pair.get(1) == Some(&cont_lbl)),
        "OpPhi predecessor must be rewritten to cont_lbl"
    );

    // --- MUST-FIX #4 + SHOULD-FIX #2: Torn-tail append separation + concurrent compact_journal ---
    let jdir = unique_temp_dir("journal_toctou");
    let store = Arc::new(
        PipelineCacheStore::open(&jdir, [0x42; 32], Arc::new(PipelineCacheTelemetry::new()))
            .expect("open journal store"),
    );
    // Write a torn line without trailing newline, then append a valid entry!
    fs::write(store.journal_path(), b"{\"schema_version\":1,\"key_hex\":\"torn").expect("write torn");
    let k_after = PipelineCacheKey([0x77; 32]);
    store
        .append_journal_entry(&JournalEntry::new(
            k_after,
            PipelineKind::Compute,
            vec!["s_after".into()],
            [0x33; 32],
            false,
            false,
        ))
        .expect("append after torn tail");
    let loaded = store.load_journal().expect("load after torn tail");
    assert_eq!(loaded.len(), 1, "new entry must not be glued onto unterminated torn line");
    assert_eq!(loaded[0].key_hex, k_after.to_hex());

    // Concurrent append + compact stress: zero entries lost!
    let mut threads = Vec::new();
    for t in 0..4u8 {
        let st = Arc::clone(&store);
        threads.push(thread::spawn(move || {
            for j in 0..15u8 {
                let mut key_bytes = [0u8; 32];
                key_bytes[0] = t + 1;
                key_bytes[1] = j + 1;
                st.append_journal_entry(&JournalEntry::new(
                    PipelineCacheKey(key_bytes),
                    PipelineKind::Compute,
                    vec![],
                    [0; 32],
                    false,
                    false,
                ))
                .expect("concurrent append");
                if j % 5 == 0 {
                    let _ = st.compact_journal().expect("concurrent compact");
                }
            }
        }));
    }
    for h in threads {
        h.join().expect("journal thread");
    }
    let final_count = store.compact_journal().expect("final compact");
    assert_eq!(final_count, 61, "1 initial + 4*15 concurrent entries must all survive compaction");

    // --- MUST-FIX #5 + SHOULD-FIX #6: Blob A FRONT_AND_BACK cull, integer formats, VUID validator ---
    let dr = DepthRasterRegisters {
        mode_cntl: 0x3, // CULL_FRONT | CULL_BACK
        ..DepthRasterRegisters::default()
    };
    let (rast, _) = BlobAPsoState::from_registers(None, Some(dr)).to_raster_and_depth_stencil();
    assert_eq!(rast.cull_mode, vk::CullModeFlags::FRONT_AND_BACK);
    assert!(is_integer_vk_format(vk::Format::B8G8R8A8_UINT));
    assert!(is_integer_vk_format(vk::Format::A2B10G10R10_SINT_PACK32));
    assert!(is_integer_vk_format(vk::Format::R64_UINT));

    let dummy_stage = ShaderStageInput::new(frag_spv, SpecKeyDigest::from_bytes([1; 32]), false);
    let mut bad_caps = DeviceCapabilities {
        identity: DeviceIdentity {
            device_name: "vuid-test".into(),
            api_version: vk::API_VERSION_1_3,
            driver_version: 1,
            vendor_id: 0,
            device_id: 0,
            device_type: vk::PhysicalDeviceType::OTHER,
            pipeline_cache_uuid: [0; 16],
            driver_id: vk::DriverId::default(),
            driver_name: String::new(),
            driver_info: String::new(),
        },
        chain_plan: PNextChainPlan::default(),
        tier: DeviceTier::HeadlessBringUp,
        sparse_binding: true,
        sparse_residency_buffer: true,
        sparse_residency_image2_d: false,
        sparse_residency_aliased: true,
        robust_buffer_access: false,
        residency_non_resident_strict: false,
        geometry_shader: false,
        shader_int64: false,
        shader_int16: false,
        shader_float64: false,
        shader_storage_image_read_without_format: false,
        shader_storage_image_write_without_format: false,
        shader_clip_distance: false,
        shader_cull_distance: false,
        sample_rate_shading: false,
        shader_image_gather_extended: false,
        dual_src_blend: false,
        sampler_anisotropy: false,
        depth_bounds: false,
        independent_blend: false,
        fragment_stores_and_atomics: false,
        vertex_pipeline_stores_and_atomics: false,
        image_cube_array: false,
        multi_draw_indirect: false,
        texture_compression_bc: false,
        shader_sampled_image_array_dynamic_indexing: false,
        shader_storage_image_array_dynamic_indexing: false,
        shader_storage_image_extended_formats: false,
        shader_resource_min_lod: false,
        depth_clamp: false,
        depth_bias_clamp: false,
        fill_mode_non_solid: false,
        multi_viewport: false,
        logic_op: false,
        occlusion_query_precise: false,
        pipeline_statistics_query: false,
        draw_indirect_first_instance: false,
        storage_buffer16_bit_access: false,
        uniform_and_storage_buffer16_bit_access: false,
        shader_draw_parameters: false,
        shader_float16: false,
        shader_int8: false,
        storage_buffer8_bit_access: false,
        uniform_and_storage_buffer8_bit_access: false,
        shader_buffer_int64_atomics: false,
        shader_shared_int64_atomics: false,
        shader_output_layer: false,
        shader_output_viewport_index: false,
        timeline_semaphore: true,
        max_timeline_semaphore_value_difference: 1 << 20,
        buffer_device_address: true,
        buffer_device_address_capture_replay: false,
        descriptor_indexing: true,
        descriptor_update_after_bind: false,
        descriptor_partially_bound: false,
        descriptor_variable_count: false,
        runtime_descriptor_array: false,
        sampler_mirror_clamp_to_edge: false,
        sampler_filter_minmax: false,
        scalar_block_layout: true,
        separate_depth_stencil_layouts: true,
        subgroup_extended_types: false,
        vulkan_memory_model: false,
        vulkan_memory_model_device_scope: false,
        host_query_reset: false,
        draw_indirect_count: false,
        denorm_flush_to_zero_f32: false,
        dynamic_rendering: true,
        synchronization2: true,
        maintenance4: false,
        robust_image_access: false,
        shader_demote_to_helper_invocation: true,
        shader_integer_dot_product: false,
        pipeline_creation_cache_control: false,
        subgroup_size_control: false,
        compute_full_subgroups: false,
        subgroup_size: 32,
        min_subgroup_size: 32,
        max_subgroup_size: 32,
        required_subgroup_size_stages: vk::ShaderStageFlags::empty(),
        supported_subgroup_stages: vk::ShaderStageFlags::empty(),
        supported_subgroup_ops: vk::SubgroupFeatureFlags::empty(),
        mesh_shader: true,
        task_shader: false,
        mesh_shader_queries: false,
        image_view_min_lod: false,
        shader_image_atomic_int64: false,
        barycentric: false,
        device_fault: false,
        memory_budget: false,
        ext_external_memory_host: false,
        min_imported_host_pointer_alignment: 4096,
        null_descriptor: false,
        robust_buffer_access2: false,
        conditional_rendering: false,
        dynamic_rendering_unused_attachments: false,
        graphics_pipeline_library: false,
        graphics_pipeline_library_fast_linking: false,
        vertex_input_dynamic_state: false,
        shader_object: false,
        pipeline_binary: false,
        memory_priority: false,
        pageable_device_local_memory: false,
        extended_dynamic_state: true,
        extended_dynamic_state2: true,
        extended_dynamic_state3: false,
        eds3_polygon_mode: false,
        eds3_color_write_mask: false,
        eds3_sample_mask: false,
        eds3_color_blend_enable: false,
        eds3_color_blend_equation: false,
        eds3_depth_clamp_enable: false,
        eds3_depth_clip_enable: false,
        host_image_copy: false,
        host_image_copy_via_vulkan14: false,
        maintenance7: false,
        separate_depth_stencil_attachment_access: false,
        custom_border_color: false,
        custom_border_color_without_format: false,
        max_custom_border_color_samplers: 0,
        vertex_attribute_divisor: false,
        vertex_attribute_zero_divisor: false,
        vertex_attribute_divisor_khr: false,
        vertex_attribute_divisor_via_vulkan14: false,
        max_vertex_attrib_divisor: 1,
        fragment_shader_pixel_interlock: false,
        conservative_rasterization: false,
        image_sliced_view_of_3d: false,
        maintenance5: false,
        maintenance5_via_vulkan14: false,
        a8_unorm_supported: false,
        swapchain: false,
        depth_range_unrestricted: false,
        swapchain_maintenance1: false,
        swapchain_maintenance1_khr: false,
        calibrated_timestamps: false,
        calibrated_timestamps_khr: false,
        transform_feedback: false,
        geometry_streams: false,
        shader_fma_float32: false,
        shader_subgroup_clock: false,
        shader_device_clock: false,
        maintenance8: false,
        maintenance10: false,
        d16_unorm_s8_uint_supported: false,
        ms_fallback_samples: [vk::SampleCountFlags::TYPE_1; 3],
        max_push_constants_size: 160,
        min_uniform_buffer_offset_alignment: 64,
        timestamp_period: 1.0,
        max_buffer_size: 1 << 30,
        sparse_address_space_size: 1 << 32,
        descriptor_limits: Default::default(),
        memory_types: Vec::new(),
        memory_heaps: Vec::new(),
        rebar_heap_bytes: 0,
        is_unified_memory: false,
        total_device_local_bytes: 0,
    };
    let mut bad_desc = GraphicsPsoDesc {
        mesh_shader: Some(dummy_stage.clone()),
        task_shader: Some(dummy_stage.clone()),
        ..GraphicsPsoDesc::default()
    };
    assert!(matches!(
        validate_graphics_pso_desc(&bad_caps, &bad_desc),
        Err(PipelineError::UnsupportedCapability(_))
    ));
    bad_caps.task_shader = true;
    bad_desc.vertex_shader = Some(dummy_stage.clone());
    assert!(matches!(
        validate_graphics_pso_desc(&bad_caps, &bad_desc),
        Err(PipelineError::InvalidDescriptor(_))
    ));
    let mut bad_ds = GraphicsPsoDesc {
        vertex_shader: Some(dummy_stage.clone()),
        ..GraphicsPsoDesc::default()
    };
    bad_ds.rendering.depth_format = vk::Format::D32_SFLOAT;
    bad_ds.rendering.stencil_format = vk::Format::D24_UNORM_S8_UINT;
    assert!(matches!(
        validate_graphics_pso_desc(&bad_caps, &bad_ds),
        Err(PipelineError::InvalidDescriptor(_))
    ));
    let mut bad_blend = GraphicsPsoDesc {
        vertex_shader: Some(dummy_stage),
        ..GraphicsPsoDesc::default()
    };
    bad_blend.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    bad_blend.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    bad_blend.blend_attachments.push(ColorBlendAttachment { blend_enable: true, ..Default::default() });
    bad_blend.blend_attachments.push(ColorBlendAttachment { blend_enable: false, ..Default::default() });
    assert!(matches!(
        validate_graphics_pso_desc(&bad_caps, &bad_blend),
        Err(PipelineError::UnsupportedCapability(_))
    ));

    // --- SHOULD-FIX #1 + MUST-FIX #6: Strict Foreground > Prewarm priority AND no FastLink downgrade ---
    let gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
        mode: CompileGateMode::Off,
        ..CompileGateConfig::default()
    }));
    let large = Arc::new(LargeModuleGate::new(LargeModuleGateConfig::default()));
    let pool1: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 1,
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        Arc::clone(&gate),
        Arc::clone(&large),
    )
    .expect("1-worker pool");

    let order = Arc::new(parking_lot::Mutex::new(Vec::<&'static str>::new()));
    let hold_start = Arc::new(Barrier::new(2));
    let hold_release = Arc::new(Barrier::new(2));
    {
        let hs = Arc::clone(&hold_start);
        let hr = Arc::clone(&hold_release);
        let ord = Arc::clone(&order);
        let _ = pool1.lookup_or_enqueue(
            [10u8; 32],
            PipelineKind::Compute,
            "blocker",
            1024,
            CompilePriority::Foreground,
            move || {
                hs.wait();
                hr.wait();
                ord.lock().push("blocker");
                Ok(1)
            },
        );
    }
    hold_start.wait();
    // Queue Prewarm FIRST, then Foreground while the single worker is busy.
    let ord_pre = Arc::clone(&order);
    let pre_res = pool1.lookup_or_enqueue(
        [11u8; 32],
        PipelineKind::Compute,
        "prewarm",
        1024,
        CompilePriority::Prewarm,
        move || {
            ord_pre.lock().push("prewarm");
            Ok(2)
        },
    );
    let ord_fg = Arc::clone(&order);
    let fg_res = pool1.lookup_or_enqueue(
        [12u8; 32],
        PipelineKind::Compute,
        "foreground",
        1024,
        CompilePriority::Foreground,
        move || {
            ord_fg.lock().push("foreground");
            Ok(3)
        },
    );
    hold_release.wait();
    if let LookupResult::Pending(t) = fg_res {
        assert_eq!(t.wait().unwrap(), 3);
    }
    if let LookupResult::Pending(t) = pre_res {
        assert_eq!(t.wait().unwrap(), 2);
    }
    assert_eq!(
        *order.lock(),
        vec!["blocker", "foreground", "prewarm"],
        "Foreground must strictly preempt queued Prewarm"
    );

    // No FastLink downgrade if LTO upgrade finishes first!
    let pool2: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 2,
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        gate,
        large,
    )
    .expect("2-worker pool");
    let k_race = [20u8; 32];
    let fast_start = Arc::new(Barrier::new(2));
    let fast_release = Arc::new(Barrier::new(2));
    let fs_c = Arc::clone(&fast_start);
    let fr_c = Arc::clone(&fast_release);
    let fast_res = pool2.lookup_or_enqueue(
        k_race,
        PipelineKind::GraphicsOrMesh,
        "fast-link",
        1024,
        CompilePriority::Foreground,
        move || {
            fs_c.wait();
            fr_c.wait();
            Ok(100) // slower FastLink
        },
    );
    fast_start.wait();
    let lto_ticket = pool2
        .enqueue_background_upgrade(
            k_race,
            PipelineKind::GraphicsOrMesh,
            "lto-upgrade",
            1024,
            || Ok(200), // LTO completes first!
        )
        .expect("enqueue upgrade");
    assert_eq!(lto_ticket.wait().unwrap(), 200);
    fast_release.wait();
    if let LookupResult::Pending(t) = fast_res {
        let _ = t.wait().unwrap();
    }
    assert!(
        matches!(pool2.lookup(&k_race), Some(LookupResult::Ready(200))),
        "slower FastLink must NEVER downgrade already-Ready LTO slot"
    );

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&outside);
    let _ = fs::remove_dir_all(&jdir);
}

#[test]
fn large_module_gate_clamps_max_inflight_and_nonblocking_prewarm_yields_to_demand() {
    use vk_pipelines::large_gate::MAX_LARGE_MODULE_INFLIGHT_CAP;

    // Excessive caller override (e.g. 16 threads) MUST clamp to MAX_LARGE_MODULE_INFLIGHT_CAP
    // so mega-compute compiles never thrash CPU/L3 across 16 simultaneous threads.
    let gate = Arc::new(LargeModuleGate::new(LargeModuleGateConfig {
        threshold_bytes: 256 * 1024,
        ram_budget_bytes: Some(16 * 1024 * 1024 * 1024),
        max_inflight: 16,
    }));
    assert_eq!(gate.max_inflight(), MAX_LARGE_MODULE_INFLIGHT_CAP);

    // Non-blocking prewarm admission caps concurrent large prewarm compiles at max_inflight / 2,
    // leaving foreground slots immediately open.
    let pre1 = gate
        .try_enter_prewarm(512 * 1024)
        .expect("first large prewarm admitted");
    let pre2 = gate
        .try_enter_prewarm(512 * 1024)
        .expect("second large prewarm admitted");
    assert!(
        gate.try_enter_prewarm(512 * 1024).is_none(),
        "third concurrent large prewarm must yield to preserve foreground headroom"
    );
    // Foreground compile still enters immediately alongside the 2 active prewarm compiles!
    let fg1 = gate.enter(512 * 1024, CompilePriority::Foreground);
    assert_eq!(gate.stats().inflight, 3);
    drop(fg1);
    drop(pre2);
    drop(pre1);

    // Active foreground demand scope blocks BOTH large and small non-blocking prewarm admissions
    // and resumes immediately on drop.
    {
        let _demand = gate.enter_demand_scope();
        assert!(gate.has_foreground_demand());
        assert!(gate.try_enter_prewarm(512 * 1024).is_none());
        assert!(gate.try_enter_prewarm(4 * 1024).is_none());
    }
    assert!(!gate.has_foreground_demand());
    assert!(gate.try_enter_prewarm(512 * 1024).is_some());
    assert!(gate.try_enter_prewarm(4 * 1024).is_some());
    assert_eq!(gate.stats().inflight, 0);
}

#[test]
fn compiler_pool_promotes_queued_prewarm_reserves_foreground_worker_and_yields_on_demand() {
    let gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
        mode: CompileGateMode::Off,
        ..CompileGateConfig::default()
    }));
    let large = Arc::new(LargeModuleGate::new(LargeModuleGateConfig {
        threshold_bytes: 256 * 1024,
        ram_budget_bytes: Some(8 * 1024 * 1024 * 1024),
        max_inflight: 4,
    }));

    // 1. In-place Foreground promotion jumps a queued Prewarm job ahead of earlier Prewarm backlog
    //    (zero FIFO head-of-line blocking!).
    let pool1: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 1,
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        Arc::clone(&gate),
        Arc::clone(&large),
    )
    .expect("1-worker pool");

    let order = Arc::new(parking_lot::Mutex::new(Vec::<u32>::new()));
    let hold_start = Arc::new(Barrier::new(2));
    let hold_release = Arc::new(Barrier::new(2));
    {
        let hs = Arc::clone(&hold_start);
        let hr = Arc::clone(&hold_release);
        let ord = Arc::clone(&order);
        let _ = pool1.lookup_or_enqueue(
            [1u8; 32],
            PipelineKind::Compute,
            "blocker",
            1024,
            CompilePriority::Foreground,
            move || {
                hs.wait();
                hr.wait();
                ord.lock().push(0);
                Ok(0)
            },
        );
    }
    hold_start.wait();

    let mut pre_tickets = Vec::new();
    for idx in 1u32..=5 {
        let mut key = [0u8; 32];
        key[0] = 50 + idx as u8;
        let ord = Arc::clone(&order);
        let res = pool1.lookup_or_enqueue(
            key,
            PipelineKind::Compute,
            format!("prewarm-{idx}"),
            1024,
            CompilePriority::Prewarm,
            move || {
                ord.lock().push(idx);
                Ok(idx)
            },
        );
        if let LookupResult::Pending(t) = res {
            pre_tickets.push((key, t));
        }
    }

    // Promote the LAST prewarm job (#5) via Foreground lookup_or_enqueue!
    let promoted_key = pre_tickets[4].0;
    let promoted_res = pool1.lookup_or_enqueue(
        promoted_key,
        PipelineKind::Compute,
        "promoted-5",
        1024,
        CompilePriority::Foreground,
        || unreachable!("promoted lookup must reuse existing queued job"),
    );
    assert!(matches!(promoted_res, LookupResult::Pending(_)));
    hold_release.wait();
    for (_, t) in pre_tickets {
        let _ = t.wait().expect("prewarm job completed");
    }
    let executed = order.lock().clone();
    assert_eq!(executed[0], 0, "blocker finishes first");
    assert_eq!(
        executed[1], 5,
        "promoted Prewarm job #5 MUST jump ahead of queued Prewarm jobs #1..#4 (got {executed:?})"
    );
    pool1.shutdown();

    // 2. Multi-worker pool reserves worker capacity for Foreground while Prewarm is busy.
    let pool2: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 2,
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        Arc::clone(&gate),
        Arc::clone(&large),
    )
    .expect("2-worker pool");

    let pre_started = Arc::new(Barrier::new(2));
    let pre_release = Arc::new(Barrier::new(2));
    let ps_c = Arc::clone(&pre_started);
    let pr_c = Arc::clone(&pre_release);
    let pre_a = pool2.lookup_or_enqueue(
        [80u8; 32],
        PipelineKind::Compute,
        "pre-a",
        1024,
        CompilePriority::Prewarm,
        move || {
            ps_c.wait();
            pr_c.wait();
            Ok(80)
        },
    );
    let pre_b = pool2.lookup_or_enqueue(
        [81u8; 32],
        PipelineKind::Compute,
        "pre-b",
        1024,
        CompilePriority::Prewarm,
        || Ok(81),
    );
    pre_started.wait();

    // Finding #4: `promote_to_foreground` MUST return `false` for a `Prewarm` job whose `build_fn`
    // is already actively running (never over-counting promotions or misreporting `trying_prewarm`).
    assert!(
        !pool2.promote_to_foreground(&[80u8; 32]),
        "promote_to_foreground must return false while Prewarm build_fn is already executing"
    );

    // Even with 2 Prewarm jobs submitted (1 active, 1 queued), Worker 1 is reserved for Foreground!
    let fg_res = pool2.lookup_or_enqueue(
        [82u8; 32],
        PipelineKind::Compute,
        "fg-preempt",
        1024,
        CompilePriority::Foreground,
        || Ok(82),
    );
    let fg_val = match fg_res {
        LookupResult::Pending(t) => t
            .wait_timeout(Duration::from_secs(2))
            .expect("Foreground MUST complete immediately on reserved worker while Prewarm is blocked")
            .expect("fg ok"),
        LookupResult::Ready(v) => v,
        LookupResult::Failed(e) => panic!("fg failed: {e}"),
    };
    assert_eq!(fg_val, 82);
    pre_release.wait();
    for res in [pre_a, pre_b] {
        if let LookupResult::Pending(t) = res {
            let _ = t.wait().expect("prewarm finished");
        }
    }
    pool2.shutdown();

    // 3. Zero deadlock on 1-worker pool when LargeModuleDemandGuard is active + large Prewarm queued.
    let pool3: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 1,
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        gate,
        Arc::clone(&large),
    )
    .expect("demand-yield 1-worker pool");
    let demand = large.enter_demand_scope();
    let pre_big = pool3.lookup_or_enqueue(
        [90u8; 32],
        PipelineKind::Compute,
        "pre-big",
        512 * 1024,
        CompilePriority::Prewarm,
        || Ok(90),
    );
    let fg_big = pool3.lookup_or_enqueue(
        [91u8; 32],
        PipelineKind::Compute,
        "fg-big",
        512 * 1024,
        CompilePriority::Foreground,
        || Ok(91),
    );
    let fg_big_val = match fg_big {
        LookupResult::Pending(t) => t
            .wait_timeout(Duration::from_secs(2))
            .expect("Foreground large compile must not deadlock against queued large Prewarm under demand")
            .expect("fg_big ok"),
        LookupResult::Ready(v) => v,
        LookupResult::Failed(e) => panic!("fg_big failed: {e}"),
    };
    assert_eq!(fg_big_val, 91);
    if let LookupResult::Pending(ref t) = pre_big {
        assert!(
            t.poll().is_none(),
            "Prewarm job must yield while LargeModuleDemandGuard is held"
        );
    }
    drop(demand);
    pool3.notify_workers();
    if let LookupResult::Pending(t) = pre_big {
        assert_eq!(
            t.wait_timeout(Duration::from_secs(2))
                .expect("Prewarm must resume after demand guard drops")
                .expect("pre_big ok"),
            90
        );
    }
    pool3.shutdown();

    // 4. Small prewarm shaders queued behind an unadmitted large prewarm shader MUST NOT be
    //    head-of-line starved when `LargeModuleGate` prewarm slots are full!
    let pool4: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 6, // max_prewarm_workers = 3 > prewarm_max_inflight = 2
            stack_size_bytes: WORKER_STACK_SIZE_BYTES,
        },
        Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
            mode: CompileGateMode::Off,
            ..CompileGateConfig::default()
        })),
        Arc::clone(&large),
    )
    .expect("6-worker pool");
    let big_started = Arc::new(Barrier::new(3)); // 2 active large prewarm workers + test thread
    let big_release = Arc::new(Barrier::new(3));
    let mut big_res = Vec::new();
    for idx in 0..2u8 {
        let bs = Arc::clone(&big_started);
        let br = Arc::clone(&big_release);
        big_res.push(pool4.lookup_or_enqueue(
            [110 + idx; 32],
            PipelineKind::Compute,
            format!("big-pre-{idx}"),
            512 * 1024,
            CompilePriority::Prewarm,
            move || {
                bs.wait();
                br.wait();
                Ok(u32::from(idx))
            },
        ));
    }
    big_started.wait();

    // Queue a 3rd large prewarm job (head of prewarm_queue, blocked by prewarm_max_inflight == 2),
    // followed by a small prewarm job (`< threshold_bytes`). The 3rd prewarm worker must run the
    // small prewarm job immediately without starving behind the 3rd large prewarm job!
    let big_third = pool4.lookup_or_enqueue(
        [112u8; 32],
        PipelineKind::Compute,
        "big-pre-2",
        512 * 1024,
        CompilePriority::Prewarm,
        || Ok(2),
    );
    let small_behind_big = pool4.lookup_or_enqueue(
        [113u8; 32],
        PipelineKind::Compute,
        "small-pre-behind-big",
        4 * 1024,
        CompilePriority::Prewarm,
        || Ok(113),
    );
    let small_val = match small_behind_big {
        LookupResult::Pending(t) => t
            .wait_timeout(Duration::from_secs(2))
            .expect("small Prewarm behind blocked large Prewarm must NOT be head-of-line starved")
            .expect("small ok"),
        LookupResult::Ready(v) => v,
        LookupResult::Failed(e) => panic!("small failed: {e}"),
    };
    assert_eq!(small_val, 113);

    big_release.wait();
    for res in big_res.into_iter().chain(std::iter::once(big_third)) {
        if let LookupResult::Pending(t) = res {
            let _ = t.wait().expect("big prewarm finished");
        }
    }
    pool4.shutdown();
}

#[test]
fn decode_blob_b_maps_xbox_rect_list_topology_19() {
    use vk_pipelines::{PrimitiveTopologyKind, decode_blob_b_to_vk};
    use vk_rdna_decode::BlobBState;

    // Xbox D3D12X `D3D_PRIMITIVE_TOPOLOGY_RECTLIST` = 19.
    let blob_b = BlobBState {
        topology_type: 19,
        ..BlobBState::default()
    };
    let (_formats, topo, _samples, _vi) = decode_blob_b_to_vk(&blob_b);
    assert_eq!(
        topo,
        PrimitiveTopologyKind::RectList,
        "Blob B topology_type == 19 must decode to PrimitiveTopologyKind::RectList"
    );
}

#[test]
fn stage_link_map_triviality_and_hash_discriminate_remaps_and_flags() {
    use vk_pipelines::provider::{stage_link_map_hash, stage_link_map_is_non_trivial};
    use vk_shader_compiler::{StageLinkEntry, StageLinkMap};

    let smooth = |location: u32| StageLinkEntry {
        location,
        flat: false,
        per_primitive: false,
        fp16: false,
        pack2: false,
    };

    let empty = StageLinkMap::default();
    assert!(!stage_link_map_is_non_trivial(&empty));
    assert_eq!(stage_link_map_hash(&empty), 0);

    let mut identity = StageLinkMap::default();
    identity.ps_attr_to_loc.insert(0, smooth(0));
    identity.producer_param_to_loc.insert(0, smooth(0));
    assert!(
        !stage_link_map_is_non_trivial(&identity),
        "identity smooth mapping must stay trivial so warm stage_link_hash == 0 caches are preserved"
    );
    assert_eq!(stage_link_map_hash(&identity), 0);

    let mut remapped_a = StageLinkMap::default();
    remapped_a.ps_attr_to_loc.insert(0, smooth(1));
    assert!(stage_link_map_is_non_trivial(&remapped_a));
    let h_a = stage_link_map_hash(&remapped_a);
    assert_ne!(h_a, 0);

    let mut remapped_b = StageLinkMap::default();
    remapped_b.ps_attr_to_loc.insert(0, smooth(2));
    let h_b = stage_link_map_hash(&remapped_b);
    assert_ne!(h_b, 0);
    assert_ne!(h_a, h_b, "distinct location remaps must produce distinct hashes");

    let mut flat_id = StageLinkMap::default();
    let mut flat_entry = smooth(0);
    flat_entry.flat = true;
    flat_id.ps_attr_to_loc.insert(0, flat_entry);
    assert!(
        stage_link_map_is_non_trivial(&flat_id),
        "flat flag on identity location must be treated as non-trivial"
    );
    assert_ne!(stage_link_map_hash(&flat_id), 0);
    assert_ne!(stage_link_map_hash(&flat_id), h_a);

    let with_bary = StageLinkMap {
        bary_fallback_loc: Some(3),
        ..StageLinkMap::default()
    };
    assert!(stage_link_map_is_non_trivial(&with_bary));
    assert_ne!(stage_link_map_hash(&with_bary), 0);

    let mut with_f16 = StageLinkMap::default();
    with_f16.f16_half_locs.insert((0, 1), 4);
    assert!(stage_link_map_is_non_trivial(&with_f16));
    assert_ne!(stage_link_map_hash(&with_f16), 0);
}

#[test]
fn online_rust_provider_isolates_cache_and_remaps_locations_across_stage_link_maps() {
    use vk_pipelines::provider::stage_link_map_hash;
    use vk_shader_compiler::{StageLinkEntry, StageLinkMap};

    /// Collects every `OpDecorate <id> Location <loc>` literal whose `<id>` is an `Input` global.
    fn collect_input_locations(words: &[u32]) -> Vec<u32> {
        let mut input_vars = std::collections::HashSet::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xFFFF) as u16;
            // OpVariable (59): [res_ty, res_id, storage_class]
            if opc == op::VARIABLE && wc >= 4 && words[i + 3] == StorageClass::Input as u32 {
                input_vars.insert(words[i + 2]);
            }
            i += wc;
        }
        let mut locs = Vec::new();
        let mut i = 5usize;
        while i < words.len() {
            let wc = (words[i] >> 16) as usize;
            let opc = (words[i] & 0xFFFF) as u16;
            // OpDecorate (71): [target_id, decoration (30 = Location), literal]
            if opc == op::DECORATE
                && wc >= 4
                && words[i + 2] == 30
                && input_vars.contains(&words[i + 1])
            {
                locs.push(words[i + 3]);
            }
            i += wc;
        }
        locs.sort_unstable();
        locs.dedup();
        locs
    }

    // Minimal clean-room RDNA2 fragment shader interpolating `attr0.x` into `mrt0`:
    //   v_interp_p1_f32 v2, v0, attr0.x
    //   v_interp_p2_f32 v2, v1, attr0.x
    //   exp mrt0 v2, v2, v2, v2 done vm
    //   s_endpgm
    let ps_words: [u32; 5] = [
        (0x32u32 << 26) | (2 << 18),                 // v_interp_p1_f32 v2, v0, attr0.x
        (0x32u32 << 26) | (2 << 18) | (1 << 16) | 1, // v_interp_p2_f32 v2, v1, attr0.x
        0xF800_180F,                                 // exp mrt0 en=0xF done vm
        (2 << 24) | (2 << 16) | (2 << 8) | 2,        // v2, v2, v2, v2
        0xBF81_0000,                                 // s_endpgm
    ];
    let ps_bytes: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let caps = TargetCaps::default();
    let provider = OnlineRustSpirvProvider::new(caps, ValidatedDigestTable::allow_all(), None)
        .expect("create online provider");

    let base_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let req = ShaderRequest {
        shader_id: "synthetic-ps-link-cache-test".to_owned(),
        raw_rdna_bytes: Some(ps_bytes),
        spec_key: base_key,
    };

    // 1. Identity compile (no link map) -> reads Location 0, stage_link_hash == 0.
    let art_loc0 = provider
        .resolve_with_header_and_link_map(&req, None, None)
        .expect("compile identity PS");
    assert_eq!(art_loc0.manifest.stage_link_hash, 0);
    assert_eq!(
        collect_input_locations(&art_loc0.spirv),
        vec![0],
        "identity PS must bind attr0 to Location 0"
    );

    // 2. Remapped compile (attr0 -> Location 1) with caller leaving req.spec_key.stage_link_hash == 0:
    //    provider MUST derive stage_link_hash, bypass the Location-0 cache entry, and emit Location 1.
    let mut link_loc1 = StageLinkMap::default();
    link_loc1.ps_attr_to_loc.insert(
        0,
        StageLinkEntry {
            location: 1,
            flat: false,
            per_primitive: false,
            fp16: false,
            pack2: false,
        },
    );
    let expected_hash = stage_link_map_hash(&link_loc1);
    assert_ne!(expected_hash, 0);

    let art_loc1 = provider
        .resolve_with_header_and_link_map(&req, None, Some(&link_loc1))
        .expect("compile remapped PS");
    assert_eq!(art_loc1.manifest.stage_link_hash, expected_hash);
    assert_ne!(
        art_loc1.spec_digest, art_loc0.spec_digest,
        "remapped stage link must produce a distinct spec_digest"
    );
    assert_ne!(
        art_loc1.spirv_blake3, art_loc0.spirv_blake3,
        "remapped stage link must produce distinct SPIR-V"
    );
    assert_eq!(
        collect_input_locations(&art_loc1.spirv),
        vec![1],
        "remapped PS must bind attr0 to Location 1 (not Location 0)"
    );

    // 3. Re-querying identity compile still hits Location 0 cleanly (zero reverse cache aliasing).
    let art_loc0_again = provider
        .resolve_with_header_and_link_map(&req, None, None)
        .expect("re-resolve identity PS");
    assert_eq!(art_loc0_again.spirv_blake3, art_loc0.spirv_blake3);
    assert_eq!(collect_input_locations(&art_loc0_again.spirv), vec![0]);

    // 4. Reusing a request carrying a stale non-zero `spec_key.stage_link_hash` with a DIFFERENT
    //    `StageLinkMap` (attr0 -> Location 2) or a trivial `StageLinkMap::default()` MUST overwrite
    //    `stage_link_hash` from the passed `link_map` rather than tagging the artifact with stale metadata.
    let mut stale_req = req.clone();
    stale_req.spec_key.stage_link_hash = expected_hash;
    let mut link_loc2 = StageLinkMap::default();
    link_loc2.ps_attr_to_loc.insert(
        0,
        StageLinkEntry {
            location: 2,
            flat: false,
            per_primitive: false,
            fp16: false,
            pack2: false,
        },
    );
    let expected_hash_loc2 = stage_link_map_hash(&link_loc2);
    assert_ne!(expected_hash_loc2, expected_hash);

    let art_loc2 = provider
        .resolve_with_header_and_link_map(&stale_req, None, Some(&link_loc2))
        .expect("compile remapped PS with stale request hash");
    assert_eq!(art_loc2.manifest.stage_link_hash, expected_hash_loc2);
    assert_ne!(art_loc2.spec_digest, art_loc1.spec_digest);
    assert_eq!(
        collect_input_locations(&art_loc2.spirv),
        vec![2],
        "stale request hash must not alias Location 1 cache or corrupt Location 2 emit"
    );

    let trivial_map = StageLinkMap::default();
    let art_trivial = provider
        .resolve_with_header_and_link_map(&stale_req, None, Some(&trivial_map))
        .expect("compile trivial link_map with stale request hash");
    assert_eq!(
        art_trivial.manifest.stage_link_hash, 0,
        "trivial StageLinkMap must reset stale non-zero stage_link_hash back to 0"
    );
    assert_eq!(collect_input_locations(&art_trivial.spirv), vec![0]);
}

#[test]
fn offline_spirv_provider_enforces_stage_link_hash_on_memory_disk_and_fallback() {
    use vk_pipelines::provider::stage_link_map_hash;
    use vk_shader_compiler::{StageLinkEntry, StageLinkMap};

    let dir = unique_temp_dir("offline_stage_link_hash");
    let frag_spv = make_fragment_spv(false, false);
    let frag_bytes: Vec<u8> = frag_spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(dir.join("ps_unlinked.spv"), &frag_bytes).expect("write ps_unlinked.spv");
    fs::write(dir.join("ps_linked.spv"), &frag_bytes).expect("write ps_linked.spv");

    let mut link_loc1 = StageLinkMap::default();
    link_loc1.ps_attr_to_loc.insert(
        0,
        StageLinkEntry {
            location: 1,
            flat: false,
            per_primitive: false,
            fp16: false,
            pack2: false,
        },
    );
    let linked_hash = stage_link_map_hash(&link_loc1);
    assert_ne!(linked_hash, 0);

    let base_manifest = ShaderArtifactManifest {
        manifest_version: CURRENT_MANIFEST_VERSION,
        src_sha256: "00".repeat(32),
        fssm_sha256: None,
        translator_rev: "vk-shader-compiler-rust".to_owned(),
        shader_abi_version: COMPILER_ABI_VERSION,
        stage: ShaderStageKind::Fragment,
        root_window: None,
        push_constant_bytes: 152,
        pc_tail_ubo: false,
        mesh_compute: false,
        bary_fallback: false,
        wave_mode: WaveMode::NativeWave32,
        int64_addresses: false,
        writes_buffer: false,
        integer_dot_fallback: false,
        f16_interp_fallback: false,
        texel_offset_fallback: false,
        address_guard: false,
        descriptor_hash: "Fnv1a".to_owned(),
        descriptor_table: "Tagged".to_owned(),
        required_set0_bindings: Vec::new(),
        required_features: Vec::new(),
        stage_link_hash: 0,
        exports_depth_or_stencil: false,
        uses_post_depth_coverage: false,
        early_fragment_tests: false,
        literal_samplers: Vec::new(),
        spirv_path: Some("ps_unlinked.spv".to_owned()),
    };
    let linked_manifest = ShaderArtifactManifest {
        stage_link_hash: linked_hash,
        spirv_path: Some("ps_linked.spv".to_owned()),
        ..base_manifest.clone()
    };

    let mut entries = rustc_hash::FxHashMap::default();
    entries.insert("disk_unlinked".to_owned(), base_manifest.clone());
    entries.insert("disk_linked".to_owned(), linked_manifest.clone());
    let index = OfflineShaderIndex {
        manifest_version: CURRENT_MANIFEST_VERSION,
        entries,
    };
    fs::write(
        dir.join("index.json"),
        serde_json::to_string_pretty(&index).expect("serialize index"),
    )
    .expect("write index.json");

    let compat = ManifestCompatibility {
        expected_abi_version: COMPILER_ABI_VERSION,
        expected_pc_tail_ubo: false,
        max_push_constant_bytes: 160,
        allow_int64_addresses: false,
        require_mesh_compute: false,
        require_bary_fallback: false,
        pinned_translator_rev: None,
    };
    let offline = Arc::new(OfflineSpirvProvider::from_dir(&dir, compat).expect("load offline dir"));
    offline.register_memory("mem_unlinked", base_manifest.clone(), frag_spv.clone());
    offline.register_memory("mem_linked", linked_manifest, frag_spv);

    let caps = TargetCaps::default();
    let key_unlinked = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let mut key_linked = key_unlinked.clone();
    key_linked.stage_link_hash = linked_hash;
    let mut key_other_linked = key_unlinked.clone();
    key_other_linked.stage_link_hash = linked_hash ^ 0x5A5A;

    // 1. Both in-memory and disk-index offline entries with stage_link_hash == 0 accept 0
    //    and MUST reject non-zero stage_link_hash requests.
    for id in ["mem_unlinked", "disk_unlinked"] {
        assert!(
            offline
                .resolve(&ShaderRequest {
                    shader_id: id.into(),
                    raw_rdna_bytes: None,
                    spec_key: key_unlinked.clone(),
                })
                .is_ok(),
            "{id}: exact stage_link_hash == 0 must succeed"
        );
        let err = offline
            .resolve(&ShaderRequest {
                shader_id: id.into(),
                raw_rdna_bytes: None,
                spec_key: key_linked.clone(),
            })
            .expect_err("unlinked offline entry must be rejected for linked request");
        assert!(
            matches!(err, PipelineError::ManifestIncompatible { .. }),
            "{id}: expected ManifestIncompatible, got {err:?}"
        );
    }

    // 2. Linked offline entries accept exact match and reject both 0 and mismatched non-zero hashes.
    for id in ["mem_linked", "disk_linked"] {
        assert!(
            offline
                .resolve(&ShaderRequest {
                    shader_id: id.into(),
                    raw_rdna_bytes: None,
                    spec_key: key_linked.clone(),
                })
                .is_ok(),
            "{id}: exact non-zero stage_link_hash must succeed"
        );
        for wrong_key in [&key_unlinked, &key_other_linked] {
            let err = offline
                .resolve(&ShaderRequest {
                    shader_id: id.into(),
                    raw_rdna_bytes: None,
                    spec_key: wrong_key.clone(),
                })
                .expect_err("mismatched stage_link_hash must be rejected");
            assert!(matches!(err, PipelineError::ManifestIncompatible { .. }));
        }
    }

    // 3. `OnlineRustSpirvProvider::resolve_with_header_and_link_map` fallback MUST pass
    //    `effective_key` (with derived `stage_link_hash`) to offline fallback so an unlinked
    //    `stage_link_hash == 0` offline entry is never silently returned for a linked request.
    let ps_words: [u32; 5] = [
        (0x32u32 << 26) | (2 << 18),
        (0x32u32 << 26) | (2 << 18) | (1 << 16) | 1,
        0xF800_180F,
        (2 << 24) | (2 << 16) | (2 << 8) | 2,
        0xBF81_0000,
    ];
    let ps_bytes: Vec<u8> = ps_words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let online_strict = OnlineRustSpirvProvider::new(
        caps,
        ValidatedDigestTable::require_validated(std::iter::empty()),
        Some(Arc::clone(&offline)),
    )
    .expect("create strict online provider");
    let req_zero_hash = ShaderRequest {
        shader_id: "mem_unlinked".into(),
        raw_rdna_bytes: Some(ps_bytes),
        spec_key: key_unlinked.clone(),
    };
    let fb_err = online_strict
        .resolve_with_header_and_link_map(&req_zero_hash, None, Some(&link_loc1))
        .expect_err("fallback must reject unlinked offline shader when link_map is non-trivial");
    assert!(
        matches!(fb_err, PipelineError::ManifestIncompatible { .. }),
        "fallback must reject unlinked offline shader with ManifestIncompatible, got {fb_err:?}"
    );

    // 4. Early `raw_rdna_bytes: None` fallback path must ALSO enforce derived `stage_link_hash`.
    let req_no_bytes = ShaderRequest {
        shader_id: "mem_unlinked".into(),
        raw_rdna_bytes: None,
        spec_key: key_unlinked.clone(),
    };
    let fb_none_err = online_strict
        .resolve_with_header_and_link_map(&req_no_bytes, None, Some(&link_loc1))
        .expect_err("raw_rdna_bytes: None fallback must reject unlinked offline shader");
    assert!(
        matches!(fb_none_err, PipelineError::ManifestIncompatible { .. }),
        "raw_rdna_bytes: None fallback must return ManifestIncompatible, got {fb_none_err:?}"
    );
    let req_no_bytes_linked = ShaderRequest {
        shader_id: "mem_linked".into(),
        raw_rdna_bytes: None,
        spec_key: key_unlinked,
    };
    assert!(
        online_strict
            .resolve_with_header_and_link_map(&req_no_bytes_linked, None, Some(&link_loc1))
            .is_ok(),
        "raw_rdna_bytes: None fallback must accept offline shader matching derived stage_link_hash"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn adaptive_compile_gate_short_waits_accumulate_and_disarm_within_default_budget() {
    let clock = Arc::new(FakeClock::new(10_000));
    let gate = Arc::new(AdaptiveCompileGate::with_clock(
        CompileGateConfig::default(),
        Arc::clone(&clock),
    ));

    // 1. Accumulate 62 short 4 ms prewarm waits (248 ms < 250 ms default budget, and strictly
    //    deterministic: each create finishes before the budget trips). Then add one more 4 ms
    //    wait that crosses the 250 ms budget while the compile is STILL active in driver,
    //    proving >64-entry rolling window accounting works without dropping short waits.
    for i in 0..62u32 {
        let cg = gate.enter_compile(CompileCreateInfo::new(
            PipelineKind::GraphicsOrMesh,
            format!("short-prewarm-{i}"),
            2048,
        ));
        let g_s = Arc::clone(&gate);
        let t_sub = thread::spawn(move || {
            let sg = g_s.enter_submit(true);
            assert!(!sg.went_ahead(), "wait {i} must complete before 250 ms budget");
            drop(sg);
        });
        while gate.waiting_submits() == 0 {
            thread::yield_now();
        }
        clock.advance_ms(4);
        drop(cg);
        t_sub.join().expect("short submit join");
        clock.advance_ms(20);
    }

    // 2. Wait #63 + #64 push total >64 entries and cross the 250 ms default probe budget while
    //    `cg_probe1` remains in driver, recording Quick Probe #1 deterministically.
    let cg_probe1 = gate.enter_compile(CompileCreateInfo::new(
        PipelineKind::GraphicsOrMesh,
        "probe-1",
        2048,
    ));
    let g_p1 = Arc::clone(&gate);
    let t_p1 = thread::spawn(move || {
        let sg = g_p1.enter_submit(true);
        assert!(sg.went_ahead(), "submit crossing 250 ms budget must probe");
        g_p1.clock().advance_ms(2);
        drop(sg);
    });
    while gate.waiting_submits() == 0 {
        thread::yield_now();
    }
    clock.advance_ms(4);
    gate.notify_clock_advanced();
    t_p1.join().expect("probe 1 join");
    drop(cg_probe1);

    // 3. Advance past `probe_span_ms` (1,000 ms) while still inside the 10 s window so the second
    //    quick concurrent probe disarms `GraphicsOrMesh` to `DriverDoesNotHold`.
    clock.advance_ms(1_100);
    let cg_final = gate.enter_compile(CompileCreateInfo::new(
        PipelineKind::GraphicsOrMesh,
        "probe-disarm",
        2048,
    ));
    let sg_final = gate.enter_submit(true);
    assert!(
        sg_final.went_ahead(),
        "second probe inside rolling window should go ahead immediately"
    );
    clock.advance_ms(2);
    drop(sg_final);
    drop(cg_final);

    assert_eq!(
        gate.verdict(PipelineKind::GraphicsOrMesh),
        GateVerdict::DriverDoesNotHold,
        "GraphicsOrMesh must disarm after two quick probes across probe_span_ms"
    );
}

#[test]
fn compiler_pool_active_presentation_throttles_prewarm_to_one_while_preserving_foreground() {
    let gate = Arc::new(AdaptiveCompileGate::new(CompileGateConfig {
        mode: CompileGateMode::Off,
        ..CompileGateConfig::default()
    }));
    let large_gate = Arc::new(LargeModuleGate::new(LargeModuleGateConfig::default()));
    let pool: PipelineCompilerPool<u32> = PipelineCompilerPool::new(
        CompilerPoolConfig {
            worker_count: 4,
            ..CompilerPoolConfig::default()
        },
        gate,
        large_gate,
    )
    .expect("create 4-worker pool");

    // Idle (before any frame is presented): full background prewarm concurrency (`4 / 2 = 2`).
    assert!(!pool.is_actively_presenting());
    assert_eq!(pool.effective_max_prewarm_workers(), 2);

    // Prove 2 prewarm jobs run concurrently when idle.
    let idle_barrier = Arc::new(Barrier::new(2));
    let mut idle_tickets = Vec::new();
    for i in 0..2u8 {
        let b = Arc::clone(&idle_barrier);
        let key = [0xA0 + i; 32];
        match pool.lookup_or_enqueue(
            key,
            PipelineKind::GraphicsOrMesh,
            "idle-prewarm",
            1024,
            CompilePriority::Prewarm,
            move || {
                b.wait();
                Ok(u32::from(i))
            },
        ) {
            LookupResult::Pending(t) => idle_tickets.push(t),
            other => panic!("expected Pending, got {other:?}"),
        }
    }
    for t in idle_tickets {
        t.wait().expect("idle prewarm must complete concurrently");
    }

    // Active presentation: `note_frame_presented()` caps concurrent `Prewarm` workers to 1,
    // while reserved normal-priority `Foreground` workers remain immediately available.
    pool.note_frame_presented();
    assert!(pool.is_actively_presenting());
    assert_eq!(pool.effective_max_prewarm_workers(), 1);

    let active_prewarm = Arc::new(AtomicUsize::new(0));
    let max_active_prewarm = Arc::new(AtomicUsize::new(0));
    let fg_started = Arc::new(Barrier::new(2));
    let release_prewarm = Arc::new(Barrier::new(2));

    let ap1 = Arc::clone(&active_prewarm);
    let mp1 = Arc::clone(&max_active_prewarm);
    let rel1 = Arc::clone(&release_prewarm);
    let p1 = match pool.lookup_or_enqueue(
        [0xB1; 32],
        PipelineKind::GraphicsOrMesh,
        "active-prewarm-1",
        1024,
        CompilePriority::Prewarm,
        move || {
            let cur = ap1.fetch_add(1, Ordering::SeqCst) + 1;
            mp1.fetch_max(cur, Ordering::SeqCst);
            rel1.wait();
            ap1.fetch_sub(1, Ordering::SeqCst);
            Ok(1)
        },
    ) {
        LookupResult::Pending(t) => t,
        other => panic!("expected Pending p1, got {other:?}"),
    };

    let ap2 = Arc::clone(&active_prewarm);
    let mp2 = Arc::clone(&max_active_prewarm);
    let p2 = match pool.lookup_or_enqueue(
        [0xB2; 32],
        PipelineKind::GraphicsOrMesh,
        "active-prewarm-2",
        1024,
        CompilePriority::Prewarm,
        move || {
            let cur = ap2.fetch_add(1, Ordering::SeqCst) + 1;
            mp2.fetch_max(cur, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(10));
            ap2.fetch_sub(1, Ordering::SeqCst);
            Ok(2)
        },
    ) {
        LookupResult::Pending(t) => t,
        other => panic!("expected Pending p2, got {other:?}"),
    };

    // Wait until prewarm #1 is running, then confirm prewarm #2 is held back while a Foreground
    // compile runs immediately on a reserved normal-priority foreground worker!
    while active_prewarm.load(Ordering::SeqCst) == 0 {
        thread::yield_now();
    }
    thread::sleep(Duration::from_millis(25));
    assert_eq!(
        max_active_prewarm.load(Ordering::SeqCst),
        1,
        "active presentation must cap concurrent Prewarm workers to 1"
    );

    let fgs = Arc::clone(&fg_started);
    let fg_ticket = match pool.lookup_or_enqueue(
        [0xC1; 32],
        PipelineKind::GraphicsOrMesh,
        "urgent-fg",
        1024,
        CompilePriority::Foreground,
        move || {
            fgs.wait();
            Ok(99)
        },
    ) {
        LookupResult::Pending(t) => t,
        other => panic!("expected Pending fg, got {other:?}"),
    };
    fg_started.wait();
    assert_eq!(fg_ticket.wait().expect("fg ticket"), 99);

    release_prewarm.wait();
    assert_eq!(p1.wait().expect("p1"), 1);
    assert_eq!(p2.wait().expect("p2"), 2);
    assert_eq!(
        max_active_prewarm.load(Ordering::SeqCst),
        1,
        "concurrent Prewarm count must never exceed 1 during active presentation"
    );
    pool.shutdown();
}

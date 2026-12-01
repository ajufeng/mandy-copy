//! Live Vulkan 1.3/1.4 + Khronos Validation Layers (VVL) + Synchronization Validation tests
//! for `vk-pipelines`.
//!
//! ALWAYS pin Raphael iGPU (`1002:164e!`):
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-pipelines --offline`

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ash::vk;
use vk_backend::{
    BindlessConfig, DeviceConfig, InstanceConfig, PipelineLayoutMode, QuirkOverrides, SurfaceMode,
    UnifiedPipelineLayout, ValidationMode, VulkanDevice, VulkanInstance,
};
use vk_pipelines::{
    BlobAPsoState, CompilePriority, ComputePsoDesc, GraphicsPsoDesc, LookupResult,
    OnlineRustSpirvProvider, PipelineBuildMode, PipelineLibrary, PipelineLibraryConfig,
    PsoSideEffects, ShaderOrigin, ShaderProvider, ShaderRequest, ShaderStageInput,
    ValidatedDigestTable, target_caps_from_device,
};
use vk_rdna_decode::blob_a::STATE_A_TAG;
use vk_spv_emit::emit_module;
use vk_spv_ir::{
    AddressingModel, BuiltIn, ExecutionMode, IrBuilder, MemoryAccess, MemoryModel, ShaderStage,
    SpecKeyDigest, StorageClass, StructMember, VarDecorations, WaveSize,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "vk_pipelines_vvl_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn try_create_headless_device() -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-pipelines-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = match VulkanInstance::new(&inst_cfg) {
        Ok(i) => Arc::new(i),
        Err(err) => {
            eprintln!("SKIP: VulkanInstance::new unavailable: {err}");
            return None;
        }
    };
    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        quirk_overrides: QuirkOverrides::default(),
        ..DeviceConfig::default()
    };
    let device = match VulkanDevice::new(Arc::clone(&instance), &dev_cfg) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            eprintln!("SKIP: VulkanDevice::new unavailable: {err}");
            return None;
        }
    };
    Some((instance, device))
}

fn assert_zero_vvl_errors(instance: &VulkanInstance, ctx: &str) {
    let n = instance.validation_error_count();
    assert_eq!(
        n,
        0,
        "expected 0 VVL errors during {ctx}, got {n}: {:?}",
        instance.validation_errors()
    );
}

fn make_vertex_spv() -> Vec<u32> {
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
    let zero = b.const_f32(0.0);
    let one = b.const_f32(1.0);
    let pos = b.composite_construct(vec4_ty, &[zero, zero, zero, one]);
    b.store(pos_var, pos, MemoryAccess::NONE);
    b.ret();
    emit_module(&b.finish()).expect("emit vertex SPIR-V 1.5")
}

fn make_fragment_spv(early_depth: bool, conflicting_mask_slot: Option<bool>) -> Vec<u32> {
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
    // Optional valid Vulkan 1.3 block placing an `f32` at the exact `user_pixel_mask` byte offset
    // (`152` for PushConstant / `24` for Set 1 Binding 0 Tail UBO), exercising
    // `SampleMaskUnsupported` -> cached `sample_mask_failed` -> safe base PSO fallback with 0 VVL errors.
    let mut red = b.const_f32(1.0);
    if let Some(use_tail_ubo) = conflicting_mask_slot {
        let zero_u = b.const_u32(0);
        let (sc, var_id) = if use_tail_ubo {
            let ubo_struct = b.ty_struct(
                Some("ConflictTailUbo"),
                vec![StructMember::with_offset(f32_ty, 24)],
                true,
            );
            let (_, v) = b.add_global(
                StorageClass::Uniform,
                ubo_struct,
                VarDecorations {
                    descriptor_set: Some(1),
                    binding: Some(0),
                    ..Default::default()
                },
                Some("tail_ubo"),
            );
            (StorageClass::Uniform, v)
        } else {
            let pc_struct = b.ty_struct(
                Some("ConflictPc"),
                vec![StructMember::with_offset(f32_ty, 152)],
                true,
            );
            let (_, v) = b.add_global(
                StorageClass::PushConstant,
                pc_struct,
                VarDecorations::default(),
                Some("pc"),
            );
            (StorageClass::PushConstant, v)
        };
        let ptr_f32 = b.ty_ptr(sc, f32_ty);
        let elem_ptr = b.access_chain(ptr_f32, var_id, &[zero_u], vk_spv_ir::InstFlags::NONE);
        red = b.load(f32_ty, elem_ptr, MemoryAccess::NONE, vk_spv_ir::InstFlags::NONE);
    }
    let one = b.const_f32(1.0);
    let half = b.const_f32(0.5);
    let col = b.composite_construct(vec4_ty, &[red, half, half, one]);
    b.store(out_var, col, MemoryAccess::NONE);
    b.ret();
    emit_module(&b.finish()).expect("emit fragment SPIR-V 1.5")
}

/// Real RDNA2 machine code (`v_mov_b32_e32 v0, 1; s_endpgm`) compiled online via `vk-shader-compiler`.
fn compile_rdna2_compute_for_device(device: &VulkanDevice) -> ShaderStageInput {
    let target_caps = target_caps_from_device(device.caps());
    let provider = OnlineRustSpirvProvider::new(target_caps, ValidatedDigestTable::allow_all(), None)
        .expect("create online provider");
    let mut rdna = Vec::new();
    rdna.extend_from_slice(&0x7E00_0281u32.to_le_bytes()); // v_mov_b32_e32 v0, 1
    rdna.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
    let spec_key = target_caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let art = provider
        .resolve(&ShaderRequest {
            shader_id: "rdna2_live_compute".into(),
            raw_rdna_bytes: Some(rdna),
            spec_key,
        })
        .expect("online compile RDNA2 compute shader");
    assert_eq!(art.origin, ShaderOrigin::OnlineRustCompiler);
    ShaderStageInput::new(art.spirv, art.spec_digest, art.manifest.writes_buffer)
}

fn make_graphics_desc(vs: Vec<u32>, fs: Vec<u32>, blob_a_mask: u32) -> GraphicsPsoDesc {
    let mut raw_blob = vec![0u8; 380];
    raw_blob[0..4].copy_from_slice(&STATE_A_TAG.to_le_bytes());
    raw_blob[0x78..0x7C].copy_from_slice(&0x0000_000Fu32.to_le_bytes());
    raw_blob[0x7C..0x80].copy_from_slice(&0x00CC_0010u32.to_le_bytes());
    raw_blob[0xCC..0xD0].copy_from_slice(&blob_a_mask.to_le_bytes());
    let blob_a = BlobAPsoState::from_raw_blob_a(&raw_blob).expect("decode blob A");

    let mut desc = GraphicsPsoDesc {
        vertex_shader: Some(ShaderStageInput::new(vs, SpecKeyDigest::from_bytes([0x10; 32]), false)),
        fragment_shader: Some(ShaderStageInput::new(fs, SpecKeyDigest::from_bytes([0x20; 32]), false)),
        ..GraphicsPsoDesc::default()
    };
    desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    desc.rendering.depth_format = vk::Format::D32_SFLOAT;
    desc.rendering.read_only_dsv = true;
    desc.apply_blob_a(&blob_a);
    desc
}

#[test]
fn vvl_monolithic_compute_and_graphics_with_disk_cache_feedback() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };
    let cache_dir = unique_temp_dir("mono_cache");
    let bindless = BindlessConfig::from_capabilities(device.caps());
    let layout = Arc::new(
        UnifiedPipelineLayout::new(Arc::clone(&device), bindless, PipelineLayoutMode::Auto)
            .expect("create UnifiedPipelineLayout"),
    );

    let cs_stage = compile_rdna2_compute_for_device(&device);
    let cs_desc = ComputePsoDesc {
        shader: cs_stage,
        spec_params: None,
        side_effects: PsoSideEffects::default(),
    };
    let gfx_desc = make_graphics_desc(make_vertex_spv(), make_fragment_spv(true, None), 0x0F);

    // Cold run: creates pipelines and writes per-pipeline .vkcache files atomically.
    {
        let lib = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: Some(cache_dir.clone()),
                enable_gpl_fast_link: false, // explicitly exercise monolithic fallback
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("create PipelineLibrary cold");

        let cs_pso = lib.compile_compute_sync(&cs_desc).expect("cold compute PSO");
        assert_eq!(cs_pso.build_mode(), PipelineBuildMode::Monolithic);
        assert!(cs_pso.feedback().valid);
        assert!(!cs_pso.feedback().cache_hit, "cold build must not report cache hit");

        let gfx_pso = lib.compile_graphics_sync(&gfx_desc).expect("cold graphics PSO");
        assert_eq!(gfx_pso.build_mode(), PipelineBuildMode::Monolithic);
        assert!(gfx_pso.feedback().valid);
        assert!(
            gfx_pso.side_effects().is_cosmetic_stub_safe(),
            "read-only DSV + no UAV write graphics PSO is cosmetic stub safe"
        );

        let store = lib.cache_store().expect("disk cache store");
        assert!(store.pipeline_cache_path(cs_pso.cache_key()).exists());
        assert!(store.pipeline_cache_path(gfx_pso.cache_key()).exists());
        drop(cs_pso);
        drop(gfx_pso);
    }

    // Warm run: new PipelineLibrary instance loads per-pipeline cache files from disk and checks
    // VkPipelineCreationFeedback!
    {
        let lib2 = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: Some(cache_dir.clone()),
                enable_gpl_fast_link: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("create PipelineLibrary warm");

        let cs_pso2 = lib2.compile_compute_sync(&cs_desc).expect("warm compute PSO");
        let gfx_pso2 = lib2.compile_graphics_sync(&gfx_desc).expect("warm graphics PSO");
        let snap = lib2.telemetry().snapshot();
        eprintln!(
            "VVL warm cache feedback: device={}, cs_hit={}, gfx_hit={}, loaded_bytes={}, hit_rate={:.2}",
            device.caps().identity.device_name,
            cs_pso2.feedback().cache_hit,
            gfx_pso2.feedback().cache_hit,
            snap.disk_bytes_loaded,
            snap.hit_rate()
        );
        assert!(cs_pso2.feedback().valid && gfx_pso2.feedback().valid);
        assert!(snap.disk_bytes_loaded > 0);
        // Verify driver reported at least one application pipeline cache hit from seeded bytes!
        assert!(
            cs_pso2.feedback().cache_hit || gfx_pso2.feedback().cache_hit,
            "expected VkPipelineCreationFeedback APPLICATION_PIPELINE_CACHE_HIT on warm per-pipeline cache reload"
        );
    }

    drop(layout);
    device.wait_idle().expect("wait_idle");
    drop(device);
    assert_zero_vvl_errors(&instance, "monolithic compute/graphics + disk cache feedback");
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn vvl_gpl_4part_fast_link_and_lto_upgrade_when_supported() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };
    let bindless = BindlessConfig::from_capabilities(device.caps());
    let layout = Arc::new(
        UnifiedPipelineLayout::new(Arc::clone(&device), bindless, PipelineLayoutMode::Auto)
            .expect("create UnifiedPipelineLayout"),
    );
    let lib = PipelineLibrary::new(
        Arc::clone(&device),
        Arc::clone(&layout),
        PipelineLibraryConfig {
            enable_gpl_fast_link: true,
            enable_background_lto_upgrade: true,
            ..PipelineLibraryConfig::default()
        },
    )
    .expect("create PipelineLibrary");

    let vs = make_vertex_spv();
    let fs = make_fragment_spv(false, None);
    let desc_a = make_graphics_desc(vs.clone(), fs.clone(), 0x0F);
    let desc_b = make_graphics_desc(vs.clone(), fs.clone(), 0x07); // RGB only -> reuses VI, PreRast, FragShader!
    let mut desc_spec = desc_a.clone();
    desc_spec.spec_params = Some(vk_spv_ir::PsoSpecParams {
        depth_bias: 2.0,
        ..Default::default()
    });

    let pso_a = lib.compile_graphics_sync(&desc_a).expect("compile graphics A");
    let pso_b = lib.compile_graphics_sync(&desc_b).expect("compile graphics B");
    let pso_spec = lib.compile_graphics_sync(&desc_spec).expect("compile graphics spec_params");

    if device.caps().graphics_pipeline_library && device.caps().graphics_pipeline_library_fast_linking
    {
        assert!(lib.is_gpl_fast_link_active());
        assert_eq!(pso_a.build_mode(), PipelineBuildMode::GplFastLink);
        assert_eq!(pso_b.build_mode(), PipelineBuildMode::GplFastLink);
        assert_eq!(pso_spec.build_mode(), PipelineBuildMode::GplFastLink);
        let gpl_stats = lib.stats().gpl;
        assert_eq!(gpl_stats.vertex_input_parts, 1, "VertexInput library must be reused");
        assert_eq!(
            gpl_stats.pre_raster_parts, 2,
            "PreRasterization library must distinguish different spec_params"
        );
        assert_eq!(
            gpl_stats.fragment_shader_parts, 2,
            "FragmentShader library must distinguish different spec_params"
        );
        assert_eq!(gpl_stats.fragment_output_parts, 2, "FragmentOutput differs by write mask");

        // Exercise single-trigger deduplicated background LTO upgrade hook on Prewarm lane.
        let lto_ticket = lib
            .schedule_lto_upgrade(desc_a.clone())
            .expect("schedule LTO upgrade");
        assert!(
            lib.schedule_lto_upgrade(desc_a.clone()).is_none(),
            "duplicate LTO upgrade for same PSO key must be deduplicated"
        );
        let lto_pso = lto_ticket.wait().expect("LTO upgrade build");
        assert_eq!(lto_pso.build_mode(), PipelineBuildMode::GplLto);

        // Concurrent get_or_enqueue_graphics on a fresh PSO schedules LTO at most once!
        let desc_c = make_graphics_desc(vs, fs, 0x03);
        let r1 = lib.get_or_enqueue_graphics(desc_c.clone(), CompilePriority::Foreground);
        let r2 = lib.get_or_enqueue_graphics(desc_c, CompilePriority::Foreground);
        let count_before = lib.scheduled_lto_count();
        assert_eq!(count_before, 2, "desc_a + desc_c = exactly 2 LTO schedules");
        if let LookupResult::Pending(t) = r1 {
            let _ = t.wait().expect("desc_c r1");
        }
        if let LookupResult::Pending(t) = r2 {
            let _ = t.wait().expect("desc_c r2");
        }
        eprintln!(
            "VVL GPL 4-part fast-link + LTO upgrade passed on {}",
            device.caps().identity.device_name
        );
    } else {
        assert!(!lib.is_gpl_fast_link_active());
        assert_eq!(pso_a.build_mode(), PipelineBuildMode::Monolithic);
        assert_eq!(pso_b.build_mode(), PipelineBuildMode::Monolithic);
    }

    drop(pso_a);
    drop(pso_b);
    drop(pso_spec);
    drop(lib);
    drop(layout);
    device.wait_idle().expect("wait_idle");
    drop(device);
    assert_zero_vvl_errors(&instance, "GPL 4-part fast-link + LTO upgrade");
}

#[test]
fn vvl_async_pool_and_sample_mask_masked_twin_both_layout_tiers() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };
    let bindless = BindlessConfig::from_capabilities(device.caps());

    // Exercise BOTH Full160 (if supported) and TailUbo128 layouts for OMSetSampleMaskX twins!
    let mut modes = vec![PipelineLayoutMode::ForceTailUbo128];
    if device.caps().max_push_constants_size >= 160 {
        modes.push(PipelineLayoutMode::ForceFull160);
    }

    let vs = make_vertex_spv();
    let fs = make_fragment_spv(true, None);
    let cs_stage = compile_rdna2_compute_for_device(&device);

    for mode in modes {
        let is_tail_ubo = mode == PipelineLayoutMode::ForceTailUbo128;
        let fs_conflict = make_fragment_spv(false, Some(is_tail_ubo));
        let layout = Arc::new(
            UnifiedPipelineLayout::new(Arc::clone(&device), bindless.clone(), mode)
                .expect("create layout"),
        );
        let lib = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                enable_gpl_fast_link: true,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("create library");

        // 1. Async Foreground compute compile + Prewarm graphics compile.
        let cs_res = lib.get_or_enqueue_compute(
            ComputePsoDesc {
                shader: cs_stage.clone(),
                spec_params: None,
                side_effects: PsoSideEffects::default(),
            },
            CompilePriority::Foreground,
        );
        let cs_pso = match cs_res {
            LookupResult::Pending(t) => t.wait().expect("async compute PSO"),
            LookupResult::Ready(p) => p,
            LookupResult::Failed(e) => panic!("compute failed: {e}"),
        };
        assert!(matches!(
            lib.lookup(cs_pso.cache_key()),
            Some(LookupResult::Ready(_))
        ));

        // 2. OMSetSampleMaskX masked twin (quad_mask = 0x05) compiles cleanly on live Vulkan!
        let gfx_base = make_graphics_desc(vs.clone(), fs.clone(), 0x0F);
        let twin_res = lib.get_or_enqueue_masked_twin(gfx_base, 0x05, CompilePriority::Foreground);
        let twin_pso = match twin_res {
            LookupResult::Pending(t) => t.wait().expect("masked twin PSO"),
            LookupResult::Ready(p) => p,
            LookupResult::Failed(e) => panic!("masked twin failed for {mode:?}: {e}"),
        };
        assert!(twin_pso.is_sample_mask_twin());

        // 3. Unsupported masked twin (conflicting offset) caches `sample_mask_failed` and falls back to base PSO!
        let gfx_conflict = make_graphics_desc(vs.clone(), fs_conflict, 0x0F);
        let conflict_digest = gfx_conflict.fragment_shader.as_ref().unwrap().spirv_blake3;
        let fb_res = lib.get_or_enqueue_masked_twin(gfx_conflict, 0x05, CompilePriority::Prewarm);
        let fb_pso = match fb_res {
            LookupResult::Pending(t) => t.wait().expect("sample_mask_failed fallback PSO"),
            LookupResult::Ready(p) => p,
            LookupResult::Failed(e) => panic!("sample_mask_failed fallback failed: {e}"),
        };
        assert!(!fb_pso.is_sample_mask_twin());
        assert!(lib.sample_mask_cache().is_failed(&conflict_digest));

        drop(cs_pso);
        drop(twin_pso);
        drop(fb_pso);
        drop(lib);
        drop(layout);
    }

    device.wait_idle().expect("wait_idle");
    drop(device);
    assert_zero_vvl_errors(&instance, "async pool + OMSetSampleMaskX masked twins");
}

#[test]
fn vvl_warm_cache_hit_skips_redundant_disk_rewrite_and_journal_duplication() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };
    let cache_dir = unique_temp_dir("cache_hit_skip");
    let bindless = BindlessConfig::from_capabilities(device.caps());
    let layout = Arc::new(
        UnifiedPipelineLayout::new(Arc::clone(&device), bindless, PipelineLayoutMode::Auto)
            .expect("create UnifiedPipelineLayout"),
    );

    let cs_stage = compile_rdna2_compute_for_device(&device);
    let cs_desc = ComputePsoDesc {
        shader: cs_stage,
        spec_params: None,
        side_effects: PsoSideEffects::default(),
    };
    let gfx_desc = make_graphics_desc(make_vertex_spv(), make_fragment_spv(true, None), 0x0F);

    let (cs_key, journal_len_after_cold);
    // 1. Cold run via async pool (exercises both `.vkcache` persistence and journal append).
    {
        let lib = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: Some(cache_dir.clone()),
                enable_gpl_fast_link: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("cold PipelineLibrary");

        let cs_pso = match lib.get_or_enqueue_compute(cs_desc.clone(), CompilePriority::Foreground)
        {
            LookupResult::Pending(t) => t.wait().expect("cold compute"),
            LookupResult::Ready(p) => p,
            LookupResult::Failed(e) => panic!("cold compute failed: {e}"),
        };
        let gfx_pso =
            match lib.get_or_enqueue_graphics(gfx_desc.clone(), CompilePriority::Foreground) {
                LookupResult::Pending(t) => t.wait().expect("cold graphics"),
                LookupResult::Ready(p) => p,
                LookupResult::Failed(e) => panic!("cold graphics failed: {e}"),
            };
        cs_key = cs_pso.cache_key();

        let store = lib.cache_store().expect("cache store");
        let entries = store.load_journal().expect("cold journal");
        assert_eq!(entries.len(), 2, "cold run must record exactly 2 journal entries");
        journal_len_after_cold = fs::metadata(store.journal_path()).expect("journal meta").len();
        assert!(store.pipeline_cache_path(cs_key).is_file());
        assert!(store.pipeline_cache_path(gfx_pso.cache_key()).is_file());
        drop(cs_pso);
        drop(gfx_pso);
    }

    // 2. Warm run: journal MUST NOT receive duplicate lines; on drivers reporting cache hits,
    //    `disk_bytes_written` MUST remain 0 (zero redundant `.vkcache` `fsync` rewrites!).
    let cs_cache_path;
    {
        let lib2 = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: Some(cache_dir.clone()),
                enable_gpl_fast_link: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("warm PipelineLibrary");

        let cs_pso2 =
            match lib2.get_or_enqueue_compute(cs_desc.clone(), CompilePriority::Foreground) {
                LookupResult::Pending(t) => t.wait().expect("warm compute"),
                LookupResult::Ready(p) => p,
                LookupResult::Failed(e) => panic!("warm compute failed: {e}"),
            };
        let gfx_pso2 =
            match lib2.get_or_enqueue_graphics(gfx_desc.clone(), CompilePriority::Foreground) {
                LookupResult::Pending(t) => t.wait().expect("warm graphics"),
                LookupResult::Ready(p) => p,
                LookupResult::Failed(e) => panic!("warm graphics failed: {e}"),
            };
        let store2 = lib2.cache_store().expect("cache store2");
        cs_cache_path = store2.pipeline_cache_path(cs_key);
        let entries2 = store2.load_journal().expect("warm journal");
        assert_eq!(entries2.len(), 2, "warm run must NOT duplicate journal entries");
        assert_eq!(
            fs::metadata(store2.journal_path()).expect("journal meta").len(),
            journal_len_after_cold,
            "warm run must NOT append bytes to known_pipelines.journal"
        );
        if cs_pso2.feedback().cache_hit && gfx_pso2.feedback().cache_hit {
            assert_eq!(
                lib2.telemetry().snapshot().disk_bytes_written,
                0,
                "genuine cache hits must skip redundant `.vkcache` rewrites"
            );
        }
        drop(cs_pso2);
        drop(gfx_pso2);
    }

    // 3. Corrupt `.vkcache` recovery: overwrite compute `.vkcache` with garbage bytes and verify
    //    a subsequent compile reports a miss and atomically repairs the `.vkcache` on disk!
    const CORRUPT_SENTINEL: &[u8] = b"CORRUPT_VKCACHE_PAYLOAD_FOR_TEST";
    fs::write(&cs_cache_path, CORRUPT_SENTINEL).expect("corrupt vkcache");
    {
        let lib3 = PipelineLibrary::new(
            Arc::clone(&device),
            Arc::clone(&layout),
            PipelineLibraryConfig {
                cache_root_dir: Some(cache_dir.clone()),
                enable_gpl_fast_link: false,
                ..PipelineLibraryConfig::default()
            },
        )
        .expect("recovery PipelineLibrary");

        let cs_pso3 =
            match lib3.get_or_enqueue_compute(cs_desc, CompilePriority::Foreground) {
                LookupResult::Pending(t) => t.wait().expect("recovery compute"),
                LookupResult::Ready(p) => p,
                LookupResult::Failed(e) => panic!("recovery compute failed: {e}"),
            };
        assert!(
            !cs_pso3.feedback().cache_hit,
            "corrupt `.vkcache` must miss driver cache and trigger atomic repair"
        );
        let repaired = fs::read(&cs_cache_path).expect("read repaired vkcache");
        assert_ne!(
            repaired.as_slice(),
            CORRUPT_SENTINEL,
            "corrupt `.vkcache` must be atomically overwritten after cache miss"
        );
        drop(cs_pso3);
    }

    drop(layout);
    device.wait_idle().expect("wait_idle");
    drop(device);
    assert_zero_vvl_errors(&instance, "warm cache-hit skip + corrupt recovery");
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
fn vvl_persist_vk_cache_if_changed_skips_identical_bytes_and_gpl_fast_link_avoids_disk_churn() {
    let Some((instance, device)) = try_create_headless_device() else {
        return;
    };
    let cache_dir = unique_temp_dir("vvl_unchanged_and_gpl_fastlink");
    let bindless = BindlessConfig::from_capabilities(device.caps());
    let layout = Arc::new(
        UnifiedPipelineLayout::new(Arc::clone(&device), bindless, PipelineLayoutMode::Auto)
            .expect("create layout"),
    );

    // 1. `persist_vk_cache_if_changed` skips writing when cache bytes equal `loaded_bytes`.
    let telemetry = Arc::new(vk_pipelines::PipelineCacheTelemetry::new());
    let store = vk_pipelines::PipelineCacheStore::open(
        &cache_dir,
        device.cache_identity_hash(),
        Arc::clone(&telemetry),
    )
    .expect("open cache store");
    let key = vk_pipelines::PipelineCacheKey::compute(
        device.cache_identity_hash(),
        vk_pipelines::PipelineKind::Compute,
        &[vk_spv_ir::SpecKeyDigest::from_bytes([0x5A; 32])],
        [0xA5; 32],
    );
    let owned_cache = vk_pipelines::OwnedPipelineCache::new(Arc::clone(&device), None)
        .expect("create OwnedPipelineCache");
    let initial_bytes = owned_cache.get_data().expect("get initial cache bytes");
    if !initial_bytes.is_empty() {
        assert!(
            store
                .persist_vk_cache_if_changed(key, &owned_cache, None)
                .expect("first persist"),
            "missing file must persist"
        );
        let written_after_first = telemetry.snapshot().disk_bytes_written;
        assert!(written_after_first > 0);

        assert!(
            !store
                .persist_vk_cache_if_changed(key, &owned_cache, Some(initial_bytes.as_slice()))
                .expect("identical persist"),
            "identical cache bytes must skip redundant temp-write + fsync"
        );
        assert_eq!(
            telemetry.snapshot().disk_bytes_written,
            written_after_first,
            "identical cache bytes must write 0 additional bytes"
        );

        // Removing the file must trigger persistence even when `loaded_bytes` matches.
        fs::remove_file(store.pipeline_cache_path(key)).expect("remove file");
        assert!(
            store
                .persist_vk_cache_if_changed(key, &owned_cache, Some(initial_bytes.as_slice()))
                .expect("recreate missing file"),
            "deleted file must be re-persisted"
        );
    }
    drop(owned_cache);

    // 2. When GPL fast-linking is active, fast-link graphics PSOs must not emit per-PSO `.vkcache`
    //    writes (eliminating thousands of empty-header `.vkcache` fsyncs on drivers like RADV).
    let gpl_cache_dir = unique_temp_dir("vvl_gpl_fastlink_no_vkcache");
    let lib = PipelineLibrary::new(
        Arc::clone(&device),
        Arc::clone(&layout),
        PipelineLibraryConfig {
            cache_root_dir: Some(gpl_cache_dir.clone()),
            enable_gpl_fast_link: true,
            enable_background_lto_upgrade: false,
            ..PipelineLibraryConfig::default()
        },
    )
    .expect("create GPL PipelineLibrary");
    let gfx_desc = make_graphics_desc(make_vertex_spv(), make_fragment_spv(false, None), 0x0F);
    let pso = lib
        .compile_graphics_sync(&gfx_desc)
        .expect("compile graphics");
    if lib.is_gpl_fast_link_active() {
        assert_eq!(pso.build_mode(), PipelineBuildMode::GplFastLink);
        assert_eq!(
            lib.telemetry().snapshot().disk_bytes_written,
            0,
            "GPL fast-link must not write per-PSO .vkcache files"
        );
    }
    drop(pso);
    drop(lib);
    drop(layout);
    device.wait_idle().expect("wait_idle");
    drop(device);
    assert_zero_vvl_errors(&instance, "persist_vk_cache_if_changed + GPL fast-link");
    let _ = fs::remove_dir_all(&cache_dir);
    let _ = fs::remove_dir_all(&gpl_cache_dir);
}

//! Live Vulkan 1.3/1.4 + VVL + SyncVal tests for Track 2A:
//! 1. Opportunistic background `CompilePriority::Prewarm` draining of deferred Xbox slot-57/67
//!    pipeline-library PSOs (compute, graphics, and derived) with clean shutdown/teardown and
//!    zero VVL errors / `vkDestroyDevice` leaks.
//! 2. `PipelineSubmitGate::prioritize_foreground` promoting a queued `Prewarm` PSO registered
//!    without retained SPIR-V (`desc = None`) directly onto `Foreground` inside `PipelineLibrary`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;
use vk_backend::{DeviceSelection, QueueRole, ValidationMode, VulkanInstance};
use vk_cmd_ir::{CommandListType, CommandRecorder, PipelineId};
use vk_d3d12x::{GuestComputePsoRequest, GuestGraphicsPsoRequest, PipelineCreationHook};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_pipelines::{
    CompilePriority, ComputePsoDesc, DerivedPsoOverride, GraphicsFixedState, LookupResult,
    PsoSideEffects, RasterizerState, RenderingFormats, ShaderProvider, ShaderRequest,
    ShaderStageInput, ShaderStageKind,
};
use vk_scheduler::WaitSet;

fn try_boot_vvl_host(app_name: &str, compiler_workers: Option<usize>) -> Option<VulkanRuntimeHost> {
    let cfg = RuntimeConfig {
        app_name: app_name.to_owned(),
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        compiler_workers,
        ..RuntimeConfig::default()
    };
    match VulkanRuntimeHost::new_headless(cfg) {
        Ok(host) => Some(host),
        Err(err) => {
            eprintln!("SKIP: VulkanRuntimeHost unavailable: {err}");
            None
        }
    }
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

/// Minimal valid synthetic RDNA2 compute kernel (`v_mov_b32_e32 v0, imm; s_endpgm`).
fn synthetic_rdna2_compute(imm: u8) -> Vec<u8> {
    let v_mov = 0x7E00_0280u32 | u32::from(imm & 0x3F);
    let mut out = Vec::with_capacity(8);
    out.extend_from_slice(&v_mov.to_le_bytes());
    out.extend_from_slice(&0xBF81_0000u32.to_le_bytes());
    out
}

/// Clean-room fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers).
#[rustfmt::skip]
const FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047,
    0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a,
    0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
    0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b,
    0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012,
    0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b,
    0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e,
    0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
    0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020,
    0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e,
    0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b, 0x00000006, 0x00000023,
    0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003,
    0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d,
    0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022,
    0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

/// Raw synthetic RDNA2 fragment shader exporting `(1.0, 0.5, 0.5, 1.0)` to `mrt0`:
///   v_mov_b32 v0, 1.0
///   v_mov_b32 v1, 0.5
///   exp mrt0 v0, v1, v1, v0 done vm
///   s_endpgm
fn synthetic_rdna2_ps() -> Vec<u8> {
    let words: [u32; 5] = [
        0x7E00_02F2, // v_mov_b32_e32 v0, 1.0
        0x7E02_02F0, // v_mov_b32_e32 v1, 0.5
        0xF800_180F, // exp mrt0 v0, v1, v1, v0 done vm (dword0)
        0x0001_0100, // exp dword1: vsrc0=0, vsrc1=1, vsrc2=1, vsrc3=0
        0xBF81_0000, // s_endpgm
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn vvl_deferred_library_psos_prewarm_in_background_and_shutdown_cleanly() {
    let Some(host) = try_boot_vvl_host("step2e-bg-prewarm-vvl", Some(2)) else {
        return;
    };
    let hook = Arc::clone(host.pipeline_hook());

    // 1. Register deferred slot-67 compute PSOs (`cs = None, kind6 = Some(...)`) and deferred
    //    slot-57 graphics + derived PSOs (`vs = None, prog_b/prog_a = Some(...)`).
    let cs_id_1 = PipelineId(70_001);
    let cs_id_2 = PipelineId(70_002);
    for (id, imm) in [(cs_id_1, 1u8), (cs_id_2, 2u8)] {
        let mut req = GuestComputePsoRequest::new(id);
        req.kind6 = Some(synthetic_rdna2_compute(imm));
        hook.on_create_compute_pso(req);
    }

    let gfx_base_id = PipelineId(70_010);
    let gfx_derived_id = PipelineId(70_011);
    {
        let mut rendering = RenderingFormats::default();
        rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
        let fixed = GraphicsFixedState {
            has_explicit_formats: true,
            rendering,
            ..GraphicsFixedState::default()
        };
        let mut req = GuestGraphicsPsoRequest::new(gfx_base_id);
        req.prog_b = Some(
            FS_TRI_VS_SPIRV
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect(),
        );
        req.prog_a = Some(synthetic_rdna2_ps());
        req.fixed_state = Some(fixed);
        hook.on_create_graphics_pso(req);
        let rast = RasterizerState {
            cull_mode: vk::CullModeFlags::NONE,
            ..RasterizerState::default()
        };
        hook.on_create_derived_pso(
            gfx_base_id,
            gfx_derived_id,
            &[DerivedPsoOverride::Rasterizer(rast)],
        );
    }

    // 2. Wait for the background prewarm worker to opportunistically drain all 4 deferred PSOs
    //    WITHOUT any draw/dispatch touching them first!
    let deadline = Instant::now() + Duration::from_secs(10);
    while (hook.deferred_pending_count() > 0 || hook.prewarmed_psos() < 4)
        && Instant::now() < deadline
    {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        hook.deferred_pending_count(),
        0,
        "background prewarm worker must drain deferred slot-57/67 PSOs during idle"
    );
    assert!(
        hook.prewarmed_psos() >= 4,
        "expected >= 4 background-prewarmed PSOs, got {}",
        hook.prewarmed_psos()
    );

    // 3. Submit a live compute command list referencing prewarmed `cs_id_1` and confirm clean GPU
    //    execution + retirement.
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(cs_id_1).unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close list");
    let out = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit prewarmed compute PSO");
    assert!(
        host.scheduler_handle()
            .wait_ticket(out[0].dispatch.ticket, Duration::from_secs(5))
            .expect("wait ticket")
    );
    assert!(
        !host.submit_gate().is_pending(cs_id_1),
        "executed prewarmed PSO must be marked ready in submit gate"
    );

    // 4. Queue extra deferred PSOs right before teardown to stress shutdown/join under VVL.
    for i in 0..8u64 {
        let mut req = GuestComputePsoRequest::new(PipelineId(71_000 + i));
        req.kind6 = Some(synthetic_rdna2_compute((10 + i) as u8));
        hook.on_create_compute_pso(req);
    }

    drop(hook);
    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_errors(
        &inst,
        "vvl_deferred_library_psos_prewarm_in_background_and_shutdown_cleanly",
    );
}

#[test]
fn vvl_submit_gate_promotes_prewarm_pso_without_retained_spirv_desc() {
    let Some(host) = try_boot_vvl_host("step2e-fg-promote-vvl", Some(2)) else {
        return;
    };
    let lib = Arc::clone(host.pipeline_library());
    let gate = Arc::clone(host.submit_gate());
    let online = Arc::clone(host.online_shader_provider());
    let target_caps = *online.target_caps();

    // Hold a foreground demand scope so newly enqueued `Prewarm` PSOs remain queued in
    // `PipelineCompilerPool::prewarm_queue` rather than starting immediately.
    let demand = lib.large_module_gate().enter_demand_scope();

    let mut target_id = PipelineId(80_000);
    let mut target_ticket = None;
    for i in 0..4u8 {
        let rdna = synthetic_rdna2_compute(20 + i);
        let spec_key = target_caps.default_specialization_key(
            ShaderStageKind::Compute.into(),
            vk_spv_ir::WaveSize::Wave32,
        );
        let art = online
            .resolve(&ShaderRequest {
                shader_id: format!("promote-cs-{i}"),
                raw_rdna_bytes: Some(rdna),
                spec_key,
            })
            .expect("resolve synthetic compute shader");
        let desc = ComputePsoDesc {
            shader: ShaderStageInput::new(
                art.spirv,
                art.spec_digest,
                art.manifest.writes_buffer,
            ),
            spec_params: None,
            side_effects: PsoSideEffects::default(),
        };
        if let LookupResult::Pending(ticket) =
            lib.get_or_enqueue_compute(desc, CompilePriority::Prewarm)
        {
            let id = PipelineId(80_000 + u64::from(i));
            // Register with `desc = None` (zero retained SPIR-V in `pending_psos`)!
            gate.register_pending_compute(id, ticket.clone(), None);
            target_id = id;
            target_ticket = Some(ticket);
        }
    }

    let ticket = target_ticket.expect("expected queued Prewarm compute ticket");
    // Even while `demand` is still held (blocking all `Prewarm` jobs), promoting `target_id`
    // via `PipelineSubmitGate::prioritize_foreground` moves it onto `Foreground` and completes it!
    assert!(
        gate.prioritize_foreground(target_id),
        "prioritize_foreground must promote queued Prewarm PSO by ticket key"
    );
    assert_eq!(gate.stats().foreground_promotions, 1);

    let compiled = ticket
        .wait_timeout(Duration::from_secs(5))
        .expect("promoted Foreground PSO must compile immediately while demand blocks Prewarm")
        .expect("compiled pipeline ok");
    drop(compiled);

    drop(demand);
    lib.notify_prewarm_workers();
    drop(gate);
    drop(lib);
    drop(online);

    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_errors(
        &inst,
        "vvl_submit_gate_promotes_prewarm_pso_without_retained_spirv_desc",
    );
}

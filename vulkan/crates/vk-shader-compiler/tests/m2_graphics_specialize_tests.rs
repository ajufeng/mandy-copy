#![forbid(unsafe_code)]

//! M2 end-to-end tests: `VINTRP` f32/f16/PerVertexKHR/fallbacks, PS `s_wqm`/helper waterfall
//! `v_readfirstlane`/`vm`/`col` latches (both helper ballot policies), GS native lowering,
//! `StageLinkMap`, and native specializations (`OMSetSampleMaskX` 160 B & 128 B + `PostDepthCoverage`
//! rejection, `D24`/`D16` `OpSpecConstant`, `--hdr-clamp`, `--nan-scrub`, `--address-guard`).

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{
    ComponentType, DB_DEPTH_BEFORE_SHADER, ProducerOutputRecord, PsInputRecord,
    ShaderStage as DecodeStage, SignatureElement, WaveSize as DecodeWave,
};
use vk_shader_compiler::{
    CompileError, compile_program_with_header, compile_program_with_header_and_link_map,
    compute_stage_link_map, specialize::run_specializations,
};
use vk_spv_emit::constants::{exec_mode, op};
use vk_spv_interp::{
    DispatchEnv, HelperBallotPolicy, InterpConfig, Scalar, SpecOverride, Value as InterpValue,
    run_compute, run_fragment_quad,
};
use vk_spv_ir::{
    DepthQuantMode, ExecutionMode, IrBuilder, PushConstantTier, SPEC_ID_DEPTH_BIAS,
    SPEC_ID_DEPTH_CLAMP, SPEC_ID_DEPTH_SLOPE, SPEC_ID_HDR_CLAMP_MAX, ShaderStage,
    StageSubgroupGuarantee, TargetCaps, WaveSize,
};

fn has_opcode(words: &[u32], opcode: u16) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == opcode {
            return true;
        }
        i += wc;
    }
    false
}

fn has_exec_mode(words: &[u32], mode: u32) -> bool {
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == op::EXECUTION_MODE && wc >= 3 && words[i + 2] == mode {
            return true;
        }
        i += wc;
    }
    false
}

fn ps_caps() -> TargetCaps {
    TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        subgroup_vertex: StageSubgroupGuarantee::Exact(32),
        subgroup_geometry: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// 1. VINTRP f32/f16, PerVertexKHR, --f16-interp-fallback, --bary-fallback, StageLinkMap
// ---------------------------------------------------------------------------

#[test]
fn test_vintrp_f32_f16_per_vertex_fallbacks_and_stage_link_map() {
    // PS reading:
    // - attr0.x via v_interp_p1_f32 / v_interp_p2_f32 (smooth)
    // - attr1.x via v_interp_mov_f32 p0 (Flat)
    // - attr2.x via v_interp_p1ll_f16 / v_interp_p2_f16 (PerVertexKHR OR --f16-interp-fallback)
    //   preserving pre-loaded high 16 bits 0xDEAD in v6 (SHADER-430)!
    let ps_asm = r#"
        v_interp_p1_f32 v4, v0, attr0.x
        v_interp_p2_f32 v4, v1, attr0.x
        v_interp_mov_f32 v5, p0, attr1.x
        v_mov_b32 v6, 0xDEAD0000
        v_interp_p1ll_f16 v7, v0, attr2.x
        v_interp_p2_f16 v6, v1, attr2.x, v7 clamp
        exp mrt0 v4, v5, v6, v7 done vm
        s_endpgm
    "#;
    let (ps_code, ps_dec) = decode_asm(ps_asm, DecodeWave::Wave32);
    let mut ps_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &ps_code, 1);

    // Build VS + PS headers with swapped registers to verify StageLinkMap canonical semantic linking!
    let vs_asm = r#"
        exp pos0 v0, v1, v2, v3 done
        exp param0 v0, v1, v2, v3
        exp param1 v0, v1, v2, v3
        exp param2 v0, v1, v2, v3
        s_endpgm
    "#;
    let (vs_code, vs_dec) = decode_asm(vs_asm, DecodeWave::Wave32);
    let mut vs_hdr = synth_header(DecodeStage::Vs, DecodeWave::Wave32, &vs_code, 1);
    vs_hdr.osg1 = vec![
        SignatureElement {
            stream: 0,
            semantic: "TEXCOORD".to_string(),
            semantic_index: 1,
            system_value: 0,
            component_type: ComponentType::Float,
            register: 0,
            mask: 0xF,
            rw_mask: 0xF,
        },
        SignatureElement {
            stream: 0,
            semantic: "TEXCOORD".to_string(),
            semantic_index: 0,
            system_value: 0,
            component_type: ComponentType::Float,
            register: 1,
            mask: 0xF,
            rw_mask: 0xF,
        },
    ];
    ps_hdr.isg1 = vec![
        SignatureElement {
            stream: 0,
            semantic: "TEXCOORD".to_string(),
            semantic_index: 0,
            system_value: 0,
            component_type: ComponentType::Float,
            register: 0,
            mask: 0xF,
            rw_mask: 0xF,
        },
        SignatureElement {
            stream: 0,
            semantic: "TEXCOORD".to_string(),
            semantic_index: 1,
            system_value: 0,
            component_type: ComponentType::Float,
            register: 1,
            mask: 0xF,
            rw_mask: 0xF,
        },
    ];
    // Add FSSM row-fallback entry for attr2 / param2 (packed f16).
    vs_hdr.producer_outputs.push(ProducerOutputRecord {
        usage: 5,
        row: 2,
        param: 2,
        flags: 0x01, // fp16
    });
    ps_hdr.ps_inputs.push(PsInputRecord {
        usage: 5,
        row: 2,
        mask: 0xF,
        attr: 2,
        row2: 2,
        slot: 2,
        flags: 0x08, // fp16
    });

    // Mode A: Native PerVertexKHR + canonical StageLinkMap
    let link_a = compute_stage_link_map(Some(&vs_hdr), Some(&ps_hdr), false, false);
    assert_eq!(link_a.ps_location(0), link_a.producer_location(1)); // TEXCOORD0 linked!
    assert_eq!(link_a.ps_location(1), link_a.producer_location(0)); // TEXCOORD1 linked!
    assert_eq!(link_a.ps_location(2), link_a.producer_location(2)); // FSSM row fallback linked!

    let caps = ps_caps();
    let vs_key = caps.default_specialization_key(ShaderStage::Vertex, WaveSize::Wave32);
    let ps_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let vs_comp =
        compile_program_with_header_and_link_map(&vs_dec, &vs_hdr, &vs_key, link_a.clone())
            .expect("compile linked vs");
    let ps_comp =
        compile_program_with_header_and_link_map(&ps_dec, &ps_hdr, &ps_key, link_a.clone())
            .expect("compile linked ps");
    validate_spirv(&vs_comp.spirv, "linked_vs");
    validate_spirv(&ps_comp.spirv, "linked_ps_per_vertex");

    // Mode B: --f16-interp-fallback + --bary-fallback (NO PerVertexKHR, descending locations!)
    let link_b = compute_stage_link_map(Some(&vs_hdr), Some(&ps_hdr), true, true);
    assert_eq!(link_b.bary_fallback_loc, Some(29));
    assert_ne!(link_b.f16_half_location(2, 0), 29);

    let mut ps_key_fb = ps_key.clone();
    ps_key_fb.f16_interp_fallback = true;
    ps_key_fb.bary_fallback = true;
    let ps_fb =
        compile_program_with_header_and_link_map(&ps_dec, &ps_hdr, &ps_key_fb, link_b.clone())
            .expect("compile ps fallbacks");
    validate_spirv(&ps_fb.spirv, "ps_f16_and_bary_fallback");

    // Execute Mode B semantically in vk-spv-interp!
    let mut env = DispatchEnv::new();
    let loc0 = link_b.ps_location(0);
    let loc1 = link_b.ps_location(1);
    let loc2_lo = link_b.f16_half_location(2, 0);
    for lane in 0..4u32 {
        env = env
            .with_location_input(lane, loc0, InterpValue::vec4([3.25, 0.0, 0.0, 0.0]))
            .with_location_input(lane, loc1, InterpValue::vec4([7.5, 0.0, 0.0, 0.0]))
            .with_location_input(
                lane,
                loc2_lo,
                InterpValue::vec4([1.5, 0.0, 0.0, 0.0]), // clamped to 1.0 -> f16 0x3C00
            );
    }
    let icfg = InterpConfig {
        subgroup_size: 32,
        helper_ballot_policy: HelperBallotPolicy::StrictNonHelperZero,
        ..Default::default()
    };
    let out = run_fragment_quad(&ps_fb.spirv, &icfg, &env, [false; 4]).expect("interp ps vintrp");
    match out.invocations[0].location_outputs.get(&0) {
        Some(InterpValue::Vec(c)) => {
            assert_eq!(c[0], Scalar::F32(3.25));
            assert_eq!(c[1], Scalar::F32(7.5));
            // v6 had 0xDEAD0000; clamped 1.5 -> 1.0 -> f16 0x3C00 inserted into low 16 bits -> 0xDEAD3C00!
            let bits = match c[2] {
                Scalar::F32(f) => f.to_bits(),
                Scalar::U32(u) => u,
                other => panic!("unexpected c[2]: {other:?}"),
            };
            assert_eq!(bits, 0xDEAD_3C00);
        }
        other => panic!("unexpected MRT0: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 2. PS s_wqm + fresh OpIsHelperInvocationEXT v_readfirstlane + vm/col latches
// ---------------------------------------------------------------------------

#[test]
fn test_ps_wqm_helper_readfirstlane_vm_col_latches_and_both_helper_policies() {
    // Lane 0 is live, lane 1 killed via v_cmpx_lt_f32 (FragCoord.x < 1.0 -> lane 0 stays active,
    // lane 1 becomes inactive and gets demoted at exp mrt0 done vm!).
    // Before kill, s_wqm enables whole quad, then v_readfirstlane_b32 reads lane 0's value!
    let asm = r#"
        s_wqm_b32 exec_lo, exec_lo
        v_mov_b32 v4, 0x3f800000
        v_cmpx_lt_f32 v0, v4
        v_readfirstlane_b32 s4, v0
        v_mov_b32 v5, s4
        exp mrt0 v5, v1, v2, v3 done vm
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let mut hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &code, 1);
    hdr.db_shader_control = Some(DB_DEPTH_BEFORE_SHADER);

    let caps = ps_caps();
    let key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile ps wqm+vm");
    validate_spirv(&compiled.spirv, "ps_wqm_vm_latches");
    assert!(has_opcode(&compiled.spirv, op::DEMOTE_TO_HELPER_INVOCATION));
    assert!(
        !has_exec_mode(&compiled.spirv, exec_mode::EARLY_FRAGMENT_TESTS),
        "EarlyFragmentTests MUST be stripped on vm demote"
    );

    // Run under BOTH helper ballot policies!
    for policy in [
        HelperBallotPolicy::StrictNonHelperZero,
        HelperBallotPolicy::RadvHelperOne,
    ] {
        let cfg = InterpConfig {
            subgroup_size: 32,
            helper_ballot_policy: policy,
            ..Default::default()
        };
        let env = DispatchEnv::new();
        // FragCoord.x = [0.5, 1.5, 0.5, 1.5] -> lanes 0 & 2 live (< 1.0), lanes 1 & 3 demoted!
        let res = run_fragment_quad(&compiled.spirv, &cfg, &env, [false, false, false, true])
            .expect("interp ps wqm");
        assert!(!res.invocations[0].is_helper);
        assert!(res.invocations[1].is_helper);
        assert!(!res.invocations[2].is_helper);
        assert!(res.invocations[3].is_helper);
        match res.invocations[0].location_outputs.get(&0) {
            Some(InterpValue::Vec(c)) => assert_eq!(c[0], Scalar::F32(0.5)),
            other => panic!("unexpected MRT0 under {policy:?}: {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Native Geometry Shader (GS) lowering (%gs_stage + MSG_GS EmitVertex/EndPrimitive)
// ---------------------------------------------------------------------------

#[test]
fn test_geometry_shader_native_lowering_and_emit_cut() {
    // GS: reads vertex 0 position (reg 0) & attr0 (reg 1) from ES/GS ring, writes to %gs_stage
    // slot 0, emits vertex + cuts strip via s_sendmsg(MSG_GS, EMIT_CUT), then MSG_GS_DONE.
    let asm = r#"
        v_and_b32 v2, 0xffff, v0
        ds_read_b128 v[4:7], v2 offset:0
        ds_read_b128 v[8:11], v2 offset:16
        s_waitcnt lgkmcnt(0)
        v_mov_b32 v12, 0
        ds_write_b128 v12, v[4:7] offset:0
        ds_write_b128 v12, v[8:11] offset:16
        s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT_CUT, 0)
        s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_NOP)
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let mut hdr = synth_header(DecodeStage::Gs, DecodeWave::Wave32, &code, 1);
    hdr.max_vertices = 3;
    hdr.isg1 = vec![
        SignatureElement {
            stream: 0,
            semantic: "SV_Position".to_string(),
            semantic_index: 0,
            system_value: 1,
            component_type: ComponentType::Float,
            register: 0,
            mask: 0xF,
            rw_mask: 0xF,
        },
        SignatureElement {
            stream: 0,
            semantic: "TEXCOORD".to_string(),
            semantic_index: 0,
            system_value: 0,
            component_type: ComponentType::Float,
            register: 1,
            mask: 0xF,
            rw_mask: 0xF,
        },
    ];
    hdr.osg1 = hdr.isg1.clone();

    let caps = ps_caps();
    let key = caps.default_specialization_key(ShaderStage::Geometry, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile gs");
    validate_spirv(&compiled.spirv, "geometry_shader_emit_cut");
    assert!(has_opcode(&compiled.spirv, op::EMIT_VERTEX));
    assert!(has_opcode(&compiled.spirv, op::END_PRIMITIVE));
}

// ---------------------------------------------------------------------------
// 4. Native Specializations: OMSetSampleMaskX, PostDepthCoverage reject,
//    D24/D16 OpSpecConstant, --hdr-clamp, --nan-scrub, --address-guard
// ---------------------------------------------------------------------------

#[test]
fn test_specializations_sample_mask_d24_d16_hdr_clamp_nan_scrub_and_address_guard() {
    // A. PostDepthCoverage rejection on OMSetSampleMaskX masked twin.
    {
        let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
        b.add_execution_mode(ExecutionMode::OriginUpperLeft);
        b.add_execution_mode(ExecutionMode::PostDepthCoverage);
        b.ret();
        let mut module = b.finish();
        let caps = ps_caps();
        let mut key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
        key.sample_mask_demote = true;
        let err = run_specializations(&mut module, &key)
            .expect_err("PostDepthCoverage + sample_mask_demote MUST reject");
        assert!(matches!(err, CompileError::IncompatibleSpecialization(_)));
    }

    // B. PS with D24 & D16 OpSpecConstant (SpecId 0..=2) + --hdr-clamp (SpecId 3) + --nan-scrub
    //    + OMSetSampleMaskX (Full160 offset 152).
    let ps_asm = r#"
        v_mov_b32 v4, 0x7fc00000
        v_mov_b32 v5, 0x43480000
        v_mov_b32 v6, 0xc3480000
        v_mov_b32 v7, 0x3f800000
        exp mrt0 v4, v5, v6, v7 done vm
        s_endpgm
    "#;
    let (ps_code, ps_dec) = decode_asm(ps_asm, DecodeWave::Wave32);
    let mut ps_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &ps_code, 1);
    ps_hdr.db_shader_control = Some(DB_DEPTH_BEFORE_SHADER);

    for (mode, label, expected_levels) in [
        (DepthQuantMode::D24, "spec_ps_d24", 16_777_215.0f64),
        (DepthQuantMode::D16, "spec_ps_d16", 65_535.0f64),
    ] {
        let caps = ps_caps();
        let mut key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
        key.sample_mask_demote = true;
        key.depth24_export = mode;
        key.hdr_clamp_enabled = true;
        key.nan_scrub = true;
        assert_eq!(key.pc_tier, PushConstantTier::Full160);

        let compiled = compile_program_with_header(&ps_dec, &ps_hdr, &key).expect("compile spec ps");
        validate_spirv(&compiled.spirv, label);
        assert!(has_exec_mode(&compiled.spirv, exec_mode::DEPTH_REPLACING));
        assert!(!has_exec_mode(&compiled.spirv, exec_mode::EARLY_FRAGMENT_TESTS));
        assert!(has_opcode(&compiled.spirv, op::SPEC_CONSTANT));

        // Execute with SpecOverride:
        // - SpecId 0 (depth_bias) = 10 / levels
        // - SpecId 1 (depth_slope) = 1.0
        // - SpecId 2 (depth_clamp) = 0.05 (positive cap)
        // - SpecId 3 (hdr_clamp_max) = 100.0 (clamps +200 -> +100, -200 -> -100)
        let mut pc = vec![0u8; 160];
        put_u32(&mut pc, 152, 0x3); // Full160 offset 152: keep lanes 0 & 1, demote lanes 2 & 3!

        let bias_const = (10.0 / expected_levels) as f32;
        let mut env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_spec_override(SPEC_ID_DEPTH_BIAS, SpecOverride::F32(bias_const))
            .with_spec_override(SPEC_ID_DEPTH_SLOPE, SpecOverride::F32(1.0))
            .with_spec_override(SPEC_ID_DEPTH_CLAMP, SpecOverride::F32(0.05))
            .with_spec_override(SPEC_ID_HDR_CLAMP_MAX, SpecOverride::F32(100.0));
        // Sloped depth across 2x2 quad: z = [0.25, 0.26, 0.25, 0.26] -> |dz/dx| = 0.01, |dz/dy| = 0.0
        env.frag_coords.insert(0, [0.5, 0.5, 0.25, 1.0]);
        env.frag_coords.insert(1, [1.5, 0.5, 0.26, 1.0]);
        env.frag_coords.insert(2, [0.5, 1.5, 0.25, 1.0]);
        env.frag_coords.insert(3, [1.5, 1.5, 0.26, 1.0]);

        let cfg = InterpConfig {
            subgroup_size: 32,
            helper_ballot_policy: HelperBallotPolicy::StrictNonHelperZero,
            ..Default::default()
        };
        let res = run_fragment_quad(&compiled.spirv, &cfg, &env, [false; 4]).expect("interp spec ps");
        assert!(!res.invocations[0].is_helper);
        assert!(!res.invocations[1].is_helper);
        assert!(res.invocations[2].is_helper);
        assert!(res.invocations[3].is_helper);

        // MRT0: v4=NaN -> scrubbed 0.0; v5=200.0 -> clamped 100.0; v6=-200.0 -> -100.0; v7=1.0!
        match res.invocations[0].location_outputs.get(&0) {
            Some(InterpValue::Vec(c)) => {
                assert_eq!(c[0], Scalar::F32(0.0));
                assert_eq!(c[1], Scalar::F32(100.0));
                assert_eq!(c[2], Scalar::F32(-100.0));
                assert_eq!(c[3], Scalar::F32(1.0));
            }
            other => panic!("unexpected MRT0: {other:?}"),
        }

        // FragDepth on lane 0: quantize(0.25 + (bias_const + 1.0 * 0.01))
        let z_expected_unq = 0.25f32 + (bias_const + (0.26f32 - 0.25f32));
        let q_code = (z_expected_unq as f64 * expected_levels).round();
        let z_expected = (q_code / expected_levels) as f32;
        let got_z = res.invocations[0].frag_depth.expect("FragDepth must be written");
        assert!(
            (got_z - z_expected).abs() <= (1.0 / expected_levels as f32),
            "[{label}] got_z={got_z} expected={z_expected}"
        );
    }

    // C. Stage 3.0 --address-guard (strictly before lower_addr64): null VA & non-canonical VA
    //    must safely yield 0 without trapping on PSB OOB!
    let ag_asm = r#"
        v_mov_b32 v1, 0
        global_load_dword v2, v1, s[2:3]
        s_waitcnt vmcnt(0)
        v_lshlrev_b32 v3, 2, v0
        global_store_dword v3, v2, s[0:1]
        s_endpgm
    "#;
    let (ag_code, ag_dec) = decode_asm(ag_asm, DecodeWave::Wave32);
    let ag_hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &ag_code, 4);
    let caps = caps_cs(32);
    let mut ag_key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    ag_key.address_guard = true;
    let ag_comp = compile_program_with_header(&ag_dec, &ag_hdr, &ag_key).expect("compile ag");
    validate_spirv(&ag_comp.spirv, "address_guard_before_lower_addr64");
    assert!(ag_comp.manifest.addr64_lowered);
    assert!(!ag_comp.manifest.uses_int64);

    let out_va: u64 = 0x1_0000_0000;
    for bad_va in [0u64, 1u64 << 50] {
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_va);
        put_u64(&mut pc, 8, bad_va);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_va, vec![0xFFu8; 16]);
        let res = run_compute(
            &ag_comp.spirv,
            &InterpConfig {
                subgroup_size: 32,
                check_workgroup_races: true,
                trap_on_poison_store: true,
                ..Default::default()
            },
            &env,
        )
        .expect("address-guard must prevent trap on bad VA");
        assert_eq!(res.memory.psb_buffers[0].read_u32(0), Some(0));
    }
}

// ---------------------------------------------------------------------------
// 5. Round-2 Regressions: multi-branch PS vm/col latches, f16+bary_fallback
//    rejection, GS dynamic vaddr & MSG_GS_DONE(EMIT_CUT), short PC extend
// ---------------------------------------------------------------------------

#[test]
fn test_m2_regressions_ps_multi_branch_vm_f16_bary_gs_dyn_vaddr_and_short_pc_extend() {
    // A. MUST-FIX #7: Multi-branch PS with two divergent `exp mrt0 ... vm` branches.
    // FragCoord = [(0.5,0.5), (1.5,0.5), (0.5,1.5), (1.5,1.5)].
    // Lane 0 (x<1, y<1): branch A -> exp mrt0 (1, 0, 0, 1) vm
    // Lane 2 (x<1, y>=1): branch B -> exp mrt0 (0, 1, 0, 1) vm
    // Lanes 1 & 3 (x>=1): never active at any `exp ... vm` -> demoted at epilogue!
    let ps_asm = r#"
        v_mov_b32 v4, 0x3f800000
        v_cmpx_lt_f32 v0, v4
        v_cmp_lt_f32 vcc_lo, v1, v4
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v5, 0x3f800000
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0
        v_mov_b32 v8, 0x3f800000
        exp mrt0 v5, v6, v7, v8 vm
        s_andn2_b32 exec_lo, s4, exec_lo
        v_mov_b32 v5, 0
        v_mov_b32 v6, 0x3f800000
        v_mov_b32 v7, 0
        v_mov_b32 v8, 0x3f800000
        exp mrt0 v5, v6, v7, v8 done vm
        s_mov_b32 exec_lo, s4
        s_endpgm
    "#;
    let (ps_code, ps_dec) = decode_asm(ps_asm, DecodeWave::Wave32);
    let ps_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &ps_code, 1);
    let caps = ps_caps();
    let ps_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let ps_comp = compile_program_with_header(&ps_dec, &ps_hdr, &ps_key).expect("compile multi-vm");
    validate_spirv(&ps_comp.spirv, "ps_multi_branch_vm_latches");
    for policy in [
        HelperBallotPolicy::StrictNonHelperZero,
        HelperBallotPolicy::RadvHelperOne,
    ] {
        let cfg = InterpConfig {
            subgroup_size: 32,
            helper_ballot_policy: policy,
            ..Default::default()
        };
        let res = run_fragment_quad(&ps_comp.spirv, &cfg, &DispatchEnv::new(), [false; 4])
            .expect("interp multi-vm");
        assert!(!res.invocations[0].is_helper, "lane 0 must survive ({policy:?})");
        assert!(res.invocations[1].is_helper, "lane 1 must be demoted ({policy:?})");
        assert!(!res.invocations[2].is_helper, "lane 2 must survive ({policy:?})");
        assert!(res.invocations[3].is_helper, "lane 3 must be demoted ({policy:?})");
        match res.invocations[0].location_outputs.get(&0) {
            Some(InterpValue::Vec(c)) => {
                assert_eq!(c[0], Scalar::F32(1.0));
                assert_eq!(c[1], Scalar::F32(0.0));
            }
            other => panic!("lane 0 MRT0 wrong: {other:?}"),
        }
        match res.invocations[2].location_outputs.get(&0) {
            Some(InterpValue::Vec(c)) => {
                assert_eq!(c[0], Scalar::F32(0.0));
                assert_eq!(c[1], Scalar::F32(1.0));
            }
            other => panic!("lane 2 MRT0 wrong: {other:?}"),
        }
    }

    // B. MUST-FIX #8: `v_interp_*_f16` with `bary_fallback && !f16_interp_fallback` MUST error cleanly!
    let f16_asm = r#"
        v_interp_p1ll_f16 v4, v0, attr0.x
        v_interp_p2_f16 v4, v1, attr0.x, v4
        exp mrt0 v4, v4, v4, v4 done vm
        s_endpgm
    "#;
    let (f16_code, f16_dec) = decode_asm(f16_asm, DecodeWave::Wave32);
    let f16_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &f16_code, 1);
    let mut bad_f16_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    bad_f16_key.bary_fallback = true;
    bad_f16_key.f16_interp_fallback = false;
    let err = compile_program_with_header(&f16_dec, &f16_hdr, &bad_f16_key)
        .expect_err("bary_fallback without f16_interp_fallback must reject v_interp_*_f16");
    assert!(matches!(err, CompileError::UnsupportedFeature { .. }));

    // C. MUST-FIX #9: GS dynamic vaddr on ds_write_b32 + ds_read_b32 with low-byte offset +
    //    s_sendmsg(MSG_GS_DONE, EMIT_CUT) emits vertex cleanly!
    let gs_asm = r#"
        v_mov_b32 v4, 16
        ds_read_b32 v5, v4
        v_mov_b32 v6, 0
        v_mov_b32 v7, 0x3f800000
        ds_write_b32 v6, v7
        v_mov_b32 v6, 32
        ds_write_b32 v6, v5
        s_waitcnt lgkmcnt(0)
        s_sendmsg sendmsg(MSG_GS, GS_OP_EMIT, 0)
        s_sendmsg sendmsg(MSG_GS_DONE, GS_OP_EMIT_CUT, 0)
        s_endpgm
    "#;
    let (gs_code, gs_dec) = decode_asm(gs_asm, DecodeWave::Wave32);
    let mut gs_hdr = synth_header(DecodeStage::Gs, DecodeWave::Wave32, &gs_code, 1);
    gs_hdr.max_vertices = 4;
    gs_hdr.isg1 = vec![
        SignatureElement {
            stream: 0,
            semantic: "SV_Position".to_string(),
            semantic_index: 0,
            system_value: 1,
            component_type: ComponentType::Float,
            register: 0,
            mask: 0xF,
            rw_mask: 0xF,
        },
        SignatureElement {
            stream: 0,
            semantic: "TEXCOORD".to_string(),
            semantic_index: 0,
            system_value: 0,
            component_type: ComponentType::Float,
            register: 1,
            mask: 0xF,
            rw_mask: 0xF,
        },
    ];
    gs_hdr.osg1 = gs_hdr.isg1.clone();
    let gs_caps = TargetCaps {
        subgroup_geometry: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let gs_key = gs_caps.default_specialization_key(ShaderStage::Geometry, WaveSize::Wave32);
    let gs_comp = compile_program_with_header(&gs_dec, &gs_hdr, &gs_key).expect("compile gs dyn");
    validate_spirv(&gs_comp.spirv, "gs_dyn_vaddr_and_done_emit_cut");
    assert!(has_opcode(&gs_comp.spirv, op::EMIT_VERTEX));
    assert!(has_opcode(&gs_comp.spirv, op::END_PRIMITIVE));

    // D. MUST-FIX #10: Standalone apply_sample_mask_demote under Full160 extends a `< 160 B`
    //    PushConstant array (`uint[32]` = 128 B) in-place to `uint[40]` (160 B)!
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);
    let u32_ty = b.ty_u32();
    let len32 = b.const_u32(32);
    let arr32 = b.ty_array(u32_ty, len32, Some(4));
    let pc_st = b.ty_struct(
        Some("ShortPC"),
        vec![vk_spv_ir::StructMember::with_offset(arr32, 0)],
        true,
    );
    let (_, pc_var) = b.add_global(
        vk_spv_ir::StorageClass::PushConstant,
        pc_st,
        vk_spv_ir::VarDecorations::default(),
        Some("short_pc"),
    );
    let c0 = b.const_u32(0);
    let pc_ptr_ty = b.ty_ptr(vk_spv_ir::StorageClass::PushConstant, u32_ty);
    let p0 = b.access_chain(pc_ptr_ty, pc_var, &[c0, c0], vk_spv_ir::InstFlags::NONE);
    let _v = b.load(
        u32_ty,
        p0,
        vk_spv_ir::MemoryAccess::NONE,
        vk_spv_ir::InstFlags::NONE,
    );
    b.ret();
    let mut m = b.finish();
    let mut sm_key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    sm_key.pc_tier = PushConstantTier::Full160;
    sm_key.sample_mask_demote = true;
    run_specializations(&mut m, &sm_key).expect("short PC extend must succeed");
    vk_spv_ir::verify_module(&m).expect("extended PC IR verify");
    let words = vk_spv_emit::emit_module(&m).expect("emit extended PC");
    validate_spirv(&words, "standalone_short_pc_extend_160b");

    let mut pc160 = vec![0u8; 160];
    put_u32(&mut pc160, 152, 0b0101); // keep lanes 0 & 2, demote lanes 1 & 3
    let sm_res = run_fragment_quad(
        &words,
        &InterpConfig {
            subgroup_size: 32,
            ..Default::default()
        },
        &DispatchEnv::new().with_push_constants(pc160),
        [false; 4],
    )
    .expect("interp extended PC");
    assert!(!sm_res.invocations[0].is_helper);
    assert!(sm_res.invocations[1].is_helper);
    assert!(!sm_res.invocations[2].is_helper);
    assert!(sm_res.invocations[3].is_helper);
}

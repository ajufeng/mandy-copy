//! Wave 6A P0 ISA correctness, execution parity (`vk-spv-interp`), and IR pass regression suite.
//!
//! Covers every CRITICAL-1..4, HIGH-1..9, and MED-1 fix by compiling hand-written RDNA2 shaders
//! (zero game data), validating every emitted SPIR-V module with `spirv-val --target-env vulkan1.3`,
//! and executing them on `vk-spv-interp` with strict race & poison-store checks enabled.

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{
    ComponentType, ShaderStage as DecodeStage, SignatureElement, WaveSize as DecodeWave,
};
use vk_shader_compiler::{
    BufferWriteSlots, compile_container_all, compile_program, compile_program_with_header,
};
use vk_spv_interp::{
    DispatchEnv, InterpConfig, run_compute, run_fragment_quad, run_mesh,
};
use vk_spv_ir::{
    InstFlags, IrBuilder, Op, ShaderClockMode, ShaderStage, StageSubgroupGuarantee, TargetCaps,
    WaveSize, verify_module,
};

fn strict_cfg(sg: u32) -> InterpConfig {
    InterpConfig {
        subgroup_size: sg,
        check_workgroup_races: true,
        trap_on_poison_store: true,
        fuel_limit: 2_000_000,
        ..Default::default()
    }
}

fn put_vsharp(pc: &mut [u8], byte_off: usize, va: u64, num_records: u32, stride: u32) {
    let w0 = va as u32;
    let w1 = (((va >> 32) as u32) & 0xFFFF) | ((stride & 0x3FFF) << 16);
    let w2 = num_records;
    let w3 = 0x0002_0000; // TYPE=0 (buffer), raw format
    put_u32(pc, byte_off, w0);
    put_u32(pc, byte_off + 4, w1);
    put_u32(pc, byte_off + 8, w2);
    put_u32(pc, byte_off + 12, w3);
}

/// CRITICAL-1: Compute shaders preserve `user_sgprs` + `compute_rsrc2` and load `gl_WorkGroupID`
/// into `s[user_sgprs..]` gated by `compute_rsrc2` bits 7, 8, 9 (while headerless raw `.asm`
/// preserves push-constant loading).
#[test]
fn wave6a_critical1_compute_workgroup_id_sgpr_abi() {
    // s[0:1] = out BDA (user_sgprs = 2); s2 = tgid_x, s3 = tgid_y, s4 = tgid_z.
    let asm = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s10, vcc_lo
        v_mov_b32 v1, 0
        v_mov_b32 v2, s2
        v_mov_b32 v3, s3
        v_mov_b32 v4, s4
        global_store_dword v1, v2, s[0:1] offset:0
        global_store_dword v1, v3, s[0:1] offset:4
        global_store_dword v1, v4, s[0:1] offset:8
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    // 1. With header (`user_sgprs = 2`, TGID_X|Y|Z = bits 7|8|9).
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    hdr.user_sgprs = 2;
    hdr.compute_rsrc2 = Some((2 << 1) | (1 << 7) | (1 << 8) | (1 << 9));
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile CS TGID");
    validate_spirv(&compiled.spirv, "wave6a_cs_tgid");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    // Deliberately seed pc[2..5] with poison garbage to prove WorkgroupId (NOT pc) populates s2..s4!
    put_u32(&mut pc, 8, 0xDEAD_0002);
    put_u32(&mut pc, 12, 0xDEAD_0003);
    put_u32(&mut pc, 16, 0xDEAD_0004);
    let mut env = DispatchEnv::new()
        .with_push_constants(pc.clone())
        .with_psb(out_va, vec![0u8; 16]);
    env.workgroup_id = [3, 5, 7];

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp CS TGID");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0).unwrap(), 3, "s2 must receive WorkgroupId.x");
    assert_eq!(mem.read_u32(4).unwrap(), 5, "s3 must receive WorkgroupId.y");
    assert_eq!(mem.read_u32(8).unwrap(), 7, "s4 must receive WorkgroupId.z");

    // 2. Headerless raw `.asm` (`compute_rsrc2 = None`) must still load pc[2..5] into s2..s4.
    let compiled_raw = compile_program(&prog, &key).expect("compile raw CS");
    validate_spirv(&compiled_raw.spirv, "wave6a_cs_raw");
    let res_raw = run_compute(&compiled_raw.spirv, &strict_cfg(32), &env).expect("interp raw CS");
    let mem_raw = &res_raw.memory.psb_buffers[0];
    assert_eq!(mem_raw.read_u32(0).unwrap(), 0xDEAD_0002);
    assert_eq!(mem_raw.read_u32(4).unwrap(), 0xDEAD_0003);
    assert_eq!(mem_raw.read_u32(8).unwrap(), 0xDEAD_0004);
}

/// CRITICAL-2: Mesh shader initializes `v5` (`g * NumThreads + lidx`), `s3[27:24]` (wave ID
/// without clobbering `s3` with `pc[3]`), and exports per-vertex `Param(0)`, `PerPrimitiveEXT`
/// `Param(1)`, and `Pos(1)` (`ClipDistance`/`Layer`). Also validates VS `Pos(1)`.
#[test]
fn wave6a_critical2_mesh_v5_s3_and_param_pos_exports() {
    // 128-thread Wave64 mesh shader (2 waves of 64 lanes).
    // Lane 0 exports `v5` into param0.x and wave_id (s3[27:24]) into param0.y;
    // Lane 64 writes its wave_id (1) and v5 into out_bda[0..2] via s[0:1] so we observe both waves.
    // Lane 0 exports vertex 0 + primitive 0 + per-primitive param1 + pos1 (ClipDistance + Layer).
    let asm = r#"
        s_bfe_u32 s8, s3, 0x40018
        v_mov_b32 v6, s8
        // Store wave 0 lane 0 & wave 1 lane 64 (v5, s3_wave_id) to BDA s[0:1]
        v_cmp_eq_u32 vcc, v0, 0
        s_and_saveexec_b64 s[10:11], vcc
        v_mov_b32 v10, 0
        global_store_dword v10, v5, s[0:1] offset:0
        global_store_dword v10, v6, s[0:1] offset:4
        s_mov_b64 exec, s[10:11]

        v_cmp_eq_u32 vcc, v0, 64
        s_and_saveexec_b64 s[10:11], vcc
        v_mov_b32 v10, 0
        global_store_dword v10, v5, s[0:1] offset:8
        global_store_dword v10, v6, s[0:1] offset:12
        s_mov_b64 exec, s[10:11]

        // Allocate 3 vertices, 1 primitive: v_cnt[11:0] | (p_cnt[11:0] << 12) in m0
        s_mov_b32 m0, 0x00001003
        s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)

        // Vertex 0..2 positions & per-vertex param0 = (float(v5), float(wave_id), 1.0, 2.0)
        v_cvt_f32_u32 v12, v5
        v_cvt_f32_u32 v13, v6
        v_mov_b32 v14, 1.0
        v_mov_b32 v15, 2.0
        exp pos0 v12, v13, v14, v15
        exp param0 v12, v13, v14, v15

        // Pos1 misc: z = (viewport << 16) | layer = (2 << 16) | 5
        v_mov_b32 v16, 0x00020005
        exp pos1 v14, v14, v16, v14

        // Per-primitive param1 & triangle primitive 0 -> (0, 1, 2)
        v_mov_b32 v17, 4.0
        exp param1 v17, v14, v15, v17
        v_mov_b32 v18, 0x00100400
        exp prim v18, off, off, off done
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave64);
    let caps = TargetCaps {
        subgroup_mesh: StageSubgroupGuarantee::Exact(64),
        ..Default::default()
    };
    let key = caps.default_specialization_key(ShaderStage::Mesh, WaveSize::Wave64);
    let mut hdr = synth_header(DecodeStage::Ms, DecodeWave::Wave64, &code, 128);
    hdr.max_vertices = 3;
    hdr.max_primitives = 1;
    hdr.mesh_topology = 2;
    hdr.psg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_RenderTargetArrayIndex".into(),
        semantic_index: 0,
        system_value: 4,
        component_type: ComponentType::Uint,
        register: 1,
        mask: 0x1,
        rw_mask: 0x1,
    });
    hdr.psg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_ViewportArrayIndex".into(),
        semantic_index: 0,
        system_value: 5,
        component_type: ComponentType::Uint,
        register: 2,
        mask: 0x1,
        rw_mask: 0x1,
    });
    hdr.psg1.push(SignatureElement {
        stream: 0,
        semantic: "PRIM_COLOR".into(),
        semantic_index: 0,
        system_value: 0,
        component_type: ComponentType::Float,
        register: 1,
        mask: 0xF,
        rw_mask: 0xF,
    });

    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile MS");
    validate_spirv(&compiled.spirv, "wave6a_ms_full");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    put_u32(&mut pc, 12, 0xDEAD_BEEF); // pc[3] must NOT clobber s3 MERGED_WAVE_INFO!
    let mut env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 16]);
    env.num_workgroups = [2, 3, 4];
    env.workgroup_id = [1, 2, 1]; // g = 1 + 2 * (2 + 3 * 1) = 11

    let res = run_mesh(&compiled.spirv, &strict_cfg(64), &env).expect("interp MS");
    let mem = &res.memory.psb_buffers[0];
    let expected_g = 11u32;
    assert_eq!(mem.read_u32(0).unwrap(), expected_g * 128, "lane 0 v5");
    assert_eq!(mem.read_u32(4).unwrap(), 0, "wave 0 s3[27:24]");
    assert_eq!(
        mem.read_u32(8).unwrap(),
        expected_g * 128 + 64,
        "lane 64 v5"
    );
    assert_eq!(mem.read_u32(12).unwrap(), 1, "wave 1 s3[27:24]");

    // Verify per-vertex param0 (location 0) & PerPrimitiveEXT param1 (location 1) arrived!
    let v0_p0 = res
        .memory
        .mesh_output
        .vertex_outputs
        .get(&(0, 0))
        .expect("vertex 0 param0 must be exported");
    let v0_s = v0_p0.to_scalars().unwrap();
    assert_eq!(v0_s[0].as_f64().unwrap() as f32, (expected_g * 128) as f32);
    assert_eq!(v0_s[2].as_f64().unwrap() as f32, 1.0);
    assert_eq!(v0_s[3].as_f64().unwrap() as f32, 2.0);

    let p0_p1 = res
        .memory
        .mesh_output
        .primitive_outputs
        .get(&(0, 1))
        .expect("primitive 0 PerPrimitiveEXT param1 must be exported");
    let p0_s = p0_p1.to_scalars().unwrap();
    assert_eq!(p0_s[0].as_f64().unwrap() as f32, 4.0);
    assert_eq!(
        res.memory.mesh_output.primitive_layers.get(&0),
        Some(&5),
        "PSG1 SV_RenderTargetArrayIndex must emit Layer == 5 from pos1.z[10:0]"
    );
    assert_eq!(
        res.memory.mesh_output.primitive_viewports.get(&0),
        Some(&2),
        "PSG1 SV_ViewportArrayIndex must emit ViewportIndex == 2 from pos1.z[19:16]"
    );

    // Also verify Vertex shader `Pos(1)` ClipDistance + `Pos(0)` compiles & passes spirv-val 1.3.
    let vs_asm = r#"
        v_mov_b32 v1, 1.0
        v_mov_b32 v2, 0.5
        exp pos0 v1, v1, v2, v1
        exp pos1 v2, v1, v2, v1 done
        s_endpgm
    "#;
    let (vs_code, vs_prog) = decode_asm(vs_asm, DecodeWave::Wave32);
    let vs_caps = TargetCaps::default();
    let vs_key = vs_caps.default_specialization_key(ShaderStage::Vertex, WaveSize::Wave32);
    let mut vs_hdr = synth_header(DecodeStage::Vs, DecodeWave::Wave32, &vs_code, 32);
    vs_hdr.osg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_ClipDistance".into(),
        semantic_index: 0,
        system_value: 2,
        component_type: ComponentType::Float,
        register: 1,
        mask: 0x3,
        rw_mask: 0x3,
    });
    let vs_comp = compile_program_with_header(&vs_prog, &vs_hdr, &vs_key).expect("compile VS pos1");
    validate_spirv(&vs_comp.spirv, "wave6a_vs_pos1");
}

/// CRITICAL-3: Pixel shader `SPI_PS_INPUT_ADDR` steps through ALL bits `0..=15` in GFX10 hardware
/// order: bit 3 (`PERSP_PULL_MODEL_ENA`, 3 VGPRs) doesn't shift `FragCoord`/`FrontFacing`, bits
/// 4..=6 use `BaryCoordNoPerspKHR`, bits 0/4 use `Sample`, bits 2/6 use `Centroid`, and bits
/// 13..=15 populate `ANCILLARY`, `SAMPLE_COVERAGE`, and `POS_FIXED_PT`.
#[test]
fn wave6a_critical3_ps_spi_ps_input_addr_layout() {
    // Enable bits:
    //   1 (PERSP_CENTER: v0, v1)
    //   3 (PERSP_PULL_MODEL: v2, v3, v4 -> 3 VGPRs!)
    //   5 (LINEAR_CENTER: v5, v6 -> BaryCoordNoPerspKHR = (0.25, 0.25) in vk-spv-interp)
    //   8..11 (FragCoord.x/y/z/w: v7, v8, v9, v10)
    //   12 (FrontFacing: v11)
    //   13 (ANCILLARY: v12)
    //   14 (SAMPLE_COVERAGE: v13)
    //   15 (POS_FIXED_PT: v14)
    let spi_addr: u32 = (1 << 1)
        | (1 << 3)
        | (1 << 5)
        | (0xF << 8)
        | (1 << 12)
        | (1 << 13)
        | (1 << 14)
        | (1 << 15);
    let asm = r#"
        // Export linear barycentrics (v5, v6) + FragCoord.x/z (v7, v9) to mrt0
        exp mrt0 v5, v6, v7, v9
        // Export FrontFacing (v11), SAMPLE_COVERAGE (v13), POS_FIXED_PT (v14), ANCILLARY (v12) to mrt1
        exp mrt1 v11, v13, v14, v12 done vm
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = TargetCaps::default();
    let key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let mut hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &code, 32);
    hdr.spi_ps_input_addr = Some(spi_addr);
    hdr.osg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_Target".into(),
        semantic_index: 0,
        system_value: 64,
        component_type: ComponentType::Float,
        register: 0,
        mask: 0xF,
        rw_mask: 0xF,
    });
    hdr.osg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_Target".into(),
        semantic_index: 1,
        system_value: 64,
        component_type: ComponentType::Uint,
        register: 1,
        mask: 0xF,
        rw_mask: 0xF,
    });
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile PS SPI_ADDR");
    validate_spirv(&compiled.spirv, "wave6a_ps_spi_all");

    let mut env = DispatchEnv::new();
    let frag_coords = [
        [12.5, 34.5, 0.75, 2.0],
        [13.5, 34.5, 0.75, 2.0],
        [12.5, 35.5, 0.75, 2.0],
        [13.5, 35.5, 0.75, 2.0],
    ];
    for (q, fc) in frag_coords.into_iter().enumerate() {
        env.frag_coords.insert(q as u32, fc);
    }
    let res = run_fragment_quad(&compiled.spirv, &strict_cfg(32), &env, [false; 4])
        .expect("interp PS SPI_ADDR");

    let mrt0 = res.invocations[0]
        .location_outputs
        .get(&0)
        .expect("mrt0 missing")
        .to_scalars()
        .unwrap();
    assert_eq!(mrt0[0].as_f64().unwrap() as f32, 0.25, "v5 linear bary I");
    assert_eq!(mrt0[1].as_f64().unwrap() as f32, 0.25, "v6 linear bary J");
    assert_eq!(
        mrt0[2].as_f64().unwrap() as f32,
        12.5,
        "v7 FragCoord.x must not be shifted by bit 3!"
    );
    assert_eq!(mrt0[3].as_f64().unwrap() as f32, 0.75, "v9 FragCoord.z");

    let mrt1 = res.invocations[0]
        .location_outputs
        .get(&1)
        .expect("mrt1 missing")
        .to_scalars()
        .unwrap();
    assert_eq!(mrt1[0].as_u64_bits().unwrap() as u32, 1, "v11 FrontFacing");
    assert_eq!(
        mrt1[1].as_u64_bits().unwrap() as u32,
        1,
        "v13 SampleCoverage"
    );
    assert_eq!(
        mrt1[2].as_u64_bits().unwrap() as u32,
        12 | (34 << 16),
        "v14 POS_FIXED_PT"
    );

    // Also validate Sample (bit 0) + Centroid (bit 6) decorations on spirv-val 1.3.
    let asm_q = "exp mrt0 v0, v1, v2, v3 done vm\ns_endpgm\n";
    let (code_q, prog_q) = decode_asm(asm_q, DecodeWave::Wave32);
    let mut hdr_qual = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &code_q, 32);
    hdr_qual.spi_ps_input_addr = Some((1 << 0) | (1 << 6));
    let comp_q = compile_program_with_header(&prog_q, &hdr_qual, &key).expect("compile PS qual");
    validate_spirv(&comp_q.spirv, "wave6a_ps_sample_centroid");
}

/// CRITICAL-4: Natural alignment guards across ALL 32-bit & 64-bit buffer/global atomics plus
/// overflow-proof 4-byte buffer bounds (`off64 + 4 <= total_bytes64`).
#[test]
fn wave6a_critical4_atomic_natural_alignment_and_4byte_buf_bounds() {
    // s[0:1] = target BDA (16 bytes initialized to [100, 200, 300, 400])
    // s[2:3] = results BDA (16 u32s)
    // s[4:7] = V# for target BDA, num_records = 16 bytes
    // s[8:11] = V# for 6-byte buffer at target BDA (offset 4 is 4+4=8 > 6 -> OOB!)
    let asm = r#"
        // Lane 0 active, lane 1 inactive (EXEC = 0x1), preload v10..v13 = 0xCAFEBABE
        v_mov_b32 v10, 0xCAFEBABE
        v_mov_b32 v11, 0xCAFEBABE
        v_mov_b32 v12, 0xCAFEBABE
        v_mov_b32 v13, 0xCAFEBABE
        v_mov_b32 v14, 0xCAFEBABE
        v_mov_b32 v15, 0xCAFEBABE
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s20, vcc_lo

        // 1. Unaligned 32-bit global_atomic_add at offset +2 (must drop & return 0!)
        v_mov_b32 v1, 2
        v_mov_b32 v10, 7
        global_atomic_add v10, v1, v10, s[0:1] glc

        // 2. Unaligned 32-bit buffer_atomic_add at offset +2 (must drop & return 0!)
        v_mov_b32 v11, 9
        buffer_atomic_add v11, v1, s[4:7], 0 offen glc

        // 3. Unaligned 32-bit buffer_atomic_cmpswap at offset +2 (must drop & return 0!)
        v_mov_b32 v20, 999
        v_mov_b32 v21, 100
        buffer_atomic_cmpswap v[20:21], v1, s[4:7], 0 offen glc
        v_mov_b32 v12, v20

        // 4. Unaligned 64-bit global_atomic_or_x2 at offset +4 (4-byte aligned, NOT 8-byte aligned!)
        v_mov_b32 v2, 4
        v_mov_b32 v14, 0x11
        v_mov_b32 v15, 0x22
        global_atomic_or_x2 v[14:15], v2, v[14:15], s[0:1] glc

        // 5. Aligned 64-bit buffer_atomic_or_x2 at offset +8 (8-byte aligned -> MUST succeed!)
        v_mov_b32 v3, 8
        v_mov_b32 v22, 0x1000
        v_mov_b32 v23, 0x2000
        buffer_atomic_or_x2 v[22:23], v3, s[4:7], 0 offen glc

        // 6. 4-byte buffer bounds check: offset 4 into 6-byte V# s[8:11] -> OOB!
        //    buffer_load_dword returns 0; buffer_store_dword does NOT overwrite target[1] (200).
        v_mov_b32 v24, 0x77777777
        buffer_store_dword v24, v2, s[8:11], 0 offen
        buffer_load_dword v13, v2, s[8:11], 0 offen

        // Restore EXEC so lane 1 can also dump its preserved v10 (0xCAFEBABE)!
        s_mov_b32 exec_lo, s20
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s21, vcc_lo
        v_mov_b32 v30, 0
        global_store_dword v30, v10, s[2:3] offset:0
        global_store_dword v30, v11, s[2:3] offset:4
        global_store_dword v30, v12, s[2:3] offset:8
        global_store_dword v30, v13, s[2:3] offset:12
        global_store_dword v30, v14, s[2:3] offset:16
        global_store_dword v30, v15, s[2:3] offset:20
        global_store_dword v30, v22, s[2:3] offset:24
        global_store_dword v30, v23, s[2:3] offset:28
        s_mov_b32 exec_lo, s21

        v_cmp_eq_u32 vcc_lo, v0, 1
        s_and_saveexec_b32 s22, vcc_lo
        v_mov_b32 v30, 0
        global_store_dword v30, v10, s[2:3] offset:32
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile atomic align");
    validate_spirv(&compiled.spirv, "wave6a_atomic_align");

    let target_va = 0x0000_0001_0000_0000u64;
    let res_va = 0x0000_0002_0000_0000u64;
    let mut target_mem = vec![0u8; 16];
    put_u32(&mut target_mem, 0, 100);
    put_u32(&mut target_mem, 4, 200);
    put_u32(&mut target_mem, 8, 300);
    put_u32(&mut target_mem, 12, 400);

    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, target_va);
    put_u64(&mut pc, 8, res_va);
    put_vsharp(&mut pc, 16, target_va, 16, 0);
    put_vsharp(&mut pc, 32, target_va, 6, 0);

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(target_va, target_mem)
        .with_psb(res_va, vec![0xAA; 64]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp atomic align");

    let tgt = &res.memory.psb_buffers[0];
    let out = &res.memory.psb_buffers[1];
    // Target memory dwords 0 & 1 MUST be untouched by unaligned atomics & 4-byte OOB store!
    assert_eq!(tgt.read_u32(0).unwrap(), 100, "dword 0 untouched");
    assert_eq!(tgt.read_u32(4).unwrap(), 200, "dword 1 untouched");
    // Target memory dwords 2 & 3 MUST reflect the aligned 8-byte atomic_or_x2!
    assert_eq!(tgt.read_u32(8).unwrap(), 300 | 0x1000);
    assert_eq!(tgt.read_u32(12).unwrap(), 400 | 0x2000);

    // Active unaligned `glc` lanes receive 0; OOB 4-byte load receives 0.
    assert_eq!(out.read_u32(0).unwrap(), 0, "unaligned global_atomic_add -> 0");
    assert_eq!(out.read_u32(4).unwrap(), 0, "unaligned buffer_atomic_add -> 0");
    assert_eq!(out.read_u32(8).unwrap(), 0, "unaligned buffer_atomic_cmpswap -> 0");
    assert_eq!(out.read_u32(12).unwrap(), 0, "4-byte OOB buffer_load_dword -> 0");
    assert_eq!(out.read_u32(16).unwrap(), 0, "unaligned global_atomic_or_x2 lo -> 0");
    assert_eq!(out.read_u32(20).unwrap(), 0, "unaligned global_atomic_or_x2 hi -> 0");
    assert_eq!(out.read_u32(24).unwrap(), 300, "aligned buffer_atomic_or_x2 old lo");
    assert_eq!(out.read_u32(28).unwrap(), 400, "aligned buffer_atomic_or_x2 old hi");
    // Inactive lane 1 MUST preserve its prior v10 sentinel!
    assert_eq!(
        out.read_u32(32).unwrap(),
        0xCAFE_BABE,
        "inactive lane vdst preserved"
    );
}

/// HIGH-1 & HIGH-2: Partial-wave absent-lane safety on `readlane`/`dpp16`/`dpp8`/`ds_swizzle`
/// (with `trap_on_poison_store = true`!) AND `ds_swizzle_b32` zeroing inactive *source* lanes
/// while preserving inactive *destination* lanes.
#[test]
fn wave6a_high1_high2_partial_wave_and_ds_swizzle_inactive_src() {
    // Dispatched with only 5 threads (lanes 0..4 launched; lanes 5..31 ABSENT!).
    let asm = r#"
        // Seed v1 = (lane + 1) * 100
        v_add_nc_u32 v1, v0, 1
        v_mul_lo_u32 v1, v1, 100

        // 1. v_readlane_b32 targeting ABSENT lane 15 -> must NOT poison!
        v_readlane_b32 s4, v1, 15
        v_mov_b32 v2, s4

        // 2. DPP16 row_shl:1 bound_ctrl:1 fi:1: lane 4 reads ABSENT lane 5 -> must yield 0, not poison!
        v_mov_b32_dpp v3, v1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1 fi:1

        // 3. Divergent EXEC: lanes 0, 2, 4 active; lanes 1, 3 INACTIVE!
        //    Preload v4 = 0x11112222 (sentinel for inactive dest preservation).
        v_mov_b32 v4, 0x11112222
        v_and_b32 v9, v0, 1
        v_cmp_eq_u32 vcc_lo, v9, 0
        s_and_saveexec_b32 s10, vcc_lo

        // ds_swizzle_b32 swap 1 (quad_perm:[1,0,3,2]):
        //   Active lane 0 reads INACTIVE lane 1 -> MUST be 0 (NOT 200)!
        //   Active lane 2 reads INACTIVE lane 3 -> MUST be 0 (NOT 400)!
        //   Active lane 4 reads ABSENT lane 5 -> MUST be 0 (NOT poison)!
        //   Inactive lane 1 keeps v4 == 0x11112222!
        ds_swizzle_b32 v4, v1 offset:0x80B1

        // DPP8 fi:0 reading lane 1 (inactive) -> MUST be 0!
        v_mov_b32_dpp v5, v1 dpp8:[1,0,3,2,5,4,7,6]
        // DPP8 fi:1 reading lane 1 (inactive, launched) -> MUST read 200 on lane 0, and 0 on lane 4 (absent lane 5)!
        v_mov_b32_dpp v6, v1 dpp8:[1,0,3,2,5,4,7,6] fi:1

        // Restore full 5-lane EXEC so every launched lane stores its results.
        s_mov_b32 exec_lo, s10
        v_lshlrev_b32 v8, 4, v0
        global_store_dword v8, v3, s[0:1] offset:0
        global_store_dword v8, v4, s[0:1] offset:4
        global_store_dword v8, v5, s[0:1] offset:8
        global_store_dword v8, v6, s[0:1] offset:12
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 5);
    hdr.compute_rsrc2 = None;

    // Test BOTH NativeWave (`Exact(32)`) AND SplitHalvesWave (`Exact(64)` -> Wave32 on 64-lane
    // physical subgroup with only 5 threads launched!).
    for (mode_name, sg_size) in [("native32", 32u32), ("split_halves_w32_on_sg64", 64u32)] {
        let caps = caps_cs(sg_size);
        let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
        let compiled = compile_program_with_header(&prog, &hdr, &key).expect(mode_name);
        validate_spirv(&compiled.spirv, mode_name);

        let out_va = 0x0000_0001_0000_0000u64;
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_va);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_va, vec![0xCC; 5 * 16]);
        let res = run_compute(&compiled.spirv, &strict_cfg(sg_size), &env)
            .expect("partial-wave execution must not trap on absent-lane poison!");
        let mem = &res.memory.psb_buffers[0];

        // Check lane 0 (active) & lane 4 (reads absent lane 5) & lane 1 (inactive dest):
        assert_eq!(mem.read_u32(0).unwrap(), 200, "{mode_name}: lane 0 dpp16 row_shl:1");
        assert_eq!(
            mem.read_u32(4 * 16).unwrap(),
            0,
            "{mode_name}: lane 4 dpp16 row_shl:1 absent lane 5 -> 0"
        );
        assert_eq!(
            mem.read_u32(4).unwrap(),
            0,
            "{mode_name}: lane 0 ds_swizzle from inactive lane 1 -> 0!"
        );
        assert_eq!(
            mem.read_u32(16 + 4).unwrap(),
            0x1111_2222,
            "{mode_name}: inactive lane 1 preserves ds_swizzle vdst!"
        );
        assert_eq!(
            mem.read_u32(4 * 16 + 4).unwrap(),
            0,
            "{mode_name}: lane 4 ds_swizzle from absent lane 5 -> 0!"
        );
        assert_eq!(
            mem.read_u32(8).unwrap(),
            0,
            "{mode_name}: lane 0 dpp8 fi:0 from inactive lane 1 -> 0!"
        );
        assert_eq!(
            mem.read_u32(12).unwrap(),
            200,
            "{mode_name}: lane 0 dpp8 fi:1 from inactive launched lane 1 -> 200!"
        );
        assert_eq!(
            mem.read_u32(4 * 16 + 12).unwrap(),
            0,
            "{mode_name}: lane 4 dpp8 fi:1 from absent lane 5 -> 0!"
        );
    }
}

/// HIGH-3: Wave64 `s_*_saveexec_b32` preserves `EXEC_HI` untouched and writes only `s[dst]`
/// (never clobbering `s[dst + 1]`), verified across Native, SplitHalves, and EmulatedXbuf!
#[test]
fn wave6a_high3_wave64_saveexec_b32_preserves_exec_hi_and_dst_hi() {
    let asm = r#"
        s_mov_b32 s10, 0xAAAAAAAA
        s_mov_b32 s11, 0xBEEFCAFE
        s_mov_b32 s12, 0x0000FFFF
        // Must mask ONLY EXEC_LO with 0x0000FFFF, leaving EXEC_HI = 0xFFFFFFFF untouched,
        // and write ONLY s10 = old EXEC_LO (0xFFFFFFFF), leaving s11 = 0xBEEFCAFE!
        s_and_saveexec_b32 s10, s12
        v_mov_b32 v1, 1
        s_mov_b64 exec, -1
        // Every lane writes its v1 (1 if stayed active, 0 if masked out) to out[lane]
        v_lshlrev_b32 v2, 2, v0
        global_store_dword v2, v1, s[0:1] offset:0
        // Lane 0 also writes s10 and s11 to out[64..66]
        v_cmp_eq_u32 vcc, v0, 0
        s_and_saveexec_b64 s[14:15], vcc
        v_mov_b32 v3, 0
        v_mov_b32 v4, s10
        v_mov_b32 v5, s11
        global_store_dword v3, v4, s[0:1] offset:256
        global_store_dword v3, v5, s[0:1] offset:260
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave64);
    for (name, sg_cap, sg_run) in [
        ("native64", StageSubgroupGuarantee::Exact(64), 64u32),
        ("split32", StageSubgroupGuarantee::Exact(32), 32u32),
        ("emul_xbuf", StageSubgroupGuarantee::Varying { min: 16, max: 64 }, 32u32),
    ] {
        let caps = TargetCaps {
            subgroup_compute: sg_cap,
            ..Default::default()
        };
        let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
        let compiled = compile_program(&prog, &key).expect(name);
        validate_spirv(&compiled.spirv, name);

        let out_va = 0x0000_0001_0000_0000u64;
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_va);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_va, vec![0u8; 272]);
        let res = run_compute(&compiled.spirv, &strict_cfg(sg_run), &env).expect(name);
        let mem = &res.memory.psb_buffers[0];

        for lane in 0..64u32 {
            let got = mem.read_u32((lane as usize) * 4).unwrap();
            let want = u32::from(!(16..32).contains(&lane));
            assert_eq!(got, want, "{name}: lane {lane} active after saveexec_b32");
        }
        assert_eq!(
            mem.read_u32(256).unwrap(),
            0xFFFF_FFFF,
            "{name}: s10 = old EXEC_LO"
        );
        assert_eq!(
            mem.read_u32(260).unwrap(),
            0xBEEF_CAFE,
            "{name}: s11 must NOT be clobbered by saveexec_b32!"
        );
    }
}

/// HIGH-4: `v_cvt_pkrtz_f16_f32` RTZ saturation & `clamp`, F32 `DX10_CLAMP` on NaN, and
/// `v_cvt_{i,u}32_f32` NaN -> 0 & range saturation.
#[test]
fn wave6a_high4_float_pkrtz_dx10_clamp_and_cvt_int_f32() {
    // s2 = 65519.0f, s3 = -65519.0f, s4 = qNaN (0x7FC00000), s5 = +Inf (0x7F800000),
    // s6 = -Inf (0xFF800000), s7 = 1e20f, s8 = -1e20f, s9 = -42.7f, s10 = 42.9f
    let asm = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s20, vcc_lo
        v_mov_b32 v10, 0

        // 1. v_cvt_pkrtz_f16_f32(65519.0, -65519.0) -> (0x7BFF, 0xFBFF) RTZ saturation!
        v_mov_b32 v1, s2
        v_cvt_pkrtz_f16_f32 v2, v1, s3
        global_store_dword v10, v2, s[0:1] offset:0

        // 2. v_cvt_pkrtz_f16_f32 clamp(2.0, -1.0) -> (0x3C00, 0x0000)
        v_mov_b32 v1, 2.0
        v_cvt_pkrtz_f16_f32 v2, v1, -1.0 clamp
        global_store_dword v10, v2, s[0:1] offset:4

        // 3. F32 DX10_CLAMP: v_add_f32_e64(qNaN, 0.0) clamp -> +0.0 (0x00000000)!
        v_mov_b32 v1, s4
        v_add_f32_e64 v2, v1, 0.0 clamp
        global_store_dword v10, v2, s[0:1] offset:8

        // 4. v_cvt_i32_f32 on qNaN, +Inf, -Inf, 1e20, -1e20, -42.7
        v_cvt_i32_f32 v2, s4
        global_store_dword v10, v2, s[0:1] offset:12
        v_cvt_i32_f32 v2, s5
        global_store_dword v10, v2, s[0:1] offset:16
        v_cvt_i32_f32 v2, s6
        global_store_dword v10, v2, s[0:1] offset:20
        v_cvt_i32_f32 v2, s7
        global_store_dword v10, v2, s[0:1] offset:24
        v_cvt_i32_f32 v2, s8
        global_store_dword v10, v2, s[0:1] offset:28
        v_cvt_i32_f32 v2, s9
        global_store_dword v10, v2, s[0:1] offset:32

        // 5. v_cvt_u32_f32 on qNaN, +Inf, -42.7, 1e20, 42.9
        v_cvt_u32_f32 v2, s4
        global_store_dword v10, v2, s[0:1] offset:36
        v_cvt_u32_f32 v2, s5
        global_store_dword v10, v2, s[0:1] offset:40
        v_cvt_u32_f32 v2, s9
        global_store_dword v10, v2, s[0:1] offset:44
        v_cvt_u32_f32 v2, s7
        global_store_dword v10, v2, s[0:1] offset:48
        v_cvt_u32_f32 v2, s10
        global_store_dword v10, v2, s[0:1] offset:52
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile float semantics");
    validate_spirv(&compiled.spirv, "wave6a_float_semantics");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    put_u32(&mut pc, 8, 65519.0f32.to_bits());
    put_u32(&mut pc, 12, (-65519.0f32).to_bits());
    put_u32(&mut pc, 16, 0x7FC0_0000); // qNaN
    put_u32(&mut pc, 20, 0x7F80_0000); // +Inf
    put_u32(&mut pc, 24, 0xFF80_0000); // -Inf
    put_u32(&mut pc, 28, 1e20f32.to_bits());
    put_u32(&mut pc, 32, (-1e20f32).to_bits());
    put_u32(&mut pc, 36, (-42.7f32).to_bits());
    put_u32(&mut pc, 40, 42.9f32.to_bits());

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 64]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp float");
    let mem = &res.memory.psb_buffers[0];

    assert_eq!(mem.read_u32(0).unwrap(), 0xFBFF_7BFF, "pkrtz RTZ saturation");
    assert_eq!(mem.read_u32(4).unwrap(), 0x0000_3C00, "pkrtz clamp");
    assert_eq!(mem.read_u32(8).unwrap(), 0x0000_0000, "F32 DX10_CLAMP NaN -> +0.0");
    assert_eq!(mem.read_u32(12).unwrap(), 0, "cvt_i32_f32(NaN) -> 0");
    assert_eq!(mem.read_u32(16).unwrap(), i32::MAX as u32, "cvt_i32_f32(+Inf)");
    assert_eq!(mem.read_u32(20).unwrap(), i32::MIN as u32, "cvt_i32_f32(-Inf)");
    assert_eq!(mem.read_u32(24).unwrap(), i32::MAX as u32, "cvt_i32_f32(1e20)");
    assert_eq!(mem.read_u32(28).unwrap(), i32::MIN as u32, "cvt_i32_f32(-1e20)");
    assert_eq!(mem.read_u32(32).unwrap(), (-42i32) as u32, "cvt_i32_f32(-42.7)");
    assert_eq!(mem.read_u32(36).unwrap(), 0, "cvt_u32_f32(NaN) -> 0");
    assert_eq!(mem.read_u32(40).unwrap(), u32::MAX, "cvt_u32_f32(+Inf)");
    assert_eq!(mem.read_u32(44).unwrap(), 0, "cvt_u32_f32(-42.7) -> 0");
    assert_eq!(mem.read_u32(48).unwrap(), u32::MAX, "cvt_u32_f32(1e20)");
    assert_eq!(mem.read_u32(52).unwrap(), 42, "cvt_u32_f32(42.9)");
}

/// HIGH-5 & MED-1: `peephole_dce` preserves `InstFlags::NON_UNIFORM` across `Op::Select` &
/// `try_fold_u32`, and iterative `compute_func_rpo` + `O(1)` Euler-tour `DomInfo` handle a
/// 1,500-block deep linear CFG without stack overflow.
#[test]
fn wave6a_high5_med1_peephole_non_uniform_and_deep_cfg() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.add_execution_mode(vk_spv_ir::ExecutionMode::LocalSize(32, 1, 1));
    let u32_ty = b.ty_u32();
    let (_, sink) = b.add_local_var(u32_ty, Some("sink"));
    let c0 = b.const_u32(0);
    let c7 = b.const_u32(7);
    let c_true = b.const_bool(true);
    let nu_sel = b.emit_val(
        u32_ty,
        InstFlags::NON_UNIFORM,
        Op::Select {
            cond: c_true,
            true_val: c7,
            false_val: c7,
        },
    );
    let nu_or = b.emit_val(u32_ty, InstFlags::NON_UNIFORM, Op::BitwiseOr(nu_sel, c0));
    b.store(sink, nu_or, vk_spv_ir::MemoryAccess::NONE);

    // Chain 1,500 linear blocks to stress iterative RPO + O(1) Euler-tour dominators.
    for _ in 0..1500 {
        let next = b.create_block(None);
        b.branch(next);
        b.switch_to_block(next);
    }
    b.ret();

    let mut module = b.finish();
    vk_shader_compiler::passes::peephole_dce::run_peephole_dce(&mut module);
    verify_module(&module).expect("deep CFG module must verify cleanly");

    let entry = module.func(module.entry_func);
    let nu_count = entry
        .insts
        .iter()
        .filter(|i| i.flags.contains(InstFlags::NON_UNIFORM))
        .count();
    assert_eq!(
        nu_count, 2,
        "peephole_dce must NEVER strip InstFlags::NON_UNIFORM from Select or BitwiseOr!"
    );
}

/// HIGH-7, HIGH-8, HIGH-9: `ds_append` `M0[15:0]`, `s_absdiff_i32` overflow, `v_add/sub_nc_u32`
/// integer `clamp`, `SDWA` `UNUSED_SEXT`, `s_memtime` (both `Off` -> 0 and `Khr` -> `OpReadClockKHR`),
/// `literal_samplers` manifest tracking, `buffer_write_slots`, and `compile_container_all`.
#[test]
fn wave6a_high7_high8_high9_ds_append_m0_absdiff_sdwa_clock_manifest_and_container() {
    // 1. Execution test: ds_append with M0=16 + offset:4 (LDS dword 5), s_absdiff_i32(MAX, MIN),
    //    v_add_nc_u32 clamp, v_sub_nc_u32 clamp, SDWA UNUSED_SEXT, s_memtime(Off -> 0,0).
    let asm = r#"
        // Seed LDS dword 5 (byte offset 20) = 1000, dword 1 (byte offset 4) = 9999
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s20, vcc_lo
        v_mov_b32 v1, 20
        v_mov_b32 v2, 1000
        ds_write_b32 v1, v2
        v_mov_b32 v1, 4
        v_mov_b32 v2, 9999
        ds_write_b32 v1, v2
        s_mov_b32 exec_lo, s20
        s_barrier

        // M0 = 16, offset:4 -> byte_off = 20 -> dword 5! 32 active lanes add 32 -> old = 1000, new = 1032!
        s_mov_b32 m0, 16
        ds_append v3 offset:4
        s_barrier

        // s_absdiff_i32(0x7FFFFFFF, 0x80000000) == 0xFFFFFFFF (no signed wrap!)
        s_mov_b32 s4, 0x7FFFFFFF
        s_mov_b32 s5, 0x80000000
        s_absdiff_i32 s6, s4, s5

        // v_add_nc_u32_e64 clamp: 0xFFFFFFF0 + 0x100 -> 0xFFFFFFFF
        v_mov_b32 v4, 0xFFFFFFF0
        v_add_nc_u32_e64 v5, v4, 0x100 clamp
        // v_sub_nc_u32_e64 clamp: 5 - 10 -> 0
        v_mov_b32 v6, 5
        v_sub_nc_u32_e64 v7, v6, 10 clamp

        // SDWA UNUSED_SEXT: v_mov_b32_sdwa v8, 0x80 dst_sel:BYTE_1 dst_unused:UNUSED_SEXT -> 0xFFFF8000
        v_mov_b32 v9, 0x80
        v_mov_b32_sdwa v8, v9 dst_sel:BYTE_1 dst_unused:UNUSED_SEXT src0_sel:DWORD

        // s_memtime under ShaderClockMode::Off must zero stale s[14:15]!
        s_mov_b32 s14, 0x12345678
        s_mov_b32 s15, 0x9ABCDEF0
        s_memtime s[14:15]

        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s21, vcc_lo
        v_mov_b32 v10, 20
        ds_read_b32 v11, v10
        v_mov_b32 v12, 0
        v_mov_b32 v13, s6
        v_mov_b32 v14, s14
        v_mov_b32 v15, s15
        global_store_dword v12, v3, s[0:1] offset:0
        global_store_dword v12, v11, s[0:1] offset:4
        global_store_dword v12, v13, s[0:1] offset:8
        global_store_dword v12, v5, s[0:1] offset:12
        global_store_dword v12, v7, s[0:1] offset:16
        global_store_dword v12, v8, s[0:1] offset:20
        global_store_dword v12, v14, s[0:1] offset:24
        global_store_dword v12, v15, s[0:1] offset:28
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile HIGH-8/9");
    validate_spirv(&compiled.spirv, "wave6a_high8_high9");
    assert_eq!(compiled.manifest.buffer_write_slots, BufferWriteSlots::Dynamic);

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0xEE; 64]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp HIGH-8/9");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0).unwrap(), 1000, "ds_append M0+off old value");
    assert_eq!(mem.read_u32(4).unwrap(), 1032, "ds_append M0+off updated dword 5");
    assert_eq!(mem.read_u32(8).unwrap(), 0xFFFF_FFFF, "s_absdiff_i32 no overflow");
    assert_eq!(mem.read_u32(12).unwrap(), 0xFFFF_FFFF, "v_add_nc_u32 clamp");
    assert_eq!(mem.read_u32(16).unwrap(), 0, "v_sub_nc_u32 clamp");
    assert_eq!(mem.read_u32(20).unwrap(), 0xFFFF_8000, "SDWA UNUSED_SEXT");
    assert_eq!(mem.read_u32(24).unwrap(), 0, "s_memtime Off lo == 0");
    assert_eq!(mem.read_u32(28).unwrap(), 0, "s_memtime Off hi == 0");

    // 2. s_memtime under ShaderClockMode::Khr emits OpReadClockKHR and passes spirv-val 1.3.
    let mut caps_clk = caps_cs(32);
    caps_clk.shader_clock_khr = true;
    let mut key_clk = caps_clk.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    key_clk.shader_clock = ShaderClockMode::Khr;
    let comp_clk = compile_program(&prog, &key_clk).expect("compile s_memtime Khr");
    validate_spirv(&comp_clk.spirv, "wave6a_memtime_khr");

    // 3. Literal S# sampler tracking + early_depth on ShaderManifest.
    let ps_lit_asm = r#"
        s_mov_b32 s12, 0x00001001
        s_mov_b32 s13, 0x00002002
        s_mov_b32 s14, 0x00003003
        s_mov_b32 s15, 0x00004004
        image_sample v[4:7], v[0:1], s[0:7], s[12:15] dmask:0xf dim:SQ_RSRC_IMG_2D
        exp mrt0 v4, v5, v6, v7 done vm
        s_endpgm
    "#;
    let (ps_code, ps_prog) = decode_asm(ps_lit_asm, DecodeWave::Wave32);
    let ps_caps = TargetCaps::default();
    let ps_key = ps_caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let mut ps_hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &ps_code, 32);
    ps_hdr.db_shader_control = Some(1 << 12); // DEPTH_BEFORE_SHADER -> early_depth = true
    let ps_comp = compile_program_with_header(&ps_prog, &ps_hdr, &ps_key).expect("compile PS lit S#");
    validate_spirv(&ps_comp.spirv, "wave6a_ps_lit_sampler");
    assert!(ps_comp.manifest.early_depth, "early_depth must be true");
    assert_eq!(
        ps_comp.manifest.literal_samplers,
        vec![[0x0000_1001, 0x0000_2002, 0x0000_3003, 0x0000_4004]],
        "literal_samplers must capture constant-propagated S#"
    );

    // 4. Static buffer_write_slots tracing respecting stage user-SGPR layout (CS + Mesh).
    let static_buf_asm = r#"
        v_mov_b32 v1, 42
        buffer_store_dword v1, v0, s[4:7], 0 offen
        s_endpgm
    "#;
    let (sb_code, sb_prog) = decode_asm(static_buf_asm, DecodeWave::Wave32);
    let sb_comp = compile_program(&sb_prog, &key).expect("compile static buf write");
    assert!(sb_comp.manifest.writes_buffer);
    assert_eq!(
        sb_comp.manifest.buffer_write_slots,
        BufferWriteSlots::Static(vec![16]),
        "root V# s[4:7] should trace to byte offset 16"
    );
    // Compute with user_sgprs=4 (`s[4:7]` are system SGPRs, not push constants) -> Dynamic!
    let mut sb_sys_hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &sb_code, 32);
    sb_sys_hdr.compute_rsrc2 = Some((4 << 1) | (1 << 7));
    let sb_sys_comp =
        compile_program_with_header(&sb_prog, &sb_sys_hdr, &key).expect("compile CS sys V#");
    assert_eq!(
        sb_sys_comp.manifest.buffer_write_slots,
        BufferWriteSlots::Dynamic,
        "CS V# beyond compute_rsrc2 user_sgprs must not report false static push-constant offset"
    );
    // Mesh with V# in s[16:19] -> maps to pc[8..12] = byte offset 32 (not 64!).
    let ms_buf_asm = r#"
        v_mov_b32 v1, 42
        buffer_store_dword v1, v0, s[16:19], 0 offen
        s_endpgm
    "#;
    let (msb_code, msb_prog) = decode_asm(ms_buf_asm, DecodeWave::Wave32);
    let msb_key = TargetCaps {
        subgroup_mesh: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    }
    .default_specialization_key(ShaderStage::Mesh, WaveSize::Wave32);
    let msb_hdr = synth_header(DecodeStage::Ms, DecodeWave::Wave32, &msb_code, 32);
    let msb_comp =
        compile_program_with_header(&msb_prog, &msb_hdr, &msb_key).expect("compile MS s16 V#");
    assert_eq!(
        msb_comp.manifest.buffer_write_slots,
        BufferWriteSlots::Static(vec![32]),
        "Mesh V# s[16:19] must trace to pc[8] (byte offset 32)"
    );

    // 5. compile_container_all compiles ALL programs in a multi-program FSSM blob (VS + PS).
    let fssm_blob = build_two_program_fssm(&[0x00, 0x00, 0x81, 0xBF], &[0x00, 0x00, 0x81, 0xBF]);
    let all_progs =
        compile_container_all(&fssm_blob, &TargetCaps::default(), None).expect("compile_container_all");
    assert_eq!(all_progs.len(), 2, "must compile BOTH VS and PS programs");
    assert_eq!(all_progs[0].manifest.stage, ShaderStage::Vertex);
    assert_eq!(all_progs[1].manifest.stage, ShaderStage::Fragment);
    for (i, c) in all_progs.iter().enumerate() {
        validate_spirv(&c.spirv, &format!("wave6a_multi_fssm_{i}"));
    }
}

/// Builds a minimal clean-room 2-program FSSM blob containing both VS (slot +0x28) and PS (+0x30).
fn build_two_program_fssm(vs_code: &[u8], ps_code: &[u8]) -> Vec<u8> {
    const PAYLOAD_HDR: usize = 0x10;
    const REC_SIZE: usize = 0x54;
    const VS_STAGE_DATA: usize = 0x200;
    const PS_STAGE_DATA: usize = 0x1000;
    const UNSET: u64 = 0xDEAD_BEEF_DEAD_BEEF;

    let vs_rec_off = 0x80usize;
    let ps_rec_off = vs_rec_off + REC_SIZE + VS_STAGE_DATA;
    let code_start = ps_rec_off + REC_SIZE + PS_STAGE_DATA;
    let vs_code_off = code_start;
    let ps_code_off = vs_code_off + vs_code.len();
    let total_payload = ps_code_off + ps_code.len();

    let mut blob = vec![0u8; PAYLOAD_HDR + total_payload];
    blob[0..4].copy_from_slice(b"FSSM");
    blob[4..8].copy_from_slice(&0x101u32.to_le_bytes());
    blob[8..16].copy_from_slice(&(total_payload as u64).to_le_bytes());

    let p = &mut blob[PAYLOAD_HDR..];
    p[0..8].copy_from_slice(&6u64.to_le_bytes()); // GRAPHICS_SLOT_COUNT
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        p[slot_off..slot_off + 8].copy_from_slice(&UNSET.to_le_bytes());
    }
    p[0x28..0x30].copy_from_slice(&(vs_rec_off as u64).to_le_bytes());
    p[0x30..0x38].copy_from_slice(&(ps_rec_off as u64).to_le_bytes());

    // VS record: code_off (+0x00), code_len (+0x08), flags (+0x14)
    p[vs_rec_off..vs_rec_off + 8].copy_from_slice(&(vs_code_off as u64).to_le_bytes());
    p[vs_rec_off + 8..vs_rec_off + 16].copy_from_slice(&(vs_code.len() as u64).to_le_bytes());
    p[vs_rec_off + 0x14..vs_rec_off + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes()); // Wave32

    // PS record
    p[ps_rec_off..ps_rec_off + 8].copy_from_slice(&(ps_code_off as u64).to_le_bytes());
    p[ps_rec_off + 8..ps_rec_off + 16].copy_from_slice(&(ps_code.len() as u64).to_le_bytes());
    p[ps_rec_off + 0x14..ps_rec_off + 0x18].copy_from_slice(&(1u32 << 5).to_le_bytes()); // Wave32

    p[vs_code_off..vs_code_off + vs_code.len()].copy_from_slice(vs_code);
    p[ps_code_off..ps_code_off + ps_code.len()].copy_from_slice(ps_code);
    blob
}

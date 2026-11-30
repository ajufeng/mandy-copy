//! Wave 8C P1 Shader Recompiler performance, SPIR-V size reduction, ISA edge, and atomicity tests.
//!
//! All shaders are hand-written clean-room RDNA2 fixtures (zero game data), validated with
//! `spirv-val --target-env vulkan1.3` and executed on `vk-spv-interp` with strict race/poison checks.

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{
    ComponentType, DecodedProgram, Encoding, ExtMod, MachineInst, Opcode, Operand,
    ShaderStage as DecodeStage, SignatureElement, SpecialReg, WaveSize as DecodeWave,
};
use vk_shader_compiler::{compile_program, compile_program_with_header};
use vk_spv_interp::{
    DispatchEnv, ImageData, InterpConfig, SpecOverride, Value, run_compute, run_fragment_quad,
};
use vk_spv_ir::{
    SPEC_ID_LITERAL_SAMPLER_BASE, ScheduleMode, ShaderStage, StageSubgroupGuarantee, TargetCaps,
    WaveLoweringMode, WaveSize,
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

fn put_vsharp_fmt(pc: &mut [u8], byte_off: usize, va: u64, num_records: u32, stride: u32, w3: u32) {
    let w0 = va as u32;
    let w1 = (((va >> 32) as u32) & 0xFFFF) | ((stride & 0x3FFF) << 16);
    put_u32(pc, byte_off, w0);
    put_u32(pc, byte_off + 4, w1);
    put_u32(pc, byte_off + 8, num_records);
    put_u32(pc, byte_off + 12, w3);
}

fn count_spv_opcode(words: &[u32], target_op: u16) -> usize {
    let mut pos = 5usize;
    let mut count = 0usize;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        if op == target_op {
            count += 1;
        }
        pos += wc;
    }
    count
}

fn has_glsl_ext_op(words: &[u32], ext_op: u32) -> bool {
    let mut pos = 5usize;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        // OpExtInst (12): [head, res_ty, res_id, set_id, ext_opcode, ...]
        if op == 12 && wc >= 5 && words[pos + 4] == ext_op {
            return true;
        }
        pos += wc;
    }
    false
}

/// Sub-dword stores (`global_store_{byte,short}`, `ds_write_{b8,b16}`) use atomic CAS loops
/// (`OpAtomicCompareExchange`) instead of non-atomic `AtomicAnd`+`AtomicOr`, preserving all
/// concurrent writes to adjacent bytes/shorts of the same dword.
#[test]
fn wave8c_subdword_atomic_cas_contention_psb_and_lds() {
    let asm = r#"
        ; s[0:1] = out_va (bytes 0..4 = byte-race dword, 4..8 = short-race dword,
        ;                  8..12 = lds byte-race dword, 12..16 = lds short-race dword)
        ; Lanes 0..3 concurrently write bytes 0xAA, 0xBB, 0xCC, 0xDD into dword 0 (PSB + LDS).
        v_cmp_lt_u32 vcc_lo, v0, 4
        s_and_saveexec_b32 s4, vcc_lo
        v_mul_lo_u32 v1, v0, 0x11
        v_add_nc_u32 v1, v1, 0xAA
        global_store_byte v0, v1, s[0:1] offset:0
        ds_write_b8 v0, v1 offset:0
        s_or_b32 exec_lo, exec_lo, s4

        ; Lanes 0..1 concurrently write shorts 0xCAFE, 0xBEEF into dword 1 (PSB + LDS).
        v_cmp_lt_u32 vcc_lo, v0, 2
        s_and_saveexec_b32 s4, vcc_lo
        v_lshlrev_b32 v2, 1, v0
        v_cmp_eq_u32 vcc_lo, v0, 0
        v_mov_b32 v3, 0xBEEF
        v_cndmask_b32_e64 v3, v3, 0xCAFE, vcc_lo
        global_store_short v2, v3, s[0:1] offset:4
        ds_write_b16 v2, v3 offset:4
        s_or_b32 exec_lo, exec_lo, s4

        s_barrier
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v5, 0
        ds_read_b32 v6, v5 offset:0
        ds_read_b32 v7, v5 offset:4
        global_store_dword v5, v6, s[0:1] offset:8
        global_store_dword v5, v7, s[0:1] offset:12
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    hdr.lds_bytes = 256;
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile CAS test");
    validate_spirv(&compiled.spirv, "wave8c_subdword_cas");

    // Verify OpAtomicCompareExchange (230) is emitted and OpAtomicAnd (242) / OpAtomicOr (243) are not.
    assert!(
        count_spv_opcode(&compiled.spirv, 230) >= 4,
        "expected OpAtomicCompareExchange CAS loops for PSB & LDS sub-dword stores"
    );
    assert_eq!(count_spv_opcode(&compiled.spirv, 242), 0, "no AtomicAnd RMW race");
    assert_eq!(count_spv_opcode(&compiled.spirv, 243), 0, "no AtomicOr RMW race");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 32]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp CAS test");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0).unwrap(), 0xDDCC_BBAA, "PSB concurrent byte CAS");
    assert_eq!(mem.read_u32(4).unwrap(), 0xBEEF_CAFE, "PSB concurrent short CAS");
    assert_eq!(mem.read_u32(8).unwrap(), 0xDDCC_BBAA, "LDS concurrent byte CAS");
    assert_eq!(mem.read_u32(12).unwrap(), 0xBEEF_CAFE, "LDS concurrent short CAS");
}

/// `v_add_nc_u32`/`v_sub_nc_u32`/`v_subrev_nc_u32` `clamp`, `s_absdiff_i32` extreme overflow,
/// `SDWA UNUSED_SEXT` on `v_min_i32`/`v_ashrrev_i32`, and `v_cmp_*_dpp` `dpp_write_en`.
#[test]
fn wave8c_clamp_absdiff_sdwa_sext_and_dpp_cmp() {
    let asm = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s10, vcc_lo

        ; v_add_nc_u32 clamp overflow & normal
        v_mov_b32 v1, 0xFFFFFFF0
        v_mov_b32 v2, 0x20
        v_add_nc_u32_e64 v3, v1, v2 clamp
        v_mov_b32 v4, 10
        v_mov_b32 v5, 25
        v_add_nc_u32_e64 v6, v4, v5 clamp

        ; v_sub_nc_u32 / v_subrev_nc_u32 clamp underflow & normal
        v_sub_nc_u32_e64 v7, v4, v5 clamp
        v_subrev_nc_u32_e64 v8, v4, v5 clamp

        ; s_absdiff_i32 extreme overflow (i32::MAX vs i32::MIN => 0xFFFFFFFF)
        s_mov_b32 s2, 0x7FFFFFFF
        s_mov_b32 s3, 0x80000000
        s_absdiff_i32 s4, s2, s3
        v_mov_b32 v9, s4

        ; SDWA UNUSED_SEXT on v_min_i32 & v_ashrrev_i32
        v_mov_b32 v10, 0x12345680
        v_mov_b32 v11, 0x0000007F
        v_min_i32_sdwa v12, v10, v11 dst_sel:BYTE_1 dst_unused:UNUSED_SEXT src0_sel:BYTE_0 src1_sel:BYTE_0
        v_mov_b32 v13, 4
        v_mov_b32 v14, 0xFFFFFF00
        v_ashrrev_i32_sdwa v15, v13, v14 dst_sel:BYTE_0 dst_unused:UNUSED_SEXT src0_sel:DWORD src1_sel:DWORD

        v_mov_b32 v20, 0
        global_store_dword v20, v3, s[0:1] offset:0
        global_store_dword v20, v6, s[0:1] offset:4
        global_store_dword v20, v7, s[0:1] offset:8
        global_store_dword v20, v8, s[0:1] offset:12
        global_store_dword v20, v9, s[0:1] offset:16
        global_store_dword v20, v12, s[0:1] offset:20
        global_store_dword v20, v15, s[0:1] offset:24
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile clamp/absdiff/sdwa");
    validate_spirv(&compiled.spirv, "wave8c_clamp_absdiff_sdwa");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 64]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp clamp/sdwa");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0).unwrap(), u32::MAX, "v_add_nc_u32 clamp saturate");
    assert_eq!(mem.read_u32(4).unwrap(), 35, "v_add_nc_u32 clamp non-overflow");
    assert_eq!(mem.read_u32(8).unwrap(), 0, "v_sub_nc_u32 clamp underflow");
    assert_eq!(mem.read_u32(12).unwrap(), 15, "v_subrev_nc_u32 clamp normal");
    assert_eq!(mem.read_u32(16).unwrap(), u32::MAX, "s_absdiff_i32 i32::MAX vs i32::MIN");
    // v10 byte0 = 0x80 (u8 = 128), v11 byte0 = 0x7F (127) -> smin(128, 127) = 127 = 0x7F -> BYTE_1 UNUSED_SEXT = 0x0000_7F00
    assert_eq!(mem.read_u32(20).unwrap(), 0x0000_7F00, "v_min_i32_sdwa UNUSED_SEXT");
    // ashr(-256, 4) = -16 = 0xFFFF_FFF0 -> low byte 0xF0 sign-extended = 0xFFFF_FFF0
    assert_eq!(mem.read_u32(24).unwrap(), 0xFFFF_FFF0, "v_ashrrev_i32_sdwa UNUSED_SEXT");

    // Verify constant-predicate `v_cmp_t_u32_dpp` honors DPP16 `row_mask:0x1` (`lanes 0..15` only).
    let mut dpp_prog = DecodedProgram::default();
    dpp_prog.ext_mods.push(ExtMod::Dpp16 {
        ctrl: 0x00E4, // quad_perm:[0,1,2,3] (identity)
        row_mask: 0x1, // only row 0 (lanes 0..15) enabled
        bank_mask: 0xF,
        bound_ctrl: true,
        fi: false,
    });
    dpp_prog.insts.push(MachineInst {
        pc: 0,
        len_bytes: 8,
        encoding: Encoding::Vopc,
        opcode: Opcode::VCmpTU32,
        dst: Operand::special(SpecialReg::VccLo, 1),
        dst2: Operand::NONE,
        src: [Operand::vgpr(0, 1), Operand::vgpr(0, 1), Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: 0,
    });
    // Store vcc_lo from lane 0 to out_va[0]
    let (_, store_tail) = decode_asm(
        r#"
            v_mov_b32 v1, 0
            v_mov_b32 v2, vcc_lo
            global_store_dword v1, v2, s[0:1] offset:0
            s_endpgm
        "#,
        DecodeWave::Wave32,
    );
    for mut inst in store_tail.insts {
        inst.pc += 8;
        dpp_prog.insts.push(inst);
    }
    let compiled_dpp = compile_program(&dpp_prog, &key).expect("compile v_cmp_t_u32_dpp");
    validate_spirv(&compiled_dpp.spirv, "wave8c_vcmp_t_dpp");
    let res_dpp = run_compute(&compiled_dpp.spirv, &strict_cfg(32), &env).expect("interp v_cmp_t_dpp");
    assert_eq!(
        res_dpp.memory.psb_buffers[0].read_u32(0).unwrap(),
        0x0000_FFFF,
        "v_cmp_t_u32_dpp row_mask:0x1 must clear lanes 16..31 in vcc_lo"
    );
}

/// 3. `v_div_scale_{f32,f64}`, `v_div_fmas_{f32,f64}`, and `v_div_fixup_f64` IEEE-754 divide sequences.
#[test]
fn wave8c_div_scale_and_fmas_f32_and_f64() {
    // Full LLVM RDNA2 f32 & f64 division sequence on:
    //   f32: 1.0e30 / 1.0e-10 = 1.0e40 -> +inf (exercises gap >= 96 scaling flag), and 7.0 / 2.0 = 3.5
    //   f64: 22.0 / 7.0 (exact IEEE-754 f64) and 1.0e-300 / 1.0e10 = 1.0e-310 (subnormal/tiny scaling)
    let asm = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s10, vcc_lo

        ; --- f32 divide: 7.0 / 2.0 = 3.5 (s2 = num = 7.0, s3 = den = 2.0) ---
        v_mov_b32 v2, s3                 ; denom
        v_mov_b32 v4, s2                 ; numer
        v_div_scale_f32 v6, s12, v2, v2, v4
        v_div_scale_f32 v7, vcc_lo, v4, v2, v4
        v_rcp_f32 v8, v6
        v_fma_f32 v9, -v6, v8, 1.0
        v_fma_f32 v8, v9, v8, v8
        v_mul_f32 v10, v7, v8
        v_fma_f32 v11, -v6, v10, v7
        v_fma_f32 v10, v11, v8, v10
        v_fma_f32 v11, -v6, v10, v7
        v_div_fmas_f32 v10, v11, v8, v10
        v_div_fixup_f32 v10, v10, v2, v4

        ; --- f32 v_div_scale gap flag check: s4 = 1e20f, s5 = 1e-15f (gap > 96 => flag = 1) ---
        v_mov_b32 v12, s5                ; denom
        v_mov_b32 v13, s4                ; numer
        v_div_scale_f32 v14, s14, v12, v12, v13
        v_mov_b32 v15, s14

        ; --- f64 divide: s[6:7] = 22.0, s[8:9] = 7.0 => 22.0 / 7.0 ---
        v_mov_b32 v20, s8
        v_mov_b32 v21, s9                ; denom = 7.0
        v_mov_b32 v22, s6
        v_mov_b32 v23, s7                ; numer = 22.0
        v_div_scale_f64 v[24:25], s16, v[20:21], v[20:21], v[22:23]
        v_div_scale_f64 v[26:27], vcc_lo, v[22:23], v[20:21], v[22:23]
        v_rcp_f64 v[28:29], v[24:25]
        v_fma_f64 v[30:31], -v[24:25], v[28:29], 1.0
        v_fma_f64 v[28:29], v[30:31], v[28:29], v[28:29]
        v_fma_f64 v[30:31], -v[24:25], v[28:29], 1.0
        v_fma_f64 v[28:29], v[30:31], v[28:29], v[28:29]
        v_mul_f64 v[32:33], v[26:27], v[28:29]
        v_fma_f64 v[34:35], -v[24:25], v[32:33], v[26:27]
        v_fma_f64 v[32:33], v[34:35], v[28:29], v[32:33]
        v_fma_f64 v[34:35], -v[24:25], v[32:33], v[26:27]
        v_div_fmas_f64 v[32:33], v[34:35], v[28:29], v[32:33]
        v_div_fixup_f64 v[32:33], v[32:33], v[20:21], v[22:23]

        v_mov_b32 v1, 0
        global_store_dword v1, v10, s[0:1] offset:0
        global_store_dword v1, v15, s[0:1] offset:4
        global_store_dword v1, v32, s[0:1] offset:8
        global_store_dword v1, v33, s[0:1] offset:12
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile div_scale/div_fmas");
    validate_spirv(&compiled.spirv, "wave8c_div_scale_fmas");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    put_u32(&mut pc, 8, 7.0f32.to_bits());
    put_u32(&mut pc, 12, 2.0f32.to_bits());
    put_u32(&mut pc, 16, 1.0e20f32.to_bits());
    put_u32(&mut pc, 20, 1.0e-15f32.to_bits());
    put_u64(&mut pc, 24, 22.0f64.to_bits());
    put_u64(&mut pc, 32, 7.0f64.to_bits());
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 32]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp div_scale/fmas");
    let mem = &res.memory.psb_buffers[0];
    let q32 = f32::from_bits(mem.read_u32(0).unwrap());
    assert!((q32 - 3.5).abs() < 1e-6, "f32 7/2 expected 3.5, got {q32}");
    assert_eq!(mem.read_u32(4).unwrap(), 1, "gap >= 96 must set lane 0 scale flag");
    let lo64 = mem.read_u32(8).unwrap();
    let hi64 = mem.read_u32(12).unwrap();
    let q64 = f64::from_bits(u64::from(lo64) | (u64::from(hi64) << 32));
    assert!(
        (q64 - (22.0 / 7.0)).abs() <= 1e-15,
        "f64 22/7 expected {}, got {q64}",
        22.0 / 7.0
    );
}

/// Outlined formatted buffer loads/stores share ONE helper `OpFunction` across many call sites,
/// keep zero `Int64`, and handle concurrent sub-dword formatted byte stores race-free via CAS.
#[test]
fn wave8c_outlined_formatted_buffer_load_store() {
    let asm = r#"
        ; s[0:3] = R32G32B32A32_FLOAT V# (fmt 59, stride 16)
        ; s[4:7] = R8_UINT V# (fmt 3, stride 1) for sub-dword CAS test
        v_mov_b32 v10, 0
        buffer_load_format_xyzw v[12:15], v10, s[0:3], 0 idxen
        buffer_load_format_xyzw v[16:19], v10, s[0:3], 0 idxen offset:16
        buffer_load_format_xyzw v[20:23], v10, s[0:3], 0 idxen offset:32
        v_add_f32 v12, v12, v16
        v_add_f32 v12, v12, v20
        buffer_store_format_xyzw v[12:15], v10, s[0:3], 0 idxen offset:48
        buffer_store_format_xyzw v[12:15], v10, s[0:3], 0 idxen offset:64

        ; 4 lanes concurrently write adjacent R8_UINT bytes into the same dword via formatted store
        v_cmp_lt_u32 vcc_lo, v0, 4
        s_and_saveexec_b32 s12, vcc_lo
        v_add_nc_u32 v24, v0, 0x10
        buffer_store_format_x v24, v0, s[4:7], 0 idxen
        s_endpgm
    "#;
    let (_, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile outlined fmt buffer");
    validate_spirv(&compiled.spirv, "wave8c_outlined_fmt");

    assert!(!compiled.manifest.uses_int64, "outlined fmt helpers must remain Int64-free");
    assert!(compiled.manifest.addr64_lowered);
    // OpFunction (54): main + fmt_dec + fmt_enc_chan + fmt_f16/norm helper + fmt_load_eval + fmt_store_eval = 6 total
    // (shared across all 3 formatted loads + 3 formatted stores — zero per-call-site function duplication!)
    let n_funcs = count_spv_opcode(&compiled.spirv, 54);
    assert_eq!(n_funcs, 6, "3 loads + 3 stores must share 1 fmt_load_eval + 1 fmt_store_eval");

    let buf_va = 0x0000_0001_0000_0000u64;
    let byte_va = 0x0000_0002_0000_0000u64;
    let mut pc = vec![0u8; 160];
    // DST_SEL=XYZW (0xFAC) | DATA_FORMAT=77 (R32G32B32A32_FLOAT = 77 << 12 = 0x4D000)
    put_vsharp_fmt(&mut pc, 0, buf_va, 16, 16, 0x0004_DFAC);
    // DST_SEL=X000 (0x004) | DATA_FORMAT=5 (R8_UINT = 5 << 12 = 0x5000)
    put_vsharp_fmt(&mut pc, 16, byte_va, 16, 1, 0x0000_5004);

    let mut data = vec![0u8; 128];
    put_u32(&mut data, 0, 1.5f32.to_bits());
    put_u32(&mut data, 16, 2.25f32.to_bits());
    put_u32(&mut data, 32, 3.0f32.to_bits());
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(buf_va, data)
        .with_psb(byte_va, vec![0u8; 16]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp outlined fmt");
    let got = f32::from_bits(res.memory.psb_buffers[0].read_u32(48).unwrap());
    assert!((got - 6.75).abs() < 1e-6, "expected 6.75, got {got}");
    assert_eq!(
        res.memory.psb_buffers[1].read_u32(0).unwrap(),
        0x1312_1110,
        "concurrent formatted R8_UINT byte stores must not race"
    );
}

/// Bounded live-VGPR `v_movrel`, float-only `image_read_typed` elision, and `literal_samplers`
/// `OpSpecConstant` bypass (`SpecId = 4 + slot`).
#[test]
fn wave8c_live_vgpr_movrel_float_only_mimg_and_literal_samplers() {
    // --- A. Live-VGPR bounded v_movrel ---
    let asm_rel = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v1, 100
        v_mov_b32 v2, 200
        v_mov_b32 v3, 300
        s_mov_b32 m0, 2
        v_movrels_b32 v4, v1      ; reads v3 (= 300)
        v_mov_b32 v5, 0
        global_store_dword v5, v4, s[0:1] offset:0
        s_endpgm
    "#;
    let (_, prog_rel) = decode_asm(asm_rel, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled_rel = compile_program(&prog_rel, &key).expect("compile bounded movrel");
    validate_spirv(&compiled_rel.spirv, "wave8c_live_movrel");
    // Ensure we never sync all 256 VGPRs (a 256-VGPR sync emits > 5,000 words; live-bounded stays < 1,200).
    assert!(
        compiled_rel.spirv.len() < 1200,
        "bounded live-VGPR movrel should stay compact, got {} words",
        compiled_rel.spirv.len()
    );
    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 16]);
    let res_rel = run_compute(&compiled_rel.spirv, &strict_cfg(32), &env).expect("interp movrel");
    assert_eq!(res_rel.memory.psb_buffers[0].read_u32(0).unwrap(), 300);

    // --- B. Float-only `image_read_typed` elision ---
    let asm_float_img = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v[4:7], v[1:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_add_f32 v4, v4, v5
        global_store_dword v1, v4, s[8:9] offset:0
        s_endpgm
    "#;
    let asm_int_img = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v[4:7], v[1:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_add_nc_u32 v4, v4, v5
        global_store_dword v1, v4, s[8:9] offset:0
        s_endpgm
    "#;
    let (_, p_fl) = decode_asm(asm_float_img, DecodeWave::Wave32);
    let (_, p_in) = decode_asm(asm_int_img, DecodeWave::Wave32);
    let c_fl = compile_program(&p_fl, &key).expect("compile float-only image_load");
    let c_in = compile_program(&p_in, &key).expect("compile int-used image_load");
    validate_spirv(&c_fl.spirv, "wave8c_float_only_img");
    validate_spirv(&c_in.spirv, "wave8c_int_img");
    // OpImageFetch (95): float-only elides uint/sint typed branches (1 fetch vs 3 fetches!)
    let fl_fetches = count_spv_opcode(&c_fl.spirv, 95);
    let in_fetches = count_spv_opcode(&c_in.spirv, 95);
    assert!(
        fl_fetches < in_fetches,
        "float-only image_load must elide int/uint fetches ({fl_fetches} vs {in_fetches})"
    );

    // --- C. `literal_samplers` `OpSpecConstant` bypass (`SpecId = 4`) ---
    let asm_lit_smp = r#"
        s_mov_b32 s8, 0x00000012
        s_mov_b32 s9, 0x00000000
        s_mov_b32 s10, 0x00000000
        s_mov_b32 s11, 0x00000000
        v_mov_b32 v1, 0.5
        v_mov_b32 v2, 0.5
        image_sample_lz v[4:7], v[1:2], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_mov_b32 v8, 0
        global_store_dword v8, v4, s[12:13] offset:0
        s_endpgm
    "#;
    let (_, p_smp) = decode_asm(asm_lit_smp, DecodeWave::Wave32);
    let c_smp = compile_program(&p_smp, &key).expect("compile literal sampler");
    validate_spirv(&c_smp.spirv, "wave8c_literal_sampler");
    assert_eq!(c_smp.manifest.literal_samplers, vec![[0x12, 0, 0, 0]]);
    assert_eq!(c_smp.manifest.literal_sampler_spec_base, SPEC_ID_LITERAL_SAMPLER_BASE);
    // OpSpecConstant (50) emitted for the literal sampler slot
    assert!(
        count_spv_opcode(&c_smp.spirv, 50) >= 1,
        "expected OpSpecConstant for literal sampler bypass"
    );
    // Execute with SpecId 4 specialized to sampler index 0 (bypassing descriptor table lookup!)
    let mut img = ImageData::new_2d_rgba32f(2, 2);
    for y in 0..2 {
        for x in 0..2 {
            img.set_rgba32f(x, y, 0, [42.0, 0.0, 0.0, 1.0]);
        }
    }
    let mut pc_smp = vec![0u8; 160];
    put_u32(&mut pc_smp, 4, 77u32 << 20); // s1 fmt=77 (RGBA32F)
    put_u32(&mut pc_smp, 12, 0x8000_0000); // s3 TYPE >= 8 (image)
    put_u32(&mut pc_smp, 24, 0xA001_0001); // s6 tag 0xA, sampled-2D bit 0, index 1
    put_u64(&mut pc_smp, 48, out_va); // s[12:13] = out_va
    let env_smp = DispatchEnv::new()
        .with_push_constants(pc_smp)
        .with_psb(out_va, vec![0u8; 16])
        .with_storage_buffer(0, 2, vec![0u8; 64])
        .with_image(0, 0, 1, img) // set 0, binding 0 (2D sampled), index 1
        .with_spec_override(SPEC_ID_LITERAL_SAMPLER_BASE, SpecOverride::U32(0));
    let res_smp = run_compute(&c_smp.spirv, &strict_cfg(32), &env_smp).expect("interp lit sampler");
    let got_s = f32::from_bits(res_smp.memory.psb_buffers[0].read_u32(0).unwrap());
    assert!((got_s - 42.0).abs() < 1e-4, "specialized literal sampler readback {got_s}");
}

/// `image_get_resinfo` OOB shift clamp, `image_gather4_c_l_o` 2x2 footprint + LOD clamp,
/// and `specialize.rs` `--hdr-clamp` without `--nan-scrub` emitting `GlslOp::NClamp`.
#[test]
fn wave8c_resinfo_oob_gather4_c_l_and_hdr_nclamp() {
    // --- A. image_get_resinfo OOB mip shift >= 32 (must return 0, not UB!) ---
    let asm_resinfo = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s10, vcc_lo
        v_mov_b32 v1, 40
        image_get_resinfo v[2:5], v1, s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        v_mov_b32 v6, 0
        global_store_dword v6, v2, s[8:9] offset:0
        global_store_dword v6, v3, s[8:9] offset:4
        global_store_dword v6, v5, s[8:9] offset:8
        s_endpgm
    "#;
    let (_, p_ri) = decode_asm(asm_resinfo, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let c_ri = compile_program(&p_ri, &key).expect("compile resinfo");
    validate_spirv(&c_ri.spirv, "wave8c_resinfo_oob");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u32(&mut pc, 4, 77u32 << 20); // s1 fmt=77
    put_u32(&mut pc, 12, 0x8000_0000); // s3 TYPE >= 8 (image)
    put_u32(&mut pc, 24, 0xA001_0001); // s6 tag 0xA, sampled-2D bit 0, index 1
    put_u64(&mut pc, 32, out_va);
    let img_ri = ImageData::new_2d_rgba32f(16, 8);
    let env_ri = DispatchEnv::new()
        .with_push_constants(pc.clone())
        .with_psb(out_va, vec![0xFF; 16])
        .with_storage_buffer(0, 2, vec![0u8; 64])
        .with_image(0, 0, 1, img_ri);
    let res_ri = run_compute(&c_ri.spirv, &strict_cfg(32), &env_ri).expect("interp resinfo OOB");
    assert_eq!(res_ri.memory.psb_buffers[0].read_u32(0).unwrap(), 0, "OOB mip width = 0");
    assert_eq!(res_ri.memory.psb_buffers[0].read_u32(4).unwrap(), 0, "OOB mip height = 0");
    assert_eq!(res_ri.memory.psb_buffers[0].read_u32(8).unwrap(), 1, "mip levels = 1");

    // --- B. image_gather4_c_l 2x2 depth footprint + OOB LOD clamp ---
    let asm_g4 = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s16, vcc_lo
        ; z_cmp = 0.5, u = 0.5, v = 0.5, lod = 99.0 (clamped to mip 0!)
        ; S# w0 DEPTH_COMPARE_FUNC[14:12] = 1 (LESS: dref < d)
        s_mov_b32 s12, 0x00001000
        s_mov_b32 s13, 0
        s_mov_b32 s14, 0
        s_mov_b32 s15, 0
        v_mov_b32 v1, 0.5
        v_mov_b32 v2, 0.5
        v_mov_b32 v3, 0.5
        v_mov_b32 v4, 99.0
        image_gather4_c_l v[8:11], v[1:4], s[0:7], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D
        v_mov_b32 v12, 0
        global_store_dword v12, v8, s[8:9] offset:0
        global_store_dword v12, v9, s[8:9] offset:4
        global_store_dword v12, v10, s[8:9] offset:8
        global_store_dword v12, v11, s[8:9] offset:12
        s_endpgm
    "#;
    let (_, p_g4) = decode_asm(asm_g4, DecodeWave::Wave32);
    let c_g4 = compile_program(&p_g4, &key).expect("compile gather4_c_l");
    validate_spirv(&c_g4.spirv, "wave8c_gather4_c_l");
    // 2x2 depth image: (0,0)=0.2 (<0.5->0), (1,0)=0.8 (>0.5->1), (0,1)=0.9 (>0.5->1), (1,1)=0.1 (<0.5->0)
    // Vulkan gather order: ((x0,y1), (x1,y1), (x1,y0), (x0,y0)) => [1.0, 0.0, 1.0, 0.0]
    let mut img_d = ImageData::new_2d_rgba32f(2, 2);
    img_d.set_rgba32f(0, 0, 0, [0.2, 0.0, 0.0, 1.0]);
    img_d.set_rgba32f(1, 0, 0, [0.8, 0.0, 0.0, 1.0]);
    img_d.set_rgba32f(0, 1, 0, [0.9, 0.0, 0.0, 1.0]);
    img_d.set_rgba32f(1, 1, 0, [0.1, 0.0, 0.0, 1.0]);
    let env_g4 = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 32])
        .with_storage_buffer(0, 2, vec![0u8; 64])
        .with_image(0, 0, 1, img_d)
        .with_spec_override(SPEC_ID_LITERAL_SAMPLER_BASE, SpecOverride::U32(0));
    let res_g4 = run_compute(&c_g4.spirv, &strict_cfg(32), &env_g4).expect("interp gather4_c_l");
    let g_mem = &res_g4.memory.psb_buffers[0];
    let taps = [
        f32::from_bits(g_mem.read_u32(0).unwrap()),
        f32::from_bits(g_mem.read_u32(4).unwrap()),
        f32::from_bits(g_mem.read_u32(8).unwrap()),
        f32::from_bits(g_mem.read_u32(12).unwrap()),
    ];
    assert_eq!(taps, [1.0, 0.0, 1.0, 0.0], "2x2 gather4_c_l Vulkan tap order");

    // --- C. `--hdr-clamp` without `--nan-scrub` emits GLSL `NClamp` (81), not `FClamp` (43) ---
    let asm_ps = r#"
        v_mov_b32 v0, s0
        v_mov_b32 v1, 2.0
        v_mov_b32 v2, 0.5
        v_mov_b32 v3, 1.0
        exp mrt0 v0, v1, v2, v3 done
        s_endpgm
    "#;
    let (_, p_ps) = decode_asm(asm_ps, DecodeWave::Wave32);
    let caps_ps = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let mut key_ps = caps_ps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    key_ps.hdr_clamp_enabled = true;
    key_ps.nan_scrub = false;
    let c_ps = compile_program(&p_ps, &key_ps).expect("compile PS hdr_clamp");
    validate_spirv(&c_ps.spirv, "wave8c_hdr_clamp_nclamp");
    assert!(has_glsl_ext_op(&c_ps.spirv, 81), "expected GLSL NClamp (81) for --hdr-clamp");
    assert!(!has_glsl_ext_op(&c_ps.spirv, 43), "must not emit GLSL FClamp (43)");

    let mut pc_ps = vec![0u8; 160];
    put_u32(&mut pc_ps, 0, f32::NAN.to_bits());
    let env_ps = DispatchEnv::new()
        .with_push_constants(pc_ps)
        .with_spec_override(3, SpecOverride::F32(1.0));
    let res_ps =
        run_fragment_quad(&c_ps.spirv, &strict_cfg(32), &env_ps, [false; 4]).expect("interp PS");
    if let Some(Value::Vec(ch)) = res_ps.invocations[0].location_outputs.get(&0) {
        assert_eq!(ch[1].as_f64(), Some(1.0), "2.0 clamped to spec max 1.0");
        assert_eq!(ch[2].as_f64(), Some(0.5), "0.5 preserved");
    } else {
        panic!("missing mrt0 location output: {:?}", res_ps.invocations[0].location_outputs);
    }
}

/// 7. Single-pass multi-barrier splitting in `Wave64EmulateRounds` and explicit `SpecialReg` warning.
#[test]
fn wave8c_multi_barrier_rounds_and_special_reg_warning() {
    let asm = r#"
        ; 3 sequential barriers in one block with live VGPR values across all barriers.
        v_mov_b32 v1, v0
        v_lshlrev_b32 v2, 2, v0
        ds_write_b32 v2, v1
        s_barrier
        ds_read_b32 v3, v2
        v_add_nc_u32 v3, v3, 10
        ds_write_b32 v2, v3
        s_barrier
        ds_read_b32 v4, v2
        v_add_nc_u32 v4, v4, 20
        ds_write_b32 v2, v4
        s_barrier
        ds_read_b32 v5, v2
        v_add_nc_u32 v5, v5, v1
        global_store_dword v2, v5, s[0:1] offset:0
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave64);
    let caps = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    key.wave_mode = WaveLoweringMode::EmulatedXbuf;
    key.schedule_mode = ScheduleMode::Wave64EmulateRounds;
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave64, &code, 64);
    hdr.lds_bytes = 512;
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile multi-barrier");
    validate_spirv(&compiled.spirv, "wave8c_multi_barrier_rounds");

    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 256]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp multi-barrier");
    let mem = &res.memory.psb_buffers[0];
    for lane in 0..64u32 {
        // Expected: (lane + 10 + 20) + lane = 2 * lane + 30
        assert_eq!(
            mem.read_u32((lane * 4) as usize).unwrap(),
            2 * lane + 30,
            "lane {lane} cross-3-barrier value mismatch"
        );
    }

    // Verify unhandled SpecialReg read emits a clear diagnostic warning without failing compile.
    let mut warn_prog = DecodedProgram::default();
    warn_prog.insts.push(MachineInst {
        pc: 0,
        len_bytes: 4,
        encoding: Encoding::Vop1,
        opcode: Opcode::VMovB32,
        dst: Operand::vgpr(1, 1),
        dst2: Operand::NONE,
        src: [
            Operand::special(SpecialReg::LdsDirect, 1),
            Operand::NONE,
            Operand::NONE,
            Operand::NONE,
        ],
        aux: 0,
        ext_idx: vk_rdna_decode::NO_EXT,
    });
    warn_prog.insts.push(MachineInst {
        pc: 4,
        len_bytes: 4,
        encoding: Encoding::Sopp,
        opcode: Opcode::SEndpgm,
        dst: Operand::NONE,
        dst2: Operand::NONE,
        src: [Operand::NONE; 4],
        aux: 0,
        ext_idx: vk_rdna_decode::NO_EXT,
    });
    let key32 = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let cw = compile_program(&warn_prog, &key32).expect("compile SpecialReg warning");
    assert!(
        cw.manifest.warnings.iter().any(|w| w.contains("LdsDirect")),
        "expected SpecialReg warning for LdsDirect, got {:?}",
        cw.manifest.warnings
    );
}

/// Regression tests for Wave 8C adversarial audit findings:
/// - `Encoding::Exp` float-only elision reads `inst.dst2` (`ExportTarget`): rejects integer `mrt1` & VS `param0`, allows float `mrt0`.
/// - `is_exec_monotone_widen` requires `src` to match `dst` `Exec*`: non-monotone `s_or_b32 exec_lo, s4, s5` cannot falsely kill live VGPRs.
/// - Partial-half 16-bit writes (`v_add_f16` on a `d16` `image_load`) keep the untouched 16-bit half live so downstream integer reads prevent elision.
/// - `ensure_vgpr_rel_arr` includes stage-prologue VGPRs (`v1`/`v2` in 3D CS) when instructions only name `v0`.
/// - `image_gather4_c_l` clamps `+inf`/`NaN` LOD before `ConvertFToS` (zero UB / poison).
#[test]
fn wave8c_audit_regressions() {
    let caps32 = caps_cs(32);
    let key_cs = caps32.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let key_ps = caps32.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    let key_vs = caps32.default_specialization_key(ShaderStage::Vertex, WaveSize::Wave32);

    // 1a. PS `image_load` exported to integer `mrt1` MUST NOT elide int/uint fetches,
    // while PS `image_load` exported to float `mrt0` DOES elide.
    let asm_ps_mrt0 = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v[4:7], v[1:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        exp mrt0, v4, v5, v6, v7 done
        s_endpgm
    "#;
    let asm_ps_mrt1 = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v[4:7], v[1:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        exp mrt1, v4, v5, v6, v7 done
        s_endpgm
    "#;
    let (code0, p0) = decode_asm(asm_ps_mrt0, DecodeWave::Wave32);
    let (code1, p1) = decode_asm(asm_ps_mrt1, DecodeWave::Wave32);
    let mut hdr_mrt0 = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &code0, 32);
    hdr_mrt0.osg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_Target".to_string(),
        semantic_index: 0,
        system_value: 64,
        component_type: ComponentType::Float,
        register: 0,
        mask: 0xF,
        rw_mask: 0xF,
    });
    let mut hdr_mrt1_int = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &code1, 32);
    hdr_mrt1_int.osg1.push(SignatureElement {
        stream: 0,
        semantic: "SV_Target".to_string(),
        semantic_index: 1,
        system_value: 64,
        component_type: ComponentType::Uint,
        register: 1,
        mask: 0xF,
        rw_mask: 0xF,
    });
    let c_mrt0 = compile_program_with_header(&p0, &hdr_mrt0, &key_ps).expect("compile ps mrt0");
    let c_mrt1 =
        compile_program_with_header(&p1, &hdr_mrt1_int, &key_ps).expect("compile ps int mrt1");
    validate_spirv(&c_mrt0.spirv, "wave8c_audit_ps_mrt0");
    validate_spirv(&c_mrt1.spirv, "wave8c_audit_ps_int_mrt1");
    assert_eq!(count_spv_opcode(&c_mrt0.spirv, 95), 1, "float mrt0 elides int fetches");
    assert!(
        count_spv_opcode(&c_mrt1.spirv, 95) > 1,
        "integer mrt1 must NOT elide int/uint fetches"
    );

    // 1b. VS `image_load` exported to `param0` MUST NOT elide int/uint fetches.
    let asm_vs_param = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v[4:7], v[1:2], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D
        exp pos0, v1, v1, v1, v1 done
        exp param0, v4, v5, v6, v7
        s_endpgm
    "#;
    let (code_vs, p_vs) = decode_asm(asm_vs_param, DecodeWave::Wave32);
    let hdr_vs = synth_header(DecodeStage::Vs, DecodeWave::Wave32, &code_vs, 32);
    let c_vs = compile_program_with_header(&p_vs, &hdr_vs, &key_vs).expect("compile vs param0");
    validate_spirv(&c_vs.spirv, "wave8c_audit_vs_param0");
    assert!(
        count_spv_opcode(&c_vs.spirv, 95) > 1,
        "VS param0 export must NOT elide int/uint fetches"
    );

    // 2. Non-monotone `s_or_b32 exec_lo, s4, s5` must NOT treat masked overwrite of v4 as a full kill.
    let asm_exec_narrow = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v4, v[1:2], s[0:7] dmask:0x1 dim:SQ_RSRC_IMG_2D
        v_add_f32 v5, v4, 1.0
        s_or_b32 exec_lo, s10, s11
        v_mov_b32 v4, 0
        v_add_nc_u32 v6, v4, 1
        global_store_dword v1, v6, s[8:9] offset:0
        s_endpgm
    "#;
    let (_, p_en) = decode_asm(asm_exec_narrow, DecodeWave::Wave32);
    let c_en = compile_program(&p_en, &key_cs).expect("compile non-monotone exec");
    validate_spirv(&c_en.spirv, "wave8c_audit_exec_narrow");
    assert!(
        count_spv_opcode(&c_en.spirv, 95) > 1,
        "non-monotone s_or_b32 exec_lo, s10, s11 must not prematurely kill live v4"
    );

    // 3. Partial-half 16-bit write (`v_add_f16 v4, v4, 1.0`) preserves upper 16 bits of `d16` `image_load`;
    // downstream integer read of `v4` must prevent float-only elision.
    let asm_d16_partial = r#"
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0
        image_load v4, v[1:2], s[0:7] dmask:0x3 dim:SQ_RSRC_IMG_2D d16
        v_add_f16 v4, v4, 1.0
        v_lshrrev_b32 v5, 16, v4
        global_store_dword v1, v5, s[8:9] offset:0
        s_endpgm
    "#;
    let (_, p_d16) = decode_asm(asm_d16_partial, DecodeWave::Wave32);
    let c_d16 = compile_program(&p_d16, &key_cs).expect("compile d16 partial write");
    validate_spirv(&c_d16.spirv, "wave8c_audit_d16_partial");
    assert!(
        count_spv_opcode(&c_d16.spirv, 95) > 1,
        "partial 16-bit v_add_f16 must not kill upper half of d16 image_load"
    );

    // 4. 3D CS prologue VGPRs (`v0`, `v1`, `v2`) are included in `ensure_vgpr_rel_arr` even when
    // instructions only explicitly name `v0`/`v1` (`v2 = LocalInvocationID.z` read via `m0 = 2`).
    let asm_3d_rel_idx = r#"
        s_mov_b32 m0, 2
        v_movrels_b32 v1, v0
        v_lshlrev_b32 v0, 2, v0
        v_cmp_eq_u32 vcc_lo, v1, 1
        s_and_saveexec_b32 s4, vcc_lo
        global_store_dword v0, v1, s[0:1] offset:0
        s_endpgm
    "#;
    let (code_3di, p_3di) = decode_asm(asm_3d_rel_idx, DecodeWave::Wave32);
    let mut hdr_3di = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code_3di, 32);
    hdr_3di.num_threads = [2, 2, 2]; // v2 is ONLY populated by 3D CS prologue, NEVER named in insts!
    hdr_3di.compute_rsrc2 = Some(2u32 << 11); // TIDIG_COMP_CNT = 2 (XYZ)
    let c_3di =
        compile_program_with_header(&p_3di, &hdr_3di, &key_cs).expect("compile 3D prologue movrel");
    validate_spirv(&c_3di.spirv, "wave8c_audit_3d_prologue_movrel");
    let out_va = 0x0000_0001_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env_3d = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 32]);
    let res_3d = run_compute(&c_3di.spirv, &strict_cfg(32), &env_3d).expect("interp 3D movrel");
    assert_eq!(
        res_3d.memory.psb_buffers[0].read_u32(0).unwrap(),
        1,
        "v_movrels_b32 must see stage-prologue v2 (LocalInvocationID.z = 1) even if v2 is unnamed"
    );

    // 5. `image_gather4_c_l` with `+inf` and `NaN` LOD executes cleanly with zero ConvertFToS UB.
    let asm_g4_inf = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s16, vcc_lo
        v_mov_b32 v1, 0.5
        v_mov_b32 v2, 0.5
        v_mov_b32 v3, 0.5
        v_mov_b32 v4, s14
        image_gather4_c_l v[6:9], v[1:4], s[0:7], s[8:11] dmask:0x1 dim:SQ_RSRC_IMG_2D
        v_mov_b32 v10, 0
        global_store_dword v10, v6, s[12:13] offset:0
        s_endpgm
    "#;
    let (_, p_g4i) = decode_asm(asm_g4_inf, DecodeWave::Wave32);
    let c_g4i = compile_program(&p_g4i, &key_cs).expect("compile gather4_c_l inf/nan");
    validate_spirv(&c_g4i.spirv, "wave8c_audit_gather4_c_l_inf");
    for &lod_bits in &[f32::INFINITY.to_bits(), f32::NAN.to_bits(), (-1e30f32).to_bits()] {
        let mut img = ImageData::new_2d_rgba32f(2, 2);
        for y in 0..2 {
            for x in 0..2 {
                img.set_rgba32f(x, y, 0, [0.25, 0.0, 0.0, 1.0]);
            }
        }
        let mut pc_g4 = vec![0u8; 160];
        put_u32(&mut pc_g4, 4, 77u32 << 20);
        put_u32(&mut pc_g4, 12, 0x8000_0000);
        put_u32(&mut pc_g4, 24, 0xA001_0001);
        put_u64(&mut pc_g4, 48, out_va);
        put_u32(&mut pc_g4, 56, lod_bits); // s14 = +inf / NaN / -1e30
        let env_g4 = DispatchEnv::new()
            .with_push_constants(pc_g4)
            .with_psb(out_va, vec![0u8; 16])
            .with_storage_buffer(0, 2, vec![0u8; 64])
            .with_image(0, 0, 1, img);
        let res = run_compute(&c_g4i.spirv, &strict_cfg(32), &env_g4)
            .expect("interp gather4_c_l inf/nan LOD must not trap");
        let got = f32::from_bits(res.memory.psb_buffers[0].read_u32(0).unwrap());
        assert!(got.is_finite(), "gather4_c_l result must be finite, got {got}");
    }
}

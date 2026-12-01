//! M3 parity unit & semantic execution tests covering every newly supported RDNA2 opcode family:
//! - `OpCapability MinLod` emission for `image_sample_*_cl`
//! - `v_mbcnt_lo_u32_b32` & `v_mbcnt_hi_u32_b32` (Wave32 & Wave64)
//! - Extended SALU (`s_andn2_wrexec_*`, `s_absdiff_i32`, `s_bcnt0_i32_b64`, `s_flbit_i32_b64/i64`,
//!   `s_bfm_b64`, `s_bfe_u64/i64`, `s_quadmask_*`, `s_bitreplicate_b64_b32`, `s_pack_lh_b32_b16`,
//!   `s_mul_hi_u32/i32`)
//! - VOPC/VOPCX (`f16`, `f64`, `i64`, `u64`, `i32`/`u32` `f`/`t`)
//! - F16 / 16-bit / VOP3P packed ops & conversions (`v_pk_fma_f16`, `v_pk_mul_lo_u16`,
//!   `v_pk_lshlrev_b16`, `v_pk_ashrrev_i16`, `v_pack_b32_f16`, `v_med3_f16`, `v_fract_f16`,
//!   `v_mad_u32_u16`, `v_mad_i32_i16`, `v_cvt_pk_u8_f32`, `v_cvt_pk_u16_u32`, `v_sat_pk_u8_i16`)
//! - Extended VALU (`v_bfm_b32`, `v_xnor_b32`, `v_ffbh_i32`, `v_mul_hi_*`, `v_lerp_u8`,
//!   `v_cvt_off_f32_i4`, `v_div_fixup_f32`, `v_permlane16_b32`, `v_movrel*`, `v_swaprel_b32`)
//! - F64 VALU (`v_add_f64`, `v_cvt_f32_f64` high-word literals, `v_trunc_f64`, `v_rcp_f64`,
//!   `v_frexp_mant_f64`, `v_frexp_exp_i32_f64`)
//! - DS/LDS (`ds_append`, `ds_consume`, `ds_read/write_addtid_b32`, sub-dword & D16,
//!   `ds_read2st64_b32`, `ds_cmpst_rtn_f32`, `ds_wrxchg2_rtn_b32`) & VMEM sub-dword / D16 / CAS / x2.
//!
//! Hand-written clean-room shaders only — zero game data anywhere.

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{ShaderStage as DecodeStage, WaveSize as DecodeWave};
use vk_shader_compiler::{compile_program, compile_program_with_header};
use vk_spv_interp::{DispatchEnv, InterpConfig, run_compute};
use vk_spv_ir::{ShaderStage, StageSubgroupGuarantee, TargetCaps, WaveSize};

fn strict_cfg(sg: u32) -> InterpConfig {
    InterpConfig {
        subgroup_size: sg,
        check_workgroup_races: true,
        trap_on_poison_store: true,
        fuel_limit: 2_000_000,
        ..Default::default()
    }
}

/// Verifies `image_sample_d_cl` emits `OpCapability MinLod` (42) and validates cleanly under
/// both Vulkan 1.2 and Vulkan 1.3 `spirv-val`.
#[test]
fn m3_minlod_capability_emitted_for_image_sample_cl() {
    let asm = r#"
        v_mov_b32 v0, 0.125
        v_mov_b32 v1, 0.0
        v_mov_b32 v2, 0.0
        v_mov_b32 v3, 0.125
        v_mov_b32 v4, 0.5
        v_mov_b32 v5, 0.5
        v_mov_b32 v6, 1.0
        image_sample_d_cl v[10:13], v[0:6], s[0:7], s[8:11] dmask:0xf dim:SQ_RSRC_IMG_2D
        s_waitcnt vmcnt(0)
        global_store_dword v0, v10, s[12:13]
        s_endpgm
    "#;
    let (_code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&prog, &key).expect("compile image_sample_d_cl");
    validate_spirv(&compiled.spirv, "m3_minlod_capability");
    // Verify `OpCapability MinLod` (opcode 17, word_count 2 => 0x0002_0011, capability 42) exists.
    let has_minlod = compiled
        .spirv
        .windows(2)
        .any(|w| w[0] == ((2u32 << 16) | 17u32) && w[1] == 42u32);
    assert!(has_minlod, "expected OpCapability MinLod (42) in SPIR-V binary");
}

/// Verifies `v_mbcnt_lo_u32_b32` and `v_mbcnt_hi_u32_b32` bit-exact semantics in Wave64
/// (lanes 0..31 count in lo and 0 in hi; lanes 32..63 count all lo bits + prefix in hi).
#[test]
fn m3_interp_mbcnt_lo_hi_wave64() {
    let asm = r#"
        v_mbcnt_lo_u32_b32 v1, 0x55555555, 0
        v_mbcnt_hi_u32_b32 v2, 0x55555555, v1
        v_lshlrev_b32 v3, 2, v0
        global_store_dword v3, v2, s[0:1]
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave64);
    let caps = caps_cs(64);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave64, &code, 64);
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_mbcnt_w64");

    let out_bda = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_bda);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_bda, vec![0u8; 64 * 4]);

    let res = run_compute(&compiled.spirv, &strict_cfg(64), &env).expect("run");
    let mem = &res.memory.psb_buffers[0];
    for lane in 0u32..64 {
        let got = mem.read_u32((lane as usize) * 4).unwrap();
        let expected = lane.div_ceil(2);
        assert_eq!(got, expected, "lane {lane}: mbcnt_lo+hi mismatch");
    }
}

/// Verifies extended SALU ops (`s_absdiff_i32`, `s_bcnt0_i32_b64`, `s_flbit_i32_b64`,
/// `s_flbit_i32_i64`, `s_bfm_b64`, `s_bfe_u64`, `s_quadmask_b32`, `s_bitreplicate_b64_b32`,
/// `s_pack_lh_b32_b16`, `s_mul_hi_u32`, `s_mul_hi_i32`, and `s_andn2_wrexec_b32`) via `vk-spv-interp`.
#[test]
fn m3_interp_salu_extended_ops() {
    let asm = r#"
        s_mov_b32 s4, -5
        s_absdiff_i32 s5, s4, 7

        s_mov_b32 s6, 0xF
        s_mov_b32 s7, 0
        s_bcnt0_i32_b64 s8, s[6:7]

        s_mov_b32 s6, 8
        s_mov_b32 s7, 0
        s_flbit_i32_b64 s9, s[6:7]

        s_mov_b32 s6, -8
        s_mov_b32 s7, -1
        s_flbit_i32_i64 s10, s[6:7]

        s_bfm_b64 s[12:13], 4, 30
        s_bfe_u64 s[14:15], s[12:13], 0x0004001E

        s_mov_b32 s16, 0x10000021
        s_quadmask_b32 s17, s16

        s_mov_b32 s18, 0x00010005
        s_bitreplicate_b64_b32 s[20:21], s18

        s_mov_b32 s22, 0xAAAA1234
        s_mov_b32 s23, 0x5678BBBB
        s_pack_lh_b32_b16 s24, s22, s23

        s_mov_b32 s25, 0x80000000
        s_mul_hi_u32 s26, s25, 4
        s_mov_b32 s27, -2
        s_mul_hi_i32 s28, s27, 3

        s_mov_b32 exec_lo, 1
        s_andn2_wrexec_b32 s29, 7
        s_mov_b32 exec_lo, 1

        v_mov_b32 v1, s5
        v_mov_b32 v2, s8
        v_mov_b32 v3, s9
        v_mov_b32 v4, s10
        v_mov_b32 v5, s12
        v_mov_b32 v6, s13
        v_mov_b32 v7, s14
        v_mov_b32 v8, s17
        v_mov_b32 v9, s20
        v_mov_b32 v10, s21
        v_mov_b32 v11, s24
        v_mov_b32 v12, s26
        v_mov_b32 v13, s28
        v_mov_b32 v14, s29
        v_mov_b32 v20, 0
        global_store_dwordx4 v20, v[1:4], s[0:1] offset:0
        global_store_dwordx4 v20, v[5:8], s[0:1] offset:16
        global_store_dwordx4 v20, v[9:12], s[0:1] offset:32
        global_store_dwordx2 v20, v[13:14], s[0:1] offset:48
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_salu_ext");

    let out_bda = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_bda);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_bda, vec![0u8; 64]);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run");
    let mem = &res.memory.psb_buffers[0];
    let got: Vec<u32> = (0..14).map(|i| mem.read_u32(i * 4).unwrap()).collect();
    assert_eq!(
        got,
        vec![
            12,          // s_absdiff_i32(-5, 7)
            60,          // s_bcnt0_i32_b64(0xF)
            60,          // s_flbit_i32_b64(8)
            61,          // s_flbit_i32_i64(-8): ~(-8)=7 -> MSB bit 2 -> 63-2 = 61 leading 1s
            0xC000_0000, // s_bfm_b64(4, 30) lo
            0x0000_0003, // s_bfm_b64(4, 30) hi
            0xF,         // s_bfe_u64 lo
            0x83,        // s_quadmask_b32(0x10000021)
            0x0000_0033, // s_bitreplicate_b64_b32 lo
            0x0000_0003, // s_bitreplicate_b64_b32 hi
            0x5678_1234, // s_pack_lh_b32_b16
            2,           // s_mul_hi_u32(0x80000000, 4)
            u32::MAX,    // s_mul_hi_i32(-2, 3) == -1
            6,           // s_andn2_wrexec_b32(7, exec=1) == 6
        ]
    );
}

/// Verifies extended VALU ops (`v_bfm_b32`, `v_xnor_b32`, `v_mul_hi_u32/i32`, `v_lerp_u8`,
/// `v_cvt_off_f32_i4`, `v_div_fixup_f32`, `v_movrels_b32`, `v_swaprel_b32`, `v_sat_pk_u8_i16`,
/// `v_mad_u32_u16`, `v_pk_mul_lo_u16`) via `vk-spv-interp`.
#[test]
fn m3_interp_valu_packed_and_rel_vgpr_ops() {
    let asm = r#"
        v_bfm_b32 v1, 4, 8
        v_mov_b32 v2, 0xF0F00000
        v_mov_b32 v3, 0xFFFF0000
        v_xnor_b32_e32 v2, v2, v3
        v_mov_b32 v3, 0x80000000
        v_mul_hi_u32 v3, v3, 6
        v_mov_b32 v4, -4
        v_mul_hi_i32 v4, v4, 5
        v_mov_b32 v5, 0x00040301
        v_mov_b32 v6, 0x00060402
        v_mov_b32 v7, 0x00010100
        v_lerp_u8 v5, v5, v6, v7
        v_cvt_off_f32_i4_e32 v6, 0xC
        v_mov_b32 v7, -2.0
        v_div_fixup_f32 v7, 1.0, 0.0, v7
        v_mov_b32 v8, 0xABCD0000
        v_mov_b32 v9, 0x012CFFFB
        v_sat_pk_u8_i16_e32 v8, v9
        v_mov_b32 v9, 0x00030004
        v_mov_b32 v10, 0x00050006
        v_pk_mul_lo_u16 v9, v9, v10
        v_mad_u32_u16 v10, 3, 7, 100
        v_mov_b32 v20, 0x11
        v_mov_b32 v21, 0x22
        s_mov_b32 m0, 1
        v_movrels_b32 v11, v20
        v_swaprel_b32 v20, v20

        v_cmpx_eq_u32_e32 0, v0
        v_mov_b32 v30, 0
        global_store_dwordx4 v30, v[1:4], s[0:1] offset:0
        global_store_dwordx4 v30, v[5:8], s[0:1] offset:16
        global_store_dwordx4 v30, v[9:12], s[0:1] offset:32
        global_store_dword v30, v20, s[0:1] offset:48
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_valu_ext");

    let out_bda = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_bda);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_bda, vec![0u8; 64]);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run");
    let mem = &res.memory.psb_buffers[0];
    let rd = |idx: usize| mem.read_u32(idx * 4).unwrap();
    assert_eq!(rd(0), 0x0F00);
    assert_eq!(rd(1), 0xF0F0_FFFF);
    assert_eq!(rd(2), 3);
    assert_eq!(rd(3), u32::MAX);
    assert_eq!(rd(4), 0x0005_0401);
    assert_eq!(rd(5), (-0.25f32).to_bits());
    assert_eq!(rd(6), f32::NEG_INFINITY.to_bits());
    assert_eq!(rd(7), 0xABCD_FF00);
    assert_eq!(rd(8), 0x000F_0018);
    assert_eq!(rd(9), 121);
    assert_eq!(rd(10), 0x22);
    assert_eq!(rd(12), 0x22);
}

/// Verifies F16/F64/I64/U64 VOPC/VOPCX, F64 VALU (high-word literals + frexp), VOP3P `v_pk_fma_f16`,
/// DS (`ds_append`, `ds_read/write_addtid_b32`, `ds_write_b8`, `ds_read_u8_d16`, `ds_cmpst_rtn_f32`),
/// and VMEM (`buffer_load_short_d16_hi`, `buffer_store_byte`, `buffer_atomic_fcmpswap`,
/// `global_atomic_cmpswap`, `global_atomic_or_x2`) all validate cleanly under Vulkan 1.2 & 1.3.
#[test]
fn m3_compile_and_validate_f16_f64_vopc_ds_and_vmem_families() {
    let asm = r#"
        v_add_f64 v[4:5], 1.0, 0xbff80000
        v_cvt_f32_f64 v6, v[4:5]
        v_trunc_f64 v[4:5], v[4:5]
        v_rcp_f64 v[4:5], 0x40300000
        v_frexp_mant_f64 v[4:5], 0x40180000
        v_frexp_exp_i32_f64 v7, 0x40180000
        v_cmp_lt_f64 vcc_lo, v[4:5], 1.0
        v_cmp_eq_u64 vcc_lo, v[4:5], v[4:5]
        v_cmp_nlg_f16 vcc_lo, v6, v7
        v_cmp_f_u32 vcc_lo, v6, v7
        v_cmpx_t_i64 v[4:5], v[4:5]

        v_pk_fma_f16 v8, v6, v7, v6
        v_pk_lshlrev_b16 v8, v6, v8
        v_pk_ashrrev_i16 v8, v6, v8
        v_pack_b32_f16 v8, v6, v7
        v_med3_f16 v8, v6, v7, v8
        v_fract_f16 v8, v8
        v_cvt_pk_u8_f32 v8, v6, 1, v8
        v_cvt_pk_u16_u32 v8, v6, v7
        v_permlane16_b32 v8, v8, s4, s5 op_sel:[1, 0]

        ds_nop
        ds_append v9 offset:0
        ds_consume v9 offset:0
        s_mov_b32 m0, 0x0040
        ds_write_addtid_b32 v8 offset:0
        ds_read_addtid_b32 v10 offset:0
        v_mov_b32 v11, 0x100
        ds_write_b8 v11, v8 offset:1
        ds_read_u8_d16 v10, v11 offset:1
        ds_write2st64_b32 v11, v8, v10 offset0:0 offset1:1
        ds_read2st64_b32 v[12:13], v11 offset0:0 offset1:1
        ds_cmpst_rtn_f32 v14, v11, v8, v10
        ds_wrxchg2_rtn_b32 v[12:13], v11, v8, v10 offset0:0 offset1:1

        buffer_load_short_d16_hi v15, v11, s[0:3], 0 offen
        buffer_store_byte v15, v11, s[0:3], 0 offen
        buffer_atomic_fcmpswap v[12:13], v11, s[0:3], 0 offen glc
        buffer_atomic_xor_x2 v[12:13], v11, s[0:3], 0 offen glc
        global_atomic_cmpswap v14, v11, v[12:13], s[4:5] glc
        global_atomic_or_x2 v11, v[12:13], s[4:5]
        global_store_short v11, v14, s[4:5] offset:3
        global_load_sbyte_d16_hi v15, v11, s[4:5] offset:4
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    hdr.lds_bytes = 4096;
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_all_families_combined");
}

/// Verifies `ds_append`, `ds_write_b8` + `ds_read_u8_d16`, `ds_cmpst_rtn_f32` (`-0.0 == +0.0`),
/// `global_atomic_cmpswap`, and unaligned `global_store_short` (byte offset 3 crossing dwords!)
/// bit-exact execution in `vk-spv-interp` with `check_workgroup_races: true`!
#[test]
fn m3_interp_ds_and_vmem_subdword_and_atomics() {
    let asm = r#"
        v_mov_b32 v1, 0
        v_cmpx_eq_u32_e32 0, v0
        ds_write_b32 v1, v1
        s_mov_b32 exec_lo, 0x0F
        s_barrier
        ds_append v2 offset:0
        s_mov_b32 exec_lo, -1
        s_barrier
        ds_read_b32 v3, v1

        v_cmpx_eq_u32_e32 0, v0
        v_mov_b32 v4, 0x40
        v_mov_b32 v5, 0
        ds_write_b32 v4, v5
        v_mov_b32 v6, 0xAB
        ds_write_b8 v4, v6 offset:1
        v_mov_b32 v7, 0xCAFE0000
        ds_read_u8_d16 v7, v4 offset:1

        v_mov_b32 v8, 0x80
        ds_write_b32 v8, v5
        v_mov_b32 v9, 0x80000000
        v_mov_b32 v10, 1.0
        ds_cmpst_rtn_f32 v11, v8, v9, v10
        ds_read_b32 v12, v8

        v_mov_b32 v13, 0x77
        v_mov_b32 v14, 9
        v_mov_b32 v15, 32
        global_atomic_cmpswap v16, v15, v[13:14], s[0:1] glc

        v_mov_b32 v17, 0xBEEF
        v_mov_b32 v18, 36
        global_store_short v18, v17, s[0:1] offset:3

        v_mov_b32 v20, 0
        global_store_dword v20, v2, s[0:1] offset:0
        global_store_dword v20, v3, s[0:1] offset:4
        global_store_dword v20, v7, s[0:1] offset:8
        global_store_dword v20, v11, s[0:1] offset:12
        global_store_dword v20, v12, s[0:1] offset:16
        global_store_dword v20, v16, s[0:1] offset:20
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    hdr.lds_bytes = 4096;
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_interp_ds_vmem");

    let out_bda = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_bda);
    let mut psb_init = vec![0u8; 64];
    put_u32(&mut psb_init, 32, 9);
    put_u32(&mut psb_init, 36, 0x4433_2211);
    put_u32(&mut psb_init, 40, 0x8877_6655);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_bda, psb_init);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run");
    let mem = &res.memory.psb_buffers[0];
    let rd = |off: usize| mem.read_u32(off).unwrap();
    assert_eq!(rd(0), 0, "ds_append old value");
    assert_eq!(rd(4), 4, "ds_append incremented by 4 active lanes");
    assert_eq!(rd(8), 0xCAFE_00AB, "ds_write_b8 + ds_read_u8_d16");
    assert_eq!(rd(12), 0, "ds_cmpst_rtn_f32 returned old +0.0");
    assert_eq!(rd(16), 1.0f32.to_bits(), "ds_cmpst_rtn_f32 swapped +0.0==(-0.0) to 1.0");
    assert_eq!(rd(20), 9, "global_atomic_cmpswap returned old 9");
    assert_eq!(rd(32), 0x77, "global_atomic_cmpswap wrote 0x77");
    assert_eq!(rd(36), 0xEF33_2211, "unaligned global_store_short low byte in dword 9");
    assert_eq!(rd(40), 0x8877_66BE, "unaligned global_store_short high byte in dword 10");
}

/// Regression tests for RDNA2 ISA audit edge cases:
/// - `v_add_nc_u16_e64` / `v_sub_nc_u16_e64` with `clamp` (unsigned saturation)
/// - `v_fmac_f16_e64` with `op_sel[3]=1` (high-half accumulator read & write)
/// - `v_add_f16_dpp` / `v_cvt_f16_u16_dpp` (`quad_perm:[1,0,3,2]` DPP16 on `src[0]`)
/// - `v_cvt_i32_f64` / `v_cvt_u32_f64` NaN->0 & saturation (`±Inf`, negative inputs)
/// - `DX10_CLAMP=1` NaN->`+0.0` before `FClamp` on `f16`, `pk_f16`, and `v_cvt_{u16,i16}_f16`
/// - `v_movreld_b32` / `v_movrels_b32` wraparound OOB (`base=4, M0=0xFFFF_FFFC`: write dropped,
///   read returns `v0` per AMD RDNA2 ISA §3.6.1)
#[test]
fn m3_interp_isa_audit_alu_and_rel_vgpr_edge_cases() {
    let asm = r#"
        // Save lane ID in v25 so we can safely test v0 protection under v_movreld_b32 wraparound.
        v_mov_b32 v25, v0

        // 1. v_add_nc_u16 / v_sub_nc_u16 clamp saturation (preserving upper 16 bits)
        v_mov_b32 v1, 0xAAAAFFF0
        v_mov_b32 v2, 0x00000020
        v_add_nc_u16_e64 v1, v1, v2 clamp
        v_mov_b32 v3, 0xBBBB0005
        v_mov_b32 v4, 0x00000010
        v_sub_nc_u16_e64 v3, v3, v4 clamp

        // 2. v_fmac_f16_e64 with op_sel[3]=1 (VOP3 bit 14): lo=1.0(0x3C00), hi=2.0(0x4000)
        //    3.0(0x4200) * 2.0(0x4000) + hi(2.0) = 8.0(0x4800); lo stays 0x3C00.
        v_mov_b32 v5, 0x40003C00
        v_mov_b32 v6, 0x00004200
        v_mov_b32 v7, 0x00004000
        .long 0xd5364005, 0x02020f06

        // 3. DX10_CLAMP=1 NaN->+0.0 on f16, pk_f16, f64, and v_cvt_{u16,i16}_f16
        //    v8 = (lo=qNaN 0x7E00, hi=2.0 0x4000); v9 = (lo=0.0, hi=1.0 0x3C00)
        //    -> pk_add clamp = (clamp(qNaN)=+0.0, clamp(3.0)=1.0) = 0x3C00_0000.
        v_mov_b32 v8, 0x40007E00
        v_mov_b32 v9, 0x3C000000
        v_add_f16_e64 v10, v8, 0 clamp
        v_pk_add_f16 v11, v8, v9 op_sel_hi:[1,1] clamp
        v_mov_b32 v12, 0xCAFE1234
        v_cvt_u16_f16_e32 v12, v8
        v_mov_b32 v13, 0xBEEF5678
        v_cvt_i16_f16_e32 v13, v8

        // 4. f64 conversions on RDNA2 high-word literals (qNaN=0x7FF80000, +Inf=0x7FF00000, -Inf=0xFFF00000)
        //    (avoids PackDouble2x32/UnpackDouble2x32 which vk-spv-interp does not emulate yet)
        v_cvt_i32_f64 v16, 0x7FF80000
        v_cvt_u32_f64 v17, 0x7FF80000
        v_cvt_i32_f64 v20, 0x7FF00000
        v_cvt_u32_f64 v21, 0x7FF00000
        v_cvt_i32_f64 v24, 0xFFF00000
        v_cvt_u32_f64 v19, 0xBFF00000

        // 5. v_add_f16_dpp & v_cvt_f16_u16_dpp (quad_perm:[1,0,3,2] swaps lane 0 <-> lane 1)
        //    Lane 0 has 1.0f16 (0x3C00) / u16 10; Lane 1 has 2.0f16 (0x4000) / u16 20.
        //    After quad_perm:[1,0,3,2]: lane 0 reads lane 1's src0 ->
        //      v_add_f16_dpp: 2.0 + 1.0 = 3.0f16 (0x4200)
        //      v_cvt_f16_u16_dpp: f16(20) = 20.0f16 (0x4D00)
        v_cmp_eq_u32_e32 vcc_lo, 0, v25
        v_mov_b32 v28, 0x00003C00
        v_cndmask_b32_e32 v26, 0x4000, v28, vcc_lo
        v_mov_b32 v29, 10
        v_cndmask_b32_e32 v27, 20, v29, vcc_lo
        v_add_f16_dpp v28, v26, v28 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_cvt_f16_u16_dpp v29, v27 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf

        // 6. v_movreld_b32 / v_movrels_b32 with base=4, M0=0xFFFF_FFFC (must NOT wrap to v0!)
        v_mov_b32 v0, 0x12345678
        s_mov_b32 m0, 0xFFFFFFFC
        v_movreld_b32 v4, 0xDEADBEEF
        v_movrels_b32 v30, v4

        v_cmpx_eq_u32_e32 0, v25
        v_mov_b32 v31, 0
        global_store_dword v31, v1, s[0:1] offset:0
        global_store_dword v31, v3, s[0:1] offset:4
        global_store_dword v31, v5, s[0:1] offset:8
        global_store_dword v31, v10, s[0:1] offset:12
        global_store_dword v31, v11, s[0:1] offset:16
        global_store_dword v31, v12, s[0:1] offset:20
        global_store_dword v31, v13, s[0:1] offset:24
        global_store_dword v31, v16, s[0:1] offset:28
        global_store_dword v31, v17, s[0:1] offset:32
        global_store_dword v31, v19, s[0:1] offset:36
        global_store_dword v31, v20, s[0:1] offset:40
        global_store_dword v31, v21, s[0:1] offset:44
        global_store_dword v31, v24, s[0:1] offset:52
        global_store_dword v31, v28, s[0:1] offset:56
        global_store_dword v31, v29, s[0:1] offset:60
        global_store_dword v31, v0, s[0:1] offset:64
        global_store_dword v31, v30, s[0:1] offset:68
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_isa_audit_alu_rel");

    let out_bda = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_bda);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_bda, vec![0u8; 96]);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run");
    let mem = &res.memory.psb_buffers[0];
    let rd = |off: usize| mem.read_u32(off).unwrap();
    assert_eq!(rd(0), 0xAAAA_FFFF, "v_add_nc_u16 clamp saturates to 0xFFFF");
    assert_eq!(rd(4), 0xBBBB_0000, "v_sub_nc_u16 clamp saturates to 0x0000");
    assert_eq!(rd(8), 0x4800_3C00, "v_fmac_f16 op_sel[3]=1 reads & writes hi half");
    assert_eq!(rd(12) & 0xFFFF, 0x0000, "v_add_f16 clamp(NaN) == +0.0");
    assert_eq!(rd(16), 0x3C00_0000, "v_pk_add_f16 clamp((qNaN, 3.0)) == (+0.0, 1.0)");
    assert_eq!(rd(20), 0xCAFE_0000, "v_cvt_u16_f16(NaN) == 0 preserving hi");
    assert_eq!(rd(24), 0xBEEF_0000, "v_cvt_i16_f16(NaN) == 0 preserving hi");
    assert_eq!(rd(28), 0, "v_cvt_i32_f64(NaN) == 0");
    assert_eq!(rd(32), 0, "v_cvt_u32_f64(NaN) == 0");
    assert_eq!(rd(36), 0, "v_cvt_u32_f64(-1.0) == 0");
    assert_eq!(rd(40), i32::MAX as u32, "v_cvt_i32_f64(+Inf) == i32::MAX");
    assert_eq!(rd(44), u32::MAX, "v_cvt_u32_f64(+Inf) == u32::MAX");
    assert_eq!(rd(52), i32::MIN as u32, "v_cvt_i32_f64(-Inf) == i32::MIN");
    assert_eq!(rd(56) & 0xFFFF, 0x4200, "v_add_f16_dpp quad_perm 2.0+1.0 == 3.0");
    assert_eq!(rd(60) & 0xFFFF, 0x4D00, "v_cvt_f16_u16_dpp quad_perm f16(20) == 20.0");
    assert_eq!(rd(64), 0x1234_5678, "v_movreld_b32 wraparound must not clobber v0");
    assert_eq!(
        rd(68),
        0x1234_5678,
        "v_movrels_b32 wraparound OOB read returns v0 per RDNA2 ISA §3.6.1"
    );
}

/// Validates `v_add_f64 ... clamp` (NaN->+0.0 before `FClamp`) and `v_fract_f64` (`IsInf -> qNaN`)
/// SPIR-V structure and Vulkan 1.2 + 1.3 `spirv-val` compliance.
#[test]
fn m3_validate_f64_clamp_nan_and_fract_inf_spirv() {
    let asm = r#"
        v_add_f64 v[4:5], v[2:3], 0.0 clamp
        v_fract_f64 v[6:7], v[2:3]
        global_store_dwordx4 v0, v[4:7], s[0:1]
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 32);
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_f64_clamp_nan_fract_inf");
    // Verify OpIsNan (156) and OpIsInf (157) are emitted in the instruction stream.
    let mut has_isnan = false;
    let mut has_isinf = false;
    let mut i = 5usize;
    while i < compiled.spirv.len() {
        let w = compiled.spirv[i];
        let op = w & 0xFFFF;
        let wc = (w >> 16) as usize;
        assert!(wc >= 1);
        if op == 156 {
            has_isnan = true;
        } else if op == 157 {
            has_isinf = true;
        }
        i += wc;
    }
    assert!(has_isnan, "expected OpIsNan before FClamp in v_add_f64 clamp");
    assert!(has_isinf, "expected OpIsInf guard in v_fract_f64");
}

/// Regression tests for LDS & VMEM & partial-wave audit edge cases:
/// - Concurrent aligned `ds_read_u16` (dword 0) + adjacent `ds_write_b32` (dword 1) with
///   `check_workgroup_races: true` (must NOT touch dword 1 -> 0 Workgroup data races!)
/// - `ds_append` with `EXEC == 0` on a partial wave (`wg_x = 16`, `subgroup_size = 32`)
/// - `s_andn2_wrexec_b32` SCC on a partial wave when `D != 0` only in absent lane bit 31
/// - `buffer_atomic_or_x2` OOB at `total_bytes - 4` vs in-bounds at `total_bytes - 8`
/// - `buffer_store_short` OOB at `0xFFFF_FFFF` (must not corrupt byte 0) and partial OOB at `total_bytes - 1`
#[test]
fn m3_interp_isa_audit_lds_vmem_and_partial_wave_edge_cases() {
    let asm = r#"
        // Initialize LDS dword 0 = 0x22221111, dword 1 = 0x44443333, dword 2 (counter) = 0
        v_cmpx_eq_u32_e32 0, v0
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0x22221111
        ds_write_b32 v1, v2 offset:0
        v_mov_b32 v2, 0x44443333
        ds_write_b32 v1, v2 offset:4
        v_mov_b32 v2, 0
        ds_write_b32 v1, v2 offset:8
        s_mov_b32 exec_lo, -1
        s_barrier

        // 1. Concurrent aligned ds_read_u16 at dword 0 (lane 0) & ds_write_b32 at dword 1 (lane 1)
        //    with NO barrier between them -> must pass check_workgroup_races: true!
        s_mov_b32 s10, exec_lo
        v_cmpx_eq_u32_e32 0, v0
        v_mov_b32 v3, 0
        ds_read_u16 v4, v3 offset:0
        s_mov_b32 exec_lo, s10
        v_cmpx_eq_u32_e32 1, v0
        v_mov_b32 v5, 4
        v_mov_b32 v6, 0x99998888
        ds_write_b32 v5, v6 offset:0
        s_mov_b32 exec_lo, s10
        s_barrier

        // 2. ds_append with EXEC == 0 on a 16-lane partial wave (subgroup_size = 32):
        //    must not shuffle from absent lane & must leave counter at 0.
        s_mov_b32 exec_lo, 0
        ds_append v7 offset:8
        s_mov_b32 exec_lo, s10
        s_barrier

        // 3. s_andn2_wrexec_b32 SCC on a 16-lane partial wave:
        //    EXEC is 0x0000FFFF (only lanes 0..15 exist); src = 0x8000FFFF -> D = 0x80000000 != 0.
        //    Even though 0 present lanes are active in new EXEC, SCC MUST be 1!
        s_andn2_wrexec_b32 s11, 0x8000FFFF
        s_cselect_b32 s12, 1, 0
        s_mov_b32 exec_lo, s10

        // 4. VMEM buffer bounds checks on 64-byte buffer descriptor in s[4:7]:
        //    - buffer_atomic_or_x2 at voff=60 (total_bytes - 4): OOB, must be dropped!
        //    - buffer_atomic_or_x2 at voff=56 (total_bytes - 8): in-bounds, ORs dwords 14 & 15!
        //    - buffer_store_short at voff=0xFFFF_FFFF (byte_off==3, OOB): must NOT corrupt byte 0!
        //    - buffer_store_short at voff=63 (total_bytes - 1, crossing): writes low byte to 63 only!
        v_cmpx_eq_u32_e32 0, v0
        v_mov_b32 v8, 60
        v_mov_b32 v9, 0x00000F00
        v_mov_b32 v10, 0x0000F000
        buffer_atomic_or_x2 v[9:10], v8, s[4:7], 0 offen

        v_mov_b32 v8, 56
        v_mov_b32 v9, 0x00000010
        v_mov_b32 v10, 0x00000020
        buffer_atomic_or_x2 v[9:10], v8, s[4:7], 0 offen

        v_mov_b32 v8, 0xFFFFFFFF
        v_mov_b32 v11, 0xBEEF
        buffer_store_short v11, v8, s[4:7], 0 offen

        v_mov_b32 v8, 63
        v_mov_b32 v11, 0x775A
        buffer_store_short v11, v8, s[4:7], 0 offen

        // Store verification results into output buffer s[0:1]
        v_mov_b32 v12, 0
        ds_read_b32 v13, v12 offset:4
        ds_read_b32 v14, v12 offset:8
        v_mov_b32 v15, s11
        v_mov_b32 v16, s12
        global_store_dword v12, v4, s[0:1] offset:0
        global_store_dword v12, v13, s[0:1] offset:4
        global_store_dword v12, v14, s[0:1] offset:8
        global_store_dword v12, v15, s[0:1] offset:12
        global_store_dword v12, v16, s[0:1] offset:16
        s_endpgm
    "#;
    let (code, prog) = decode_asm(asm, DecodeWave::Wave32);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    // Partial wave: 16 invocations in a 32-lane subgroup!
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 16);
    hdr.lds_bytes = 4096;
    let compiled = compile_program_with_header(&prog, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "m3_isa_audit_lds_vmem_partial");

    let out_bda = 0x1_0000_0000u64;
    let vbuf_bda = 0x2_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_bda);
    // V# in s[4:7] (byte offset 16..32): base = vbuf_bda, stride = 0, num_records = 64, type = 0.
    put_u32(&mut pc, 16, vbuf_bda as u32);
    put_u32(&mut pc, 20, ((vbuf_bda >> 32) as u32) & 0xFFFF);
    put_u32(&mut pc, 24, 64);
    put_u32(&mut pc, 28, 0);

    let mut vbuf_init = vec![0u8; 64];
    put_u32(&mut vbuf_init, 0, 0xCAFE_BABE);
    put_u32(&mut vbuf_init, 56, 0x0000_0001);
    put_u32(&mut vbuf_init, 60, 0x0000_0002);

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_bda, vec![0u8; 64])
        .with_psb(vbuf_bda, vbuf_init);

    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run");
    let out_mem = &res.memory.psb_buffers[0];
    let vbuf_mem = &res.memory.psb_buffers[1];
    assert_eq!(out_mem.read_u32(0).unwrap(), 0x1111, "aligned ds_read_u16");
    assert_eq!(out_mem.read_u32(4).unwrap(), 0x9999_8888, "concurrent adjacent ds_write_b32");
    assert_eq!(out_mem.read_u32(8).unwrap(), 0, "ds_append with EXEC==0 leaves counter 0");
    assert_eq!(out_mem.read_u32(12).unwrap(), 0x8000_0000, "s_andn2_wrexec_b32 D");
    assert_eq!(out_mem.read_u32(16).unwrap(), 1, "s_andn2_wrexec_b32 SCC == (D != 0)");
    assert_eq!(
        vbuf_mem.read_u32(0).unwrap(),
        0xCAFE_BABE,
        "OOB buffer_store_short at 0xFFFF_FFFF must not corrupt byte 0"
    );
    assert_eq!(
        vbuf_mem.read_u32(56).unwrap(),
        0x0000_0011,
        "in-bounds buffer_atomic_or_x2 at total_bytes-8 lo"
    );
    assert_eq!(
        vbuf_mem.read_u32(60).unwrap(),
        0x5A00_0022,
        "OOB atomic_or_x2 at total_bytes-4 dropped; in-bounds atomic hi + byte 63 store applied"
    );
}

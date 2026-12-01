//! End-to-end semantic execution tests compiling hand-written RDNA2 shaders via
//! `/usr/bin/llvm-mc` -> `vk-rdna-decode` -> `vk-shader-compiler`, validating every emitted
//! SPIR-V binary with `/usr/bin/spirv-val` (`vulkan1.2` + `vulkan1.3`), and executing them
//! on `vk-spv-interp` (with `check_workgroup_races: true`, `trap_on_poison_store: true`,
//! and BOTH PS helper policies `StrictNonHelperZero` & `RadvHelperOne`).
//!
//! Zero game data anywhere.

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWave};
use vk_shader_compiler::{CompileError, compile_program, compile_program_with_header};
use vk_spv_interp::{
    DispatchEnv, HelperBallotPolicy, InterpConfig, Value, run_compute, run_fragment_quad, run_mesh,
};
use vk_spv_ir::{
    FmaMode, ScheduleMode, ShaderStage, StageSubgroupGuarantee, TargetCaps, WaveLoweringMode,
    WaveSize,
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

/// 1. 64-bit scalar & per-lane vector carry/borrow, 64-bit shift-by-0/32 (no UB),
///    `s_flbit_i32_b32(0) == -1`, `s_flbit_i32(0/-1) == -1`, `v_mul_legacy_f32(0, NaN/Inf) == 0`,
///    `v_perm_b32` (bytes 0..7, sign-ext 8..11, 12->0x00, >=13->0xFF), `v_alignbit` sh=0, and
///    single-rounded `FmaMode::Exact`.
#[test]
fn interp_64bit_carry_borrow_flbit_perm_legacy_mul_and_fma_exact() {
    // s[0:1] = out BDA (16 u32 slots for lane 0 + per-lane slots starting at +64)
    // s2 = 0xFFFF_FFFF, s3 = 5, s4 = 0, s5 = 0x7FC0_0000 (qNaN), s6 = 0x7F80_0000 (+Inf)
    // s7 = f32 (1 + 2^-23), s8 = f32 (1 - 2^-23), s9 = f32 (-1.0)
    let asm = r#"
        // Scalar 64-bit add with carry: 0x0000_0001_FFFF_FFFF + 0x0000_0002_0000_0005 = 0x0000_0004_0000_0004
        s_mov_b32 s10, 1
        s_add_u32 s11, s2, s3
        s_addc_u32 s12, s10, 2

        // Scalar 64-bit sub with borrow: 0x0000_0005_0000_0002 - 0x0000_0001_0000_0005 = 0x0000_0003_FFFF_FFFD
        s_mov_b32 s13, 2
        s_mov_b32 s14, 5
        s_sub_u32 s15, s13, s3
        s_subb_u32 s16, s14, 1

        // s_flbit_i32_b32(0) == -1, s_flbit_i32(0) == -1, s_flbit_i32(-1) == -1
        s_flbit_i32_b32 s17, s4
        s_flbit_i32 s18, s4
        s_flbit_i32 s19, s2

        // 64-bit shifts by 0 and 32 (zero UB)
        s_lshl_b64 s[20:21], s[2:3], s4
        s_lshr_b64 s[22:23], s[2:3], 32

        // v_mul_legacy_f32(0.0, NaN) == +0.0 and v_mul_legacy_f32(0.0, +Inf) == +0.0
        v_mov_b32 v1, 0.0
        v_mul_legacy_f32 v2, v1, s5
        v_mul_legacy_f32 v3, v1, s6

        // v_perm_b32: lo = 0x8001_7F02 (half0 pos 0x7F02, half1 neg 0x8001),
        //             hi = 0x7F03_8004 (half0 neg 0x8004, half1 pos 0x7F03)
        // sel = 0x0B0A0908 -> [lo[15]=0x00, lo[31]=0xFF, hi[15]=0xFF, hi[31]=0x00] = 0x00FF_FF00
        v_mov_b32 v4, 0x80017F02
        v_mov_b32 v5, 0x7F038004
        v_perm_b32 v6, v5, v4, 0x0B0A0908
        // sel = 0xFF0E0D0C -> [0x00, 0xFF, 0xFF, 0xFF] = 0xFFFF_FF00
        v_perm_b32 v7, v5, v4, 0xFF0E0D0C

        // v_alignbit_b32 with sh == 0 (returns lo = 0x80017F02, zero UB)
        v_alignbit_b32 v8, v5, v4, s4

        // Single-rounded FMA exact: fma(1 + 2^-23, 1 - 2^-23, -1.0) == -2^-46 (0xA880_0000)
        v_mov_b32 v9, s7
        v_fma_f32 v10, v9, s8, s9

        // Per-lane 64-bit vector add with carry: (0xFFFF_FFFE + lane) -> carries iff lane >= 2!
        v_mov_b32 v11, 0xFFFFFFFE
        v_add_co_u32 v12, vcc_lo, v11, v0
        v_add_co_ci_u32 v13, vcc_lo, 0, 0, vcc_lo

        // Lane 0 stores scalar/VALU results into out[0..15]
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s24, vcc_lo
        v_mov_b32 v14, 0
        v_mov_b32 v15, s11
        global_store_dword v14, v15, s[0:1] offset:0
        v_mov_b32 v15, s12
        global_store_dword v14, v15, s[0:1] offset:4
        v_mov_b32 v15, s15
        global_store_dword v14, v15, s[0:1] offset:8
        v_mov_b32 v15, s16
        global_store_dword v14, v15, s[0:1] offset:12
        v_mov_b32 v15, s17
        global_store_dword v14, v15, s[0:1] offset:16
        v_mov_b32 v15, s18
        global_store_dword v14, v15, s[0:1] offset:20
        v_mov_b32 v15, s19
        global_store_dword v14, v15, s[0:1] offset:24
        v_mov_b32 v15, s20
        global_store_dword v14, v15, s[0:1] offset:28
        v_mov_b32 v15, s22
        global_store_dword v14, v15, s[0:1] offset:32
        global_store_dword v14, v2, s[0:1] offset:36
        global_store_dword v14, v3, s[0:1] offset:40
        global_store_dword v14, v6, s[0:1] offset:44
        global_store_dword v14, v7, s[0:1] offset:48
        global_store_dword v14, v8, s[0:1] offset:52
        global_store_dword v14, v10, s[0:1] offset:56
        s_mov_b32 exec_lo, s24

        // All 4 lanes store their per-lane carry-out `v13` into out[16 + lane]
        v_lshlrev_b32 v16, 2, v0
        global_store_dword v16, v13, s[0:1] offset:64
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    key.fma_mode = FmaMode::Exact;

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "interp_arith_fma_exact");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u32(&mut pc, 8, 0xFFFF_FFFF);
    put_u32(&mut pc, 12, 5);
    put_u32(&mut pc, 16, 0);
    put_u32(&mut pc, 20, 0x7FC0_0000); // qNaN
    put_u32(&mut pc, 24, 0x7F80_0000); // +Inf
    put_u32(&mut pc, 28, (1.0f32 + f32::from_bits(0x3400_0000)).to_bits()); // 1 + 2^-23
    put_u32(&mut pc, 32, (1.0f32 - f32::from_bits(0x3400_0000)).to_bits()); // 1 - 2^-23
    put_u32(&mut pc, 36, (-1.0f32).to_bits());

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 128]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    assert_eq!(mem.read_u32(0), Some(4)); // s_add_u32 lo
    assert_eq!(mem.read_u32(4), Some(4)); // s_addc_u32 hi (1 + 2 + carry)
    assert_eq!(mem.read_u32(8), Some(0xFFFF_FFFD)); // s_sub_u32 lo
    assert_eq!(mem.read_u32(12), Some(3)); // s_subb_u32 hi (5 - 1 - borrow)
    assert_eq!(mem.read_u32(16), Some(u32::MAX)); // s_flbit_i32_b32(0) == -1
    assert_eq!(mem.read_u32(20), Some(u32::MAX)); // s_flbit_i32(0) == -1
    assert_eq!(mem.read_u32(24), Some(u32::MAX)); // s_flbit_i32(-1) == -1
    assert_eq!(mem.read_u32(28), Some(0xFFFF_FFFF)); // s_lshl_b64(..., 0).lo
    assert_eq!(mem.read_u32(32), Some(5)); // s_lshr_b64(..., 32).lo == hi
    assert_eq!(mem.read_u32(36), Some(0)); // v_mul_legacy_f32(0.0, NaN) == +0.0
    assert_eq!(mem.read_u32(40), Some(0)); // v_mul_legacy_f32(0.0, +Inf) == +0.0
    assert_eq!(mem.read_u32(44), Some(0x00FF_FF00)); // v_perm_b32 8..11 sign-ext
    assert_eq!(mem.read_u32(48), Some(0xFFFF_FF00)); // v_perm_b32 0x0C / >=0x0D
    assert_eq!(mem.read_u32(52), Some(0x8001_7F02)); // v_alignbit sh=0
    assert_eq!(mem.read_u32(56), Some(0xA880_0000)); // FmaMode::Exact == -2^-46
    // Per-lane carry-out: lanes 0,1 -> 0; lanes 2,3 -> 1!
    assert_eq!(mem.read_u32(64), Some(0));
    assert_eq!(mem.read_u32(68), Some(0));
    assert_eq!(mem.read_u32(72), Some(1));
    assert_eq!(mem.read_u32(76), Some(1));
}

/// 2. Standard RDNA2 if/else (`s_and_saveexec_b32` + `s_andn2_saveexec_b32`) verifying
///    `EXEC = src0 & ~EXEC` and inactive-lane VGPR/store masking.
#[test]
fn interp_exec_if_else_andn2_saveexec_and_inactive_masking() {
    let asm = r#"
        v_mov_b32 v2, 999
        v_cmp_lt_u32 vcc_lo, v0, 4
        s_and_saveexec_b32 s4, vcc_lo
        v_add_nc_u32 v2, v0, 100
        s_andn2_saveexec_b32 s4, s4
        v_add_nc_u32 v2, v0, 200
        s_or_b32 exec_lo, exec_lo, s4
        // Also verify inactive lanes do NOT write memory:
        v_cmp_eq_u32 vcc_lo, v0, 2
        s_and_saveexec_b32 s5, vcc_lo
        v_mov_b32 v3, 0xCAFEBABE
        v_lshlrev_b32 v4, 2, v0
        global_store_dword v4, v3, s[0:1] offset:32
        s_mov_b32 exec_lo, s5
        // Store v2 from all 8 lanes to out[0..8]
        v_lshlrev_b32 v1, 2, v0
        global_store_dword v1, v2, s[0:1] offset:0
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "interp_andn2_saveexec");

    let out_addr: u64 = 0x2_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let mut init_buf = vec![0u8; 64];
    for i in 0..8usize {
        put_u32(&mut init_buf, 32 + i * 4, 0x1111_0000 + i as u32);
    }

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, init_buf);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    for lane in 0..8u32 {
        let expected = if lane < 4 { 100 + lane } else { 200 + lane };
        assert_eq!(mem.read_u32((lane * 4) as usize), Some(expected), "lane {lane}");
        let expected_masked = if lane == 2 {
            0xCAFE_BABE
        } else {
            0x1111_0000 + lane
        };
        assert_eq!(
            mem.read_u32(32 + (lane * 4) as usize),
            Some(expected_masked),
            "masked store lane {lane}"
        );
    }
}

/// 3. BDA `global_load_ushort`/`sshort` at byte offset 3 (cross-dword load, zero UB),
///    `SQ_RSRC_BUF.TYPE == 0` guard (valid vs OOB vs `TYPE != 0`), and `v_dot4_i32_i8`
///    under BOTH `OpSDot` and `--integer-dot-fallback`.
#[test]
fn interp_bda_short_cross_buffer_type_guard_and_dot4() {
    // s[0:3] = valid V# (base = in_addr, stride = 0, num_records = 16, w3 = 0)
    // s[4:7] = invalid-type V# (base = 0xDEAD_0000 unmapped!, num_records = 16, w3 = 0x4000_0000 TYPE=1)
    // s[8:9] = out_addr, s[10:11] = in_addr
    let asm = r#"
        // Lane 0 tests byte offsets 0..3 for global_load_ushort and offset 3 for global_load_sshort
        v_mov_b32 v1, 3
        global_load_ushort v2, v1, s[10:11]
        global_load_sshort v3, v1, s[10:11]
        // Valid buffer load (in-bounds offset = lane*4, lane 0..3 valid, lane 4..7 OOB -> 0)
        v_lshlrev_b32 v4, 2, v0
        buffer_load_dword v5, v4, s[0:3], 0 offen
        // Invalid TYPE=1 buffer load (must NOT deref unmapped 0xDEAD_0000; returns 0!)
        buffer_load_dword v6, v4, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        // v_dot4_i32_i8: a = [1, 3, -5, 7] (0x07FB0301), b = [-2, 4, 6, -8] (0xF80604FE) -> -76
        v_mov_b32 v7, 0x07FB0301
        v_mov_b32 v8, 0xF80604FE
        v_dot4_i32_i8 v9, v7, v8, 100
        // Store per-lane v5 (out[0..8]) and v6 (out[8..16])
        global_store_dword v4, v5, s[8:9] offset:0
        global_store_dword v4, v6, s[8:9] offset:32
        // Lane 0 stores v2 (ushort@3), v3 (sshort@3), v9 (dot4 + 100 = 24)
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s12, vcc_lo
        v_mov_b32 v10, 0
        global_store_dword v10, v2, s[8:9] offset:64
        global_store_dword v10, v3, s[8:9] offset:68
        global_store_dword v10, v9, s[8:9] offset:72
        s_mov_b32 exec_lo, s12
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let mut caps = caps_cs(32);
    caps.integer_dot_product = true;

    for fallback in [false, true] {
        let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
        key.integer_dot_fallback = fallback;
        let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile");
        validate_spirv(&compiled.spirv, if fallback { "dot4_fb" } else { "dot4_sdot" });

        let in_addr: u64 = 0x3_0000_0000;
        let out_addr: u64 = 0x3_0001_0000;
        // Bytes at in_addr: [0x11, 0x22, 0x33, 0x44, 0x85, 0x66, 0x77, 0x88, ...]
        // u16 at offset 3 = [0x44, 0x85] = 0x8544 (signed = -31420 = 0xFFFF_8544)!
        let mut in_buf = vec![0u8; 16];
        put_u32(&mut in_buf, 0, 0x4433_2211);
        put_u32(&mut in_buf, 4, 0x8877_6685);
        put_u32(&mut in_buf, 8, 0xAAAA_BBBB);
        put_u32(&mut in_buf, 12, 0xCCCC_DDDD);

        let mut pc = vec![0u8; 160];
        // s[0:3] valid V#
        put_u32(&mut pc, 0, in_addr as u32);
        put_u32(&mut pc, 4, (in_addr >> 32) as u32);
        put_u32(&mut pc, 8, 16);
        put_u32(&mut pc, 12, 0); // TYPE = 0
        // s[4:7] invalid TYPE = 1 V# pointing to unmapped address
        put_u32(&mut pc, 16, 0xDEAD_0000);
        put_u32(&mut pc, 20, 0);
        put_u32(&mut pc, 24, 16);
        put_u32(&mut pc, 28, 0x4000_0000); // TYPE = 1
        // s[8:9] out_addr, s[10:11] in_addr
        put_u64(&mut pc, 32, out_addr);
        put_u64(&mut pc, 40, in_addr);

        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(in_addr, in_buf)
            .with_psb(out_addr, vec![0u8; 128]);
        let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
        let mem = &res.memory.psb_buffers[1];

        // Valid buffer loads (lanes 0..3) and OOB buffer loads (lanes 4..7 -> 0)
        assert_eq!(mem.read_u32(0), Some(0x4433_2211));
        assert_eq!(mem.read_u32(4), Some(0x8877_6685));
        assert_eq!(mem.read_u32(8), Some(0xAAAA_BBBB));
        assert_eq!(mem.read_u32(12), Some(0xCCCC_DDDD));
        for lane in 4..8usize {
            assert_eq!(mem.read_u32(lane * 4), Some(0), "OOB buffer load lane {lane}");
        }
        // TYPE != 0 guard returns 0 on all lanes without touching unmapped memory
        for lane in 0..8usize {
            assert_eq!(mem.read_u32(32 + lane * 4), Some(0), "TYPE!=0 lane {lane}");
        }
        // Cross-dword short loads at byte offset 3
        assert_eq!(mem.read_u32(64), Some(0x0000_8544));
        assert_eq!(mem.read_u32(68), Some(0xFFFF_8544));
        // v_dot4_i32_i8 + 100 == -76 + 100 == 24
        assert_eq!(mem.read_u32(72), Some(24));
    }
}

/// 4. LDS barrier + unconditional OOB bounds AND multi-wave divergent `ScheduleMode::BarrierRounds`
///    (wave 0 hits `s_barrier` inside a branch while wave 1 skips it -> zero BarrierDivergence!).
#[test]
fn interp_lds_oob_bounds_and_divergent_barrier_rounds() {
    // 64 threads (2 wave32s): wave 0 (lanes 0..31) enters branch with ds_write + s_barrier + ds_read;
    // wave 1 (lanes 32..63) skips the branch completely!
    let asm = r#"
        v_readfirstlane_b32 s4, v0
        s_cmp_lt_u32 s4, 32
        s_cbranch_scc0 .Lskip
        // In-bounds LDS write + OOB LDS write (byte offset 4096 >= 256 bytes LDS)
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v2, v0, 500
        ds_write_b32 v1, v2
        v_mov_b32 v5, 4096
        ds_write_b32 v5, v2
        s_waitcnt lgkmcnt(0)
        s_barrier
        // Read sibling lane (lane ^ 1) from LDS + OOB read (must return 0)
        v_xor_b32 v3, v0, 1
        v_lshlrev_b32 v3, 2, v3
        ds_read_b32 v4, v3
        ds_read_b32 v6, v5
        s_waitcnt lgkmcnt(0)
        v_add_nc_u32 v4, v4, v6
        global_store_dword v1, v4, s[0:1]
        s_endpgm
    .Lskip:
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v4, v0, 9000
        global_store_dword v1, v4, s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 64);
    hdr.lds_bytes = 256; // 64 dwords
    let key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile");
    assert_eq!(compiled.manifest.schedule_mode, ScheduleMode::BarrierRounds);
    assert!(compiled.manifest.upgraded_to_vmm);
    validate_spirv(&compiled.spirv, "interp_divergent_barrier_rounds");

    let out_addr: u64 = 0x4_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 64 * 4]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env)
        .expect("divergent BarrierRounds must NOT hit BarrierDivergence or WorkgroupRace");
    let mem = &res.memory.psb_buffers[0];

    for lane in 0..64u32 {
        let expected = if lane < 32 {
            500 + (lane ^ 1) // OOB read contributed 0
        } else {
            9000 + lane
        };
        assert_eq!(mem.read_u32((lane * 4) as usize), Some(expected), "lane {lane}");
    }
}

/// 5. Wave64 parity across ALL 3 compute `WaveLoweringMode`s (`Native` 64, `SplitHalves` 32,
///    `EmulatedXbuf` 32) — including `s_and_saveexec_b64`, `s_andn2_saveexec_b64`,
///    `v_readfirstlane_b32`, `ds_permute_b32` (non-identity swap + `offset:4` + partial EXEC),
///    and `ds_bpermute_b32` (`offset:4` + inactive source -> `0`) + partial-wave `wg_threads = 40`.
#[test]
fn interp_wave64_parity_native_split_halves_emulated_xbuf() {
    let asm = r#"
        // Mask out lanes >= 48 so inactive-source handling is exercised in both halves
        v_cmp_lt_u32 vcc, v0, 48
        s_and_saveexec_b64 s[4:5], vcc

        // Test v_readfirstlane_b32 (active lanes 0..47 -> lane 0 has value 1000)
        v_add_nc_u32 v1, v0, 1000
        v_readfirstlane_b32 s6, v1

        // ds_permute_b32 with offset:4 -> dst_lane = ((lane * 4 + 4) >> 2) & 31 = (lane + 1) & 31
        // within each 32-lane half! (In upper half: active lanes 32..47 scatter to 33..48; lane 32 gets 0)
        v_lshlrev_b32 v2, 2, v0
        ds_permute_b32 v3, v2, v1 offset:4

        // ds_bpermute_b32 with offset:4 -> src_lane = (lane + 1) & 31 within each 32-lane half
        // (For lane 47, src is lane 48 which is INACTIVE -> must return 0!)
        ds_bpermute_b32 v4, v2, v1 offset:4
        s_waitcnt lgkmcnt(0)

        // Combine: v5 = s6 + v3 + v4 on active lanes (0..47)
        v_add_nc_u32 v5, v3, v4
        v_add_nc_u32 v5, v5, s6

        // Flip to else lanes (48..63) via s_andn2_saveexec_b64, then merge back with s_or_b64
        s_andn2_saveexec_b64 s[4:5], s[4:5]
        v_add_nc_u32 v5, v0, 77000
        s_or_b64 exec, exec, s[4:5]

        v_lshlrev_b32 v6, 2, v0
        global_store_dword v6, v5, s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave64);
    let hdr_full = synth_header(DecodeStage::Cs, DecodeWave::Wave64, &code, 64);

    let run_mode = |mode: WaveLoweringMode, sg: u32, hdr: &ProgramHeader<'_>| -> Vec<u32> {
        let caps = caps_cs(sg);
        let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
        key.wave_mode = mode;
        let compiled = compile_program_with_header(&decoded, hdr, &key).expect("compile");
        validate_spirv(&compiled.spirv, &format!("wave64_{mode:?}"));
        let out_addr: u64 = 0x5_0000_0000;
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_addr);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_addr, vec![0u8; 64 * 4]);
        let res = run_compute(&compiled.spirv, &strict_cfg(sg), &env)
            .unwrap_or_else(|e| panic!("interp failed for {mode:?}: {e}"));
        let mem = &res.memory.psb_buffers[0];
        (0..hdr.num_threads[0])
            .map(|i| mem.read_u32((i * 4) as usize).unwrap())
            .collect()
    };

    let out_native = run_mode(WaveLoweringMode::Native, 64, &hdr_full);
    let out_split = run_mode(WaveLoweringMode::SplitHalves, 32, &hdr_full);
    let out_emu = run_mode(WaveLoweringMode::EmulatedXbuf, 32, &hdr_full);

    assert_eq!(out_native, out_split, "Native vs SplitHalves Wave64 mismatch");
    assert_eq!(out_native, out_emu, "Native vs EmulatedXbuf Wave64 mismatch");

    // Verify exact expected math for all 64 lanes!
    for lane in 0..64u32 {
        let expected = if lane >= 48 {
            77000 + lane
        } else {
            let half = lane & 32;
            let in_half = lane & 31;
            // ds_permute sent from src = half | ((in_half + 31) & 31) iff src < 48
            let perm_src = half | ((in_half + 31) & 31);
            let perm_val = if perm_src < 48 { 1000 + perm_src } else { 0 };
            // ds_bpermute reads from src = half | ((in_half + 1) & 31) iff src < 48
            let bperm_src = half | ((in_half + 1) & 31);
            let bperm_val = if bperm_src < 48 { 1000 + bperm_src } else { 0 };
            1000 + perm_val + bperm_val
        };
        assert_eq!(out_native[lane as usize], expected, "lane {lane}");
    }

    // Partial-wave test (40 active threads < 64) under SplitHalves & EmulatedXbuf: zero uninit reads!
    let hdr_partial = synth_header(DecodeStage::Cs, DecodeWave::Wave64, &code, 40);
    let part_split = run_mode(WaveLoweringMode::SplitHalves, 32, &hdr_partial);
    let part_emu = run_mode(WaveLoweringMode::EmulatedXbuf, 32, &hdr_partial);
    assert_eq!(part_split, part_emu, "partial-wave SplitHalves vs EmulatedXbuf mismatch");
    // Lane 39 reads bpermute from lane 40 (absent -> 0), permute from lane 38 (1038)
    assert_eq!(part_split[39], 1000 + 1038);
}

/// 6. Fragment shader `ds_swizzle_b32` quad swap + `OMSetSampleMaskX` `OpDemoteToHelperInvocation`
///    under `TailUbo128` executed with BOTH `StrictNonHelperZero` & `RadvHelperOne`.
#[test]
fn interp_fragment_ds_swizzle_and_demote_both_helper_policies() {
    let asm = r#"
        // v0 = FragCoord.x (0.5, 1.5, 0.5, 1.5) -> quad swap 0x80B1 swaps 0<->1, 2<->3
        ds_swizzle_b32 v4, v0 offset:0x80B1
        exp mrt0 v4, v1, v2, v3 done vm
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Ps, DecodeWave::Wave32, &code, 32);
    let caps = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        max_push_constants_size: 128,
        ..Default::default()
    };
    let mut key = caps.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    key.sample_mask_demote = true;

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile");
    assert!(compiled.manifest.uses_tail_ubo);
    validate_spirv(&compiled.spirv, "interp_ps_swizzle_demote");

    // TailUbo128: offset 24 = user_pixel_mask = 0b0101 (keeps pixels 0 & 2, demotes pixels 1 & 3)
    let mut ubo = vec![0u8; 32];
    put_u32(&mut ubo, 24, 0b0101);
    let env = DispatchEnv::new()
        .with_push_constants(vec![0u8; 128])
        .with_uniform(1, 0, ubo);

    for policy in [
        HelperBallotPolicy::StrictNonHelperZero,
        HelperBallotPolicy::RadvHelperOne,
    ] {
        let cfg = InterpConfig {
            subgroup_size: 32,
            helper_ballot_policy: policy,
            trap_on_poison_store: true,
            ..Default::default()
        };
        let res = run_fragment_quad(&compiled.spirv, &cfg, &env, [false, false, false, false])
            .expect("run_fragment_quad");

        // Pixels 1 & 3 demoted to helper by OMSetSampleMaskX!
        assert!(!res.invocations[0].is_helper);
        assert!(res.invocations[1].is_helper);
        assert!(!res.invocations[2].is_helper);
        assert!(res.invocations[3].is_helper);

        // Live pixels 0 & 2 receive partner's FragCoord.x (1.5) via OpGroupNonUniformQuadSwap!
        for px in [0usize, 2] {
            let Some(Value::Vec(lanes)) = res.invocations[px].location_outputs.get(&0) else {
                panic!("expected vec4 MRT0 output on live pixel {px}");
            };
            assert_eq!(lanes[0].as_f64(), Some(1.5), "quad swap x on pixel {px} ({policy:?})");
        }
        // Demoted helper pixels do NOT export MRT0!
        assert!(!res.invocations[1].location_outputs.contains_key(&0));
        assert!(!res.invocations[3].location_outputs.contains_key(&0));
    }
}

/// 7. Loop-carried read-before-write accumulator (MF2) AND structured loop with nested
///    `Selection` early `break` (MF6).
#[test]
fn interp_loop_accumulator_read_before_write_and_early_break() {
    // s4 = counter (0..10), s5 = accumulator (NEVER written before loop header — read-before-write!).
    // Inside loop: if (s4 == 4) { s_branch .Lexit; } else { s5 += s4; s4 += 1; }
    // Expected s5 = 0 + 1 + 2 + 3 = 6!
    let asm = r#"
        s_mov_b32 s4, 0
    .Lloop:
        s_cmp_eq_u32 s4, 4
        s_cbranch_scc0 .Lcont
        s_branch .Lexit
    .Lcont:
        s_add_u32 s5, s5, s4
        v_add_nc_u32 v2, v2, v0
        s_add_u32 s4, s4, 1
        s_cmp_lt_u32 s4, 10
        s_cbranch_scc1 .Lloop
    .Lexit:
        v_add_nc_u32 v3, v2, s5
        v_lshlrev_b32 v1, 2, v0
        global_store_dword v1, v3, s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile");
    validate_spirv(&compiled.spirv, "interp_loop_early_break");

    let out_addr: u64 = 0x6_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 16]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    // Loop ran 4 iterations (s4 = 0,1,2,3): s5 = 6, v2 = 4 * lane -> v3 = 6 + 4 * lane
    for lane in 0..4u32 {
        assert_eq!(mem.read_u32((lane * 4) as usize), Some(6 + 4 * lane), "lane {lane}");
    }
}

/// 8. `DPP16` `row_mask`/`bank_mask`/`bound_ctrl:0` preserving `old_vdst`, `MeshEXT` execution
///    (staging + `OpSetMeshOutputsEXT` + uninit-prim culling), and explicit error rejections.
#[test]
fn interp_dpp16_mesh_ext_and_explicit_rejections() {
    // Part A: DPP16 row_shl:1 with bank_mask:0x5 (banks 0 & 2 = lanes 0..3, 8..11 enabled;
    // banks 1 & 3 = lanes 4..7, 12..15 masked -> preserve old_vdst 777!) and bound_ctrl:0
    // (lane 15 OOB -> also preserves old_vdst 777!).
    let dpp_asm = r#"
        v_add_nc_u32 v1, v0, 10
        v_mov_b32 v2, 777
        v_mov_b32 v4, 1000
        v_add_nc_u32_dpp v2, v1, v4 row_shl:1 row_mask:0xf bank_mask:0x5 bound_ctrl:0
        v_lshlrev_b32 v3, 2, v0
        global_store_dword v3, v2, s[0:1]
        s_endpgm
    "#;
    let (dpp_code, dpp_dec) = decode_asm(dpp_asm, DecodeWave::Wave32);
    let dpp_hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &dpp_code, 16);
    let dpp_key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let dpp_out = compile_program_with_header(&dpp_dec, &dpp_hdr, &dpp_key).expect("dpp compile");
    validate_spirv(&dpp_out.spirv, "interp_dpp16");

    let out_addr: u64 = 0x7_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 64]);
    let res = run_compute(&dpp_out.spirv, &strict_cfg(32), &env).expect("dpp interp");
    let mem = &res.memory.psb_buffers[0];
    for lane in 0..16u32 {
        let bank = (lane >> 2) & 3;
        let bank_ok = (0x5u32 >> bank) & 1 != 0;
        let in_range = lane < 15;
        let expected = if bank_ok && in_range {
            (lane + 1 + 10) + 1000
        } else {
            777 // preserved old_vdst!
        };
        assert_eq!(mem.read_u32((lane * 4) as usize), Some(expected), "dpp lane {lane}");
    }

    // Part B: MeshEXT execution — 4 verts, 3 prims; lanes 0,1 emit prims, lane 2 leaves prim 2 uninit!
    let mesh_asm = r#"
        // m0 = (3 << 12) | 4 = 0x3004 -> 4 vertices, 3 primitives
        s_mov_b32 m0, 0x00003004
        s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        v_cvt_f32_u32 v1, v0
        v_mov_b32 v2, 1.0
        exp pos0 v1, v2, v2, v2
        // Only lanes 0 and 1 emit prim; lane 2 does NOT emit prim -> epilogue culls prim 2!
        v_cmp_lt_u32 vcc_lo, v0, 2
        s_and_saveexec_b32 s4, vcc_lo
        // packed = (2 << 19) | (1 << 10) | (0 << 1) | 0 = 0x00100400 -> tri (0, 1, 2), cull = false
        v_mov_b32 v3, 0x00100400
        exp prim v3, off, off, off done
        s_mov_b32 exec_lo, s4
        s_endpgm
    "#;
    let (m_code, m_dec) = decode_asm(mesh_asm, DecodeWave::Wave32);
    let m_hdr = synth_header(DecodeStage::Ms, DecodeWave::Wave32, &m_code, 4);
    let m_caps = TargetCaps {
        subgroup_mesh: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let m_key = m_caps.default_specialization_key(ShaderStage::Mesh, WaveSize::Wave32);
    let m_out = compile_program_with_header(&m_dec, &m_hdr, &m_key).expect("mesh compile");
    validate_spirv(&m_out.spirv, "interp_mesh_ext");

    let m_res = run_mesh(&m_out.spirv, &strict_cfg(32), &DispatchEnv::new()).expect("run_mesh");
    let mo = &m_res.memory.mesh_output;
    assert!(mo.set_mesh_outputs_called);
    assert_eq!(mo.vertex_count, Some(4));
    assert_eq!(mo.primitive_count, Some(3));
    for v in 0..4u32 {
        assert_eq!(mo.vertex_positions.get(&v), Some(&[v as f32, 1.0, 1.0, 1.0]));
    }
    assert_eq!(mo.primitive_indices.get(&0), Some(&vec![0, 1, 2]));
    assert_eq!(mo.cull_primitive.get(&0), Some(&false));
    assert_eq!(mo.primitive_indices.get(&1), Some(&vec![0, 1, 2]));
    assert_eq!(mo.cull_primitive.get(&1), Some(&false));
    // Unwritten primitive 2 MUST be explicitly culled with (0, 0, 0)!
    assert_eq!(mo.primitive_indices.get(&2), Some(&vec![0, 0, 0]));
    assert_eq!(mo.cull_primitive.get(&2), Some(&true));

    // Part C: Formatted buffer now compiles cleanly (zero Int64), while s_trap & unresolved s_setpc_b64 reject explicitly.
    let (_, fmt_dec) = decode_asm(
        "buffer_load_format_x v1, v0, s[0:3], 0 offen\ns_endpgm\n",
        DecodeWave::Wave32,
    );
    let fmt_out = compile_program(&fmt_dec, &dpp_key).expect("formatted buffer must compile in M2");
    assert!(!fmt_out.manifest.uses_int64);
    common::validate_spirv(&fmt_out.spirv, "formatted_buf_m2");

    let (_, trap_dec) = decode_asm("s_trap 0\ns_endpgm\n", DecodeWave::Wave32);
    let trap_err = compile_program(&trap_dec, &dpp_key).expect_err("s_trap must reject");
    assert!(matches!(trap_err, CompileError::UnsupportedOpcode { .. }));

    let (_, setpc_dec) = decode_asm("s_setpc_b64 s[0:1]\n", DecodeWave::Wave32);
    let setpc_err = compile_program(&setpc_dec, &dpp_key).expect_err("unresolved s_setpc_b64 must reject");
    assert!(matches!(setpc_err, CompileError::InvalidCfg { .. }));
}

/// 9. Exact RDNA2 ISA semantics for `v_dot4_i32_i8` (wrapping, signed `clamp` saturation both ways,
///    and VOP3P `op_sel:[0,1,0] op_sel_hi:[1,0,1]` 16-bit half-word selection) and `v_dot4_u32_u8`
///    (wrapping, unsigned `clamp` saturation, and repeated accumulation), verified bit-for-bit
///    against the `gfx1036` hardware words from `tests/semantic/fixtures/packed_dot4_{i8,u8}.asm`
///    under BOTH native `OpSDot`/`OpUDot` and `integer_dot_fallback = true`.
#[test]
fn interp_packed_dot4_i8_and_u8_clamp_and_opsel_match_gfx1036() {
    // Hardware VOP3P encoding of `v_dot4_i32_i8 v5, v6, v7, v8 op_sel:[0,1,0] op_sel_hi:[1,0,1]`:
    // w0 = 0xCC165005 (opc=0x16, op_sel=0b010, op_sel_hi[2]=1, vdst=v5)
    // w1 = 0x0C220F06 (op_sel_hi[1:0]=0b01, src2=v8(0x108), src1=v7(0x107), src0=v6(0x106))
    let i8_asm = r#"
        v_mov_b32 v1, 0x7f7f7f7f
        v_mov_b32 v2, 0x7fffffff
        v_dot4_i32_i8 v3, v1, v1, v2
        v_dot4_i32_i8 v4, v1, v1, v2 clamp
        v_mov_b32 v9, 0x80808080
        v_mov_b32 v10, 0x80000000
        v_dot4_i32_i8 v9, v9, v1, v10 clamp
        v_mov_b32 v6, 0x04030201
        v_mov_b32 v7, 0x08070605
        v_mov_b32 v8, 0
        .byte 0x05, 0x50, 0x16, 0xcc, 0x06, 0x0f, 0x22, 0x0c
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v11, 0
        global_store_dword v11, v3, s[0:1] offset:0
        global_store_dword v11, v4, s[0:1] offset:4
        global_store_dword v11, v9, s[0:1] offset:8
        global_store_dword v11, v5, s[0:1] offset:12
        s_endpgm
    "#;
    let u8_asm = r#"
        v_mov_b32 v1, 0x80ff0102
        v_mov_b32 v2, 0x7f02ff03
        v_mov_b32 v3, 5
        v_dot4_u32_u8 v4, v1, v2, v3
        v_mov_b32 v5, -1
        v_dot4_u32_u8 v6, v5, v5, v5
        v_dot4_u32_u8 v7, v5, v5, v5 clamp
        v_mov_b32 v8, 0
        v_dot4_u32_u8 v8, v1, v2, v8
        v_dot4_u32_u8 v8, v1, v2, v8
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v9, 0
        global_store_dword v9, v4, s[0:1] offset:0
        global_store_dword v9, v6, s[0:1] offset:4
        global_store_dword v9, v7, s[0:1] offset:8
        global_store_dword v9, v8, s[0:1] offset:12
        s_endpgm
    "#;

    let cases: &[(&str, &str, [u32; 4])] = &[
        ("dot4_i8", i8_asm, [0x8000_FC03, 0x7FFF_FFFF, 0x8000_0000, 0x0000_003E]),
        ("dot4_u8", u8_asm, [0x0000_4288, 0x0003_F803, 0xFFFF_FFFF, 0x0000_8506]),
    ];

    for &(tag, asm, expected) in cases {
        let (_, dec) = decode_asm(asm, DecodeWave::Wave32);
        for fallback in [false, true] {
            let mut key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
            key.integer_dot_fallback = fallback;
            let compiled = compile_program(&dec, &key).expect("dot4 compile failed");
            validate_spirv(&compiled.spirv, &format!("{tag}_fb_{fallback}"));
            let out_addr: u64 = 0x8_0000_0000;
            let mut pc = vec![0u8; 160];
            put_u64(&mut pc, 0, out_addr);
            let env = DispatchEnv::new()
                .with_push_constants(pc)
                .with_psb(out_addr, vec![0u8; 32]);
            let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("dot4 interp");
            let mem = &res.memory.psb_buffers[0];
            let got = [
                mem.read_u32(0).unwrap(),
                mem.read_u32(4).unwrap(),
                mem.read_u32(8).unwrap(),
                mem.read_u32(12).unwrap(),
            ];
            assert_eq!(got, expected, "{tag} (fallback={fallback}) mismatch");
        }
    }

    // Unsupported VOP3P `neg_lo` or non-default `op_sel[2]` on `v_dot4_i32_i8` must fail loudly.
    let key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    for (bad_name, bad_asm) in [
        ("neg_lo", ".byte 0x05, 0x40, 0x16, 0xcc, 0x06, 0x0f, 0x22, 0x3c\ns_endpgm\n"),
        ("opsel_s2", ".byte 0x05, 0x60, 0x16, 0xcc, 0x06, 0x0f, 0x22, 0x1c\ns_endpgm\n"),
    ] {
        let (_, bad_dec) = decode_asm(bad_asm, DecodeWave::Wave32);
        let err = compile_program(&bad_dec, &key).expect_err(bad_name);
        assert!(matches!(err, CompileError::UnsupportedOpcode { .. }), "{bad_name}: {err:?}");
    }
}

/// 11. `v_log_f32` IEEE/RDNA2 special values (`+0.0 -> -inf`, `-0.0 -> -inf`, `x < 0 -> qNaN`,
///     `x > 0 -> log2(x)`) without invoking SPIR-V `GLSL.std.450 Log2(x <= 0)` UB, plus the
///     gamma/power chain `exp2(mul_legacy(log2(0.0), 1.5)) == 0.0`.
#[test]
fn interp_vlog_f32_non_positive_special_values_and_zero_power_chain() {
    let asm = r#"
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v9, 0

        // 0: v_log_f32(+0.0) == -inf (0xFF80_0000)
        v_log_f32 v1, 0.0
        global_store_dword v9, v1, s[0:1] offset:0

        // 1: v_log_f32(-0.0) == -inf (0xFF80_0000)
        v_mov_b32 v2, 0x80000000
        v_log_f32 v2, v2
        global_store_dword v9, v2, s[0:1] offset:4

        // 2: v_log_f32(-2.0) == qNaN
        v_mov_b32 v3, 0xC0000000
        v_log_f32 v3, v3
        global_store_dword v9, v3, s[0:1] offset:8

        // 3: v_log_f32(8.0) == 3.0 (0x4040_0000)
        v_mov_b32 v4, 0x41000000
        v_log_f32 v4, v4
        global_store_dword v9, v4, s[0:1] offset:12

        // 4: v_log_f32(0.25) == -2.0 (0xC000_0000)
        v_mov_b32 v5, 0x3E800000
        v_log_f32 v5, v5
        global_store_dword v9, v5, s[0:1] offset:16

        // 5: exp2(mul_legacy(log2(0.0), 1.5)) == 0.0 (exact black without NaN)
        v_mov_b32 v6, 0x3FC00000
        v_mul_legacy_f32 v7, v1, v6
        v_exp_f32 v7, v7
        global_store_dword v9, v7, s[0:1] offset:20

        s_endpgm
    "#;
    let (_, dec) = decode_asm(asm, DecodeWave::Wave32);
    let key = caps_cs(32).default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program(&dec, &key).expect("v_log_f32 compile failed");
    validate_spirv(&compiled.spirv, "interp_vlog_f32_special_values");

    let out_addr: u64 = 0x9_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 32]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("v_log_f32 interp");
    let mem = &res.memory.psb_buffers[0];

    let r_pos_zero = f32::from_bits(mem.read_u32(0).unwrap());
    let r_neg_zero = f32::from_bits(mem.read_u32(4).unwrap());
    let r_neg_two = f32::from_bits(mem.read_u32(8).unwrap());
    let r_eight = f32::from_bits(mem.read_u32(12).unwrap());
    let r_quarter = f32::from_bits(mem.read_u32(16).unwrap());
    let r_pow_zero = f32::from_bits(mem.read_u32(20).unwrap());

    assert_eq!(r_pos_zero.to_bits(), f32::NEG_INFINITY.to_bits(), "+0.0 -> -inf");
    assert_eq!(r_neg_zero.to_bits(), f32::NEG_INFINITY.to_bits(), "-0.0 -> -inf");
    assert!(r_neg_two.is_nan(), "-2.0 -> NaN, got {r_neg_two}");
    assert!((r_eight - 3.0).abs() < 1e-5, "log2(8.0) == 3.0, got {r_eight}");
    assert!((r_quarter - (-2.0)).abs() < 1e-5, "log2(0.25) == -2.0, got {r_quarter}");
    assert_eq!(r_pow_zero, 0.0, "0.0^1.5 must be exact 0.0, got {r_pow_zero}");
}

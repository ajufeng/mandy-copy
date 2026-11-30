//! Synthetic end-to-end unit & `vk-spv-interp` semantic regression tests for all 8 corpus-parity
//! instruction/CFG families:
//! 1. VOP3P `v_fma_mix_f32` / `v_fma_mixlo_f16` / `v_fma_mixhi_f16` (`op_sel`, `op_sel_hi`, `abs`, `neg`, `clamp`).
//! 2. `v_cmp_class_f32` / `v_cmpx_class_f32` / `v_cmp_class_f16` / `v_cmp_class_f64` (all 10 IEEE-754 class bits).
//! 3. Multi-block SSA dominance across early-exit `s_endpgm` selections and nested memory sub-blocks.
//! 4. In-blob `s_swappc_b64` + `s_setpc_b64` subroutine calls (multi-callsite + nested + self-swap).
//! 5. Vertex shader external fetch-program `s_swappc_b64` with `ISG1` Vulkan `Location` inputs.
//! 6. 64-bit VALU shifts `v_lshlrev_b64` / `v_lshrrev_b64` / `v_ashrrev_i64` (edge counts & overlapping regs).
//! 7. Cubemap `v_cubeid_f32` / `v_cubesc_f32` / `v_cubetc_f32` / `v_cubema_f32` (all 6 faces, ties, `-0.0`).
//! 8. Source operands `235..=239` (`src_pops_exiting_wave_id`, base/limit) and 16-bit integer `v_cmp_*_u16`/`i16`.
//!
//! Zero game data anywhere.

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{
    ComponentType, ShaderStage as DecodeStage, SignatureElement, WaveSize as DecodeWave,
};
use vk_shader_compiler::compile_program_with_header;
use vk_spv_interp::{DispatchEnv, InterpConfig, run_compute};
use vk_spv_ir::{ShaderStage, TargetCaps, WaveSize};

fn strict_cfg(sg: u32) -> InterpConfig {
    InterpConfig {
        subgroup_size: sg,
        check_workgroup_races: true,
        trap_on_poison_store: true,
        fuel_limit: 2_000_000,
        ..Default::default()
    }
}

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// 1. VOP3P `v_fma_mix_f32`, `v_fma_mixlo_f16`, `v_fma_mixhi_f16`:
///    verifies `op_sel_hi` (f32 vs f16), `op_sel` (lo16 vs hi16), `abs` (`neg_hi`), `neg` (`neg_lo`),
///    DX10 `clamp` (including NaN -> +0.0), and half preservation on `mixlo_f16`/`mixhi_f16`.
#[test]
fn interp_fma_mix_f32_lo_hi_f16_mods_and_clamp() {
    let asm = r#"
        // v1 = pack_f16(lo = -2.0 = 0xC000, hi = 3.0 = 0x4200)
        // v2 = f32(-4.0 = 0xC0800000)
        // v3 = pack_f16(lo = 0.5 = 0x3800, hi = 1.5 = 0x3E00)
        v_mov_b32 v1, 0x4200C000
        v_mov_b32 v2, 0xC0800000
        v_mov_b32 v3, 0x3E003800

        // Case 0: v_fma_mix_f32 with op_sel_hi:[1,0,1], op_sel:[0,0,1], -|v1|, |v2|, -v3
        //   a = -|-2.0| = -2.0, b = |-4.0| = 4.0, c = -1.5 => (-2.0 * 4.0) - 1.5 = -9.5 (0xC1180000)
        v_fma_mix_f32 v4, -|v1|, |v2|, -v3 op_sel:[0,0,1] op_sel_hi:[1,0,1]

        // Case 1: v_fma_mix_f32 with clamp > 1.0: (3.0 * 4.0) + 0.5 = 12.5 -> clamp -> 1.0 (0x3F800000)
        v_fma_mix_f32 v5, v1, |v2|, v3 op_sel:[1,0,0] op_sel_hi:[1,0,1] clamp

        // Case 2: v_fma_mix_f32 with clamp < 0.0: (-2.0 * 4.0) + 0.5 = -7.5 -> clamp -> 0.0 (0x00000000)
        v_fma_mix_f32 v6, v1, |v2|, v3 op_sel:[0,0,0] op_sel_hi:[1,0,1] clamp

        // Case 3: v_fma_mix_f32 with NaN + clamp -> DX10_CLAMP maps NaN to +0.0 (0x00000000)
        v_mov_b32 v10, 0x7FC00000
        v_fma_mix_f32 v7, v10, 1.0, 0.5 op_sel_hi:[0,1,1] clamp

        // Case 4: v_fma_mixlo_f16 preserves upper 16 bits (0xABCD) while writing lo16 = f16(0.5 * 3.0 + 0.5 = 2.0 = 0x4000)
        v_mov_b32 v8, 0xABCD1234
        v_fma_mixlo_f16 v8, 0.5, v1, v3 op_sel:[0,1,0] op_sel_hi:[1,1,1]

        // Case 5: v_fma_mixhi_f16 preserves lower 16 bits (0x5678) while writing hi16 = f16(-1.0 * -2.0 + 1.5 = 3.5 = 0x4300)
        v_mov_b32 v9, 0x99995678
        v_fma_mixhi_f16 v9, -1.0, v1, v3 op_sel:[0,0,1] op_sel_hi:[1,1,1]

        // Case 6 (MF-1 hardware parity): float inline constant `1.0` with `op_sel_hi=1, op_sel=1`
        //   occupies `[15:0]` as f16 with `0x0000` in `[31:16]`, so `op_sel=1` reads `+0.0`!
        //   `fma(+0.0, -4.0, 1.5) = 1.5` (0x3FC00000), NOT `-2.5`.
        v_fma_mix_f32 v12, 1.0, v2, v3 op_sel:[1,0,1] op_sel_hi:[1,0,1]

        // Case 7 (MF-1 hardware parity): float inline constant `0.15915494` (`1/(2*pi)`, code 248)
        //   with `op_sel_hi=1, op_sel=0` reads f16 `0x3118` (= 0.1591796875f32), NOT f32 `0.15915494`!
        v_fma_mix_f32 v13, 0.15915494, 1.0, 0.0 op_sel:[0,0,0] op_sel_hi:[1,0,0]

        // Lane 0 stores all 8 results
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v11, 0
        global_store_dword v11, v4, s[0:1] offset:0
        global_store_dword v11, v5, s[0:1] offset:4
        global_store_dword v11, v6, s[0:1] offset:8
        global_store_dword v11, v7, s[0:1] offset:12
        global_store_dword v11, v8, s[0:1] offset:16
        global_store_dword v11, v9, s[0:1] offset:20
        global_store_dword v11, v12, s[0:1] offset:24
        global_store_dword v11, v13, s[0:1] offset:28
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 1);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile fma_mix");
    validate_spirv(&compiled.spirv, "interp_fma_mix");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 64]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    assert_eq!(mem.read_u32(0), Some((-9.5f32).to_bits()));
    assert_eq!(mem.read_u32(4), Some(1.0f32.to_bits()));
    assert_eq!(mem.read_u32(8), Some(0.0f32.to_bits()));
    assert_eq!(mem.read_u32(12), Some(0.0f32.to_bits()));
    assert_eq!(mem.read_u32(16), Some(0xABCD_4000));
    assert_eq!(mem.read_u32(20), Some(0x4300_5678));
    assert_eq!(mem.read_u32(24), Some(1.5f32.to_bits()));
    // f16(0x3118) widened to f32 is exactly `0.1591796875f32` (0x3E230000).
    assert_eq!(mem.read_u32(28), Some(0.159_179_69_f32.to_bits()));
}

/// 2. `v_cmp_class_f32` (all 10 IEEE-754 class bits, VOPC + VOP3 `abs`/`neg`),
///    `v_cmpx_class_f32`, `v_cmp_class_f16`, and `v_cmp_class_f64` (zero `Int64` cap!).
#[test]
fn interp_cmp_class_f32_f16_f64_all_10_bits_and_cmpx() {
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        global_load_dword v2, v1, s[2:3] offset:0
        s_waitcnt vmcnt(0)

        // Exact single-bit mask (1 << lane): every lane 0..9 must match its own class!
        v_lshlrev_b32 v3, v0, 1
        v_cmp_class_f32_e32 vcc_lo, v2, v3
        v_cndmask_b32 v4, 0, 1, vcc_lo

        // Complement mask ((~v3) & 0x3FF): every lane 0..9 must return false (0)!
        v_not_b32 v5, v3
        v_and_b32 v5, v5, 0x3FF
        v_cmp_class_f32_e64 s10, v2, v5
        v_cndmask_b32 v6, 0, 1, s10

        // VOP3 neg modifier on +Inf (lane 9) -> becomes -Inf (bit 2 = 0x004)
        v_cmp_class_f32_e64 s11, -v2, 0x004
        v_cndmask_b32 v7, 0, 1, s11

        // VOP3 abs modifier on -0.0 (lane 5) & +0.0 (lane 6) -> +0.0 (bit 6 = 0x040)
        v_cmp_class_f32_e64 s12, |v2|, 0x040
        v_cndmask_b32 v8, 0, 1, s12

        // Store per-lane pack: v4 | (v6 << 4) | (v7 << 8) | (v8 << 12)
        v_lshlrev_b32 v6, 4, v6
        v_lshlrev_b32 v7, 8, v7
        v_lshlrev_b32 v8, 12, v8
        v_or3_b32 v9, v4, v6, v7
        v_or_b32 v9, v9, v8
        global_store_dword v1, v9, s[0:1] offset:0

        // v_cmp_class_f16 (lo16 = -subnormal 0x8001 -> bit 4 = 0x10)
        // MF-2: inline float mask `0.15915494` (code 248) has f16 bits `0x3118` -> mask `0x118`
        // (includes bit 4 `-subnormal`, excludes bit 1 `qNaN`), whereas f32 bits `0x3E22F983` would
        // give `0x183` (excludes bit 4, includes bit 1)!
        v_mov_b32 v10, 0x3C008001
        v_cmp_class_f16_e64 s13, v10, 0x010
        v_cmp_class_f16_e64 s16, v10, 0.15915494
        v_mov_b32 v19, 0x00007E00
        v_cmp_class_f16_e64 s17, v19, 0.15915494
        v_mov_b32 v12, 0
        v_mov_b32 v13, 0x7FF00000
        v_cmp_class_f64_e64 s14, v[12:13], 0x200
        v_mov_b32 v14, 0xAAAA
        v_mov_b32 v16, 0x042
        v_cmpx_class_f32_e32 v2, v16
        v_mov_b32 v14, 0x7777
        s_mov_b32 exec_lo, 0x3FF
        global_store_dword v1, v14, s[0:1] offset:64

        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s15, vcc_lo
        v_mov_b32 v17, 0
        v_mov_b32 v18, s13
        global_store_dword v17, v18, s[0:1] offset:128
        v_mov_b32 v18, s14
        global_store_dword v17, v18, s[0:1] offset:132
        v_mov_b32 v18, s16
        global_store_dword v17, v18, s[0:1] offset:136
        v_mov_b32 v18, s17
        global_store_dword v17, v18, s[0:1] offset:140
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 10);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile cmp_class");
    validate_spirv(&compiled.spirv, "interp_cmp_class");
    assert!(
        !compiled.manifest.uses_int64,
        "v_cmp_class_f64 must not require Int64"
    );

    let out_addr: u64 = 0x1_0000_0000;
    let in_addr: u64 = 0x2_0000_0000;
    let class_samples: [u32; 10] = [
        0x7F80_0001, // 0: sNaN
        0x7FC0_0000, // 1: qNaN
        0xFF80_0000, // 2: -Inf
        0xBF80_0000, // 3: -1.0 (-normal)
        0x8000_0001, // 4: -subnormal
        0x8000_0000, // 5: -0.0
        0x0000_0000, // 6: +0.0
        0x0000_0001, // 7: +subnormal
        0x3F80_0000, // 8: +1.0 (+normal)
        0x7F80_0000, // 9: +Inf
    ];
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u64(&mut pc, 8, in_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 256])
        .with_psb(in_addr, words_to_le_bytes(&class_samples));
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    for lane in 0..10usize {
        let got = mem.read_u32(lane * 4).unwrap();
        let mut expected = 1u32;
        if lane == 9 {
            expected |= 1 << 8;
        }
        if lane == 5 || lane == 6 {
            expected |= 1 << 12;
        }
        assert_eq!(got, expected, "v_cmp_class_f32 mismatch on class lane {lane}");

        let cmpx_val = mem.read_u32(64 + lane * 4).unwrap();
        let exp_cmpx = if lane == 1 || lane == 6 { 0x7777 } else { 0xAAAA };
        assert_eq!(cmpx_val, exp_cmpx, "v_cmpx_class_f32 mismatch on lane {lane}");
    }
    assert_eq!(
        mem.read_u32(128).unwrap() & 1,
        1,
        "v_cmp_class_f16 lo16 -subnormal"
    );
    assert_eq!(
        mem.read_u32(132).unwrap() & 1,
        1,
        "v_cmp_class_f64 +Inf"
    );
    assert_eq!(
        mem.read_u32(136).unwrap() & 1,
        1,
        "MF-2: v_cmp_class_f16 inline float mask 0.15915494 -> f16 0x3118 matches -subnormal"
    );
    assert_eq!(
        mem.read_u32(140).unwrap() & 1,
        0,
        "MF-2: v_cmp_class_f16 inline float mask 0.15915494 -> f16 0x3118 excludes qNaN"
    );
}

/// 3. SSA dominance across chained early-exit `s_endpgm` branches and internal guarded memory sub-blocks.
#[test]
fn interp_ssa_dominance_early_exit_and_chained_selections() {
    let asm = r#"
        v_mov_b32 v1, 100
        s_cmp_eq_u32 s2, 0
        s_cbranch_scc0 .Lcase1
        v_add_nc_u32 v1, v1, 11
        v_mov_b32 v2, 0
        global_store_dword v2, v1, s[0:1] offset:0
        s_endpgm
    .Lcase1:
        s_cmp_eq_u32 s2, 1
        s_cbranch_scc0 .Lcase2
        v_add_nc_u32 v1, v1, 22
        v_mov_b32 v2, 0
        global_store_dword v2, v1, s[0:1] offset:0
        s_endpgm
    .Lcase2:
        v_add_nc_u32 v1, v1, 33
        v_mov_b32 v2, 0
        global_store_dword v2, v1, s[0:1] offset:0
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 1);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile early-exit CFG");
    validate_spirv(&compiled.spirv, "interp_ssa_early_exit");

    for (sel, expected) in [(0u32, 111u32), (1, 122), (2, 133)] {
        let out_addr: u64 = 0x1_0000_0000;
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_addr);
        put_u32(&mut pc, 8, sel);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_addr, vec![0u8; 16]);
        let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
        assert_eq!(res.memory.psb_buffers[0].read_u32(0), Some(expected), "sel={sel}");
    }
}

/// 4. In-blob `s_swappc_b64` + `s_setpc_b64` subroutine calls:
///    two call sites to the same callee + nested call saving/restoring return PC + self-swap.
#[test]
fn interp_swappc_setpc_nested_and_multi_callsite() {
    let asm = r#"
        // s[0:1] = out BDA, s2 = x (7)
        // inner(a) = 2*a + 3; outer(a) = inner(a) + 10 = 2*a + 13
        // outer(outer(7)) = outer(27) = 67
        s_mov_b32 s10, s2

        s_getpc_b64 s[4:5]
    .Lafter_getpc1:
        s_add_u32 s4, s4, .Louter - .Lafter_getpc1
        s_addc_u32 s5, s5, 0
        s_swappc_b64 s[30:31], s[4:5]

        s_getpc_b64 s[4:5]
    .Lafter_getpc2:
        s_add_u32 s4, s4, .Louter - .Lafter_getpc2
        s_addc_u32 s5, s5, 0
        s_swappc_b64 s[30:31], s[4:5]

        v_mov_b32 v1, 0
        v_mov_b32 v2, s10
        global_store_dword v1, v2, s[0:1] offset:0
        s_endpgm

    .Louter:
        s_mov_b64 s[32:33], s[30:31]
        s_getpc_b64 s[6:7]
    .Lafter_getpc3:
        s_add_u32 s6, s6, .Linner - .Lafter_getpc3
        s_addc_u32 s7, s7, 0
        s_swappc_b64 s[6:7], s[6:7]
        s_add_u32 s10, s10, 10
        s_setpc_b64 s[32:33]

    .Linner:
        s_lshl_b32 s10, s10, 1
        s_add_u32 s10, s10, 3
        s_setpc_b64 s[6:7]
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 1);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile swappc/setpc");
    validate_spirv(&compiled.spirv, "interp_swappc_nested");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u32(&mut pc, 8, 7);
    // Non-zero code_base (push_constants[34..36] = bytes 136..144) verifies relative PC subtraction.
    put_u64(&mut pc, 136, 0x0000_0001_2345_0000);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 16]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    assert_eq!(res.memory.psb_buffers[0].read_u32(0), Some(67));
}

/// 5. External Vertex Shader fetch-program `s_swappc_b64` with `ISG1` Vulkan `Location` inputs.
#[test]
fn compile_vs_external_swappc_fetch_program() {
    let asm = r#"
        s_swappc_b64 s[30:31], s[0:1]
        exp pos0 v4, v5, v6, v7 done
        exp param0 v8, v9, v10, v11
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let mut hdr = synth_header(DecodeStage::Vs, DecodeWave::Wave32, &code, 0);
    hdr.isg1 = vec![
        SignatureElement {
            stream: 0,
            semantic: "POSITION".to_string(),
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
            semantic_index: 0,
            system_value: 0,
            component_type: ComponentType::Uint,
            register: 1,
            mask: 0xF,
            rw_mask: 0xF,
        },
    ];
    let caps = TargetCaps::default();
    let key = caps.default_specialization_key(ShaderStage::Vertex, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile VS fetch swappc");
    validate_spirv(&compiled.spirv, "vs_external_swappc_fetch");
}

/// 6. 64-bit VALU shifts `v_lshlrev_b64`, `v_lshrrev_b64`, `v_ashrrev_i64`
///    with dynamic edge shift counts (`0, 1, 31, 32, 33, 63, 64, 65`) and overlapping registers.
#[test]
fn interp_shift64_valu_edge_counts_and_overlap() {
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        global_load_dword v4, v1, s[4:5] offset:0
        s_waitcnt vmcnt(0)

        v_mul_lo_u32 v10, v0, 24

        // Left shift overwriting shift count reg v4 (v[4:5] = v[2:3] << v4)
        v_mov_b32 v2, s2
        v_mov_b32 v3, s3
        v_mov_b32 v6, v4
        v_lshlrev_b64 v[4:5], v4, v[2:3]
        global_store_dwordx2 v10, v[4:5], s[0:1] offset:0

        // Logical right shift overlapping hi source word (v[3:4] = v[2:3] >>u v6)
        v_lshrrev_b64 v[3:4], v6, v[2:3]
        global_store_dwordx2 v10, v[3:4], s[0:1] offset:8

        // Arithmetic right shift overwriting both source words (v[2:3] = v[2:3] >>s v6)
        v_mov_b32 v2, s2
        v_mov_b32 v3, s3
        v_ashrrev_i64 v[2:3], v6, v[2:3]
        global_store_dwordx2 v10, v[2:3], s[0:1] offset:16
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile shift64");
    validate_spirv(&compiled.spirv, "interp_shift64_valu");
    assert!(
        !compiled.manifest.uses_int64,
        "64-bit VALU shifts must not require Int64"
    );

    let out_addr: u64 = 0x1_0000_0000;
    let cnt_addr: u64 = 0x2_0000_0000;
    let val: u64 = 0x8000_0001_0000_0005;
    let counts: [u32; 8] = [0, 1, 31, 32, 33, 63, 64, 65];
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u64(&mut pc, 8, val);
    put_u64(&mut pc, 16, cnt_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 256])
        .with_psb(cnt_addr, words_to_le_bytes(&counts));
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    for (i, &c) in counts.iter().enumerate() {
        let sh = c & 63;
        let base = i * 24;
        let got_shl = u64::from(mem.read_u32(base).unwrap())
            | (u64::from(mem.read_u32(base + 4).unwrap()) << 32);
        let got_shr = u64::from(mem.read_u32(base + 8).unwrap())
            | (u64::from(mem.read_u32(base + 12).unwrap()) << 32);
        let got_ashr = u64::from(mem.read_u32(base + 16).unwrap())
            | (u64::from(mem.read_u32(base + 20).unwrap()) << 32);

        assert_eq!(got_shl, val.wrapping_shl(sh), "lshlrev count={c}");
        assert_eq!(got_shr, val.wrapping_shr(sh), "lshrrev count={c}");
        assert_eq!(got_ashr, (val as i64).wrapping_shr(sh) as u64, "ashrrev count={c}");
    }
}

/// 7. Cubemap `v_cubeid_f32`, `v_cubesc_f32`, `v_cubetc_f32`, `v_cubema_f32` across all 6 faces,
///    tie-breaking (`Z > Y > X`), signed `v_cubema_f32`, and `-0.0` -> `+0.0` on `v_cubema_f32`.
#[test]
fn interp_cube_family_all_6_faces_and_ties() {
    let asm = r#"
        v_lshlrev_b32 v1, 4, v0
        global_load_dwordx3 v[2:4], v1, s[2:3] offset:0
        s_waitcnt vmcnt(0)

        v_cubeid_f32 v5, v2, v3, v4
        v_cubesc_f32 v6, v2, v3, v4
        v_cubetc_f32 v7, v2, v3, v4
        v_cubema_f32 v8, v2, v3, v4
        global_store_dwordx4 v1, v[5:8], s[0:1] offset:0
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 9);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile cube ops");
    validate_spirv(&compiled.spirv, "interp_cube_family");

    let out_addr: u64 = 0x1_0000_0000;
    let in_addr: u64 = 0x2_0000_0000;
    let cases: [([f32; 3], [u32; 4]); 9] = [
        ([4.0, 1.0, 2.0], [0.0f32.to_bits(), (-2.0f32).to_bits(), (-1.0f32).to_bits(), 8.0f32.to_bits()]),
        ([-4.0, 1.0, 2.0], [1.0f32.to_bits(), 2.0f32.to_bits(), (-1.0f32).to_bits(), (-8.0f32).to_bits()]),
        ([1.0, 5.0, 2.0], [2.0f32.to_bits(), 1.0f32.to_bits(), 2.0f32.to_bits(), 10.0f32.to_bits()]),
        ([1.0, -5.0, 2.0], [3.0f32.to_bits(), 1.0f32.to_bits(), (-2.0f32).to_bits(), (-10.0f32).to_bits()]),
        ([1.0, 2.0, 6.0], [4.0f32.to_bits(), 1.0f32.to_bits(), (-2.0f32).to_bits(), 12.0f32.to_bits()]),
        ([1.0, 2.0, -6.0], [5.0f32.to_bits(), (-1.0f32).to_bits(), (-2.0f32).to_bits(), (-12.0f32).to_bits()]),
        ([3.0, 3.0, -3.0], [5.0f32.to_bits(), (-3.0f32).to_bits(), (-3.0f32).to_bits(), (-6.0f32).to_bits()]),
        ([3.0, 3.0, 1.0], [2.0f32.to_bits(), 3.0f32.to_bits(), 1.0f32.to_bits(), 6.0f32.to_bits()]),
        ([-0.0, -0.0, -0.0], [4.0f32.to_bits(), (-0.0f32).to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits()]),
    ];
    let mut in_words = Vec::with_capacity(9 * 4);
    for (xyz, _) in &cases {
        in_words.push(xyz[0].to_bits());
        in_words.push(xyz[1].to_bits());
        in_words.push(xyz[2].to_bits());
        in_words.push(0);
    }
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u64(&mut pc, 8, in_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 256])
        .with_psb(in_addr, words_to_le_bytes(&in_words));
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    for (i, (_, exp)) in cases.iter().enumerate() {
        let base = i * 16;
        let got = [
            mem.read_u32(base).unwrap(),
            mem.read_u32(base + 4).unwrap(),
            mem.read_u32(base + 8).unwrap(),
            mem.read_u32(base + 12).unwrap(),
        ];
        assert_eq!(got, *exp, "cube case {i} mismatch");
    }
}

/// 8. Special source operands `235..=239` (`src_pops_exiting_wave_id` etc.) and
///    16-bit integer comparisons (`v_cmp_eq_u16`, `v_cmp_lt_u16`, `v_cmp_lt_i16`, `v_cmpx_eq_u16`).
#[test]
fn interp_src_235_to_239_and_cmp_u16_i16() {
    let asm = r#"
        s_mov_b32 s4, src_shared_base
        s_mov_b32 s5, src_shared_limit
        s_mov_b32 s6, src_private_base
        s_mov_b32 s7, src_private_limit
        s_mov_b32 s8, src_pops_exiting_wave_id
        s_or_b32 s9, s4, s5
        s_or_b32 s9, s9, s6
        s_or_b32 s9, s9, s7
        s_or_b32 s9, s9, s8

        // lo16 = 5 on both (hi16 differs: 0xAAAA vs 0xBBBB -> proves high bits are ignored!)
        v_mov_b32 v1, 0xAAAA0005
        v_mov_b32 v2, 0xBBBB0005
        v_cmp_eq_u16_e32 vcc_lo, v1, v2
        v_cndmask_b32 v3, 0, 1, vcc_lo
        // lo16 = 0xFFFF (-1i16 / 65535u16) vs 0x0001 (+1)
        v_mov_b32 v11, 0x1234FFFF
        v_mov_b32 v12, 0x56780001
        v_cmp_lt_u16_e64 s10, v11, v12
        v_cndmask_b32 v4, 0, 1, s10
        v_cmp_lt_i16_e64 s11, v11, v12
        v_cndmask_b32 v5, 0, 1, s11

        v_mov_b32 v6, 0x1234
        v_mov_b32 v7, 0
        v_cmpx_eq_u16_e32 v0, v7
        v_mov_b32 v6, 0x5678
        s_mov_b32 exec_lo, 0x3

        v_lshlrev_b32 v8, 2, v0
        global_store_dword v8, v6, s[0:1] offset:16
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s12, vcc_lo
        v_mov_b32 v9, 0
        v_mov_b32 v10, s9
        global_store_dword v9, v10, s[0:1] offset:0
        global_store_dword v9, v3, s[0:1] offset:4
        global_store_dword v9, v4, s[0:1] offset:8
        global_store_dword v9, v5, s[0:1] offset:12
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 2);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile src239 + cmp_u16");
    validate_spirv(&compiled.spirv, "interp_src239_cmp_u16");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 64]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp run");
    let mem = &res.memory.psb_buffers[0];

    assert_eq!(mem.read_u32(0), Some(0), "src 235..=239 must read as 0");
    assert_eq!(mem.read_u32(4), Some(1), "v_cmp_eq_u16 lo16 5 == 5");
    assert_eq!(mem.read_u32(8), Some(0), "v_cmp_lt_u16 lo16 65535 < 1");
    assert_eq!(mem.read_u32(12), Some(1), "v_cmp_lt_i16 lo16 -1 < 1");
    assert_eq!(mem.read_u32(16), Some(0x5678), "v_cmpx_eq_u16 lane 0 kept");
    assert_eq!(mem.read_u32(20), Some(0x1234), "v_cmpx_eq_u16 lane 1 masked");
}

/// 9 (SF-2). Wave64 `v_cmpx_class_f32` & `v_cmpx_eq_u16` across both lo32 (`0..31`) and hi32
///    (`32..63`) lanes, plus raw VOP3 `op_sel:[1,1]` hi16 tests for `v_cmp_class_f16`,
///    `v_cmp_lt_u16`, and `v_cmp_lt_i16`.
#[test]
fn interp_wave64_cmpx_and_vop3_opsel_hi16() {
    // Part A: Wave64 (64 lanes) v_cmpx_class_f32 + v_cmpx_eq_u16
    let asm_w64 = r#"
        v_lshlrev_b32 v1, 2, v0
        // Lane 5 and Lane 40 get -0.0 (bit 5 = 0x20), all others get +1.0 (bit 8 = 0x100)
        v_mov_b32 v2, 0x3F800000
        v_cmp_eq_u32 vcc, v0, 5
        v_cndmask_b32 v2, v2, 0x80000000, vcc
        v_cmp_eq_u32 vcc, v0, 40
        v_cndmask_b32 v2, v2, 0x80000000, vcc

        v_mov_b32 v3, 0x1111
        v_mov_b32 v4, 0x020
        s_mov_b64 s[8:9], exec
        v_cmpx_class_f32_e32 v2, v4
        v_mov_b32 v3, 0x2222
        s_mov_b64 exec, s[8:9]
        global_store_dword v1, v3, s[0:1] offset:0

        // v_cmpx_eq_u16 keeping only lane 3 and lane 55
        v_mov_b32 v5, 0x3333
        v_mov_b32 v6, 99
        v_cmp_eq_u32 vcc, v0, 3
        v_cndmask_b32 v6, v6, 7, vcc
        v_cmp_eq_u32 vcc, v0, 55
        v_cndmask_b32 v6, v6, 7, vcc
        v_mov_b32 v7, 7
        v_cmpx_eq_u16_e32 v6, v7
        v_mov_b32 v5, 0x4444
        s_mov_b64 exec, s[8:9]
        global_store_dword v1, v5, s[0:1] offset:256
        s_endpgm
    "#;
    let (code64, decoded64) = decode_asm(asm_w64, DecodeWave::Wave64);
    let hdr64 = synth_header(DecodeStage::Cs, DecodeWave::Wave64, &code64, 64);
    let caps64 = caps_cs(64);
    let key64 = caps64.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    let compiled64 = compile_program_with_header(&decoded64, &hdr64, &key64).expect("compile w64");
    validate_spirv(&compiled64.spirv, "interp_wave64_cmpx");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env64 = DispatchEnv::new()
        .with_push_constants(pc.clone())
        .with_psb(out_addr, vec![0u8; 512]);
    let res64 = run_compute(&compiled64.spirv, &strict_cfg(64), &env64).expect("run w64");
    let mem64 = &res64.memory.psb_buffers[0];
    for lane in 0..64usize {
        let exp_cls = if lane == 5 || lane == 40 { 0x2222 } else { 0x1111 };
        assert_eq!(mem64.read_u32(lane * 4), Some(exp_cls), "w64 cmpx_class lane {lane}");
        let exp_u16 = if lane == 3 || lane == 55 { 0x4444 } else { 0x3333 };
        assert_eq!(mem64.read_u32(256 + lane * 4), Some(exp_u16), "w64 cmpx_u16 lane {lane}");
    }

    // Part B: Raw VOP3 `op_sel:[1,1]` hi16 selection for `v_cmp_class_f16`, `v_cmp_lt_u16`, `v_cmp_lt_i16`.
    // VOP3 word0: (0x35 << 26) | (opc << 16) | (op_sel=0b0011 << 11) | sdst
    // VOP3 word1: src0 | (src1 << 9)
    //   v1 = 0xFC00_3C00 (hi16 = -Inf f16 = bit 2 = 0x004; lo16 = +1.0 = bit 8 = 0x100)
    //   v2 = 0x0004_0100 (hi16 = 0x004; lo16 = 0x100)
    //   v3 = 0xFFFF_0001 (hi16 = 0xFFFF = -1i16/65535u16; lo16 = 1)
    //   v4 = 0x0001_FFFF (hi16 = 1; lo16 = 0xFFFF)
    let w0_cls_hi = (0x35u32 << 26) | (0x08Fu32 << 16) | (0b0011u32 << 11) | 10; // s10 = class(v1.hi, v2.hi)
    let w1_cls_hi = (256 + 1) | ((256 + 2) << 9);
    let w0_cls_mismatch = (0x35u32 << 26) | (0x08Fu32 << 16) | (0b0001u32 << 11) | 11; // s11 = class(v1.hi=-Inf, v2.lo=0x100) -> 0
    let w1_cls_mismatch = w1_cls_hi;
    let w0_ltu_hi = (0x35u32 << 26) | (0x0A9u32 << 16) | (0b0011u32 << 11) | 12; // s12 = u16(v3.hi=65535 < v4.hi=1) -> 0
    let w1_ltu_hi = (256 + 3) | ((256 + 4) << 9);
    let w0_lti_hi = (0x35u32 << 26) | (0x089u32 << 16) | (0b0011u32 << 11) | 13; // s13 = i16(v3.hi=-1 < v4.hi=1) -> 1
    let w1_lti_hi = w1_ltu_hi;
    let asm_hi = format!(
        r#"
        v_mov_b32 v1, 0xFC003C00
        v_mov_b32 v2, 0x00040100
        v_mov_b32 v3, 0xFFFF0001
        v_mov_b32 v4, 0x0001FFFF
        .long {w0_cls_hi:#x}, {w1_cls_hi:#x}
        .long {w0_cls_mismatch:#x}, {w1_cls_mismatch:#x}
        .long {w0_ltu_hi:#x}, {w1_ltu_hi:#x}
        .long {w0_lti_hi:#x}, {w1_lti_hi:#x}
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s14, vcc_lo
        v_mov_b32 v9, 0
        v_mov_b32 v5, s10
        v_mov_b32 v6, s11
        v_mov_b32 v7, s12
        v_mov_b32 v8, s13
        global_store_dword v9, v5, s[0:1] offset:0
        global_store_dword v9, v6, s[0:1] offset:4
        global_store_dword v9, v7, s[0:1] offset:8
        global_store_dword v9, v8, s[0:1] offset:12
        s_endpgm
    "#
    );
    let (code_hi, decoded_hi) = decode_asm(&asm_hi, DecodeWave::Wave32);
    let hdr_hi = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code_hi, 1);
    let caps32 = caps_cs(32);
    let key32 = caps32.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled_hi = compile_program_with_header(&decoded_hi, &hdr_hi, &key32).expect("compile opsel hi16");
    validate_spirv(&compiled_hi.spirv, "interp_vop3_opsel_hi16");

    let env_hi = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 64]);
    let res_hi = run_compute(&compiled_hi.spirv, &strict_cfg(32), &env_hi).expect("run hi16");
    let mem_hi = &res_hi.memory.psb_buffers[0];
    assert_eq!(mem_hi.read_u32(0).unwrap() & 1, 1, "v_cmp_class_f16 op_sel:[1,1] -Inf & 0x004");
    assert_eq!(mem_hi.read_u32(4).unwrap() & 1, 0, "v_cmp_class_f16 op_sel:[1,0] -Inf & 0x100");
    assert_eq!(mem_hi.read_u32(8).unwrap() & 1, 0, "v_cmp_lt_u16 op_sel:[1,1] 65535 < 1");
    assert_eq!(mem_hi.read_u32(12).unwrap() & 1, 1, "v_cmp_lt_i16 op_sel:[1,1] -1 < 1");
}

/// 10 (Part B1). `v_ldexp_f32` and `v_ldexp_f16`: normal, subnormal, `±0.0`, `±Inf`, `NaN`,
///    large overflow/underflow exponents, and extreme `i32::MIN`/`i32::MAX` exponents.
#[test]
fn interp_ldexp_f32_and_f16_edge_cases() {
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        global_load_dword v2, v1, s[2:3] offset:0
        global_load_dword v3, v1, s[2:3] offset:64
        s_waitcnt vmcnt(0)

        v_ldexp_f32 v4, v2, v3
        global_store_dword v1, v4, s[0:1] offset:0

        // v_ldexp_f16: lane 0 tests lo16=1.5 (0x3E00) * 2^3 = 12.0 (0x4A00),
        //              lane 1 tests subnormal 0x0001 * 2^10 = 0x0400,
        //              lane 2 tests 1.0 (0x3C00) * 2^-30 = +0.0 (0x0000),
        //              lane 3 tests -1.0 (0xBC00) * 2^40 = -Inf (0xFC00)
        global_load_dword v5, v1, s[2:3] offset:128
        global_load_dword v6, v1, s[2:3] offset:192
        s_waitcnt vmcnt(0)
        v_ldexp_f16 v7, v5, v6
        global_store_dword v1, v7, s[0:1] offset:64
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 10);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile ldexp");
    validate_spirv(&compiled.spirv, "interp_ldexp");

    let out_addr: u64 = 0x1_0000_0000;
    let in_addr: u64 = 0x2_0000_0000;
    let mut in_buf = vec![0u8; 256];
    let f32_cases: [(u32, i32, u32); 10] = [
        (1.5f32.to_bits(), 3, 12.0f32.to_bits()),          // normal +exp
        (1.5f32.to_bits(), -2, 0.375f32.to_bits()),        // normal -exp
        (0x0000_0001, 23, 0x0080_0000),                    // min subnormal (2^-149) * 2^23 -> min normal (2^-126)
        (0x0080_0000, -1, 0x0040_0000),                    // min normal * 2^-1 -> max subnormal/2
        (0x8000_0000, 100, 0x8000_0000),                   // -0.0 preserves sign
        (0x7F80_0000, -200, 0x7F80_0000),                  // +Inf stays +Inf
        (0x7FC0_0000, 5, 0x7FC0_0000),                     // qNaN stays NaN
        (1.0f32.to_bits(), 500, 0x7F80_0000),              // overflow -> +Inf
        ((-1.0f32).to_bits(), i32::MIN, 0x8000_0000),      // i32::MIN underflow -> -0.0
        (1.0f32.to_bits(), i32::MAX, 0x7F80_0000),         // i32::MAX overflow -> +Inf
    ];
    for (i, &(x, e, _)) in f32_cases.iter().enumerate() {
        put_u32(&mut in_buf, i * 4, x);
        put_u32(&mut in_buf, 64 + i * 4, e as u32);
    }
    let f16_cases: [(u32, i32, u16); 4] = [
        (0x3E00, 3, 0x4A00),   // 1.5 * 8 = 12.0
        (0x0001, 10, 0x0400),  // min f16 subnormal * 2^10 = min f16 normal
        (0x3C00, -30, 0x0000), // 1.0 * 2^-30 -> +0.0
        (0xBC00, 40, 0xFC00),  // -1.0 * 2^40 -> -Inf
    ];
    for (i, &(x, e, _)) in f16_cases.iter().enumerate() {
        put_u32(&mut in_buf, 128 + i * 4, x);
        put_u32(&mut in_buf, 192 + i * 4, e as u32);
    }

    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u64(&mut pc, 8, in_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 128])
        .with_psb(in_addr, in_buf);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run ldexp");
    let mem = &res.memory.psb_buffers[0];
    for (i, &(_, _, exp)) in f32_cases.iter().enumerate() {
        let got = mem.read_u32(i * 4).unwrap();
        if (exp & 0x7FFF_FFFF) > 0x7F80_0000 {
            assert!((got & 0x7FFF_FFFF) > 0x7F80_0000, "ldexp_f32 case {i} expected NaN");
        } else {
            assert_eq!(got, exp, "ldexp_f32 case {i} mismatch");
        }
    }
    for (i, &(_, _, exp16)) in f16_cases.iter().enumerate() {
        let got = mem.read_u32(64 + i * 4).unwrap() as u16;
        assert_eq!(got, exp16, "ldexp_f16 case {i} mismatch");
    }
}

/// 11 (Part B2). `v_pk_fmac_f16`: VGPR dual-f16 FMA and float inline constant (`1.0` -> lo=1.0, hi=+0.0).
#[test]
fn interp_pk_fmac_f16_vgpr_and_inline_const() {
    let asm = r#"
        // v1 = (lo = 2.0 = 0x4000, hi = -3.0 = 0xC200)
        // v2 = (lo = 4.0 = 0x4400, hi =  2.0 = 0x4000)
        // v3 = (lo = 1.0 = 0x3C00, hi =  1.5 = 0x3E00)
        // v_pk_fmac_f16 v3, v1, v2 => lo = 2*4+1 = 9.0 (0x4880), hi = -3*2+1.5 = -4.5 (0xC480)
        v_mov_b32 v1, 0xC2004000
        v_mov_b32 v2, 0x40004400
        v_mov_b32 v3, 0x3E003C00
        v_pk_fmac_f16 v3, v1, v2

        // Float inline constant `1.0` occupies lo16 = 1.0, hi16 = +0.0!
        // v4 = (lo = 0.5 = 0x3800, hi = 5.0 = 0x4500)
        // v_pk_fmac_f16 v4, 1.0, v2 => lo = 1.0*4.0+0.5 = 4.5 (0x4480), hi = 0.0*2.0+5.0 = 5.0 (0x4500)
        v_mov_b32 v4, 0x45003800
        v_pk_fmac_f16 v4, 1.0, v2

        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s4, vcc_lo
        v_mov_b32 v5, 0
        global_store_dword v5, v3, s[0:1] offset:0
        global_store_dword v5, v4, s[0:1] offset:4
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 1);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile pk_fmac_f16");
    validate_spirv(&compiled.spirv, "interp_pk_fmac_f16");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 32]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run pk_fmac_f16");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0), Some(0xC480_4880), "v_pk_fmac_f16 vgpr");
    assert_eq!(mem.read_u32(4), Some(0x4500_4480), "v_pk_fmac_f16 inline 1.0 (hi16=+0.0)");
}

/// 12 (Part B3). `s_sethalt 0` (no-op) continues execution; `s_sethalt 1` terminates the wave cleanly.
#[test]
fn interp_s_sethalt_zero_and_one() {
    let asm = r#"
        s_sethalt 0
        v_mov_b32 v1, 0
        v_mov_b32 v2, 0x12345678
        global_store_dword v1, v2, s[0:1] offset:0
        s_sethalt 1
        v_mov_b32 v2, 0xBAD0BAD0
        global_store_dword v1, v2, s[0:1] offset:4
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 1);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile s_sethalt");
    validate_spirv(&compiled.spirv, "interp_s_sethalt");

    let out_addr: u64 = 0x1_0000_0000;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, vec![0u8; 32]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run s_sethalt");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0), Some(0x1234_5678), "store after s_sethalt 0 executes");
    assert_eq!(mem.read_u32(4), Some(0), "store after s_sethalt 1 must not execute");
}

/// 13 (Part B4). `global_atomic_fmin`/`fmax` and `buffer_atomic_fmin`/`fmax`:
///    multi-lane contention across 8 lanes, `NaN` preservation of non-NaN, unaligned-address drop,
///    and OOB buffer drop — with zero `ShaderAtomicFloat2EXT` dependency.
#[test]
fn interp_global_and_buffer_atomic_fmin_fmax() {
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        global_load_dword v2, v1, s[2:3] offset:0
        s_waitcnt vmcnt(0)

        // All 8 lanes contend on out[0] (global_atomic_fmin glc) and out[4] (global_atomic_fmax)
        v_mov_b32 v3, 0
        global_atomic_fmin v4, v3, v2, s[0:1] offset:0 glc
        global_atomic_fmax v3, v2, s[0:1] offset:4
        s_waitcnt vmcnt(0)

        // Lane 0 tests unaligned global_atomic_fmax at offset 9 (must drop & return 0!)
        // and buffer_atomic_fmin (in-bounds offset 12, OOB offset 16) via raw V# in s[4:7].
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s8, vcc_lo
        v_mov_b32 v5, 0x42C80000 // 100.0
        global_atomic_fmax v6, v3, v5, s[0:1] offset:9 glc
        s_waitcnt vmcnt(0)
        global_store_dword v3, v6, s[0:1] offset:20

        // buffer_atomic_fmin at offset 12 (in bounds of 16-byte buffer) & offset 16 (OOB -> 0)
        v_mov_b32 v7, 0xC0A00000 // -5.0
        buffer_atomic_fmin v7, off, s[4:7], 0 offset:12 glc
        v_mov_b32 v8, 0xC1200000 // -10.0
        buffer_atomic_fmin v8, off, s[4:7], 0 offset:16 glc
        s_waitcnt vmcnt(0)
        global_store_dword v3, v7, s[0:1] offset:24
        global_store_dword v3, v8, s[0:1] offset:28
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile atomic_fminmax");
    validate_spirv(&compiled.spirv, "interp_atomic_fminmax");

    let out_addr: u64 = 0x1_0000_0000;
    let in_addr: u64 = 0x2_0000_0000;
    // 8 lane values: [3.0, -2.5, NaN, 7.25, -0.0, 0.0, 1.5, -1.0]
    // min = -2.5, max = 7.25
    let lane_vals: [u32; 8] = [
        3.0f32.to_bits(),
        (-2.5f32).to_bits(),
        0x7FC0_0000,
        7.25f32.to_bits(),
        0x8000_0000,
        0x0000_0000,
        1.5f32.to_bits(),
        (-1.0f32).to_bits(),
    ];
    let mut out_init = vec![0u8; 64];
    put_u32(&mut out_init, 0, 10.0f32.to_bits());    // initial global fmin seed
    put_u32(&mut out_init, 4, (-10.0f32).to_bits()); // initial global fmax seed
    put_u32(&mut out_init, 8, 0x3F80_0000);          // sentinel untouched by unaligned offset 9
    put_u32(&mut out_init, 12, 2.0f32.to_bits());    // initial buffer_atomic_fmin seed

    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_addr);
    put_u64(&mut pc, 8, in_addr);
    // Raw buffer V# in s[4:7]: base = out_addr, num_records = 16 bytes, w3 = 0x00020000 (TYPE=0)
    put_u32(&mut pc, 16, out_addr as u32);
    put_u32(&mut pc, 20, ((out_addr >> 32) & 0xFFFF) as u32);
    put_u32(&mut pc, 24, 16);
    put_u32(&mut pc, 28, 0x0002_0000);

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_addr, out_init)
        .with_psb(in_addr, words_to_le_bytes(&lane_vals));
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("run atomic_fminmax");
    let mem = &res.memory.psb_buffers[0];
    assert_eq!(mem.read_u32(0), Some((-2.5f32).to_bits()), "global_atomic_fmin across 8 lanes");
    assert_eq!(mem.read_u32(4), Some(7.25f32.to_bits()), "global_atomic_fmax across 8 lanes");
    assert_eq!(mem.read_u32(8), Some(0x3F80_0000), "unaligned global_atomic_fmax leaves mem untouched");
    assert_eq!(mem.read_u32(12), Some((-5.0f32).to_bits()), "buffer_atomic_fmin in-bounds updates mem");
    assert_eq!(mem.read_u32(20), Some(0), "unaligned global_atomic_fmax glc returns 0");
    assert_eq!(mem.read_u32(24), Some(2.0f32.to_bits()), "buffer_atomic_fmin glc returns old 2.0");
    assert_eq!(mem.read_u32(28), Some(0), "OOB buffer_atomic_fmin glc returns 0");
}

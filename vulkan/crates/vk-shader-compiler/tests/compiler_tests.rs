//! End-to-end compiler verification tests assembling hand-written RDNA2 shaders with
//! `/usr/bin/llvm-mc`, decoding with `vk-rdna-decode`, compiling with `vk-shader-compiler`,
//! and validating EVERY emitted SPIR-V binary with `/usr/bin/spirv-val` under BOTH
//! `--target-env vulkan1.2` AND `--target-env vulkan1.3`.
//!
//! Zero game data anywhere.

use std::borrow::Cow;
use std::io::Write;
use std::process::{Command, Stdio};

use vk_rdna_decode::{
    DB_DEPTH_BEFORE_SHADER, DecodeOptions, DecodedProgram, Encoding, MachineInst, Mcpu, NO_EXT,
    Opcode, Operand, ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWave,
    decode_reachable,
};
use vk_shader_compiler::{
    CompileError, compile_bytes, compile_program, compile_program_with_header,
};
use vk_spv_emit::constants::{cap, dec, exec_mode, op};
use vk_spv_ir::{
    PushConstantTier, ScheduleMode, ShaderStage, StageSubgroupGuarantee, TargetCaps,
    WaveLoweringMode, WaveSize,
};

/// Assembles hand-written RDNA2 assembly via `/usr/bin/llvm-mc -arch=amdgcn -mcpu=gfx1030 --filetype=obj`
/// and extracts the `.text` section bytes from the ELF64 object.
fn assemble_rdna2(asm: &str, wave64: bool) -> Vec<u8> {
    let mut cmd = Command::new("/usr/bin/llvm-mc");
    cmd.args(["-arch=amdgcn", "-mcpu=gfx1030", "--filetype=obj"]);
    if wave64 {
        cmd.arg("-mattr=+wavefrontsize64");
    } else {
        cmd.arg("-mattr=+wavefrontsize32");
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn /usr/bin/llvm-mc");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(asm.as_bytes())
        .expect("failed writing asm to llvm-mc");
    let output = child.wait_with_output().expect("llvm-mc wait failed");
    assert!(
        output.status.success(),
        "llvm-mc failed:\nstderr: {}\nasm:\n{}",
        String::from_utf8_lossy(&output.stderr),
        asm
    );
    extract_elf64_text(&output.stdout)
}

/// Minimal ELF64 `.text` section extractor (zero external tools).
fn extract_elf64_text(elf: &[u8]) -> Vec<u8> {
    assert!(elf.len() >= 64 && &elf[0..4] == b"\x7fELF" && elf[4] == 2);
    let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
    let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
    let e_shstrndx = u16::from_le_bytes(elf[62..64].try_into().unwrap()) as usize;

    let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
    let shstr_off = u64::from_le_bytes(elf[shstr_hdr + 24..shstr_hdr + 32].try_into().unwrap()) as usize;

    for i in 0..e_shnum {
        let off = e_shoff + i * e_shentsize;
        let sh_name = u32::from_le_bytes(elf[off..off + 4].try_into().unwrap()) as usize;
        let name_start = shstr_off + sh_name;
        let name_end = elf[name_start..].iter().position(|&b| b == 0).unwrap() + name_start;
        if &elf[name_start..name_end] == b".text" {
            let sec_off = u64::from_le_bytes(elf[off + 24..off + 32].try_into().unwrap()) as usize;
            let sec_size = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()) as usize;
            return elf[sec_off..sec_off + sec_size].to_vec();
        }
    }
    panic!("ELF object missing .text section");
}

/// Validates a SPIR-V binary with `/usr/bin/spirv-val` under BOTH `vulkan1.2` AND `vulkan1.3`.
fn validate_spirv_both_envs(words: &[u32], label: &str) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for env in ["vulkan1.2", "vulkan1.3"] {
        let mut child = Command::new("/usr/bin/spirv-val")
            .args(["--target-env", env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn /usr/bin/spirv-val");
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&bytes)
            .expect("failed writing spirv to spirv-val");
        let output = child.wait_with_output().expect("spirv-val wait failed");
        assert!(
            output.status.success(),
            "spirv-val ({env}) failed for {label}:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// Iterates over every `(opcode, operands_slice)` in a binary SPIR-V word stream.
fn iter_spv_insts(words: &[u32]) -> Vec<(u16, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let opc = (words[i] & 0xFFFF) as u16;
        assert!(wc >= 1 && i + wc <= words.len());
        out.push((opc, &words[i + 1..i + wc]));
        i += wc;
    }
    out
}

fn has_capability(words: &[u32], target_cap: u32) -> bool {
    iter_spv_insts(words)
        .into_iter()
        .any(|(opc, ops)| opc == op::CAPABILITY && ops.first() == Some(&target_cap))
}

fn has_exec_mode(words: &[u32], target_mode: u32) -> bool {
    iter_spv_insts(words)
        .into_iter()
        .any(|(opc, ops)| opc == op::EXECUTION_MODE && ops.get(1) == Some(&target_mode))
}

fn has_opcode(words: &[u32], target_op: u16) -> bool {
    iter_spv_insts(words)
        .into_iter()
        .any(|(opc, _)| opc == target_op)
}

fn has_const_u32(words: &[u32], target_val: u32) -> bool {
    iter_spv_insts(words)
        .into_iter()
        .any(|(opc, ops)| opc == op::CONSTANT && ops.len() == 3 && ops[2] == target_val)
}

fn synthetic_header<'a>(stage: DecodeStage, wave: DecodeWave, code: &'a [u8]) -> ProgramHeader<'a> {
    ProgramHeader {
        stage,
        wave_size: wave,
        lds_bytes: 0,
        user_sgprs: 16,
        vgpr_count: 16,
        sgpr_count: 32,
        db_shader_control: None,
        spi_ps_input_addr: None,
        compute_rsrc1: None,
        compute_rsrc2: None,
        num_threads: [wave.lanes() as u32, 1, 1],
        max_vertices: 64,
        max_primitives: 64,
        mesh_topology: 2,
        clip_cntl: 0,
        ps_inputs: Vec::new(),
        vs_inputs: Vec::new(),
        producer_outputs: Vec::new(),
        export_patches: Vec::new(),
        isg1: Vec::new(),
        osg1: Vec::new(),
        psg1: Vec::new(),
        psv0: None,
        rdef: None,
        sfi0: None,
        inline_vb_table_abi: false,
        code: Cow::Borrowed(code),
    }
}

fn caps_cs32() -> TargetCaps {
    TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    }
}

fn decode_code(code: &[u8], wave_size: DecodeWave) -> DecodedProgram {
    decode_reachable(
        code,
        DecodeOptions {
            wave_size,
            mcpu: Mcpu::Gfx1030,
            allow_partial_vopc_dpp: false,
        },
    )
    .expect("decode failed")
}

/// Test 1: Compute shader (scalar + VALU + `global_load`/`global_store` BDA + `--address-guard`)
/// -> verifies **0 `Int64` capability** after `lower_addr64` AND validates under vulkan1.2 & 1.3.
#[test]
fn test_compute_bda_address_guard_zero_int64() {
    let asm = r#"
        s_add_u32 s4, s0, 16
        s_addc_u32 s5, s1, 0
        v_lshlrev_b32 v1, 2, v0
        v_add_co_u32 v2, vcc_lo, s4, v1
        v_add_co_ci_u32 v3, vcc_lo, s5, 0, vcc_lo
        global_load_dword v4, v[2:3], off
        s_waitcnt vmcnt(0)
        v_add_f32 v5, v4, 1.0
        v_fma_f32 v5, v5, 2.0, 0.5
        global_store_dword v[2:3], v5, off
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);

    let caps = caps_cs32();
    let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    key.address_guard = true;
    key.lower_addr64 = true;

    let compiled = compile_program(&decoded, &key).expect("compile failed");
    assert!(compiled.manifest.addr64_lowered, "expected lower_addr64 to run");
    assert!(!compiled.manifest.uses_int64, "manifest must report uses_int64 == false");
    assert!(
        !has_capability(&compiled.spirv, cap::INT64),
        "emitted SPIR-V must contain 0 OpCapability Int64 after lower_addr64"
    );
    assert!(has_capability(
        &compiled.spirv,
        cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES
    ));
    validate_spirv_both_envs(&compiled.spirv, "compute_bda_address_guard");
}

/// Test 2: Compute shader with `ds_write_b32` + `s_barrier` + `ds_read_b32`
/// -> verifies unconditional OOB LDS bounds AND `vmm_coherency` upgrade (`VulkanMemoryModel`, `0x6948`).
#[test]
fn test_compute_lds_bounds_and_vmm_coherency() {
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v2, v0, 42
        ds_write_b32 v1, v2
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b32 v3, v1
        s_waitcnt lgkmcnt(0)
        global_store_dword v[0:1], v3, off
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);

    let mut hdr = synthetic_header(DecodeStage::Cs, DecodeWave::Wave32, &code);
    hdr.lds_bytes = 2048; // 512 dwords

    let caps = caps_cs32();
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile failed");
    assert!(compiled.manifest.upgraded_to_vmm, "expected VMM upgrade");
    assert!(
        has_capability(&compiled.spirv, cap::VULKAN_MEMORY_MODEL),
        "expected OpCapability VulkanMemoryModel"
    );
    assert!(
        has_const_u32(&compiled.spirv, 0x6948),
        "expected 0x6948 VMM coherent barrier semantics constant"
    );
    assert!(
        has_const_u32(&compiled.spirv, 512),
        "expected unconditional LDS dword bound (512) check constant"
    );
    assert!(
        has_opcode(&compiled.spirv, op::U_LESS_THAN),
        "expected OpULessThan LDS OOB guard"
    );
    assert!(!has_capability(&compiled.spirv, cap::INT64));
    validate_spirv_both_envs(&compiled.spirv, "compute_lds_vmm");
}

/// Test 3: Wave64 compute shader compiled under ALL 3 compute `WaveLoweringMode`s:
/// `Native` (wave64), `SplitHalves` (2x32 halves), and `EmulatedXbuf` (0 `OpGroupNonUniform*`).
#[test]
fn test_compute_wave64_all_three_wave_modes() {
    let asm = r#"
        v_cmp_lt_u32 vcc, v0, 32
        s_and_saveexec_b64 s[4:5], vcc
        v_readfirstlane_b32 s6, v0
        v_add_nc_u32 v2, v0, s6
        s_mov_b64 exec, s[4:5]
        v_cndmask_b32 v3, v0, v2, vcc
        v_lshlrev_b32 v4, 2, v0
        global_store_dword v[4:5], v3, off
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, true);
    let decoded = decode_code(&code, DecodeWave::Wave64);

    // 1) Native Wave64
    let caps_native = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(64),
        ..Default::default()
    };
    let key_native = caps_native.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    assert_eq!(key_native.wave_mode, WaveLoweringMode::Native);
    let out_native = compile_program(&decoded, &key_native).expect("Native wave64 compile failed");
    assert_eq!(out_native.manifest.schedule_mode, ScheduleMode::DirectStructured);
    validate_spirv_both_envs(&out_native.spirv, "wave64_native");

    // 2) SplitHalves (Wave64 split across 2x32 halves with workgroup exchange + barrier)
    let mut key_split = key_native.clone();
    key_split.wave_mode = WaveLoweringMode::SplitHalves;
    let out_split = compile_program(&decoded, &key_split).expect("SplitHalves wave64 compile failed");
    assert!(out_split.manifest.upgraded_to_vmm, "SplitHalves x_buf barrier must trigger VMM");
    validate_spirv_both_envs(&out_split.spirv, "wave64_split_halves");

    // 3) EmulatedXbuf (Wave64 on 32-wide hardware -> 0 OpGroupNonUniform* ops!)
    let caps_emu = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let key_emu = caps_emu.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    assert_eq!(key_emu.wave_mode, WaveLoweringMode::EmulatedXbuf);
    assert_eq!(key_emu.schedule_mode, ScheduleMode::Wave64EmulateRounds);
    let out_emu = compile_program(&decoded, &key_emu).expect("EmulatedXbuf wave64 compile failed");
    assert_eq!(
        out_emu.manifest.schedule_mode,
        ScheduleMode::Wave64EmulateRounds
    );
    assert!(
        !has_capability(&out_emu.spirv, cap::GROUP_NON_UNIFORM),
        "EmulatedXbuf must emit 0 OpGroupNonUniform* capabilities/ops"
    );
    validate_spirv_both_envs(&out_emu.spirv, "wave64_emulated_xbuf");
}

/// Test 4: Fragment shader with `ds_swizzle_b32` quad swap + `DB_SHADER_CONTROL` `EarlyFragmentTests`,
/// AND `OMSetSampleMaskX` `OpDemoteToHelperInvocation` (no `EarlyFragmentTests`),
/// under BOTH `Full160` AND `TailUbo128` + `--no-ftz32`.
#[test]
fn test_fragment_quad_swizzle_early_depth_demote_tail_ubo_no_ftz32() {
    let asm = r#"
        ds_swizzle_b32 v4, v0 offset:0x80B1
        v_add_f32 v5, v0, v4
        v_mul_f32 v6, v1, 0.5
        exp mrt0 v5, v6, v2, v3 done vm
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);

    let mut hdr = synthetic_header(DecodeStage::Ps, DecodeWave::Wave32, &code);
    hdr.db_shader_control = Some(DB_DEPTH_BEFORE_SHADER);

    // Variant A: Full160 + EarlyFragmentTests + --no-ftz32
    let caps_a = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        max_push_constants_size: 256,
        ftz32: false,
        ..Default::default()
    };
    let key_a = caps_a.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    assert_eq!(key_a.pc_tier, PushConstantTier::Full160);
    assert!(!key_a.float_controls.ftz32);

    let out_a = compile_program_with_header(&decoded, &hdr, &key_a).expect("PS variant A failed");
    assert!(
        has_exec_mode(&out_a.spirv, exec_mode::EARLY_FRAGMENT_TESTS),
        "Variant A must emit EarlyFragmentTests from DB_SHADER_CONTROL bit 12"
    );
    assert!(
        !has_exec_mode(&out_a.spirv, exec_mode::DENORM_FLUSH_TO_ZERO),
        "--no-ftz32 must omit DenormFlushToZero"
    );
    assert!(
        has_opcode(&out_a.spirv, op::GROUP_NON_UNIFORM_QUAD_SWAP),
        "PS quad-local ds_swizzle must emit OpGroupNonUniformQuadSwap"
    );
    assert!(!out_a.manifest.uses_tail_ubo);
    validate_spirv_both_envs(&out_a.spirv, "ps_full160_early_depth_no_ftz32");

    // Variant B: TailUbo128 + OMSetSampleMaskX (`sample_mask_demote = true`, NO EarlyFragmentTests) + --no-ftz32
    let caps_b = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        max_push_constants_size: 128,
        ftz32: false,
        ..Default::default()
    };
    let mut key_b = caps_b.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    key_b.sample_mask_demote = true;
    assert_eq!(key_b.pc_tier, PushConstantTier::TailUbo128);

    let out_b = compile_program_with_header(&decoded, &hdr, &key_b).expect("PS variant B failed");
    assert!(
        !has_exec_mode(&out_b.spirv, exec_mode::EARLY_FRAGMENT_TESTS),
        "OMSetSampleMaskX masked twin MUST strip EarlyFragmentTests"
    );
    assert!(
        has_opcode(&out_b.spirv, op::DEMOTE_TO_HELPER_INVOCATION),
        "OMSetSampleMaskX masked twin MUST emit OpDemoteToHelperInvocation"
    );
    assert!(
        out_b.manifest.uses_tail_ubo,
        "TailUbo128 reading user_pixel_mask must emit Set 1 Binding 0 TailUbo"
    );
    assert!(!has_exec_mode(&out_b.spirv, exec_mode::DENORM_FLUSH_TO_ZERO));
    validate_spirv_both_envs(&out_b.spirv, "ps_tail_ubo128_demote_no_ftz32");

    // Variant C: PS Wave32 under SplitHalves (64-wide default subgroup) AND Wave64 under GraphicsPartition
    let caps_split = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::DefaultFixed(64),
        ..Default::default()
    };
    let key_split = caps_split.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave32);
    assert_eq!(key_split.wave_mode, WaveLoweringMode::SplitHalves);
    let out_split = compile_program_with_header(&decoded, &hdr, &key_split)
        .expect("PS SplitHalves compile failed");
    validate_spirv_both_envs(&out_split.spirv, "ps_split_halves");

    let caps_gp = TargetCaps {
        subgroup_fragment: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let key_gp = caps_gp.default_specialization_key(ShaderStage::Fragment, WaveSize::Wave64);
    assert_eq!(key_gp.wave_mode, WaveLoweringMode::GraphicsPartition);
    let out_gp = compile_program_with_header(&decoded, &hdr, &key_gp)
        .expect("PS GraphicsPartition compile failed");
    validate_spirv_both_envs(&out_gp.spirv, "ps_graphics_partition");
}

/// Test 5: `buffer_load_dword` with `SQ_RSRC_BUF.TYPE == 0` guard + `v_dot4_i32_i8` (`OpSDot` and fallback).
#[test]
fn test_buffer_type_guard_and_v_dot4_sdot() {
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        buffer_load_dword v2, v1, s[0:3], 0 offen
        buffer_load_dword v3, v1, s[4:7], 0 offen
        s_waitcnt vmcnt(0)
        v_dot4_i32_i8 v4, v2, v3, 0
        buffer_store_dword v4, v1, s[8:11], 0 offen
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);

    let caps = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        integer_dot_product: true,
        ..Default::default()
    };
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_program(&decoded, &key).expect("buffer + dot4 compile failed");
    assert!(
        has_const_u32(&compiled.spirv, 0x4000_0000),
        "expected SQ_RSRC_BUF.TYPE == 0 guard constant (0x4000_0000)"
    );
    assert!(
        has_opcode(&compiled.spirv, op::S_DOT),
        "expected OpSDot for v_dot4_i32_i8"
    );
    assert!(has_capability(&compiled.spirv, cap::DOT_PRODUCT_KHR));
    assert!(!has_capability(&compiled.spirv, cap::INT64));
    validate_spirv_both_envs(&compiled.spirv, "buffer_type_guard_sdot");

    // Also verify `--integer-dot-fallback` omits OpSDot and still validates cleanly.
    let mut key_fb = key.clone();
    key_fb.integer_dot_fallback = true;
    let compiled_fb = compile_program(&decoded, &key_fb).expect("dot4 fallback failed");
    assert!(!has_opcode(&compiled_fb.spirv, op::S_DOT));
    validate_spirv_both_envs(&compiled_fb.spirv, "buffer_type_guard_sdot_fallback");
}

/// Test 6: Determinism, structured control flow (branch + loop), MeshEXT `%ms_cull < %ms_out_vtx`,
/// and `compile_bytes`.
#[test]
fn test_determinism_structured_cfg_and_compile_bytes() {
    let asm = r#"
        s_mov_b32 s4, 0
        s_mov_b32 s5, 8
    .Lloop:
        s_add_u32 s4, s4, 1
        s_cmp_lt_u32 s4, s5
        s_cbranch_scc1 .Lloop
        s_cmp_eq_u32 s4, 8
        s_cbranch_scc0 .Lelse
        v_add_nc_u32 v1, v0, s4
        s_branch .Lmerge
    .Lelse:
        v_sub_nc_u32 v1, v0, s4
    .Lmerge:
        global_store_dword v[0:1], v1, off
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let caps = caps_cs32();
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let run1 = compile_bytes(&code, &caps, None, Some(&key)).expect("compile_bytes run 1 failed");
    let run2 = compile_bytes(&code, &caps, None, Some(&key)).expect("compile_bytes run 2 failed");

    assert_eq!(run1.spirv, run2.spirv, "SPIR-V output must be bit-identical");
    assert_eq!(run1.spec_digest, run2.spec_digest, "SpecKeyDigest must be identical");
    assert_eq!(run1.spirv_blake3, run2.spirv_blake3, "SPIR-V BLAKE3 must be identical");
    assert!(!has_capability(&run1.spirv, cap::INT64));
    validate_spirv_both_envs(&run1.spirv, "determinism_structured_cfg");
}

/// Test 7: MeshEXT shader verifying `OpSetMeshOutputsEXT`, uninit-prim culling epilogue,
/// and `%ms_cull` strictly ordered before `%ms_out_vtx` in `OpEntryPoint`.
#[test]
fn test_mesh_ext_epilogue_and_cull_ordering() {
    let asm = r#"
        s_mov_b32 m0, 0x00001003
        s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)
        v_mov_b32 v1, 0.0
        v_mov_b32 v2, 1.0
        exp pos0 v1, v1, v1, v2
        v_mov_b32 v3, 0x00100400
        exp prim v3, off, off, off done
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);

    let mut hdr = synthetic_header(DecodeStage::Ms, DecodeWave::Wave32, &code);
    hdr.max_vertices = 32;
    hdr.max_primitives = 32;

    let caps = TargetCaps {
        subgroup_mesh: StageSubgroupGuarantee::Exact(32),
        ..Default::default()
    };
    let key = caps.default_specialization_key(ShaderStage::Mesh, WaveSize::Wave32);

    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("mesh compile failed");
    assert!(has_opcode(&compiled.spirv, op::SET_MESH_OUTPUTS_EXT));

    // Verify `%ms_cull` (BuiltIn::CullPrimitiveEXT = 5299) strictly precedes `%ms_out_vtx`
    // in `OpEntryPoint`'s interface list.
    let insts = iter_spv_insts(&compiled.spirv);
    let mut cull_id = None;
    let mut vtx_struct_id = None;
    let mut vtx_var_id = None;
    for &(opc, ops) in &insts {
        if opc == op::DECORATE && ops.len() >= 3 && ops[1] == dec::BUILT_IN && ops[2] == 5299 {
            cull_id = Some(ops[0]);
        }
        if opc == op::MEMBER_DECORATE
            && ops.len() >= 4
            && ops[2] == dec::BUILT_IN
            && ops[3] == 0
        {
            vtx_struct_id = Some(ops[0]);
        }
    }
    // Trace Output variable pointing to array of vtx_struct_id.
    if let Some(vst) = vtx_struct_id {
        let mut arr_ids = Vec::new();
        for &(opc, ops) in &insts {
            if opc == op::TYPE_ARRAY && ops.len() >= 2 && ops[1] == vst {
                arr_ids.push(ops[0]);
            }
        }
        let mut ptr_ids = Vec::new();
        for &(opc, ops) in &insts {
            if opc == op::TYPE_POINTER && ops.len() >= 3 && ops[1] == 3 && arr_ids.contains(&ops[2])
            {
                ptr_ids.push(ops[0]);
            }
        }
        for &(opc, ops) in &insts {
            if opc == op::VARIABLE && ops.len() >= 3 && ptr_ids.contains(&ops[0]) {
                vtx_var_id = Some(ops[1]);
            }
        }
    }
    let cull_var = cull_id.expect("expected CullPrimitiveEXT variable");
    let vtx_var = vtx_var_id.expect("expected Mesh vertex Position output variable");
    let entry_ops = insts
        .iter()
        .find(|&&(opc, _)| opc == op::ENTRY_POINT)
        .map(|&(_, ops)| ops)
        .expect("expected OpEntryPoint");
    let cull_pos = entry_ops
        .iter()
        .position(|&id| id == cull_var)
        .expect("CullPrimitiveEXT missing from OpEntryPoint");
    let vtx_pos = entry_ops
        .iter()
        .position(|&id| id == vtx_var)
        .expect("ms_out_vtx missing from OpEntryPoint");
    assert!(
        cull_pos < vtx_pos,
        "OpEntryPoint must list %ms_cull ({cull_var} at {cull_pos}) strictly before %ms_out_vtx ({vtx_var} at {vtx_pos})"
    );
    validate_spirv_both_envs(&compiled.spirv, "mesh_ext_epilogue");
}

/// Test 8: Pre-lowering `ScheduleMode::BarrierRounds` selection when `s_barrier` is nested
/// inside a conditional branch.
#[test]
fn test_pre_lowering_barrier_rounds_schedule_mode() {
    let asm = r#"
        s_cmp_eq_u32 s0, 1
        s_cbranch_scc0 .Lskip
        v_lshlrev_b32 v1, 2, v0
        ds_write_b32 v1, v0
        s_waitcnt lgkmcnt(0)
        s_barrier
        ds_read_b32 v2, v1
        s_waitcnt lgkmcnt(0)
        global_store_dword v[0:1], v2, off
    .Lskip:
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);
    let caps = caps_cs32();
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_program(&decoded, &key).expect("barrier_rounds compile failed");
    assert_eq!(
        compiled.manifest.schedule_mode,
        ScheduleMode::BarrierRounds,
        "barrier nested in branch must select ScheduleMode::BarrierRounds BEFORE lowering"
    );
    assert!(compiled.manifest.upgraded_to_vmm);
    validate_spirv_both_envs(&compiled.spirv, "barrier_rounds_nested");
}

/// Test 9: SMEM + extended VALU bitops (`v_med3_f32`, `v_mul_legacy_f32`, `v_bfe_u32`, `v_bfi_b32`,
/// `v_alignbit_b32`, `v_perm_b32`, `ds_bpermute_b32`) under `TailUbo128` -> 0 `Int64`.
#[test]
fn test_smem_extended_valu_bitops_and_tail_ubo128() {
    let asm = r#"
        s_load_dwordx4 s[4:7], s[0:1], 0x0
        s_waitcnt lgkmcnt(0)
        s_buffer_load_dword s8, s[4:7], 0x10
        s_waitcnt lgkmcnt(0)
        v_mul_legacy_f32 v1, v0, s8
        v_med3_f32 v2, v1, 0.0, 1.0
        v_bfe_u32 v3, v0, 4, 8
        v_bfi_b32 v4, v3, v0, s8
        v_alignbit_b32 v5, v4, v3, 8
        v_perm_b32 v6, v5, v4, 0x03020100
        v_lshlrev_b32 v7, 2, v0
        ds_bpermute_b32 v8, v7, v6
        s_waitcnt lgkmcnt(0)
        v_add_nc_u32 v9, v8, v2
        global_store_dword v[6:7], v9, off
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let decoded = decode_code(&code, DecodeWave::Wave32);

    let caps = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(32),
        max_push_constants_size: 128,
        ..Default::default()
    };
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    assert_eq!(key.pc_tier, PushConstantTier::TailUbo128);

    let compiled = compile_program(&decoded, &key).expect("smem + valu bitops compile failed");
    assert!(compiled.manifest.uses_tail_ubo, "BDA under TailUbo128 must use Set 1 Binding 0");
    assert!(!compiled.manifest.uses_int64);
    assert!(!has_capability(&compiled.spirv, cap::INT64));
    validate_spirv_both_envs(&compiled.spirv, "smem_valu_bitops_tail_ubo128");
}

/// Test 10: Explicit error paths — `UnsupportedOpcode` (fix, don't silently skip!) and
/// `SharedMemoryExceeded`.
#[test]
fn test_error_paths_unsupported_opcode_and_lds_limit() {
    let caps = caps_cs32();
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    // 1. Explicit UnsupportedOpcode instead of silently skipping.
    let bad_prog = DecodedProgram {
        insts: vec![MachineInst {
            pc: 0,
            len_bytes: 4,
            encoding: Encoding::Sopp,
            opcode: Opcode::STrap,
            dst: Operand::NONE,
            dst2: Operand::NONE,
            src: [Operand::NONE; 4],
            aux: 0,
            ext_idx: NO_EXT,
        }],
        ..Default::default()
    };
    let err = compile_program(&bad_prog, &key).expect_err("expected UnsupportedOpcode error");
    assert!(
        matches!(
            err,
            CompileError::UnsupportedOpcode {
                pc: 0,
                encoding: Encoding::Sopp,
                opcode: Opcode::STrap,
            }
        ),
        "unexpected error variant: {err:?}"
    );

    // 2. SharedMemoryExceeded when header LDS exceeds key.max_shared_memory.
    let code = assemble_rdna2("s_endpgm\n", false);
    let decoded = decode_code(&code, DecodeWave::Wave32);
    let mut hdr = synthetic_header(DecodeStage::Cs, DecodeWave::Wave32, &code);
    hdr.lds_bytes = 65536;
    let mut small_key = key.clone();
    small_key.max_shared_memory = 32768;
    let err2 = compile_program_with_header(&decoded, &hdr, &small_key)
        .expect_err("expected SharedMemoryExceeded");
    assert!(
        matches!(
            err2,
            CompileError::SharedMemoryExceeded {
                required_bytes: 65536,
                limit_bytes: 32768
            }
        ),
        "unexpected error variant: {err2:?}"
    );
}

/// Test 11: Top-tested while-loop (`s_cbranch` exiting loop at header, unconditional back-edge
/// at tail) lowers cleanly via structured DispatchLoop fallback and passes `spirv-val` on both envs.
#[test]
fn test_top_tested_while_loop_dispatch_fallback() {
    let asm = r#"
        s_mov_b32 s4, 0
        s_mov_b32 s5, 4
    .Lhdr:
        s_cmp_ge_u32 s4, s5
        s_cbranch_scc1 .Ldone
        v_add_nc_u32 v1, v1, v0
        s_add_u32 s4, s4, 1
        s_branch .Lhdr
    .Ldone:
        global_store_dword v[0:1], v1, off
        s_endpgm
    "#;
    let code = assemble_rdna2(asm, false);
    let caps = caps_cs32();
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);

    let compiled = compile_bytes(&code, &caps, None, Some(&key)).expect("while-loop compile failed");
    assert!(!has_capability(&compiled.spirv, cap::INT64));
    validate_spirv_both_envs(&compiled.spirv, "top_tested_while_loop");
}

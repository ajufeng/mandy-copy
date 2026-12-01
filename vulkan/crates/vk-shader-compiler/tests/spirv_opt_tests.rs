#![forbid(unsafe_code)]

//! Synthetic semantic & structural regression tests for SPIR-V size and compile-time
//! optimizations in `vk-shader-compiler`:
//! - Structured CFG for top-tested `while` loops with `break`/`continue` (zero `OpSwitch`)
//! - Multi-exit natural loops lowered via `LocalDispatchLoop` with loop-carried state
//! - EXEC-masked VGPR write chains (`Select` collapsing, `mem2reg`, global liveness DSE)
//! - SDWA (`UNUSED_PRESERVE`/`UNUSED_SEXT`) & DPP16 partial writes across `mem2reg`/DSE
//! - Barriers (`BarrierRounds`) & atomics (`ds_add_u32`, `global_atomic_add`) ordering
//! - Coalesced multi-dword `s_buffer_load`/`buffer_load`/`global_load`/`global_store` and
//!   channel-specialized `buffer_load_format_x` with partial OOB straddle and full OOB
//! - Multi-site `image_bvh64_intersect_ray` outlining + rolled 4-child box loop (0 `Int64`)
//! - Structural invariants: `CarryPair` struct dedup, invariant load hoisting, Wave64 single-ballot
//!   `Exec` pair read, `NoContraction` float non-folding, and `cfg_simplify` empty-selection collapse.
//!
//! Zero game data anywhere.

mod common;

use common::{caps_cs, decode_asm, put_u32, put_u64, synth_header, validate_spirv};
use vk_rdna_decode::{ShaderStage as DecodeStage, WaveSize as DecodeWave};
use vk_shader_compiler::compile_program_with_header;
use vk_shader_compiler::passes::{cfg_simplify, local_mem_opt, peephole_dce};
use vk_spv_emit::constants::{dec, op};
use vk_spv_emit::emit_module;
use vk_spv_interp::{DispatchEnv, InterpConfig, run_compute};
use vk_spv_ir::{
    ExecutionMode, InstFlags, IrBuilder, MemoryAccess, Op, ScheduleMode, SelectionControl,
    ShaderStage, StorageClass, StructMember, VarDecorations, WaveSize, verify_module,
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

fn count_opcode(words: &[u32], opcode: u16) -> usize {
    let mut n = 0usize;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == opcode {
            n += 1;
        }
        i += wc;
    }
    n
}

fn count_func_vars(words: &[u32]) -> usize {
    let mut n = 0usize;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        // OpVariable: [wc|59, result_type, result_id, storage_class, ...]
        // StorageClass::Function == 7
        if (words[i] & 0xFFFF) as u16 == op::VARIABLE && wc >= 4 && words[i + 3] == 7 {
            n += 1;
        }
        i += wc;
    }
    n
}

fn count_decoration(words: &[u32], deco: u32) -> usize {
    let mut n = 0usize;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if (words[i] & 0xFFFF) as u16 == op::DECORATE && wc >= 3 && words[i + 2] == deco {
            n += 1;
        }
        i += wc;
    }
    n
}

fn get_u32(buf: &vk_spv_interp::FlatBuffer, off: usize) -> u32 {
    u32::from_le_bytes(buf.data[off..off + 4].try_into().unwrap())
}

// ---------------------------------------------------------------------------
// 1. Top-tested `while` loop with early `break`, `continue`, and EXEC masking
// ---------------------------------------------------------------------------

#[test]
fn opt_top_tested_while_loop_break_continue_and_structurization() {
    // Top-tested loop: s2 = 0..10
    //   if (s2 == 3) continue (skip adding 3)
    //   if (s2 == 7) break    (stop before adding 7..9)
    //   active lanes with (v0 & 1) == 0 accumulate v1 += s2
    //   active lanes with (v0 & 1) == 1 accumulate v1 += s2 * 2
    // Expected sum of s2 in {0,1,2,4,5,6} = 18; odd lanes get 36 + lane_id, even lanes get 18 + lane_id.
    let asm = r#"
        s_mov_b32 s2, 0
        v_mov_b32 v1, v0
        v_and_b32 v2, 1, v0
        v_cmp_eq_u32 vcc_lo, v2, 0
    .Lloop_hdr:
        s_cmp_ge_u32 s2, 10
        s_cbranch_scc1 .Lloop_exit
        s_cmp_eq_u32 s2, 7
        s_cbranch_scc1 .Lloop_exit
        s_cmp_eq_u32 s2, 3
        s_cbranch_scc1 .Lloop_cont
        s_and_saveexec_b32 s4, vcc_lo
        v_add_nc_u32 v1, v1, s2
        s_xor_b32 exec_lo, exec_lo, s4
        v_lshlrev_b32 v3, 1, s2
        v_add_nc_u32 v1, v1, v3
        s_mov_b32 exec_lo, s4
    .Lloop_cont:
        s_add_u32 s2, s2, 1
        s_branch .Lloop_hdr
    .Lloop_exit:
        v_lshlrev_b32 v4, 2, v0
        global_store_dword v4, v1, s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile while loop");
    validate_spirv(&compiled.spirv, "opt_top_tested_while_loop");

    // Must be 100% structured with OpLoopMerge and ZERO OpSwitch fallback!
    assert_eq!(
        count_opcode(&compiled.spirv, op::SWITCH),
        0,
        "top-tested while loop with break/continue must structurize without OpSwitch"
    );
    assert!(
        count_opcode(&compiled.spirv, op::LOOP_MERGE) >= 1,
        "expected structured OpLoopMerge"
    );

    let out_va = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 8 * 4]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp while loop");
    let out = &res.memory.psb_buffers[0];
    for lane in 0..8u32 {
        let got = get_u32(out, (lane * 4) as usize);
        let expected = if lane & 1 == 0 {
            lane + 18
        } else {
            lane + 36
        };
        assert_eq!(got, expected, "lane {lane} mismatch");
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-exit natural loop (LocalDispatchLoop) with divergent exit blocks
// ---------------------------------------------------------------------------

#[test]
fn opt_multi_exit_loop_local_dispatch_and_loop_carried_state() {
    // Natural loop with TWO distinct exits (`exit_a` adds +1000, `exit_b` adds +2000) that
    // converge at `done` before storing loop-carried VGPR + SGPR state.
    // Input s2 selects which exit triggers (s2 == 0 -> exit_a at iter 4; s2 == 1 -> exit_b at iter 3).
    let asm = r#"
        s_mov_b32 s3, 0
        v_mov_b32 v1, v0
    .Lhdr:
        s_add_u32 s3, s3, 1
        v_add_nc_u32 v1, v1, s3
        s_cmp_eq_u32 s2, 0
        s_cbranch_scc0 .Lchk_b
        s_cmp_ge_u32 s3, 4
        s_cbranch_scc1 .Lexit_a
        s_branch .Lhdr
    .Lchk_b:
        s_cmp_ge_u32 s3, 3
        s_cbranch_scc1 .Lexit_b
        s_branch .Lhdr
    .Lexit_a:
        v_add_nc_u32 v1, v1, 1000
        s_branch .Ldone
    .Lexit_b:
        v_add_nc_u32 v1, v1, 2000
    .Ldone:
        v_lshlrev_b32 v2, 2, v0
        global_store_dword v2, v1, s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile multi-exit");
    validate_spirv(&compiled.spirv, "opt_multi_exit_loop");

    for (mode, expected_base) in [(0u32, 1 + 2 + 3 + 4 + 1000), (1u32, 1 + 2 + 3 + 2000)] {
        let out_va = 0x1_0000_0000u64;
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_va);
        put_u32(&mut pc, 8, mode);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_va, vec![0u8; 4 * 4]);
        let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp multi-exit");
        let out = &res.memory.psb_buffers[0];
        for lane in 0..4u32 {
            assert_eq!(
                get_u32(out, (lane * 4) as usize),
                lane + expected_base,
                "mode={mode} lane={lane}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. EXEC-masked Select chains + mem2reg + DSE preserve inactive lanes exactly
// ---------------------------------------------------------------------------

#[test]
fn opt_exec_masked_select_chains_and_mem2reg_preserve_inactive_lanes() {
    // Initialize v1 = 0x1000 + lane, v2 = 0x2000 + lane.
    // Under mask A (lane < 4): overwrite v1 three times in a row (exercising Select(c, x, Select(c, y, z))
    //   and intra-block dead-store elimination), plus nested mask B (lane < 2) mutating v2.
    // Under ~A (lane >= 4): mutate v2 only, leaving v1 completely untouched (must stay 0x1000 + lane!).
    let asm = r#"
        v_add_nc_u32 v1, 0x1000, v0
        v_add_nc_u32 v2, 0x2000, v0
        v_cmp_lt_u32 vcc_lo, v0, 4
        s_and_saveexec_b32 s4, vcc_lo
        // Repeated writes under the same EXEC mask (tests Select chain collapse & DSE)
        v_mov_b32 v1, 0xDEAD0001
        v_add_nc_u32 v1, v0, 10
        v_mul_lo_u32 v1, v1, 3
        // Nested mask B: only lanes 0,1 update v2
        v_cmp_lt_u32 vcc_lo, v0, 2
        s_and_saveexec_b32 s5, vcc_lo
        v_add_nc_u32 v2, v2, 77
        s_mov_b32 exec_lo, s5
        // Switch to else half (~A: lanes 4..7): v1 must remain untouched, v2 gets +500
        s_xor_b32 exec_lo, exec_lo, s4
        v_add_nc_u32 v2, v2, 500
        s_mov_b32 exec_lo, s4
        // Store (v1, v2) per lane
        v_lshlrev_b32 v3, 3, v0
        global_store_dwordx2 v3, v[1:2], s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile exec chain");
    validate_spirv(&compiled.spirv, "opt_exec_masked_select_chains");

    // Straight-line EXEC-masked shader should promote ALL Function locals to pure SSA!
    assert_eq!(
        count_func_vars(&compiled.spirv),
        0,
        "straight-line EXEC-masked shader should promote all Function local vars to SSA"
    );

    let out_va = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 8 * 8]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp exec chain");
    let out = &res.memory.psb_buffers[0];
    for lane in 0..8u32 {
        let got_v1 = get_u32(out, (lane * 8) as usize);
        let got_v2 = get_u32(out, (lane * 8 + 4) as usize);
        let exp_v1 = if lane < 4 {
            (lane + 10) * 3
        } else {
            0x1000 + lane
        };
        let exp_v2 = if lane < 2 {
            0x2000 + lane + 77
        } else if lane < 4 {
            0x2000 + lane
        } else {
            0x2000 + lane + 500
        };
        assert_eq!(got_v1, exp_v1, "lane {lane} v1 mismatch");
        assert_eq!(got_v2, exp_v2, "lane {lane} v2 mismatch");
    }
}

// ---------------------------------------------------------------------------
// 4. SDWA (UNUSED_PRESERVE / UNUSED_SEXT) & DPP16 partial writes
// ---------------------------------------------------------------------------

#[test]
fn opt_sdwa_and_dpp16_partial_writes_preserved_across_mem2reg_and_dse() {
    // v1 = 0xAABB_CC00 | lane
    // SDWA BYTE_1 UNUSED_PRESERVE overwrites ONLY bits [15:8] of v1 with (0x50 + lane)
    // v2 = SDWA WORD_0 UNUSED_SEXT from 0x0000_8000 | lane -> sign-extends bit 15 to 0xFFFF_8000 | lane
    // v3 = 0xDEAD_0000 | lane; DPP16 quad_perm:[1,0,3,2] with bank_mask:0x5 (even banks 0,2 only)
    //      updates lanes 0..3 (bank 0) and preserves lanes 4..7 (bank 1)!
    let asm = r#"
        v_or_b32 v1, 0xAABBCC00, v0
        v_add_nc_u32 v4, 0x50, v0
        v_mov_b32_sdwa v1, v4 dst_sel:BYTE_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0
        v_or_b32 v5, 0x00008000, v0
        v_mov_b32_sdwa v2, v5 dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:WORD_0
        v_or_b32 v3, 0xDEAD0000, v0
        v_add_nc_u32 v6, 0x100, v0
        v_mov_b32_dpp v3, v6 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0x5 bound_ctrl:0
        v_lshlrev_b32 v7, 4, v0
        global_store_dwordx3 v7, v[1:3], s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile sdwa+dpp");
    validate_spirv(&compiled.spirv, "opt_sdwa_and_dpp16");

    let out_va = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 8 * 16]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp sdwa+dpp");
    let out = &res.memory.psb_buffers[0];
    for lane in 0..8u32 {
        let base = (lane * 16) as usize;
        let got_v1 = get_u32(out, base);
        let got_v2 = get_u32(out, base + 4);
        let got_v3 = get_u32(out, base + 8);
        let exp_v1 = 0xAABB_0000 | ((0x50 + lane) << 8) | lane;
        let exp_v2 = 0xFFFF_8000 | lane;
        // Lanes 0..3 are bank 0 (bit 0 of bank_mask=0x5 is 1 -> quad_perm [1,0,3,2]);
        // Lanes 4..7 are bank 1 (bit 1 of bank_mask=0x5 is 0 -> preserved as 0xDEAD0000 | lane).
        let exp_v3 = if lane < 4 {
            0x100 + (lane ^ 1)
        } else {
            0xDEAD_0000 | lane
        };
        assert_eq!(got_v1, exp_v1, "lane {lane} SDWA BYTE_1 PRESERVE mismatch");
        assert_eq!(got_v2, exp_v2, "lane {lane} SDWA WORD_0 SEXT mismatch");
        assert_eq!(got_v3, exp_v3, "lane {lane} DPP16 bank_mask mismatch");
    }
}

// ---------------------------------------------------------------------------
// 5. Barriers (BarrierRounds) & atomics are never hoisted or mis-eliminated
// ---------------------------------------------------------------------------

#[test]
fn opt_barriers_and_atomics_not_hoisted_or_eliminated() {
    // 8 lanes write lane+1 to LDS[lane], sync via s_barrier, atomically add into LDS[0] & global
    // counter, sync again via s_barrier, and read back LDS[(lane+1)&7] + final LDS[0] + global sum.
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        v_add_nc_u32 v2, v0, 1
        ds_write_b32 v1, v2
        s_waitcnt lgkmcnt(0)
        s_barrier
        v_mov_b32 v3, 0
        ds_add_u32 v3, v2
        v_mov_b32 v4, 0
        global_atomic_add v5, v4, v2, s[2:3] glc
        s_waitcnt vmcnt(0) lgkmcnt(0)
        s_barrier
        v_add_nc_u32 v6, v0, 1
        v_and_b32 v6, 7, v6
        v_lshlrev_b32 v6, 2, v6
        ds_read_b32 v7, v6
        ds_read_b32 v8, v3
        s_waitcnt lgkmcnt(0)
        global_load_dword v9, v4, s[2:3] glc
        s_waitcnt vmcnt(0)
        v_lshlrev_b32 v10, 4, v0
        global_store_dwordx3 v10, v[7:9], s[0:1]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let mut hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 8);
    hdr.lds_bytes = 64;
    let caps = caps_cs(32);
    let mut key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    key.schedule_mode = ScheduleMode::BarrierRounds;
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile barriers");
    validate_spirv(&compiled.spirv, "opt_barriers_and_atomics");

    let out_va = 0x1_0000_0000u64;
    let atom_va = 0x1_0001_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    put_u64(&mut pc, 8, atom_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 8 * 16])
        .with_psb(atom_va, vec![0u8; 16]);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp barriers");
    let out = &res.memory.psb_buffers[0];
    // sum(1..=8) = 36; LDS[0] started at 1 (lane 0 write) + 36 = 37; global atom started at 0 + 36 = 36.
    for lane in 0..8u32 {
        let base = (lane * 16) as usize;
        let next_lane = (lane + 1) & 7;
        let expected_neighbor = if next_lane == 0 { 37 } else { next_lane + 1 };
        assert_eq!(get_u32(out, base), expected_neighbor, "lane {lane} neighbor LDS");
        assert_eq!(get_u32(out, base + 4), 37, "lane {lane} LDS[0] atomic sum");
        assert_eq!(get_u32(out, base + 8), 36, "lane {lane} global atomic sum");
    }
}

// ---------------------------------------------------------------------------
// 6. Coalesced multi-dword buffer/global loads + partial OOB straddle + fmt_x
// ---------------------------------------------------------------------------

#[test]
fn opt_coalesced_multi_dword_buffer_and_global_loads_partial_oob_straddle() {
    // Buffer descriptor s[4:7] points to a 16-byte buffer [0x1111, 0x2222, 0x3333, 0x4444].
    // - Lane 0: offset 0  -> all 4 dwords in bounds: (0x1111, 0x2222, 0x3333, 0x4444)
    // - Lane 1: offset 8  -> partial OOB straddle! dwords 0,1 in bounds, dwords 2,3 OOB: (0x3333, 0x4444, 0, 0)
    // - Lane 2: offset 12 -> partial OOB straddle! dword 0 in bounds, dwords 1..3 OOB: (0x4444, 0, 0, 0)
    // - Lane 3: offset 16 -> completely OOB: (0, 0, 0, 0)
    // Also exercises s_buffer_load_dwordx4 (straddling at offset 8), global_load_dwordx4 /
    // global_store_dwordx4, and 1-channel buffer_load_format_x (specialized fmt_load_eval_c1).
    let asm = r#"
        v_lshlrev_b32 v1, 2, v0
        // Lane-specific byte offsets: lane 0 -> 0, lane 1 -> 8, lane 2 -> 12, lane 3 -> 16
        global_load_dword v2, v1, s[8:9]
        s_waitcnt vmcnt(0)
        // Coalesced buffer_load_dwordx4 with partial OOB straddle
        buffer_load_dwordx4 v[4:7], v2, s[4:7], 0 offen
        // Coalesced s_buffer_load_dwordx4 straddling at offset 8 -> (0x3333, 0x4444, 0, 0)
        s_buffer_load_dwordx4 s[12:15], s[4:7], 8
        // 1-channel formatted load (uses specialized fmt_load_eval_c1) with R32_UINT V#
        buffer_load_format_x v8, v2, s[4:7], 0 offen
        s_waitcnt vmcnt(0) lgkmcnt(0)
        // Store per-lane buffer_load_dwordx4 results (16 bytes/lane) via coalesced global_store_dwordx4
        v_lshlrev_b32 v10, 4, v0
        global_store_dwordx4 v10, v[4:7], s[0:1] offset:0
        // Store s_buffer_load_dwordx4 result from lane 0 at offset +64
        v_cmp_eq_u32 vcc_lo, v0, 0
        s_and_saveexec_b32 s16, vcc_lo
        v_mov_b32 v11, 0
        v_mov_b32 v12, s12
        v_mov_b32 v13, s13
        v_mov_b32 v14, s14
        v_mov_b32 v15, s15
        global_store_dwordx4 v11, v[12:15], s[0:1] offset:64
        s_mov_b32 exec_lo, s16
        // Store per-lane buffer_load_format_x result at offset +80
        global_store_dword v1, v8, s[0:1] offset:80
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile coalesced mem");
    validate_spirv(&compiled.spirv, "opt_coalesced_multi_dword_partial_oob");

    let out_va = 0x1_0000_0000u64;
    let buf_va = 0x1_0001_0000u64;
    let offs_va = 0x1_0002_0000u64;

    let mut src_buf = vec![0u8; 16];
    put_u32(&mut src_buf, 0, 0x1111_0001);
    put_u32(&mut src_buf, 4, 0x2222_0002);
    put_u32(&mut src_buf, 8, 0x3333_0003);
    put_u32(&mut src_buf, 12, 0x4444_0004);

    let mut offs_buf = vec![0u8; 16];
    for (i, &o) in [0u32, 8, 12, 16].iter().enumerate() {
        put_u32(&mut offs_buf, i * 4, o);
    }

    // V# for 16-byte raw/formatted R32_UINT buffer (format=20 = 32_UINT on RDNA2, dst_sel=XYZW=0xFAC)
    let w0 = buf_va as u32;
    let w1 = ((buf_va >> 32) as u32) & 0xFFFF;
    let w2 = 16u32; // NUM_RECORDS = 16 bytes
    let w3 = 0x0000_0FACu32 | (20u32 << 12); // TYPE=0, FORMAT=20 (32_UINT), DST_SEL=XYZW

    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    put_u32(&mut pc, 16, w0);
    put_u32(&mut pc, 20, w1);
    put_u32(&mut pc, 24, w2);
    put_u32(&mut pc, 28, w3);
    put_u64(&mut pc, 32, offs_va);

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 128])
        .with_psb(buf_va, src_buf)
        .with_psb(offs_va, offs_buf);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp coalesced mem");
    let out = &res.memory.psb_buffers[0];

    let exp_lanes: [[u32; 4]; 4] = [
        [0x1111_0001, 0x2222_0002, 0x3333_0003, 0x4444_0004],
        [0x3333_0003, 0x4444_0004, 0, 0],
        [0x4444_0004, 0, 0, 0],
        [0, 0, 0, 0],
    ];
    for (lane, exp) in exp_lanes.iter().enumerate() {
        for (c, &expected) in exp.iter().enumerate() {
            assert_eq!(
                get_u32(out, lane * 16 + c * 4),
                expected,
                "buffer_load_dwordx4 lane={lane} c={c}"
            );
        }
    }
    // s_buffer_load_dwordx4 at offset 8 (straddling 16-byte end)
    assert_eq!(get_u32(out, 64), 0x3333_0003);
    assert_eq!(get_u32(out, 68), 0x4444_0004);
    assert_eq!(get_u32(out, 72), 0);
    assert_eq!(get_u32(out, 76), 0);
    // buffer_load_format_x (1-channel specialized helper)
    assert_eq!(get_u32(out, 80), 0x1111_0001);
    assert_eq!(get_u32(out, 84), 0x3333_0003);
    assert_eq!(get_u32(out, 88), 0x4444_0004);
    assert_eq!(get_u32(out, 92), 0);
}

// ---------------------------------------------------------------------------
// 7. Multi-site BVH4 outlining + rolled 4-child BOX32 loop + inactive lane
// ---------------------------------------------------------------------------

#[test]
fn opt_multi_site_bvh4_outlining_and_rolled_box_loop() {
    // Two separate `image_bvh64_intersect_ray` call sites in ONE shader:
    //   Site 1: runs for all 4 lanes (BOX32 sorted, TRI0 hit, TRI0 miss, bad ray).
    //   Site 2: runs only for lanes < 2 (lane 2 & 3 inactive — must preserve sentinel 0xCAFE_0000!).
    let asm = r#"
        v_lshlrev_b32 v20, 6, v0
        global_load_dwordx4 v[4:7], v20, s[0:1] offset:0
        global_load_dwordx4 v[8:11], v20, s[0:1] offset:16
        global_load_dwordx4 v[12:15], v20, s[0:1] offset:32
        s_waitcnt vmcnt(0)
        image_bvh64_intersect_ray v[16:19], v[4:15], s[4:7]
        v_mov_b32 v24, 0xCAFE0000
        v_mov_b32 v25, 0xCAFE0001
        v_mov_b32 v26, 0xCAFE0002
        v_mov_b32 v27, 0xCAFE0003
        v_cmp_lt_u32 vcc_lo, v0, 2
        s_and_saveexec_b32 s8, vcc_lo
        image_bvh64_intersect_ray v[24:27], v[4:15], s[4:7]
        s_mov_b32 exec_lo, s8
        v_lshlrev_b32 v21, 5, v0
        global_store_dwordx4 v21, v[16:19], s[2:3] offset:0
        global_store_dwordx4 v21, v[24:27], s[2:3] offset:16
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
    let caps = caps_cs(32);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile multi-bvh");
    validate_spirv(&compiled.spirv, "opt_multi_site_bvh4");
    assert!(!compiled.manifest.uses_int64, "BVH4 helper must emit 0 Int64");

    // Exactly 2 OpFunctions (main + 1 shared outlined %bvh_intersect) and 2 OpFunctionCalls!
    assert_eq!(
        count_opcode(&compiled.spirv, op::FUNCTION),
        2,
        "expected exactly main + 1 shared outlined bvh_intersect function"
    );
    assert_eq!(
        count_opcode(&compiled.spirv, op::FUNCTION_CALL),
        2,
        "expected 2 calls to shared bvh_intersect helper"
    );

    let bvh_base: u64 = 0x2_0000_0000;
    let mut bvh_mem = vec![0u8; 512];
    put_u32(&mut bvh_mem, 0, 0x100);
    put_u32(&mut bvh_mem, 4, 0x200);
    put_u32(&mut bvh_mem, 8, u32::MAX);
    put_u32(&mut bvh_mem, 12, u32::MAX);
    for (i, &v) in [0.0f32, 0.0, 5.0, 1.0, 1.0, 6.0].iter().enumerate() {
        put_u32(&mut bvh_mem, 16 + i * 4, v.to_bits());
    }
    for (i, &v) in [0.0f32, 0.0, 1.0, 1.0, 1.0, 2.0].iter().enumerate() {
        put_u32(&mut bvh_mem, 40 + i * 4, v.to_bits());
    }
    for (i, &v) in [0.0f32, 0.0, 2.0, 1.0, 0.0, 2.0, 0.0, 1.0, 2.0].iter().enumerate() {
        put_u32(&mut bvh_mem, 128 + i * 4, v.to_bits());
    }
    put_u32(&mut bvh_mem, 128 + 60, 0x0000_0009);

    let rays_va = 0x1_0000_0000u64;
    let out_va = 0x1_0001_0000u64;
    let mut rays = vec![0u8; 4 * 64];
    let write_ray = |buf: &mut [u8], lane: usize, node: u64, tmax: f32, org: [f32; 3], dir: [f32; 3]| {
        let base = lane * 64;
        put_u64(buf, base, node);
        put_u32(buf, base + 8, tmax.to_bits());
        for i in 0..3 {
            put_u32(buf, base + 12 + i * 4, org[i].to_bits());
            put_u32(buf, base + 24 + i * 4, dir[i].to_bits());
            let inv = if dir[i] == 0.0 { f32::INFINITY } else { 1.0 / dir[i] };
            put_u32(buf, base + 36 + i * 4, inv.to_bits());
        }
    };
    write_ray(&mut rays, 0, 5, 10.0, [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
    write_ray(&mut rays, 1, 16, 10.0, [0.25, 0.25, 0.0], [0.0, 0.0, 1.0]);
    write_ray(&mut rays, 2, 16, 10.0, [2.0, 2.0, 0.0], [0.0, 0.0, 1.0]);
    write_ray(&mut rays, 3, 16, 10.0, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]);

    let base40 = bvh_base >> 8;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, rays_va);
    put_u64(&mut pc, 8, out_va);
    put_u32(&mut pc, 16, base40 as u32);
    put_u32(&mut pc, 20, ((base40 >> 32) as u32 & 0xFF) | 0x8000_0000);

    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(rays_va, rays)
        .with_psb(out_va, vec![0u8; 4 * 32])
        .with_psb(bvh_base, bvh_mem);
    let res = run_compute(&compiled.spirv, &strict_cfg(32), &env).expect("interp multi-bvh");
    let out = &res.memory.psb_buffers[1];

    // Lane 0: BOX32 sorted -> [0x200, 0x100, u32::MAX, u32::MAX] at BOTH site 1 and site 2
    for site_off in [0usize, 16] {
        assert_eq!(get_u32(out, site_off), 0x200);
        assert_eq!(get_u32(out, site_off + 4), 0x100);
        assert_eq!(get_u32(out, site_off + 8), u32::MAX);
        assert_eq!(get_u32(out, site_off + 12), u32::MAX);
    }
    // Lane 1: TRI0 hit (t/det == 2.0) at BOTH site 1 and site 2
    for site_off in [32usize, 48] {
        let tk = f32::from_bits(get_u32(out, site_off));
        let det = f32::from_bits(get_u32(out, site_off + 4));
        assert!((tk / det - 2.0).abs() < 1e-5, "TRI0 hit t/det mismatch");
    }
    // Lane 2 & 3 at site 2 were INACTIVE -> must preserve 0xCAFE_0000..0xCAFE_0003!
    for lane in [2usize, 3] {
        let base = lane * 32 + 16;
        assert_eq!(get_u32(out, base), 0xCAFE_0000);
        assert_eq!(get_u32(out, base + 4), 0xCAFE_0001);
        assert_eq!(get_u32(out, base + 8), 0xCAFE_0002);
        assert_eq!(get_u32(out, base + 12), 0xCAFE_0003);
    }
}

// ---------------------------------------------------------------------------
// 8. Structural invariants: CarryPair dedup, Wave64 single-ballot Exec,
//    NoContraction float non-folding, and cfg_simplify empty-selection collapse
// ---------------------------------------------------------------------------

#[test]
fn opt_structural_invariants_carry_pair_dedup_wave64_exec_and_no_contraction() {
    // 10 repeated 64-bit carries (must share 1 CarryPair OpTypeStruct, NOT emit 10+!)
    // Wave64 `s_mov_b64 s[4:5], exec` (must emit 1 ballot for the pair and match 64-bit mask!)
    // Float `-0.0 + -0.0` (must NOT be host-folded and must preserve `-0.0` = 0x8000_0000 + NoContraction!)
    // Empty conditional branch (must be collapsed by cfg_simplify!).
    let asm = r#"
        s_mov_b32 s6, 0xFFFFFFFF
        s_mov_b32 s7, 1
        s_add_u32 s8, s6, 1
        s_addc_u32 s9, s7, 0
        s_add_u32 s8, s8, s6
        s_addc_u32 s9, s9, 1
        s_add_u32 s8, s8, 5
        s_addc_u32 s9, s9, 2
        s_add_u32 s8, s8, s6
        s_addc_u32 s9, s9, 3
        s_add_u32 s8, s8, 7
        s_addc_u32 s9, s9, 4
        // Empty selection that cfg_simplify should collapse completely
        s_cmp_eq_u32 s2, 999
        s_cbranch_scc1 .Lempty_skip
        s_nop 0
    .Lempty_skip:
        // Wave64 EXEC read pair (s[4:5] = active 64-lane mask)
        s_mov_b64 s[4:5], exec
        // Float -0.0 + -0.0 must stay -0.0 (0x8000_0000) and retain NoContraction
        v_mov_b32 v1, 0x80000000
        v_add_f32 v2, v1, v1
        v_fma_f32 v3, v1, v1, v1
        // Lane 0 writes [s4, s5, s8, s9, v2, v3]
        v_cmp_eq_u32 vcc, v0, 0
        s_and_saveexec_b64 s[10:11], vcc
        v_mov_b32 v4, 0
        v_mov_b32 v5, s4
        v_mov_b32 v6, s5
        v_mov_b32 v7, s8
        v_mov_b32 v8, s9
        global_store_dwordx4 v4, v[5:8], s[0:1] offset:0
        global_store_dwordx2 v4, v[2:3], s[0:1] offset:16
        s_mov_b64 exec, s[10:11]
        s_endpgm
    "#;
    let (code, decoded) = decode_asm(asm, DecodeWave::Wave64);
    let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave64, &code, 64);
    let caps = caps_cs(64);
    let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave64);
    let compiled = compile_program_with_header(&decoded, &hdr, &key).expect("compile invariants");
    validate_spirv(&compiled.spirv, "opt_structural_invariants");

    // Bounded OpTypeStruct count (PushConstant + PSB u32 + 1 shared CarryPair, NOT 10+ duplicates!).
    let n_structs = count_opcode(&compiled.spirv, op::TYPE_STRUCT);
    assert!(
        n_structs <= 5,
        "CarryPair struct types must be deduplicated, got {n_structs} OpTypeStruct"
    );
    // NoContraction decoration preserved on float ops.
    assert!(
        count_decoration(&compiled.spirv, dec::NO_CONTRACTION) >= 2,
        "NoContraction decoration must be preserved on float instructions"
    );

    let out_va = 0x1_0000_0000u64;
    let mut pc = vec![0u8; 160];
    put_u64(&mut pc, 0, out_va);
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_psb(out_va, vec![0u8; 32]);
    let res = run_compute(&compiled.spirv, &strict_cfg(64), &env).expect("interp invariants");
    let out = &res.memory.psb_buffers[0];

    // 64 active lanes -> exec_lo == u32::MAX, exec_hi == u32::MAX
    assert_eq!(get_u32(out, 0), u32::MAX, "Wave64 exec_lo mismatch");
    assert_eq!(get_u32(out, 4), u32::MAX, "Wave64 exec_hi mismatch");
    // 64-bit arithmetic check:
    // Start: (0xFFFFFFFF, 1) + (1, 0) = (0, 2)
    // + (0xFFFFFFFF, 1) = (0xFFFFFFFF, 3)
    // + (5, 2) = (4, 6)
    // + (0xFFFFFFFF, 3) = (3, 10)
    // + (7, 4) = (10, 14)
    assert_eq!(get_u32(out, 8), 10, "s8 low sum mismatch");
    assert_eq!(get_u32(out, 12), 14, "s9 high carry sum mismatch");
    // -0.0 + -0.0 == -0.0 (0x8000_0000), fma(-0.0, -0.0, -0.0) == +0.0 (0x0000_0000)
    assert_eq!(get_u32(out, 16), 0x8000_0000, "-0.0 + -0.0 must preserve -0.0");
    assert_eq!(get_u32(out, 20), 0x0000_0000, "fma(-0.0, -0.0, -0.0) must be +0.0");
}

// ---------------------------------------------------------------------------
// 9. Round 1 Regression (MUST-FIX #1): Constant loop exit / back-edge folding
//    must never leave OpLoopMerge with an unreachable continue block / 0 back-edges.
// ---------------------------------------------------------------------------

#[test]
fn opt_cfg_simplify_constant_loop_exit_preserves_valid_backedge() {
    let cases: &[(&str, &str, u32)] = &[
        // Case A: self-loop whose back-edge condition folds to constant false.
        (
            "self_loop_const_false_backedge",
            r#"
                s_mov_b32 s2, 0
                v_mov_b32 v1, 42
            .Lself:
                v_add_nc_u32 v1, v1, 1
                s_cmp_eq_u32 s2, 0
                s_cbranch_scc0 .Lself
                v_lshlrev_b32 v2, 2, v0
                global_store_dword v2, v1, s[0:1]
                s_endpgm
            "#,
            43,
        ),
        // Case B: top-tested loop with constant-true break on iteration 0.
        (
            "top_tested_const_true_break",
            r#"
                s_mov_b32 s2, 1
                v_mov_b32 v1, 100
            .Ltop:
                s_cmp_eq_u32 s2, 1
                s_cbranch_scc1 .Lexit
                v_add_nc_u32 v1, v1, 7
                s_branch .Ltop
            .Lexit:
                v_lshlrev_b32 v2, 2, v0
                global_store_dword v2, v1, s[0:1]
                s_endpgm
            "#,
            100,
        ),
        // Case C: nested selection inside loop taking constant-true break to loop merge.
        (
            "nested_sel_const_true_break",
            r#"
                s_mov_b32 s2, 5
                v_mov_b32 v1, 77
            .Lhdr:
                s_cmp_eq_u32 s2, 5
                s_cbranch_scc0 .Lelse
                s_branch .Ldone
            .Lelse:
                v_add_nc_u32 v1, v1, 1
                s_branch .Lhdr
            .Ldone:
                v_lshlrev_b32 v2, 2, v0
                global_store_dword v2, v1, s[0:1]
                s_endpgm
            "#,
            77,
        ),
    ];

    for &(label, asm, expected) in cases {
        let (code, decoded) = decode_asm(asm, DecodeWave::Wave32);
        let hdr = synth_header(DecodeStage::Cs, DecodeWave::Wave32, &code, 4);
        let caps = caps_cs(32);
        let key = caps.default_specialization_key(ShaderStage::Compute, WaveSize::Wave32);
        let compiled = compile_program_with_header(&decoded, &hdr, &key)
            .unwrap_or_else(|e| panic!("compile {label} failed: {e}"));
        validate_spirv(&compiled.spirv, label);

        let out_va = 0x1_0000_0000u64;
        let mut pc = vec![0u8; 160];
        put_u64(&mut pc, 0, out_va);
        let env = DispatchEnv::new()
            .with_push_constants(pc)
            .with_psb(out_va, vec![0u8; 4 * 4]);
        let res = run_compute(&compiled.spirv, &strict_cfg(32), &env)
            .unwrap_or_else(|e| panic!("interp {label} failed: {e:?}"));
        let out = &res.memory.psb_buffers[0];
        for lane in 0..4usize {
            assert_eq!(get_u32(out, lane * 4), expected, "{label} lane {lane}");
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Round 1 Regression (MUST-FIX #2): Vector-flattening OpCompositeConstruct
//     (e.g. v4u32 from [v2u32, u32, u32]) must NOT be mis-forwarded on CompositeExtract.
// ---------------------------------------------------------------------------

#[test]
fn opt_peephole_dce_vector_flattening_composite_construct_preserved() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));
    let u32_ty = b.ty_u32();
    let v2u32_ty = b.ty_vec(u32_ty, 2);
    let v4u32_ty = b.ty_vec(u32_ty, 4);

    // Output SSBO binding 0: { u32 out[4] }
    let c4 = b.const_u32(4);
    let arr_ty = b.ty_array(u32_ty, c4, Some(4));
    let ssbo_st = b.ty_struct(Some("OutBuf"), vec![StructMember::with_offset(arr_ty, 0)], true);
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_st,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(0),
            ..Default::default()
        },
        Some("out_buf"),
    );
    let ptr_u32_ty = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);

    let c0 = b.const_u32(0);
    let c11 = b.const_u32(11);
    let c22 = b.const_u32(22);
    let c33 = b.const_u32(33);
    let c44 = b.const_u32(44);
    let v2 = b.composite_construct(v2u32_ty, &[c11, c22]);
    // Flattening construct: 3 operands constructing a 4-component vector!
    let v4 = b.composite_construct(v4u32_ty, &[v2, c33, c44]);

    for idx in 0..4u32 {
        let comp = b.composite_extract(u32_ty, v4, &[idx]);
        let ci = b.const_u32(idx);
        let p = b.access_chain(ptr_u32_ty, ssbo_var, &[c0, ci], InstFlags::NONE);
        b.store(p, comp, MemoryAccess::NONE);
    }
    b.ret();

    let mut module = b.finish();
    peephole_dce::run_peephole_dce(&mut module);
    verify_module(&module).expect("verify_module after vector-flattening CompositeConstruct");
    let words = emit_module(&module).expect("emit spirv");
    validate_spirv(&words, "opt_peephole_dce_vector_flattening_composite_construct");

    let env = DispatchEnv::new().with_storage_buffer(0, 0, vec![0u8; 16]);
    let res = run_compute(&words, &strict_cfg(32), &env).expect("interp vector-flattening");
    let out = &res.memory.storage_buffers[&(0, 0)];
    assert_eq!(get_u32(out, 0), 11);
    assert_eq!(get_u32(out, 4), 22);
    assert_eq!(get_u32(out, 8), 33);
    assert_eq!(get_u32(out, 12), 44);
}

// ---------------------------------------------------------------------------
// 11. Round 1 Regression (MUST-FIX #3): Vector Op::ISubBorrow(v, v) must not
//     fold to scalar U32 constants and corrupt types.
// ---------------------------------------------------------------------------

#[test]
fn opt_peephole_dce_vector_isub_borrow_self_preserves_type() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));
    let u32_ty = b.ty_u32();
    let v2u32_ty = b.ty_vec(u32_ty, 2);
    let pair_ty = b.ty_struct(
        None,
        vec![
            StructMember::plain(v2u32_ty),
            StructMember::plain(v2u32_ty),
        ],
        false,
    );

    let c4 = b.const_u32(4);
    let arr_ty = b.ty_array(u32_ty, c4, Some(4));
    let ssbo_st = b.ty_struct(Some("OutBuf"), vec![StructMember::with_offset(arr_ty, 0)], true);
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_st,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(0),
            ..Default::default()
        },
        Some("out_buf"),
    );
    let ptr_u32_ty = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c7 = b.const_u32(7);
    let c9 = b.const_u32(9);
    let v = b.composite_construct(v2u32_ty, &[c7, c9]);
    let sb = b.emit_val(pair_ty, InstFlags::NONE, Op::ISubBorrow(v, v));
    let diff = b.composite_extract(v2u32_ty, sb, &[0]);
    let d0 = b.composite_extract(u32_ty, diff, &[0]);
    let d1 = b.composite_extract(u32_ty, diff, &[1]);
    let p0 = b.access_chain(ptr_u32_ty, ssbo_var, &[c0, c0], InstFlags::NONE);
    let p1 = b.access_chain(ptr_u32_ty, ssbo_var, &[c0, c1], InstFlags::NONE);
    b.store(p0, d0, MemoryAccess::NONE);
    b.store(p1, d1, MemoryAccess::NONE);
    b.ret();

    let mut module = b.finish();
    peephole_dce::run_peephole_dce(&mut module);
    verify_module(&module).expect("verify_module after vector ISubBorrow(v, v)");
    let words = emit_module(&module).expect("emit spirv");
    validate_spirv(&words, "opt_peephole_dce_vector_isub_borrow_self");
}

// ---------------------------------------------------------------------------
// 12. Round 1 Regression (MUST-FIX #4): Non-nullable Pointer LocalVar must
//     stay unpromoted in local_mem_opt (no illegal OpConstantNull on PSB pointer).
// ---------------------------------------------------------------------------

#[test]
fn opt_local_mem_opt_skips_non_nullable_psb_pointer_local_var() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.module_mut().addressing_model = vk_spv_ir::AddressingModel::PhysicalStorageBuffer64;
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));
    let u32_ty = b.ty_u32();
    let v2u32_ty = b.ty_vec(u32_ty, 2);

    // PushConstant providing a 64-bit BDA address as uvec2.
    let pc_st = b.ty_struct(Some("Pc"), vec![StructMember::with_offset(v2u32_ty, 0)], true);
    let (_, pc_var) = b.add_global(
        StorageClass::PushConstant,
        pc_st,
        VarDecorations::default(),
        Some("pc"),
    );
    let pc_v2_ptr = b.ty_ptr(StorageClass::PushConstant, v2u32_ty);

    let psb_st = b.ty_struct(Some("PsbU32"), vec![StructMember::with_offset(u32_ty, 0)], true);
    let psb_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, psb_st);
    let psb_elem_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, u32_ty);

    // Uninitialized Function LocalVar holding a PhysicalStorageBuffer pointer!
    let (_, ptr_local) = b.add_local_var(psb_ptr_ty, Some("spill_psb_ptr"));

    let c0 = b.const_u32(0);
    let c42 = b.const_u32(42);
    let pc_p = b.access_chain(pc_v2_ptr, pc_var, &[c0], InstFlags::NONE);
    let addr_v2 = b.load(v2u32_ty, pc_p, MemoryAccess::NONE, InstFlags::NONE);
    let addr_lo = b.composite_extract(u32_ty, addr_v2, &[0]);
    let bool_ty = b.ty_bool();
    let cond = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(addr_lo, c0));
    let psb_p = b.bitcast(psb_ptr_ty, addr_v2);

    let then_blk = b.create_block(Some("then"));
    let merge_blk = b.create_block(Some("merge"));
    b.selection_merge(merge_blk, SelectionControl::None);
    b.branch_cond(cond, then_blk, merge_blk);

    b.switch_to_block(then_blk);
    b.store(ptr_local, psb_p, MemoryAccess::NONE);
    b.branch(merge_blk);

    b.switch_to_block(merge_blk);
    let loaded_ptr = b.load(psb_ptr_ty, ptr_local, MemoryAccess::NONE, InstFlags::NONE);
    let use_blk = b.create_block(Some("use_ptr"));
    let end_blk = b.create_block(Some("end"));
    b.selection_merge(end_blk, SelectionControl::None);
    b.branch_cond(cond, use_blk, end_blk);

    b.switch_to_block(use_blk);
    let elem_p = b.access_chain(psb_elem_ptr_ty, loaded_ptr, &[c0], InstFlags::NONE);
    b.store(elem_p, c42, MemoryAccess::aligned(4));
    b.branch(end_blk);

    b.switch_to_block(end_blk);
    b.ret();

    let mut module = b.finish();
    let stats = local_mem_opt::run_local_mem_opt(&mut module);
    assert_eq!(
        stats.promoted_vars, 0,
        "PhysicalStorageBuffer pointer LocalVar must NOT be promoted by mem2reg"
    );
    assert_eq!(
        module.functions[0].local_vars.len(),
        1,
        "PhysicalStorageBuffer pointer LocalVar must remain intact"
    );
    verify_module(&module).expect("verify_module with unpromoted PSB pointer LocalVar");
    let words = emit_module(&module).expect("emit spirv");
    validate_spirv(&words, "opt_local_mem_opt_psb_pointer_local_var");
}

// ---------------------------------------------------------------------------
// 13. Round 1 Regression (SHOULD-FIX #5): Empty-selection collapse in
//     cfg_simplify must skip NON_UNIFORM merge OpPhis and propagate other
//     OpPhi InstFlags (e.g. NO_CONTRACTION) onto synthesized OpSelect.
// ---------------------------------------------------------------------------

#[test]
fn opt_cfg_simplify_preserves_phi_flags_and_non_uniform_on_empty_selection() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));
    let u32_ty = b.ty_u32();
    let bool_ty = b.ty_bool();

    let c4 = b.const_u32(4);
    let arr_ty = b.ty_array(u32_ty, c4, Some(4));
    let ssbo_st = b.ty_struct(Some("OutBuf"), vec![StructMember::with_offset(arr_ty, 0)], true);
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_st,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(0),
            ..Default::default()
        },
        Some("out_buf"),
    );
    let ptr_u32_ty = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c10 = b.const_u32(10);
    let c20 = b.const_u32(20);
    let p_in = b.access_chain(ptr_u32_ty, ssbo_var, &[c0, c0], InstFlags::NONE);
    let x = b.load(u32_ty, p_in, MemoryAccess::NONE, InstFlags::NONE);
    let cond = b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(x, c0));

    // Selection A: empty arm with NON_UNIFORM merge OpPhi -> must NOT collapse!
    let h1 = b.current_block();
    let t1 = b.create_block(Some("t1"));
    let m1 = b.create_block(Some("m1"));
    b.selection_merge(m1, SelectionControl::None);
    b.branch_cond(cond, t1, m1);
    b.switch_to_block(t1);
    b.branch(m1);
    b.switch_to_block(m1);
    let phi_nu = b.phi(u32_ty, &[(c10, t1), (c20, h1)]);
    b.set_inst_flags(phi_nu, InstFlags::NON_UNIFORM);

    // Selection B: empty arm with NO_CONTRACTION merge OpPhi -> collapses & propagates flag!
    let h2 = b.current_block();
    let t2 = b.create_block(Some("t2"));
    let m2 = b.create_block(Some("m2"));
    b.selection_merge(m2, SelectionControl::None);
    b.branch_cond(cond, t2, m2);
    b.switch_to_block(t2);
    b.branch(m2);
    b.switch_to_block(m2);
    let phi_nc = b.phi(u32_ty, &[(c10, t2), (c20, h2)]);
    b.set_inst_flags(phi_nc, InstFlags::NO_CONTRACTION);

    let p0 = b.access_chain(ptr_u32_ty, ssbo_var, &[c0, c0], InstFlags::NONE);
    let p1 = b.access_chain(ptr_u32_ty, ssbo_var, &[c0, c1], InstFlags::NONE);
    b.store(p0, phi_nu, MemoryAccess::NONE);
    b.store(p1, phi_nc, MemoryAccess::NONE);
    b.ret();

    let mut module = b.finish();
    let stats = cfg_simplify::run_cfg_simplify(&mut module);
    // Exactly Selection B collapses; Selection A stays intact because of NON_UNIFORM.
    assert_eq!(
        stats.collapsed_selections, 1,
        "only the non-NON_UNIFORM empty selection should collapse"
    );
    let has_nc_select = module.functions[0].insts.iter().any(|inst| {
        matches!(inst.op, Op::Select { .. }) && inst.flags.contains(InstFlags::NO_CONTRACTION)
    });
    assert!(
        has_nc_select,
        "synthesized OpSelect must inherit NO_CONTRACTION flag from replaced OpPhi"
    );
    verify_module(&module).expect("verify_module after phi-flag-preserving cfg_simplify");
    let words = emit_module(&module).expect("emit spirv");
    validate_spirv(&words, "opt_cfg_simplify_phi_flags");
}


//! Extended DS / LDS lowering: `ds_nop`, `ds_append`/`ds_consume`, `ds_read/write_addtid_b32`,
//! wide/strided `ds_read2/write2{st64}_{b32,b64}`, sub-dword & D16 LDS reads/writes,
//! `ds_cmpst{_rtn}_{b32,f32}`, and `ds_wrxchg2{st64}_rtn_b32`.

use vk_rdna_decode::{ExtMod, MachineInst, Opcode};
use vk_spv_ir::{
    InstFlags, MemorySemantics, Op, Scope, SelectionControl, StorageClass, ValueId,
};

use super::LowerCtx;
use super::mem_ds_exp::{lds_read_u32, lds_write_u32};
use super::mem_vmem_ext::emit_fcmpswap_loop;
use crate::error::CompileError;
use crate::wave::WaveOps;

fn ds_pair_offsets(ctx: &LowerCtx<'_>, inst: &MachineInst, off16: u16) -> (u32, u32) {
    match ctx.program.ext_mod(inst).copied() {
        Some(ExtMod::DsOffsets { offset0, offset1 }) => (u32::from(offset0), u32::from(offset1)),
        _ => (u32::from(off16 & 0xFF), u32::from(off16 >> 8)),
    }
}

/// Writes `value` (low 8 or 16 bits) into LDS byte address `byte_addr` using race-free Workgroup
/// `AtomicAnd` + `AtomicOr` (splitting 16-bit stores at `byte_off == 3` across adjacent dwords).
fn lds_write_subdword(
    ctx: &mut LowerCtx<'_>,
    byte_addr: ValueId,
    val_u32: ValueId,
    width_bits: u32,
    pc: u32,
) -> Result<(), CompileError> {
    let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
        pc,
        detail: "LDS sub-dword write in shader without Workgroup LDS".to_string(),
    })?;
    ctx.has_mem_write = true;
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c8 = ctx.b.const_u32(8);
    let c24 = ctx.b.const_u32(24);
    let c_ff = ctx.b.const_u32(0xFF);
    let c_ffff = ctx.b.const_u32(0xFFFF);

    let dw = ctx.b.shift_right_logical(byte_addr, c2);
    let byte_off = ctx.b.bitwise_and(byte_addr, c3);
    let bit_off = ctx.b.shift_left(byte_off, c3);
    let active = ctx.read_active();

    let emit_rmw = |ctx: &mut LowerCtx<'_>,
                    dw_idx: ValueId,
                    mask: ValueId,
                    ins_val: ValueId,
                    cond: ValueId| {
        let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dw_idx) {
            Some(in_b) => ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(cond, in_b)),
            None => cond,
        };
        let body_blk = ctx.b.create_block(Some("lds_sub_wr"));
        let merge_blk = ctx.b.create_block(Some("lds_sub_end"));
        ctx.b.set_lane_divergent_guard(body_blk, true);
        ctx.b.selection_merge(merge_blk, SelectionControl::None);
        ctx.b.branch_cond(guard, body_blk, merge_blk);

        ctx.b.switch_to_block(body_blk);
        let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dw_idx], InstFlags::NONE);
        let nmask = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mask));
        let _ = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::AtomicAnd {
                ptr,
                scope: Scope::Workgroup,
                semantics: MemorySemantics::NONE,
                value: nmask,
            },
        );
        let _ = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::AtomicOr {
                ptr,
                scope: Scope::Workgroup,
                semantics: MemorySemantics::NONE,
                value: ins_val,
            },
        );
        ctx.b.branch(merge_blk);
        ctx.b.switch_to_block(merge_blk);
    };

    if width_bits == 8 {
        let bval = ctx.b.bitwise_and(val_u32, c_ff);
        let mask = ctx.b.shift_left(c_ff, bit_off);
        let ins = ctx.b.shift_left(bval, bit_off);
        emit_rmw(ctx, dw, mask, ins, active);
    } else {
        let is_cross = ctx.b.iequal(byte_off, c3);
        let safe_bit = ctx.b.select(is_cross, c0, bit_off);
        let hval = ctx.b.bitwise_and(val_u32, c_ffff);
        let lo_byte = ctx.b.bitwise_and(val_u32, c_ff);
        let hi_byte_raw = ctx.b.shift_right_logical(val_u32, c8);
        let hi_byte = ctx.b.bitwise_and(hi_byte_raw, c_ff);

        let norm_mask = ctx.b.shift_left(c_ffff, safe_bit);
        let norm_ins = ctx.b.shift_left(hval, safe_bit);
        let cross_mask0 = ctx.b.const_u32(0xFF00_0000);
        let cross_ins0 = ctx.b.shift_left(lo_byte, c24);
        let mask0 = ctx.b.select(is_cross, cross_mask0, norm_mask);
        let ins0 = ctx.b.select(is_cross, cross_ins0, norm_ins);
        emit_rmw(ctx, dw, mask0, ins0, active);

        let dw1 = ctx.b.iadd(dw, c1);
        let do_hi = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, is_cross));
        emit_rmw(ctx, dw1, c_ff, hi_byte, do_hi);
    }
    Ok(())
}

/// Reads an 8-bit or 16-bit value from LDS byte address `byte_addr`, handling `byte_off == 3`
/// dword-crossing for 16-bit loads cleanly.
fn lds_read_subdword(
    ctx: &mut LowerCtx<'_>,
    byte_addr: ValueId,
    width_bits: u32,
    signed: bool,
    pc: u32,
) -> Result<ValueId, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c8 = ctx.b.const_u32(8);
    let c24 = ctx.b.const_u32(24);
    let c_ff = ctx.b.const_u32(0xFF);
    let cw = ctx.b.const_u32(width_bits);

    let dw = ctx.b.shift_right_logical(byte_addr, c2);
    let byte_off = ctx.b.bitwise_and(byte_addr, c3);
    let bit_off = ctx.b.shift_left(byte_off, c3);
    let word = lds_read_u32(ctx, dw, pc)?;

    let raw = if width_bits == 16 {
        let is_cross = ctx.b.iequal(byte_off, c3);
        let safe_bit = ctx.b.select(is_cross, c0, bit_off);
        let norm = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: word,
                offset: safe_bit,
                count: cw,
            },
        );
        // Only load `dw + 1` when `byte_off == 3` so aligned 16-bit LDS reads never touch an
        // adjacent dword (avoiding spurious Workgroup data races).
        let hdr_blk = ctx.b.current_block();
        let cross_blk = ctx.b.create_block(Some("lds_r16_x"));
        let merge_blk = ctx.b.create_block(Some("lds_r16_m"));
        ctx.b.set_lane_divergent_guard(cross_blk, true);
        ctx.b.selection_merge(merge_blk, SelectionControl::None);
        ctx.b.branch_cond(is_cross, cross_blk, merge_blk);

        ctx.b.switch_to_block(cross_blk);
        let dw1 = ctx.b.iadd(dw, c1);
        let next_word = lds_read_u32(ctx, dw1, pc)?;
        let lo_b = ctx.b.shift_right_logical(word, c24);
        let hi_b = ctx.b.bitwise_and(next_word, c_ff);
        let hi_sh = ctx.b.shift_left(hi_b, c8);
        let cross = ctx.b.bitwise_or(lo_b, hi_sh);
        let cross_exit = ctx.b.current_block();
        ctx.b.branch(merge_blk);

        ctx.b.switch_to_block(merge_blk);
        ctx.b.phi(u32_ty, &[(cross, cross_exit), (norm, hdr_blk)])
    } else {
        ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: word,
                offset: bit_off,
                count: cw,
            },
        )
    };

    if signed {
        let ri = ctx.b.bitcast(i32_ty, raw);
        let ex = ctx.b.emit_val(
            i32_ty,
            InstFlags::NONE,
            Op::BitFieldSExtract {
                base: ri,
                offset: c0,
                count: cw,
            },
        );
        Ok(ctx.b.bitcast(u32_ty, ex))
    } else {
        Ok(raw)
    }
}

fn write_d16_lane(ctx: &mut LowerCtx<'_>, dst: vk_rdna_decode::Operand, val: ValueId, hi: bool) {
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c_hi_mask = ctx.b.const_u32(0xFFFF_0000);
    let v16 = ctx.b.bitwise_and(val, c_ffff);
    let old = ctx.read_op_u32(dst);
    let merged = if hi {
        let keep = ctx.b.bitwise_and(old, c_ffff);
        let sh = ctx.b.shift_left(v16, c16);
        ctx.b.bitwise_or(keep, sh)
    } else {
        let keep = ctx.b.bitwise_and(old, c_hi_mask);
        ctx.b.bitwise_or(keep, v16)
    };
    ctx.write_op_u32(dst, merged);
}

/// Extended DS / LDS lowering. Returns `Ok(true)` if handled.
pub(crate) fn try_lower_ds_ext(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    off16: u16,
) -> Result<bool, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let c2 = ctx.b.const_u32(2);

    match inst.opcode {
        Opcode::DsNop => {}

        Opcode::DsAppend | Opcode::DsConsume => {
            let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
                pc: inst.pc,
                detail: "ds_append/ds_consume in shader without Workgroup LDS".to_string(),
            })?;
            ctx.has_mem_write = true;
            let active = ctx.read_active();
            let exec_mask = ctx
                .wave
                .active_exec_mask(&mut ctx.b, &mut ctx.wave_state, active);
            let cnt_lo = ctx
                .b
                .emit_val(u32_ty, InstFlags::NONE, Op::BitCount(exec_mask.lo));
            let cnt = if let Some(hi) = exec_mask.hi {
                let cnt_hi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(hi));
                ctx.b.iadd(cnt_lo, cnt_hi)
            } else {
                cnt_lo
            };
            let c0 = ctx.b.const_u32(0);
            let c64 = ctx.b.const_u32(64);
            let first = crate::wave::find_lsb_mask(&mut ctx.b, exec_mask, c64);
            let lane = ctx.wave.lane_id(&mut ctx.b, &mut ctx.wave_state);
            let is_first = ctx.b.iequal(lane, first);
            // GFX10/RDNA2 ISA: `ds_append` / `ds_consume` address `byte_off = M0[15:0] + offset16`.
            let m0 = ctx.read_m0();
            let c_ffff = ctx.b.const_u32(0xFFFF);
            let m0_lo = ctx.b.bitwise_and(m0, c_ffff);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let byte_off = ctx.b.iadd(m0_lo, c_off);
            let c2 = ctx.b.const_u32(2);
            let dw = ctx.b.shift_right_logical(byte_off, c2);
            let base_do = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(is_first, active));
            let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dw) {
                Some(in_b) => ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(base_do, in_b)),
                None => base_do,
            };

            let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
            let hdr_blk = ctx.b.current_block();
            let body_blk = ctx.b.create_block(Some("ds_app_ok"));
            let merge_blk = ctx.b.create_block(Some("ds_app_end"));
            ctx.b.set_lane_divergent_guard(body_blk, true);
            ctx.b.selection_merge(merge_blk, SelectionControl::None);
            ctx.b.branch_cond(guard, body_blk, merge_blk);

            ctx.b.switch_to_block(body_blk);
            let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dw], InstFlags::NONE);
            let atom_op = if inst.opcode == Opcode::DsAppend {
                Op::AtomicIAdd {
                    ptr,
                    scope: Scope::Workgroup,
                    semantics: MemorySemantics::NONE,
                    value: cnt,
                }
            } else {
                Op::AtomicISub {
                    ptr,
                    scope: Scope::Workgroup,
                    semantics: MemorySemantics::NONE,
                    value: cnt,
                }
            };
            let old_val = ctx.b.emit_val(u32_ty, InstFlags::NONE, atom_op);
            ctx.b.branch(merge_blk);

            ctx.b.switch_to_block(merge_blk);
            let phi_old = ctx.b.phi(u32_ty, &[(old_val, body_blk), (c0, hdr_blk)]);
            // Broadcast from first active lane to all active lanes; fall back to `lane` (always
            // present in the subgroup) when `EXEC == 0` so `OpGroupNonUniformShuffle` never reads
            // an absent lane on partial waves.
            let any_act = ctx.wave.any(&mut ctx.b, &mut ctx.wave_state, active);
            let safe_first = ctx.b.select(any_act, first, lane);
            let bcast = ctx
                .wave
                .readlane(&mut ctx.b, &mut ctx.wave_state, phi_old, safe_first);
            ctx.write_op_u32(inst.dst, bcast);
        }

        Opcode::DsReadAddtidB32 | Opcode::DsWriteAddtidB32 => {
            let m0 = ctx.read_m0();
            let c_ffff = ctx.b.const_u32(0xFFFF);
            let base = ctx.b.bitwise_and(m0, c_ffff);
            let lane = ctx.wave.lane_id(&mut ctx.b, &mut ctx.wave_state);
            let lane_bytes = ctx.b.shift_left(lane, c2);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let a0 = ctx.b.iadd(base, lane_bytes);
            let byte_addr = ctx.b.iadd(a0, c_off);
            let dw = ctx.b.shift_right_logical(byte_addr, c2);
            if inst.opcode == Opcode::DsReadAddtidB32 {
                let val = lds_read_u32(ctx, dw, inst.pc)?;
                ctx.write_op_u32(inst.dst, val);
            } else {
                let val = ctx.read_op_u32(inst.src[1]);
                lds_write_u32(ctx, dw, val, inst.pc)?;
            }
        }

        Opcode::DsRead2st64B32 | Opcode::DsRead2B64 | Opcode::DsRead2st64B64 => {
            let is_b64 = matches!(inst.opcode, Opcode::DsRead2B64 | Opcode::DsRead2st64B64);
            let is_st64 = matches!(
                inst.opcode,
                Opcode::DsRead2st64B32 | Opcode::DsRead2st64B64
            );
            let words_per_elem: u32 = if is_b64 { 2 } else { 1 };
            let stride_dwords: u32 = words_per_elem * if is_st64 { 64 } else { 1 };
            let (o0, o1) = ds_pair_offsets(ctx, inst, off16);
            let addr = ctx.read_op_u32(inst.src[0]);
            let base_dw = ctx.b.shift_right_logical(addr, c2);
            let mut vals = Vec::with_capacity((words_per_elem * 2) as usize);
            for off in [o0, o1] {
                let c_elem = ctx.b.const_u32(off * stride_dwords);
                let elem_dw = ctx.b.iadd(base_dw, c_elem);
                for w in 0..words_per_elem {
                    let dw = if w == 0 {
                        elem_dw
                    } else {
                        let cw = ctx.b.const_u32(w);
                        ctx.b.iadd(elem_dw, cw)
                    };
                    vals.push(lds_read_u32(ctx, dw, inst.pc)?);
                }
            }
            for (k, v) in vals.into_iter().enumerate() {
                ctx.write_op_u32_offset(inst.dst, k as u8, v);
            }
        }

        Opcode::DsWrite2st64B32 | Opcode::DsWrite2B64 | Opcode::DsWrite2st64B64 => {
            let is_b64 = matches!(inst.opcode, Opcode::DsWrite2B64 | Opcode::DsWrite2st64B64);
            let is_st64 = matches!(
                inst.opcode,
                Opcode::DsWrite2st64B32 | Opcode::DsWrite2st64B64
            );
            let words_per_elem: u32 = if is_b64 { 2 } else { 1 };
            let stride_dwords: u32 = words_per_elem * if is_st64 { 64 } else { 1 };
            let (o0, o1) = ds_pair_offsets(ctx, inst, off16);
            let addr = ctx.read_op_u32(inst.src[0]);
            let base_dw = ctx.b.shift_right_logical(addr, c2);
            let srcs = [inst.src[1], inst.src[2]];
            for (elem_idx, off) in [o0, o1].into_iter().enumerate() {
                let c_elem = ctx.b.const_u32(off * stride_dwords);
                let elem_dw = ctx.b.iadd(base_dw, c_elem);
                for w in 0..words_per_elem {
                    let dw = if w == 0 {
                        elem_dw
                    } else {
                        let cw = ctx.b.const_u32(w);
                        ctx.b.iadd(elem_dw, cw)
                    };
                    let val = ctx.read_op_u32_offset(srcs[elem_idx], w as u8, false);
                    lds_write_u32(ctx, dw, val, inst.pc)?;
                }
            }
        }

        Opcode::DsReadU8
        | Opcode::DsReadI8
        | Opcode::DsReadU16
        | Opcode::DsReadI16
        | Opcode::DsReadU8D16
        | Opcode::DsReadU8D16Hi
        | Opcode::DsReadI8D16
        | Opcode::DsReadI8D16Hi
        | Opcode::DsReadU16D16
        | Opcode::DsReadU16D16Hi => {
            let addr = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let byte_addr = ctx.b.iadd(addr, c_off);
            let width = match inst.opcode {
                Opcode::DsReadU16
                | Opcode::DsReadI16
                | Opcode::DsReadU16D16
                | Opcode::DsReadU16D16Hi => 16,
                _ => 8,
            };
            let signed = matches!(
                inst.opcode,
                Opcode::DsReadI8
                    | Opcode::DsReadI16
                    | Opcode::DsReadI8D16
                    | Opcode::DsReadI8D16Hi
            );
            let val = lds_read_subdword(ctx, byte_addr, width, signed, inst.pc)?;
            match inst.opcode {
                Opcode::DsReadU8D16 | Opcode::DsReadI8D16 | Opcode::DsReadU16D16 => {
                    write_d16_lane(ctx, inst.dst, val, false);
                }
                Opcode::DsReadU8D16Hi | Opcode::DsReadI8D16Hi | Opcode::DsReadU16D16Hi => {
                    write_d16_lane(ctx, inst.dst, val, true);
                }
                _ => ctx.write_op_u32(inst.dst, val),
            }
        }

        Opcode::DsWriteB8
        | Opcode::DsWriteB8D16Hi
        | Opcode::DsWriteB16
        | Opcode::DsWriteB16D16Hi => {
            let addr = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let byte_addr = ctx.b.iadd(addr, c_off);
            let mut val = ctx.read_op_u32(inst.src[1]);
            if matches!(
                inst.opcode,
                Opcode::DsWriteB8D16Hi | Opcode::DsWriteB16D16Hi
            ) {
                let c16 = ctx.b.const_u32(16);
                val = ctx.b.shift_right_logical(val, c16);
            }
            let width = if matches!(inst.opcode, Opcode::DsWriteB8 | Opcode::DsWriteB8D16Hi) {
                8
            } else {
                16
            };
            lds_write_subdword(ctx, byte_addr, val, width, inst.pc)?;
        }

        Opcode::DsCmpstB32 | Opcode::DsCmpstRtnB32 | Opcode::DsCmpstF32 | Opcode::DsCmpstRtnF32 => {
            let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
                pc: inst.pc,
                detail: "LDS cmpst in shader without Workgroup LDS".to_string(),
            })?;
            ctx.has_mem_write = true;
            let addr = ctx.read_op_u32(inst.src[0]);
            let c_off = ctx.b.const_u32(u32::from(off16));
            let base_byte = ctx.b.iadd(addr, c_off);
            let dw = ctx.b.shift_right_logical(base_byte, c2);
            let cmp = ctx.read_op_u32(inst.src[1]);
            let swap = ctx.read_op_u32(inst.src[2]);
            let active = ctx.read_active();
            let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dw) {
                Some(in_b) => ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_b)),
                None => active,
            };

            let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
            let hdr_blk = ctx.b.current_block();
            let body_blk = ctx.b.create_block(Some("lds_cas_ok"));
            let merge_blk = ctx.b.create_block(Some("lds_cas_end"));
            ctx.b.set_lane_divergent_guard(body_blk, true);
            ctx.b.selection_merge(merge_blk, SelectionControl::None);
            ctx.b.branch_cond(guard, body_blk, merge_blk);

            ctx.b.switch_to_block(body_blk);
            let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dw], InstFlags::NONE);
            let old = if matches!(inst.opcode, Opcode::DsCmpstF32 | Opcode::DsCmpstRtnF32) {
                emit_fcmpswap_loop(ctx, ptr, Scope::Workgroup, swap, cmp)
            } else {
                ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::AtomicCompareExchange {
                        ptr,
                        scope: Scope::Workgroup,
                        equal_sem: MemorySemantics::NONE,
                        unequal_sem: MemorySemantics::NONE,
                        value: swap,
                        comparator: cmp,
                    },
                )
            };
            let exit_blk = ctx.b.current_block();
            ctx.b.branch(merge_blk);

            ctx.b.switch_to_block(merge_blk);
            let zero = ctx.b.const_u32(0);
            let merged = ctx.b.phi(u32_ty, &[(old, exit_blk), (zero, hdr_blk)]);
            if !inst.dst.is_none() {
                ctx.write_op_u32(inst.dst, merged);
            }
        }

        Opcode::DsWrxchg2RtnB32 | Opcode::DsWrxchg2st64RtnB32 => {
            let lds = ctx.abi.lds_var.ok_or_else(|| CompileError::Lowering {
                pc: inst.pc,
                detail: "LDS wrxchg2 in shader without Workgroup LDS".to_string(),
            })?;
            ctx.has_mem_write = true;
            let (o0, o1) = ds_pair_offsets(ctx, inst, off16);
            let stride: u32 = if inst.opcode == Opcode::DsWrxchg2st64RtnB32 {
                64
            } else {
                1
            };
            let addr = ctx.read_op_u32(inst.src[0]);
            let base_dw = ctx.b.shift_right_logical(addr, c2);
            let v0 = ctx.read_op_u32(inst.src[1]);
            let v1 = ctx.read_op_u32(inst.src[2]);
            let wg_ptr_ty = ctx.b.ty_ptr(StorageClass::Workgroup, u32_ty);
            let active = ctx.read_active();

            let mut olds = [v0; 2];
            for (k, (off, val)) in [(o0, v0), (o1, v1)].into_iter().enumerate() {
                let c_off = ctx.b.const_u32(off * stride);
                let dw = ctx.b.iadd(base_dw, c_off);
                let guard = match ctx.abi.lds_in_bounds(&mut ctx.b, dw) {
                    Some(in_b) => ctx
                        .b
                        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, in_b)),
                    None => active,
                };
                let hdr_blk = ctx.b.current_block();
                let body_blk = ctx.b.create_block(Some("lds_xchg2_ok"));
                let merge_blk = ctx.b.create_block(Some("lds_xchg2_end"));
                ctx.b.set_lane_divergent_guard(body_blk, true);
                ctx.b.selection_merge(merge_blk, SelectionControl::None);
                ctx.b.branch_cond(guard, body_blk, merge_blk);

                ctx.b.switch_to_block(body_blk);
                let ptr = ctx.b.access_chain(wg_ptr_ty, lds, &[dw], InstFlags::NONE);
                let old = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::AtomicExchange {
                        ptr,
                        scope: Scope::Workgroup,
                        semantics: MemorySemantics::NONE,
                        value: val,
                    },
                );
                ctx.b.branch(merge_blk);

                ctx.b.switch_to_block(merge_blk);
                let zero = ctx.b.const_u32(0);
                olds[k] = ctx.b.phi(u32_ty, &[(old, body_blk), (zero, hdr_blk)]);
            }
            ctx.write_op_u32_offset(inst.dst, 0, olds[0]);
            ctx.write_op_u32_offset(inst.dst, 1, olds[1]);
        }

        _ => return Ok(false),
    }

    Ok(true)
}

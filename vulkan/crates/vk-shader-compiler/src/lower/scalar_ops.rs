//! Scalar ALU helpers (`SOPC`, `SOPK`, `iadd_carry_ty`, `wqm_word`, 64-bit shifts, bitops).

use vk_rdna_decode::{MachineInst, Opcode};
use vk_spv_ir::{GlslOp, InstFlags, Op, StructMember, TypeId, ValueId, WaveSize};

use super::LowerCtx;
use crate::error::CompileError;
use crate::wave::{ExecMaskOp, LaneMask, WaveOps, combine_mask_word};

/// Lowers `SOPC` and `SOPK` instructions; returns `Ok(true)` if handled.
pub(crate) fn lower_sopc_sopk(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<bool, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        Opcode::SCmpEqI32
        | Opcode::SCmpLgI32
        | Opcode::SCmpGtI32
        | Opcode::SCmpGeI32
        | Opcode::SCmpLtI32
        | Opcode::SCmpLeI32
        | Opcode::SCmpkEqI32
        | Opcode::SCmpkLgI32
        | Opcode::SCmpkGtI32
        | Opcode::SCmpkGeI32
        | Opcode::SCmpkLtI32
        | Opcode::SCmpkLeI32 => {
            let a = ctx.read_op_i32(inst.src[0]);
            let b = ctx.read_op_i32(inst.src[1]);
            let op = match inst.opcode {
                Opcode::SCmpEqI32 | Opcode::SCmpkEqI32 => Op::IEqual(a, b),
                Opcode::SCmpLgI32 | Opcode::SCmpkLgI32 => Op::INotEqual(a, b),
                Opcode::SCmpGtI32 | Opcode::SCmpkGtI32 => Op::SGreaterThan(a, b),
                Opcode::SCmpGeI32 | Opcode::SCmpkGeI32 => Op::SGreaterThanEqual(a, b),
                Opcode::SCmpLtI32 | Opcode::SCmpkLtI32 => Op::SLessThan(a, b),
                _ => Op::SLessThanEqual(a, b),
            };
            let res = ctx.b.emit_val(bool_ty, InstFlags::NONE, op);
            ctx.write_scc(res);
            Ok(true)
        }
        Opcode::SCmpEqU32
        | Opcode::SCmpLgU32
        | Opcode::SCmpGtU32
        | Opcode::SCmpGeU32
        | Opcode::SCmpLtU32
        | Opcode::SCmpLeU32
        | Opcode::SCmpkEqU32
        | Opcode::SCmpkLgU32
        | Opcode::SCmpkGtU32
        | Opcode::SCmpkGeU32
        | Opcode::SCmpkLtU32
        | Opcode::SCmpkLeU32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let op = match inst.opcode {
                Opcode::SCmpEqU32 | Opcode::SCmpkEqU32 => Op::IEqual(a, b),
                Opcode::SCmpLgU32 | Opcode::SCmpkLgU32 => Op::INotEqual(a, b),
                Opcode::SCmpGtU32 | Opcode::SCmpkGtU32 => Op::UGreaterThan(a, b),
                Opcode::SCmpGeU32 | Opcode::SCmpkGeU32 => Op::UGreaterThanEqual(a, b),
                Opcode::SCmpLtU32 | Opcode::SCmpkLtU32 => Op::ULessThan(a, b),
                _ => Op::ULessThanEqual(a, b),
            };
            let res = ctx.b.emit_val(bool_ty, InstFlags::NONE, op);
            ctx.write_scc(res);
            Ok(true)
        }
        Opcode::SCmpEqU64 | Opcode::SCmpLgU64 => {
            let (alo, ahi) = ctx.read_op_pair(inst.src[0]);
            let (blo, bhi) = ctx.read_op_pair(inst.src[1]);
            let eq_lo = ctx.b.iequal(alo, blo);
            let eq_hi = ctx.b.iequal(ahi, bhi);
            let eq = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(eq_lo, eq_hi));
            let res = if inst.opcode == Opcode::SCmpEqU64 {
                eq
            } else {
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(eq))
            };
            ctx.write_scc(res);
            Ok(true)
        }
        Opcode::SBitcmp0B32 | Opcode::SBitcmp1B32 => {
            let val = ctx.read_op_u32(inst.src[0]);
            let raw_b = ctx.read_op_u32(inst.src[1]);
            let c0 = ctx.b.const_u32(0);
            let c1 = ctx.b.const_u32(1);
            let c31 = ctx.b.const_u32(31);
            let bit = ctx.b.bitwise_and(raw_b, c31);
            let sh = ctx.b.shift_right_logical(val, bit);
            let bval = ctx.b.bitwise_and(sh, c1);
            let cmp = if inst.opcode == Opcode::SBitcmp1B32 {
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bval, c0))
            } else {
                ctx.b.iequal(bval, c0)
            };
            ctx.write_scc(cmp);
            Ok(true)
        }
        Opcode::SBitcmp0B64 | Opcode::SBitcmp1B64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let raw_b = ctx.read_op_u32(inst.src[1]);
            let c0 = ctx.b.const_u32(0);
            let c1 = ctx.b.const_u32(1);
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let c63 = ctx.b.const_u32(63);
            let bit6 = ctx.b.bitwise_and(raw_b, c63);
            let is_lo = ctx.b.uless_than(bit6, c32);
            let word = ctx.b.select(is_lo, lo, hi);
            let sh = ctx.b.bitwise_and(bit6, c31);
            let shifted = ctx.b.shift_right_logical(word, sh);
            let bval = ctx.b.bitwise_and(shifted, c1);
            let cmp = if inst.opcode == Opcode::SBitcmp1B64 {
                ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bval, c0))
            } else {
                ctx.b.iequal(bval, c0)
            };
            ctx.write_scc(cmp);
            Ok(true)
        }
        Opcode::SMovkI32 => {
            let imm = ctx.read_op_u32(inst.src[0]);
            ctx.write_op_u32(inst.dst, imm);
            Ok(true)
        }
        Opcode::SCmovkI32 => {
            let imm = ctx.read_op_u32(inst.src[0]);
            let old = ctx.read_op_u32(inst.dst);
            let scc = ctx.read_scc();
            let res = ctx.b.select(scc, imm, old);
            ctx.write_op_u32(inst.dst, res);
            Ok(true)
        }
        Opcode::SAddkI32 => {
            let old = ctx.read_op_u32(inst.dst);
            let imm = ctx.read_op_u32(inst.src[0]);
            let sum = ctx.b.iadd(old, imm);
            ctx.write_op_u32(inst.dst, sum);
            let ax = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(old, sum));
            let bx = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(imm, sum));
            let anded = ctx.b.bitwise_and(ax, bx);
            let c31 = ctx.b.const_u32(31);
            let ov = ctx.b.shift_right_logical(anded, c31);
            ctx.set_scc_nz_u32(ov);
            Ok(true)
        }
        Opcode::SMulkI32 => {
            let old = ctx.read_op_i32(inst.dst);
            let imm = ctx.read_op_i32(inst.src[0]);
            let prod = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::IMul(old, imm));
            ctx.write_op_i32(inst.dst, prod);
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub(crate) fn iadd_carry_ty(ctx: &mut LowerCtx<'_>) -> TypeId {
    let u32_ty = ctx.b.ty_u32();
    ctx.b.ty_struct(
        None,
        vec![StructMember::plain(u32_ty), StructMember::plain(u32_ty)],
        false,
    )
}

/// 4-bit nibble OR-smear for `s_wqm_b32`/`s_wqm_b64`.
pub(crate) fn wqm_word(ctx: &mut LowerCtx<'_>, w: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c_mask = ctx.b.const_u32(0x1111_1111);
    let c15 = ctx.b.const_u32(15);
    let s1 = ctx.b.shift_right_logical(w, c1);
    let s2 = ctx.b.shift_right_logical(w, c2);
    let s3 = ctx.b.shift_right_logical(w, c3);
    let o01 = ctx.b.bitwise_or(w, s1);
    let o23 = ctx.b.bitwise_or(s2, s3);
    let all = ctx.b.bitwise_or(o01, o23);
    let masked = ctx.b.bitwise_and(all, c_mask);
    ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(masked, c15))
}

pub(crate) fn bitop_u32(ctx: &mut LowerCtx<'_>, op: Opcode, a: ValueId, b: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    match op {
        Opcode::SAndB32 | Opcode::SAndB64 => ctx.b.bitwise_and(a, b),
        Opcode::SOrB32 | Opcode::SOrB64 => ctx.b.bitwise_or(a, b),
        Opcode::SXorB32 | Opcode::SXorB64 => {
            ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b))
        }
        Opcode::SAndn2B32 | Opcode::SAndn2B64 => {
            let nb = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(b));
            ctx.b.bitwise_and(a, nb)
        }
        Opcode::SOrn2B32 | Opcode::SOrn2B64 => {
            let nb = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(b));
            ctx.b.bitwise_or(a, nb)
        }
        Opcode::SNandB32 | Opcode::SNandB64 => {
            let t = ctx.b.bitwise_and(a, b);
            ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(t))
        }
        Opcode::SNorB32 | Opcode::SNorB64 => {
            let t = ctx.b.bitwise_or(a, b);
            ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(t))
        }
        _ => {
            let t = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b));
            ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(t))
        }
    }
}

pub(crate) fn shift_left_64_pair(
    ctx: &mut LowerCtx<'_>,
    lo: ValueId,
    hi: ValueId,
    sh: ValueId,
) -> (ValueId, ValueId) {
    let c0 = ctx.b.const_u32(0);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let is_zero = ctx.b.iequal(sh, c0);
    let lt32 = ctx.b.uless_than(sh, c32);
    let sh31 = ctx.b.bitwise_and(sh, c31);
    let inv_raw = ctx.b.isub(c32, sh31);
    // Keep shift count strictly in 0..=31 (avoids SPIR-V UB when sh == 0 or 32;
    // the sh == 0 / sh >= 32 selects discard `lo_r`).
    let inv = ctx.b.bitwise_and(inv_raw, c31);
    let lo_s = ctx.b.shift_left(lo, sh31);
    let hi_l = ctx.b.shift_left(hi, sh31);
    let lo_r = ctx.b.shift_right_logical(lo, inv);
    let hi_s = ctx.b.bitwise_or(hi_l, lo_r);
    let hi_big = ctx.b.shift_left(lo, sh31);
    let rlo_nz = ctx.b.select(lt32, lo_s, c0);
    let rhi_nz = ctx.b.select(lt32, hi_s, hi_big);
    let out_lo = ctx.b.select(is_zero, lo, rlo_nz);
    let out_hi = ctx.b.select(is_zero, hi, rhi_nz);
    (out_lo, out_hi)
}

pub(crate) fn shift_right_logical_64_pair(
    ctx: &mut LowerCtx<'_>,
    lo: ValueId,
    hi: ValueId,
    sh: ValueId,
) -> (ValueId, ValueId) {
    let c0 = ctx.b.const_u32(0);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let is_zero = ctx.b.iequal(sh, c0);
    let lt32 = ctx.b.uless_than(sh, c32);
    let sh31 = ctx.b.bitwise_and(sh, c31);
    let inv_raw = ctx.b.isub(c32, sh31);
    let inv = ctx.b.bitwise_and(inv_raw, c31);
    let lo_r = ctx.b.shift_right_logical(lo, sh31);
    let hi_l = ctx.b.shift_left(hi, inv);
    let lo_s = ctx.b.bitwise_or(lo_r, hi_l);
    let hi_s = ctx.b.shift_right_logical(hi, sh31);
    let lo_big = ctx.b.shift_right_logical(hi, sh31);
    let rlo_nz = ctx.b.select(lt32, lo_s, lo_big);
    let rhi_nz = ctx.b.select(lt32, hi_s, c0);
    let out_lo = ctx.b.select(is_zero, lo, rlo_nz);
    let out_hi = ctx.b.select(is_zero, hi, rhi_nz);
    (out_lo, out_hi)
}

pub(crate) fn shift_right_arith_64_pair(
    ctx: &mut LowerCtx<'_>,
    lo: ValueId,
    hi: ValueId,
    sh: ValueId,
) -> (ValueId, ValueId) {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let c0 = ctx.b.const_u32(0);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let is_zero = ctx.b.iequal(sh, c0);
    let lt32 = ctx.b.uless_than(sh, c32);
    let sh31 = ctx.b.bitwise_and(sh, c31);
    let inv_raw = ctx.b.isub(c32, sh31);
    let inv = ctx.b.bitwise_and(inv_raw, c31);

    let hi_i = ctx.b.bitcast(i32_ty, hi);
    let sign_i = ctx
        .b
        .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(hi_i, c31));
    let sign_u = ctx.b.bitcast(u32_ty, sign_i);

    let lo_r = ctx.b.shift_right_logical(lo, sh31);
    let hi_l = ctx.b.shift_left(hi, inv);
    let lo_s = ctx.b.bitwise_or(lo_r, hi_l);
    let hi_s_i = ctx
        .b
        .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(hi_i, sh31));
    let hi_s = ctx.b.bitcast(u32_ty, hi_s_i);

    let lo_big_i = ctx
        .b
        .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(hi_i, sh31));
    let lo_big = ctx.b.bitcast(u32_ty, lo_big_i);

    let rlo_nz = ctx.b.select(lt32, lo_s, lo_big);
    let rhi_nz = ctx.b.select(lt32, hi_s, sign_u);
    let out_lo = ctx.b.select(is_zero, lo, rlo_nz);
    let out_hi = ctx.b.select(is_zero, hi, rhi_nz);
    (out_lo, out_hi)
}

/// Exact 32x32 -> 64-bit unsigned multiply `(lo, hi)` using pure 32-bit arithmetic (no `Int64`).
pub(crate) fn umul_full_u32(ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    let u32_ty = ctx.b.ty_u32();
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let a0 = ctx.b.bitwise_and(a, c_ffff);
    let a1 = ctx.b.shift_right_logical(a, c16);
    let b0 = ctx.b.bitwise_and(b, c_ffff);
    let b1 = ctx.b.shift_right_logical(b, c16);

    let p00 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a0, b0));
    let p01 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a0, b1));
    let p10 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a1, b0));
    let p11 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a1, b1));

    let p00_hi = ctx.b.shift_right_logical(p00, c16);
    let p01_lo = ctx.b.bitwise_and(p01, c_ffff);
    let p10_lo = ctx.b.bitwise_and(p10, c_ffff);
    let mid0 = ctx.b.iadd(p00_hi, p01_lo);
    let mid = ctx.b.iadd(mid0, p10_lo);

    let p01_hi = ctx.b.shift_right_logical(p01, c16);
    let p10_hi = ctx.b.shift_right_logical(p10, c16);
    let mid_hi = ctx.b.shift_right_logical(mid, c16);
    let h0 = ctx.b.iadd(p11, p01_hi);
    let h1 = ctx.b.iadd(h0, p10_hi);
    let hi = ctx.b.iadd(h1, mid_hi);

    let p00_lo = ctx.b.bitwise_and(p00, c_ffff);
    let mid_lo = ctx.b.bitwise_and(mid, c_ffff);
    let mid_sh = ctx.b.shift_left(mid_lo, c16);
    let lo = ctx.b.bitwise_or(p00_lo, mid_sh);
    (lo, hi)
}

/// Exact high 32 bits of signed 32x32 -> 64-bit multiply (returned as `U32` bits, no `Int64`).
pub(crate) fn smul_hi_i32(ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId) -> ValueId {
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();
    let (_, uhi) = umul_full_u32(ctx, a, b);
    let c0_i = ctx.b.const_i32(0);
    let c0_u = ctx.b.const_u32(0);
    let a_i = ctx.b.bitcast(i32_ty, a);
    let b_i = ctx.b.bitcast(i32_ty, b);
    let a_neg = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(a_i, c0_i));
    let b_neg = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(b_i, c0_i));
    let sub_b = ctx.b.select(a_neg, b, c0_u);
    let sub_a = ctx.b.select(b_neg, a, c0_u);
    let t = ctx.b.isub(uhi, sub_b);
    ctx.b.isub(t, sub_a)
}

fn quadmask_word(ctx: &mut LowerCtx<'_>, w: ValueId) -> ValueId {
    let mut t = w;
    for sh in [1u32, 2] {
        let c_sh = ctx.b.const_u32(sh);
        let u = ctx.b.shift_right_logical(t, c_sh);
        t = ctx.b.bitwise_or(t, u);
    }
    let m0 = ctx.b.const_u32(0x1111_1111);
    t = ctx.b.bitwise_and(t, m0);
    for (sh, mask) in [(3u32, 0x0303_0303u32), (6, 0x000F_000F), (12, 0xFF)] {
        let c_sh = ctx.b.const_u32(sh);
        let u = ctx.b.shift_right_logical(t, c_sh);
        let o = ctx.b.bitwise_or(t, u);
        let cm = ctx.b.const_u32(mask);
        t = ctx.b.bitwise_and(o, cm);
    }
    t
}

fn bitreplicate_half(ctx: &mut LowerCtx<'_>, half16: ValueId) -> ValueId {
    let mut t = half16;
    for (sh, mask) in [
        (8u32, 0x00FF_00FFu32),
        (4, 0x0F0F_0F0F),
        (2, 0x3333_3333),
        (1, 0x5555_5555),
    ] {
        let c_sh = ctx.b.const_u32(sh);
        let u = ctx.b.shift_left(t, c_sh);
        let o = ctx.b.bitwise_or(t, u);
        let cm = ctx.b.const_u32(mask);
        t = ctx.b.bitwise_and(o, cm);
    }
    let c1 = ctx.b.const_u32(1);
    let u = ctx.b.shift_left(t, c1);
    ctx.b.bitwise_or(t, u)
}

/// Extended M3 SALU lowering (`wrexec`, 64-bit bitops/extract/mask/leadbit, `quadmask`,
/// `bitreplicate`, `pack_*_b32_b16`, `s_absdiff_i32`, `s_mul_hi_*`). Returns `Ok(true)` if handled.
pub(crate) fn lower_scalar_ext(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
) -> Result<bool, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        Opcode::SAndn2WrexecB32
        | Opcode::SAndn2WrexecB64
        | Opcode::SAndn1WrexecB32
        | Opcode::SAndn1WrexecB64 => {
            let is_b64 = matches!(
                inst.opcode,
                Opcode::SAndn2WrexecB64 | Opcode::SAndn1WrexecB64
            );
            let is_andn1 = matches!(
                inst.opcode,
                Opcode::SAndn1WrexecB32 | Opcode::SAndn1WrexecB64
            );
            let active = ctx.read_active();
            let old = ctx
                .wave
                .active_exec_mask(&mut ctx.b, &mut ctx.wave_state, active);
            let (s0_lo, s0_hi) = if is_b64 {
                let (lo, hi) = ctx.read_op_pair(inst.src[0]);
                (lo, Some(hi))
            } else {
                (ctx.read_op_u32(inst.src[0]), None)
            };
            let calc = |ctx: &mut LowerCtx<'_>, old_w: ValueId, src_w: ValueId| -> ValueId {
                if is_andn1 {
                    let ns = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(src_w));
                    ctx.b.bitwise_and(old_w, ns)
                } else {
                    combine_mask_word(&mut ctx.b, old_w, src_w, ExecMaskOp::AndN2)
                }
            };
            let new_lo = calc(ctx, old.lo, s0_lo);
            if !is_b64 && ctx.key.program_wave == WaveSize::Wave64 {
                // Wave64 `_b32` form modifies strictly `EXEC_LO`, keeping `EXEC_HI` untouched.
                let new_exec = LaneMask {
                    lo: new_lo,
                    hi: old.hi,
                };
                let new_act = ctx
                    .wave
                    .exec_restore(&mut ctx.b, &mut ctx.wave_state, new_exec);
                ctx.write_active(new_act);
                ctx.write_op_u32(inst.dst, new_lo);
                ctx.set_scc_nz_u32(new_lo);
            } else {
                let new_hi = match (old.hi, s0_hi) {
                    (Some(oh), Some(sh)) => Some(calc(ctx, oh, sh)),
                    _ => None,
                };
                let new_mask = LaneMask {
                    lo: new_lo,
                    hi: new_hi,
                };
                let new_act = ctx
                    .wave
                    .exec_restore(&mut ctx.b, &mut ctx.wave_state, new_mask);
                ctx.write_active(new_act);
                ctx.write_op_mask(inst.dst, new_mask);
                if let Some(hi) = new_hi {
                    ctx.set_scc_nz_pair(new_lo, hi);
                } else {
                    ctx.set_scc_nz_u32(new_lo);
                }
            }
            Ok(true)
        }
        Opcode::SAbsdiffI32 => {
            // Overflow-safe signed absolute difference: `u32(smax(a, b)) - u32(smin(a, b))`
            // returns `0xFFFF_FFFF` for `(i32::MAX, i32::MIN)` without 32-bit signed wrap.
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let ai = ctx.b.bitcast(i32_ty, a);
            let bi = ctx.b.bitcast(i32_ty, b);
            let hi_i = ctx.b.glsl(i32_ty, GlslOp::SMax, &[ai, bi], InstFlags::NONE);
            let lo_i = ctx.b.glsl(i32_ty, GlslOp::SMin, &[ai, bi], InstFlags::NONE);
            let hi_u = ctx.b.bitcast(u32_ty, hi_i);
            let lo_u = ctx.b.bitcast(u32_ty, lo_i);
            let res = ctx.b.isub(hi_u, lo_u);
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(true)
        }
        Opcode::SBcnt0I32B64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let nlo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(lo));
            let nhi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(hi));
            let c0 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(nlo));
            let c1 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(nhi));
            let res = ctx.b.iadd(c0, c1);
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(true)
        }
        Opcode::SFf0I32B64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let nlo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(lo));
            let nhi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(hi));
            let c0 = ctx.b.const_u32(0);
            let c32 = ctx.b.const_u32(32);
            let neg1 = ctx.b.const_u32(u32::MAX);
            let lo_nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(nlo, c0));
            let hi_nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(nhi, c0));
            let lsb_lo = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[nlo], InstFlags::NONE);
            let lsb_hi_raw = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[nhi], InstFlags::NONE);
            let lsb_hi = ctx.b.iadd(lsb_hi_raw, c32);
            let hi_or = ctx.b.select(hi_nz, lsb_hi, neg1);
            let res = ctx.b.select(lo_nz, lsb_lo, hi_or);
            ctx.write_op_u32(inst.dst, res);
            Ok(true)
        }
        Opcode::SFlbitI32B64 | Opcode::SFlbitI32I64 => {
            let (mut lo, mut hi) = ctx.read_op_pair(inst.src[0]);
            if inst.opcode == Opcode::SFlbitI32I64 {
                let hi_i = ctx.b.bitcast(i32_ty, hi);
                let c0_i = ctx.b.const_i32(0);
                let is_neg = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(hi_i, c0_i));
                let nlo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(lo));
                let nhi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(hi));
                lo = ctx.b.select(is_neg, nlo, lo);
                hi = ctx.b.select(is_neg, nhi, hi);
            }
            let mh = ctx.b.glsl(u32_ty, GlslOp::FindUMsb, &[hi], InstFlags::NONE);
            let ml = ctx.b.glsl(u32_ty, GlslOp::FindUMsb, &[lo], InstFlags::NONE);
            let c0 = ctx.b.const_u32(0);
            let c31 = ctx.b.const_u32(31);
            let c63 = ctx.b.const_u32(63);
            let neg1 = ctx.b.const_u32(u32::MAX);
            let ch = ctx.b.isub(c31, mh);
            let cl = ctx.b.isub(c63, ml);
            let hz = ctx.b.iequal(hi, c0);
            let lz = ctx.b.iequal(lo, c0);
            let r0 = ctx.b.select(lz, neg1, cl);
            let res = ctx.b.select(hz, r0, ch);
            ctx.write_op_u32(inst.dst, res);
            Ok(true)
        }
        Opcode::SBfmB64 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let s1 = ctx.read_op_u32(inst.src[1]);
            let c0 = ctx.b.const_u32(0);
            let c1 = ctx.b.const_u32(1);
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let c63 = ctx.b.const_u32(63);
            let c_all = ctx.b.const_u32(u32::MAX);
            let width = ctx.b.bitwise_and(s0, c63);
            let offset = ctx.b.bitwise_and(s1, c63);
            let w_lt32 = ctx.b.uless_than(width, c32);
            let w31 = ctx.b.bitwise_and(width, c31);
            let pow_w = ctx.b.shift_left(c1, w31);
            let mask_sub = ctx.b.isub(pow_w, c1);
            let mlo = ctx.b.select(w_lt32, mask_sub, c_all);
            let mhi = ctx.b.select(w_lt32, c0, mask_sub);
            let (rlo, rhi) = shift_left_64_pair(ctx, mlo, mhi, offset);
            ctx.write_op_mask(
                inst.dst,
                LaneMask {
                    lo: rlo,
                    hi: Some(rhi),
                },
            );
            Ok(true)
        }
        Opcode::SBfeU64 | Opcode::SBfeI64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let ctrl = ctx.read_op_u32(inst.src[1]);
            let c0 = ctx.b.const_u32(0);
            let c1 = ctx.b.const_u32(1);
            let c16 = ctx.b.const_u32(16);
            let c63 = ctx.b.const_u32(63);
            let c64 = ctx.b.const_u32(64);
            let c7f = ctx.b.const_u32(0x7F);
            let offset = ctx.b.bitwise_and(ctrl, c63);
            let ctrl_hi = ctx.b.shift_right_logical(ctrl, c16);
            let wid_raw = ctx.b.bitwise_and(ctrl_hi, c7f);
            let room = ctx.b.isub(c64, offset);
            let w = ctx
                .b
                .glsl(u32_ty, GlslOp::UMin, &[wid_raw, room], InstFlags::NONE);
            let is_zero = ctx.b.iequal(w, c0);
            let w1 = ctx.b.select(is_zero, c1, w);
            let ow = ctx.b.iadd(offset, w1);
            let up = ctx.b.isub(c64, ow);
            let down = ctx.b.isub(c64, w1);
            let (sh_lo, sh_hi) = shift_left_64_pair(ctx, lo, hi, up);
            let (f_lo, f_hi) = if inst.opcode == Opcode::SBfeU64 {
                shift_right_logical_64_pair(ctx, sh_lo, sh_hi, down)
            } else {
                shift_right_arith_64_pair(ctx, sh_lo, sh_hi, down)
            };
            let rlo = ctx.b.select(is_zero, c0, f_lo);
            let rhi = ctx.b.select(is_zero, c0, f_hi);
            ctx.write_op_mask(
                inst.dst,
                LaneMask {
                    lo: rlo,
                    hi: Some(rhi),
                },
            );
            ctx.set_scc_nz_pair(rlo, rhi);
            Ok(true)
        }
        Opcode::SAshrI64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let raw_sh = ctx.read_op_u32(inst.src[1]);
            let c63 = ctx.b.const_u32(63);
            let sh = ctx.b.bitwise_and(raw_sh, c63);
            let (rlo, rhi) = shift_right_arith_64_pair(ctx, lo, hi, sh);
            ctx.write_op_mask(
                inst.dst,
                LaneMask {
                    lo: rlo,
                    hi: Some(rhi),
                },
            );
            ctx.set_scc_nz_pair(rlo, rhi);
            Ok(true)
        }
        Opcode::SBitset0B64 | Opcode::SBitset1B64 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let (olo, ohi) = ctx.read_op_pair(inst.dst);
            let c1 = ctx.b.const_u32(1);
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let c63 = ctx.b.const_u32(63);
            let bit6 = ctx.b.bitwise_and(s0, c63);
            let is_lo = ctx.b.uless_than(bit6, c32);
            let bit5 = ctx.b.bitwise_and(bit6, c31);
            let mask = ctx.b.shift_left(c1, bit5);
            let (mod_lo, mod_hi) = if inst.opcode == Opcode::SBitset1B64 {
                (ctx.b.bitwise_or(olo, mask), ctx.b.bitwise_or(ohi, mask))
            } else {
                let inv = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mask));
                (ctx.b.bitwise_and(olo, inv), ctx.b.bitwise_and(ohi, inv))
            };
            let rlo = ctx.b.select(is_lo, mod_lo, olo);
            let rhi = ctx.b.select(is_lo, ohi, mod_hi);
            ctx.write_op_mask(
                inst.dst,
                LaneMask {
                    lo: rlo,
                    hi: Some(rhi),
                },
            );
            Ok(true)
        }
        Opcode::SQuadmaskB32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let res = quadmask_word(ctx, s0);
            ctx.write_op_u32(inst.dst, res);
            ctx.set_scc_nz_u32(res);
            Ok(true)
        }
        Opcode::SQuadmaskB64 => {
            let (lo, hi) = ctx.read_op_pair(inst.src[0]);
            let qlo = quadmask_word(ctx, lo);
            let qhi = quadmask_word(ctx, hi);
            let c8 = ctx.b.const_u32(8);
            let qhi_sh = ctx.b.shift_left(qhi, c8);
            let res_lo = ctx.b.bitwise_or(qlo, qhi_sh);
            let c0 = ctx.b.const_u32(0);
            ctx.write_op_mask(
                inst.dst,
                LaneMask {
                    lo: res_lo,
                    hi: Some(c0),
                },
            );
            ctx.set_scc_nz_u32(res_lo);
            Ok(true)
        }
        Opcode::SBitreplicateB64B32 => {
            let s0 = ctx.read_op_u32(inst.src[0]);
            let c16 = ctx.b.const_u32(16);
            let c_ffff = ctx.b.const_u32(0xFFFF);
            let lo16 = ctx.b.bitwise_and(s0, c_ffff);
            let hi16 = ctx.b.shift_right_logical(s0, c16);
            let rlo = bitreplicate_half(ctx, lo16);
            let rhi = bitreplicate_half(ctx, hi16);
            ctx.write_op_mask(
                inst.dst,
                LaneMask {
                    lo: rlo,
                    hi: Some(rhi),
                },
            );
            Ok(true)
        }
        Opcode::SPackLlB32B16 | Opcode::SPackLhB32B16 | Opcode::SPackHhB32B16 => {
            let x = ctx.read_op_u32(inst.src[0]);
            let y = ctx.read_op_u32(inst.src[1]);
            let c16 = ctx.b.const_u32(16);
            let c_lo = ctx.b.const_u32(0xFFFF);
            let c_hi = ctx.b.const_u32(0xFFFF_0000);
            let lo = if inst.opcode == Opcode::SPackHhB32B16 {
                ctx.b.shift_right_logical(x, c16)
            } else {
                ctx.b.bitwise_and(x, c_lo)
            };
            let hi = if inst.opcode == Opcode::SPackLlB32B16 {
                ctx.b.shift_left(y, c16)
            } else {
                ctx.b.bitwise_and(y, c_hi)
            };
            let res = ctx.b.bitwise_or(lo, hi);
            ctx.write_op_u32(inst.dst, res);
            Ok(true)
        }
        Opcode::SMulHiU32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let (_, hi) = umul_full_u32(ctx, a, b);
            ctx.write_op_u32(inst.dst, hi);
            Ok(true)
        }
        Opcode::SMulHiI32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let b = ctx.read_op_u32(inst.src[1]);
            let hi = smul_hi_i32(ctx, a, b);
            ctx.write_op_u32(inst.dst, hi);
            Ok(true)
        }
        _ => Ok(false),
    }
}

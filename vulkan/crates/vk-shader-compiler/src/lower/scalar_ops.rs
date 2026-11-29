//! Scalar ALU helpers (`SOPC`, `SOPK`, `iadd_carry_ty`, `wqm_word`, 64-bit shifts, bitops).

use vk_rdna_decode::{MachineInst, Opcode};
use vk_spv_ir::{InstFlags, Op, StructMember, TypeId, ValueId};

use super::LowerCtx;
use crate::error::CompileError;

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

//! Vector comparison lowering (`v_cmp_*` and `v_cmpx_*` for f16/f32/f64/i16/u16/i32/u32/i64/u64 + `v_cmp_class_*`).

use vk_rdna_decode::{ExtMod, MachineInst, Opcode, ValuMods};
use vk_spv_ir::{InstFlags, Op, ValueId};

use super::LowerCtx;
use super::valu_f16::{read_valu_src_f16, read_valu_src_u16};
use super::valu_f64::{read_valu_src_f64, read_valu_src_f64_bits};
use super::valu_helpers::{
    apply_dpp_src0, apply_sdwa_src, default_vcc_op, read_valu_src_f32, read_valu_src_u32,
};
use crate::error::CompileError;
use crate::wave::{LaneMask, WaveOps};

#[derive(Clone, Copy)]
enum FloatCmp {
    F,
    Lt,
    Eq,
    Le,
    Gt,
    Lg,
    Ge,
    O,
    U,
    Nge,
    Nlg,
    Ngt,
    Nle,
    Neq,
    Nlt,
    Tru,
}

#[derive(Clone, Copy)]
enum IntCmp {
    F,
    Lt,
    Eq,
    Le,
    Gt,
    Ne,
    Ge,
    T,
}

#[derive(Clone, Copy)]
enum CmpKind {
    F16(FloatCmp),
    F32(FloatCmp),
    F64(FloatCmp),
    I16(IntCmp),
    U16(IntCmp),
    I32(IntCmp),
    U32(IntCmp),
    I64(IntCmp),
    U64(IntCmp),
    ClassF16,
    ClassF32,
    ClassF64,
}

fn classify_vcmp(opcode: Opcode) -> Option<(CmpKind, bool)> {
    use CmpKind::*;
    use FloatCmp as F;
    use IntCmp as I;
    let res = match opcode {
        // --- F32 ---
        Opcode::VCmpFF32 => (F32(F::F), false),
        Opcode::VCmpxFF32 => (F32(F::F), true),
        Opcode::VCmpLtF32 => (F32(F::Lt), false),
        Opcode::VCmpxLtF32 => (F32(F::Lt), true),
        Opcode::VCmpEqF32 => (F32(F::Eq), false),
        Opcode::VCmpxEqF32 => (F32(F::Eq), true),
        Opcode::VCmpLeF32 => (F32(F::Le), false),
        Opcode::VCmpxLeF32 => (F32(F::Le), true),
        Opcode::VCmpGtF32 => (F32(F::Gt), false),
        Opcode::VCmpxGtF32 => (F32(F::Gt), true),
        Opcode::VCmpLgF32 => (F32(F::Lg), false),
        Opcode::VCmpxLgF32 => (F32(F::Lg), true),
        Opcode::VCmpGeF32 => (F32(F::Ge), false),
        Opcode::VCmpxGeF32 => (F32(F::Ge), true),
        Opcode::VCmpOF32 => (F32(F::O), false),
        Opcode::VCmpxOF32 => (F32(F::O), true),
        Opcode::VCmpUF32 => (F32(F::U), false),
        Opcode::VCmpxUF32 => (F32(F::U), true),
        Opcode::VCmpNgeF32 => (F32(F::Nge), false),
        Opcode::VCmpxNgeF32 => (F32(F::Nge), true),
        Opcode::VCmpNlgF32 => (F32(F::Nlg), false),
        Opcode::VCmpxNlgF32 => (F32(F::Nlg), true),
        Opcode::VCmpNgtF32 => (F32(F::Ngt), false),
        Opcode::VCmpxNgtF32 => (F32(F::Ngt), true),
        Opcode::VCmpNleF32 => (F32(F::Nle), false),
        Opcode::VCmpxNleF32 => (F32(F::Nle), true),
        Opcode::VCmpNeqF32 => (F32(F::Neq), false),
        Opcode::VCmpxNeqF32 => (F32(F::Neq), true),
        Opcode::VCmpNltF32 => (F32(F::Nlt), false),
        Opcode::VCmpxNltF32 => (F32(F::Nlt), true),
        Opcode::VCmpTruF32 => (F32(F::Tru), false),
        Opcode::VCmpxTruF32 => (F32(F::Tru), true),

        // --- F16 ---
        Opcode::VCmpFF16 => (F16(F::F), false),
        Opcode::VCmpxFF16 => (F16(F::F), true),
        Opcode::VCmpLtF16 => (F16(F::Lt), false),
        Opcode::VCmpxLtF16 => (F16(F::Lt), true),
        Opcode::VCmpEqF16 => (F16(F::Eq), false),
        Opcode::VCmpxEqF16 => (F16(F::Eq), true),
        Opcode::VCmpLeF16 => (F16(F::Le), false),
        Opcode::VCmpxLeF16 => (F16(F::Le), true),
        Opcode::VCmpGtF16 => (F16(F::Gt), false),
        Opcode::VCmpxGtF16 => (F16(F::Gt), true),
        Opcode::VCmpLgF16 => (F16(F::Lg), false),
        Opcode::VCmpxLgF16 => (F16(F::Lg), true),
        Opcode::VCmpGeF16 => (F16(F::Ge), false),
        Opcode::VCmpxGeF16 => (F16(F::Ge), true),
        Opcode::VCmpOF16 => (F16(F::O), false),
        Opcode::VCmpxOF16 => (F16(F::O), true),
        Opcode::VCmpUF16 => (F16(F::U), false),
        Opcode::VCmpxUF16 => (F16(F::U), true),
        Opcode::VCmpNgeF16 => (F16(F::Nge), false),
        Opcode::VCmpxNgeF16 => (F16(F::Nge), true),
        Opcode::VCmpNlgF16 => (F16(F::Nlg), false),
        Opcode::VCmpxNlgF16 => (F16(F::Nlg), true),
        Opcode::VCmpNgtF16 => (F16(F::Ngt), false),
        Opcode::VCmpxNgtF16 => (F16(F::Ngt), true),
        Opcode::VCmpNleF16 => (F16(F::Nle), false),
        Opcode::VCmpxNleF16 => (F16(F::Nle), true),
        Opcode::VCmpNeqF16 => (F16(F::Neq), false),
        Opcode::VCmpxNeqF16 => (F16(F::Neq), true),
        Opcode::VCmpNltF16 => (F16(F::Nlt), false),
        Opcode::VCmpxNltF16 => (F16(F::Nlt), true),
        Opcode::VCmpTruF16 => (F16(F::Tru), false),
        Opcode::VCmpxTruF16 => (F16(F::Tru), true),

        // --- F64 ---
        Opcode::VCmpFF64 => (F64(F::F), false),
        Opcode::VCmpxFF64 => (F64(F::F), true),
        Opcode::VCmpLtF64 => (F64(F::Lt), false),
        Opcode::VCmpxLtF64 => (F64(F::Lt), true),
        Opcode::VCmpEqF64 => (F64(F::Eq), false),
        Opcode::VCmpxEqF64 => (F64(F::Eq), true),
        Opcode::VCmpLeF64 => (F64(F::Le), false),
        Opcode::VCmpxLeF64 => (F64(F::Le), true),
        Opcode::VCmpGtF64 => (F64(F::Gt), false),
        Opcode::VCmpxGtF64 => (F64(F::Gt), true),
        Opcode::VCmpLgF64 => (F64(F::Lg), false),
        Opcode::VCmpxLgF64 => (F64(F::Lg), true),
        Opcode::VCmpGeF64 => (F64(F::Ge), false),
        Opcode::VCmpxGeF64 => (F64(F::Ge), true),
        Opcode::VCmpOF64 => (F64(F::O), false),
        Opcode::VCmpxOF64 => (F64(F::O), true),
        Opcode::VCmpUF64 => (F64(F::U), false),
        Opcode::VCmpxUF64 => (F64(F::U), true),
        Opcode::VCmpNgeF64 => (F64(F::Nge), false),
        Opcode::VCmpxNgeF64 => (F64(F::Nge), true),
        Opcode::VCmpNlgF64 => (F64(F::Nlg), false),
        Opcode::VCmpxNlgF64 => (F64(F::Nlg), true),
        Opcode::VCmpNgtF64 => (F64(F::Ngt), false),
        Opcode::VCmpxNgtF64 => (F64(F::Ngt), true),
        Opcode::VCmpNleF64 => (F64(F::Nle), false),
        Opcode::VCmpxNleF64 => (F64(F::Nle), true),
        Opcode::VCmpNeqF64 => (F64(F::Neq), false),
        Opcode::VCmpxNeqF64 => (F64(F::Neq), true),
        Opcode::VCmpNltF64 => (F64(F::Nlt), false),
        Opcode::VCmpxNltF64 => (F64(F::Nlt), true),
        Opcode::VCmpTruF64 => (F64(F::Tru), false),
        Opcode::VCmpxTruF64 => (F64(F::Tru), true),

        // --- I32 ---
        Opcode::VCmpFI32 => (I32(I::F), false),
        Opcode::VCmpxFI32 => (I32(I::F), true),
        Opcode::VCmpLtI32 => (I32(I::Lt), false),
        Opcode::VCmpxLtI32 => (I32(I::Lt), true),
        Opcode::VCmpEqI32 => (I32(I::Eq), false),
        Opcode::VCmpxEqI32 => (I32(I::Eq), true),
        Opcode::VCmpLeI32 => (I32(I::Le), false),
        Opcode::VCmpxLeI32 => (I32(I::Le), true),
        Opcode::VCmpGtI32 => (I32(I::Gt), false),
        Opcode::VCmpxGtI32 => (I32(I::Gt), true),
        Opcode::VCmpNeI32 => (I32(I::Ne), false),
        Opcode::VCmpxNeI32 => (I32(I::Ne), true),
        Opcode::VCmpGeI32 => (I32(I::Ge), false),
        Opcode::VCmpxGeI32 => (I32(I::Ge), true),
        Opcode::VCmpTI32 => (I32(I::T), false),
        Opcode::VCmpxTI32 => (I32(I::T), true),

        // --- U32 ---
        Opcode::VCmpFU32 => (U32(I::F), false),
        Opcode::VCmpxFU32 => (U32(I::F), true),
        Opcode::VCmpLtU32 => (U32(I::Lt), false),
        Opcode::VCmpxLtU32 => (U32(I::Lt), true),
        Opcode::VCmpEqU32 => (U32(I::Eq), false),
        Opcode::VCmpxEqU32 => (U32(I::Eq), true),
        Opcode::VCmpLeU32 => (U32(I::Le), false),
        Opcode::VCmpxLeU32 => (U32(I::Le), true),
        Opcode::VCmpGtU32 => (U32(I::Gt), false),
        Opcode::VCmpxGtU32 => (U32(I::Gt), true),
        Opcode::VCmpNeU32 => (U32(I::Ne), false),
        Opcode::VCmpxNeU32 => (U32(I::Ne), true),
        Opcode::VCmpGeU32 => (U32(I::Ge), false),
        Opcode::VCmpxGeU32 => (U32(I::Ge), true),
        Opcode::VCmpTU32 => (U32(I::T), false),
        Opcode::VCmpxTU32 => (U32(I::T), true),

        // --- I64 ---
        Opcode::VCmpFI64 => (I64(I::F), false),
        Opcode::VCmpxFI64 => (I64(I::F), true),
        Opcode::VCmpLtI64 => (I64(I::Lt), false),
        Opcode::VCmpxLtI64 => (I64(I::Lt), true),
        Opcode::VCmpEqI64 => (I64(I::Eq), false),
        Opcode::VCmpxEqI64 => (I64(I::Eq), true),
        Opcode::VCmpLeI64 => (I64(I::Le), false),
        Opcode::VCmpxLeI64 => (I64(I::Le), true),
        Opcode::VCmpGtI64 => (I64(I::Gt), false),
        Opcode::VCmpxGtI64 => (I64(I::Gt), true),
        Opcode::VCmpNeI64 => (I64(I::Ne), false),
        Opcode::VCmpxNeI64 => (I64(I::Ne), true),
        Opcode::VCmpGeI64 => (I64(I::Ge), false),
        Opcode::VCmpxGeI64 => (I64(I::Ge), true),
        Opcode::VCmpTI64 => (I64(I::T), false),
        Opcode::VCmpxTI64 => (I64(I::T), true),

        // --- U64 ---
        Opcode::VCmpFU64 => (U64(I::F), false),
        Opcode::VCmpxFU64 => (U64(I::F), true),
        Opcode::VCmpLtU64 => (U64(I::Lt), false),
        Opcode::VCmpxLtU64 => (U64(I::Lt), true),
        Opcode::VCmpEqU64 => (U64(I::Eq), false),
        Opcode::VCmpxEqU64 => (U64(I::Eq), true),
        Opcode::VCmpLeU64 => (U64(I::Le), false),
        Opcode::VCmpxLeU64 => (U64(I::Le), true),
        Opcode::VCmpGtU64 => (U64(I::Gt), false),
        Opcode::VCmpxGtU64 => (U64(I::Gt), true),
        Opcode::VCmpNeU64 => (U64(I::Ne), false),
        Opcode::VCmpxNeU64 => (U64(I::Ne), true),
        Opcode::VCmpGeU64 => (U64(I::Ge), false),
        Opcode::VCmpxGeU64 => (U64(I::Ge), true),
        Opcode::VCmpTU64 => (U64(I::T), false),
        Opcode::VCmpxTU64 => (U64(I::T), true),

        // --- I16 ---
        Opcode::VCmpLtI16 => (I16(I::Lt), false),
        Opcode::VCmpxLtI16 => (I16(I::Lt), true),
        Opcode::VCmpEqI16 => (I16(I::Eq), false),
        Opcode::VCmpxEqI16 => (I16(I::Eq), true),
        Opcode::VCmpLeI16 => (I16(I::Le), false),
        Opcode::VCmpxLeI16 => (I16(I::Le), true),
        Opcode::VCmpGtI16 => (I16(I::Gt), false),
        Opcode::VCmpxGtI16 => (I16(I::Gt), true),
        Opcode::VCmpNeI16 => (I16(I::Ne), false),
        Opcode::VCmpxNeI16 => (I16(I::Ne), true),
        Opcode::VCmpGeI16 => (I16(I::Ge), false),
        Opcode::VCmpxGeI16 => (I16(I::Ge), true),

        // --- U16 ---
        Opcode::VCmpLtU16 => (U16(I::Lt), false),
        Opcode::VCmpxLtU16 => (U16(I::Lt), true),
        Opcode::VCmpEqU16 => (U16(I::Eq), false),
        Opcode::VCmpxEqU16 => (U16(I::Eq), true),
        Opcode::VCmpLeU16 => (U16(I::Le), false),
        Opcode::VCmpxLeU16 => (U16(I::Le), true),
        Opcode::VCmpGtU16 => (U16(I::Gt), false),
        Opcode::VCmpxGtU16 => (U16(I::Gt), true),
        Opcode::VCmpNeU16 => (U16(I::Ne), false),
        Opcode::VCmpxNeU16 => (U16(I::Ne), true),
        Opcode::VCmpGeU16 => (U16(I::Ge), false),
        Opcode::VCmpxGeU16 => (U16(I::Ge), true),

        // --- Class F16 / F32 / F64 ---
        Opcode::VCmpClassF16 => (ClassF16, false),
        Opcode::VCmpxClassF16 => (ClassF16, true),
        Opcode::VCmpClassF32 => (ClassF32, false),
        Opcode::VCmpxClassF32 => (ClassF32, true),
        Opcode::VCmpClassF64 => (ClassF64, false),
        Opcode::VCmpxClassF64 => (ClassF64, true),

        _ => return None,
    };
    Some(res)
}

fn emit_float_cmp(ctx: &mut LowerCtx<'_>, cmp: FloatCmp, a: ValueId, b: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    match cmp {
        FloatCmp::F => ctx.b.const_bool(false),
        FloatCmp::Tru => ctx.b.const_bool(true),
        FloatCmp::Lt => ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(a, b)),
        FloatCmp::Eq => ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(a, b)),
        FloatCmp::Le => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThanEqual(a, b)),
        FloatCmp::Gt => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(a, b)),
        FloatCmp::Lg => ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdNotEqual(a, b)),
        FloatCmp::Ge => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(a, b)),
        FloatCmp::O => {
            let na = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let nb = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(b));
            let either = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(na, nb));
            ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(either))
        }
        FloatCmp::U => {
            let na = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let nb = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(b));
            ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(na, nb))
        }
        FloatCmp::Nge => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FUnordLessThan(a, b)),
        FloatCmp::Nlg => {
            let ne = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdNotEqual(a, b));
            ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(ne))
        }
        FloatCmp::Ngt => {
            let gt = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(a, b));
            ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(gt))
        }
        FloatCmp::Nle => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FUnordGreaterThan(a, b)),
        FloatCmp::Neq => ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::FUnordNotEqual(a, b)),
        FloatCmp::Nlt => {
            let lt = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(a, b));
            ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(lt))
        }
    }
}

fn emit_int32_cmp(
    ctx: &mut LowerCtx<'_>,
    cmp: IntCmp,
    signed: bool,
    a_u: ValueId,
    b_u: ValueId,
) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let i32_ty = ctx.b.ty_i32();
    match cmp {
        IntCmp::F => ctx.b.const_bool(false),
        IntCmp::T => ctx.b.const_bool(true),
        IntCmp::Eq => ctx.b.iequal(a_u, b_u),
        IntCmp::Ne => ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(a_u, b_u)),
        _ => {
            let op = if signed {
                let a = ctx.b.bitcast(i32_ty, a_u);
                let b = ctx.b.bitcast(i32_ty, b_u);
                match cmp {
                    IntCmp::Lt => Op::SLessThan(a, b),
                    IntCmp::Le => Op::SLessThanEqual(a, b),
                    IntCmp::Gt => Op::SGreaterThan(a, b),
                    _ => Op::SGreaterThanEqual(a, b),
                }
            } else {
                match cmp {
                    IntCmp::Lt => Op::ULessThan(a_u, b_u),
                    IntCmp::Le => Op::ULessThanEqual(a_u, b_u),
                    IntCmp::Gt => Op::UGreaterThan(a_u, b_u),
                    _ => Op::UGreaterThanEqual(a_u, b_u),
                }
            };
            ctx.b.emit_val(bool_ty, InstFlags::NONE, op)
        }
    }
}

fn emit_int64_cmp(
    ctx: &mut LowerCtx<'_>,
    cmp: IntCmp,
    signed: bool,
    (alo, ahi): (ValueId, ValueId),
    (blo, bhi): (ValueId, ValueId),
) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let i32_ty = ctx.b.ty_i32();
    match cmp {
        IntCmp::F => ctx.b.const_bool(false),
        IntCmp::T => ctx.b.const_bool(true),
        IntCmp::Eq => {
            let eq_lo = ctx.b.iequal(alo, blo);
            let eq_hi = ctx.b.iequal(ahi, bhi);
            ctx.b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(eq_lo, eq_hi))
        }
        IntCmp::Ne => {
            let ne_lo = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(alo, blo));
            let ne_hi = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(ahi, bhi));
            ctx.b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(ne_lo, ne_hi))
        }
        _ => {
            let hi_eq = ctx.b.iequal(ahi, bhi);
            let hi_strict_op = if signed {
                let ahi_i = ctx.b.bitcast(i32_ty, ahi);
                let bhi_i = ctx.b.bitcast(i32_ty, bhi);
                match cmp {
                    IntCmp::Lt | IntCmp::Le => Op::SLessThan(ahi_i, bhi_i),
                    _ => Op::SGreaterThan(ahi_i, bhi_i),
                }
            } else {
                match cmp {
                    IntCmp::Lt | IntCmp::Le => Op::ULessThan(ahi, bhi),
                    _ => Op::UGreaterThan(ahi, bhi),
                }
            };
            let hi_strict = ctx.b.emit_val(bool_ty, InstFlags::NONE, hi_strict_op);
            let lo_op = match cmp {
                IntCmp::Lt => Op::ULessThan(alo, blo),
                IntCmp::Le => Op::ULessThanEqual(alo, blo),
                IntCmp::Gt => Op::UGreaterThan(alo, blo),
                _ => Op::UGreaterThanEqual(alo, blo),
            };
            let lo_cmp = ctx.b.emit_val(bool_ty, InstFlags::NONE, lo_op);
            let tie = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(hi_eq, lo_cmp));
            ctx.b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(hi_strict, tie))
        }
    }
}

/// Evaluates the AMD RDNA2 10-bit `v_cmp_class_*` bitmask test (`mask & (1 << class_bit) != 0`).
///
/// Bit map (AMD GFX10.3 ISA):
/// 0: sNaN, 1: qNaN, 2: -Inf, 3: -normal, 4: -subnormal,
/// 5: -0.0, 6: +0.0, 7: +subnormal, 8: +normal, 9: +Inf.
fn emit_class_test(
    ctx: &mut LowerCtx<'_>,
    is_neg: ValueId,
    is_exp_max: ValueId,
    is_exp_zero: ValueId,
    is_mant_zero: ValueId,
    is_qnan: ValueId,
    mask: ValueId,
) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let c5 = ctx.b.const_u32(5);
    let c6 = ctx.b.const_u32(6);
    let c7 = ctx.b.const_u32(7);
    let c8 = ctx.b.const_u32(8);
    let c9 = ctx.b.const_u32(9);

    let inf_bit = ctx.b.select(is_neg, c2, c9);
    let nan_bit = ctx.b.select(is_qnan, c1, c0);
    let bit_if_max = ctx.b.select(is_mant_zero, inf_bit, nan_bit);

    let zero_bit = ctx.b.select(is_neg, c5, c6);
    let sub_bit = ctx.b.select(is_neg, c4, c7);
    let bit_if_zero = ctx.b.select(is_mant_zero, zero_bit, sub_bit);

    let bit_if_norm = ctx.b.select(is_neg, c3, c8);
    let bit_non_max = ctx.b.select(is_exp_zero, bit_if_zero, bit_if_norm);
    let class_bit = ctx.b.select(is_exp_max, bit_if_max, bit_non_max);

    let shifted = ctx.b.shift_right_logical(mask, class_bit);
    let bit = ctx.b.bitwise_and(shifted, c1);
    ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bit, c0))
}

fn emit_cmp_class_f32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let mut bits = read_valu_src_u32(ctx, inst, 0);
    if (mods.abs & 1) != 0 {
        let m = ctx.b.const_u32(0x7FFF_FFFF);
        bits = ctx.b.bitwise_and(bits, m);
    }
    if (mods.neg & 1) != 0 {
        let s = ctx.b.const_u32(0x8000_0000);
        bits = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(bits, s));
    }
    let mask = read_valu_src_u32(ctx, inst, 1);

    let c0 = ctx.b.const_u32(0);
    let c23 = ctx.b.const_u32(23);
    let c31 = ctx.b.const_u32(31);
    let c_ff = ctx.b.const_u32(0xFF);
    let c_mant = ctx.b.const_u32(0x007F_FFFF);
    let c_qbit = ctx.b.const_u32(0x0040_0000);

    let sign = ctx.b.shift_right_logical(bits, c31);
    let is_neg = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sign, c0));
    let exp_sh = ctx.b.shift_right_logical(bits, c23);
    let exp = ctx.b.bitwise_and(exp_sh, c_ff);
    let mant = ctx.b.bitwise_and(bits, c_mant);
    let is_exp_max = ctx.b.iequal(exp, c_ff);
    let is_exp_zero = ctx.b.iequal(exp, c0);
    let is_mant_zero = ctx.b.iequal(mant, c0);
    let qbit = ctx.b.bitwise_and(mant, c_qbit);
    let is_qnan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(qbit, c0));
    emit_class_test(ctx, is_neg, is_exp_max, is_exp_zero, is_mant_zero, is_qnan, mask)
}

fn emit_cmp_class_f16(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let mut raw = ctx.read_op_u32_offset(inst.src[0], 0, true);
    raw = apply_dpp_src0(ctx, inst, 0, raw);
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let mut bits = if let Some(ExtMod::Sdwa { src0_sel, .. }) = ctx.program.ext_mod(inst).copied() {
        let ext = apply_sdwa_src(ctx, raw, src0_sel, false);
        ctx.b.bitwise_and(ext, c_ffff)
    } else if (mods.op_sel & 1) != 0 {
        ctx.b.shift_right_logical(raw, c16)
    } else {
        ctx.b.bitwise_and(raw, c_ffff)
    };
    if (mods.abs & 1) != 0 {
        let m = ctx.b.const_u32(0x7FFF);
        bits = ctx.b.bitwise_and(bits, m);
    }
    if (mods.neg & 1) != 0 {
        let s = ctx.b.const_u32(0x8000);
        bits = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(bits, s));
    }
    // Per native RDNA2 hardware measurement (`docs/design.md`), `v_cmp_class_f16` `src1` is a
    // 16-bit operand: float inline constants take their binary16 bits in `[15:0]` (`0` in `[31:16]`)
    // before SDWA `src1_sel` or VOP3 `op_sel[1]`.
    let raw_mask = ctx.read_op_u32_offset(inst.src[1], 0, true);
    let mask = if let Some(ExtMod::Sdwa {
        src1_sel,
        src1_sext,
        ..
    }) = ctx.program.ext_mod(inst).copied()
    {
        apply_sdwa_src(ctx, raw_mask, src1_sel, src1_sext)
    } else if ((mods.op_sel >> 1) & 1) != 0 {
        ctx.b.shift_right_logical(raw_mask, c16)
    } else {
        ctx.b.bitwise_and(raw_mask, c_ffff)
    };

    let c0 = ctx.b.const_u32(0);
    let c10 = ctx.b.const_u32(10);
    let c15 = ctx.b.const_u32(15);
    let c_1f = ctx.b.const_u32(0x1F);
    let c_mant = ctx.b.const_u32(0x03FF);
    let c_qbit = ctx.b.const_u32(0x0200);

    let sign = ctx.b.shift_right_logical(bits, c15);
    let is_neg = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sign, c0));
    let exp_sh = ctx.b.shift_right_logical(bits, c10);
    let exp = ctx.b.bitwise_and(exp_sh, c_1f);
    let mant = ctx.b.bitwise_and(bits, c_mant);
    let is_exp_max = ctx.b.iequal(exp, c_1f);
    let is_exp_zero = ctx.b.iequal(exp, c0);
    let is_mant_zero = ctx.b.iequal(mant, c0);
    let qbit = ctx.b.bitwise_and(mant, c_qbit);
    let is_qnan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(qbit, c0));
    emit_class_test(ctx, is_neg, is_exp_max, is_exp_zero, is_mant_zero, is_qnan, mask)
}

fn emit_cmp_class_f64(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let (lo, hi) = read_valu_src_f64_bits(ctx, inst.src[0], mods, 0);
    let mask = read_valu_src_u32(ctx, inst, 1);

    let c0 = ctx.b.const_u32(0);
    let c20 = ctx.b.const_u32(20);
    let c31 = ctx.b.const_u32(31);
    let c_7ff = ctx.b.const_u32(0x7FF);
    let c_mant = ctx.b.const_u32(0x000F_FFFF);
    let c_qbit = ctx.b.const_u32(0x0008_0000);

    let sign = ctx.b.shift_right_logical(hi, c31);
    let is_neg = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sign, c0));
    let exp_sh = ctx.b.shift_right_logical(hi, c20);
    let exp = ctx.b.bitwise_and(exp_sh, c_7ff);
    let mant_hi = ctx.b.bitwise_and(hi, c_mant);
    let mant_or = ctx.b.bitwise_or(mant_hi, lo);
    let is_exp_max = ctx.b.iequal(exp, c_7ff);
    let is_exp_zero = ctx.b.iequal(exp, c0);
    let is_mant_zero = ctx.b.iequal(mant_or, c0);
    let qbit = ctx.b.bitwise_and(mant_hi, c_qbit);
    let is_qnan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(qbit, c0));
    emit_class_test(ctx, is_neg, is_exp_max, is_exp_zero, is_mant_zero, is_qnan, mask)
}

/// Lowers `v_cmp_*` and `v_cmpx_*` (f16/f32/f64/i16/u16/i32/u32/i64/u64 + `v_cmp_class_*`).
/// Returns `Ok(Some(()))` if handled.
pub(crate) fn try_lower_vcmp(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mods: ValuMods,
) -> Result<Option<()>, CompileError> {
    let Some((kind, is_cmpx)) = classify_vcmp(inst.opcode) else {
        return Ok(None);
    };
    let bool_ty = ctx.b.ty_bool();

    let pred = match kind {
        CmpKind::F16(fc) => match fc {
            FloatCmp::F => ctx.b.const_bool(false),
            FloatCmp::Tru => ctx.b.const_bool(true),
            _ => {
                let a = read_valu_src_f16(ctx, inst, 0, mods);
                let b = read_valu_src_f16(ctx, inst, 1, mods);
                emit_float_cmp(ctx, fc, a, b)
            }
        },
        CmpKind::F32(fc) => match fc {
            FloatCmp::F => ctx.b.const_bool(false),
            FloatCmp::Tru => ctx.b.const_bool(true),
            _ => {
                let a = read_valu_src_f32(ctx, inst, 0, mods);
                let b = read_valu_src_f32(ctx, inst, 1, mods);
                emit_float_cmp(ctx, fc, a, b)
            }
        },
        CmpKind::F64(fc) => match fc {
            FloatCmp::F => ctx.b.const_bool(false),
            FloatCmp::Tru => ctx.b.const_bool(true),
            _ => {
                let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
                let b = read_valu_src_f64(ctx, inst.src[1], mods, 1);
                emit_float_cmp(ctx, fc, a, b)
            }
        },
        CmpKind::I16(ic) | CmpKind::U16(ic) => match ic {
            IntCmp::F => ctx.b.const_bool(false),
            IntCmp::T => ctx.b.const_bool(true),
            _ => {
                let signed = matches!(kind, CmpKind::I16(_));
                let a = read_valu_src_u16(ctx, inst, 0, mods, signed);
                let b = read_valu_src_u16(ctx, inst, 1, mods, signed);
                emit_int32_cmp(ctx, ic, signed, a, b)
            }
        },
        CmpKind::I32(ic) | CmpKind::U32(ic) => match ic {
            IntCmp::F => ctx.b.const_bool(false),
            IntCmp::T => ctx.b.const_bool(true),
            _ => {
                let a = read_valu_src_u32(ctx, inst, 0);
                let b = read_valu_src_u32(ctx, inst, 1);
                emit_int32_cmp(ctx, ic, matches!(kind, CmpKind::I32(_)), a, b)
            }
        },
        CmpKind::I64(ic) | CmpKind::U64(ic) => match ic {
            IntCmp::F => ctx.b.const_bool(false),
            IntCmp::T => ctx.b.const_bool(true),
            _ => {
                let a = ctx.read_op_pair(inst.src[0]);
                let b = ctx.read_op_pair(inst.src[1]);
                emit_int64_cmp(ctx, ic, matches!(kind, CmpKind::I64(_)), a, b)
            }
        },
        CmpKind::ClassF16 => emit_cmp_class_f16(ctx, inst, mods),
        CmpKind::ClassF32 => emit_cmp_class_f32(ctx, inst, mods),
        CmpKind::ClassF64 => emit_cmp_class_f64(ctx, inst, mods),
    };

    if ctx.dpp_write_en.is_none()
        && matches!(ctx.program.ext_mod(inst), Some(ExtMod::Dpp16 { .. }))
    {
        // Constant-predicate compares (`F`/`Tru`/`T`) skip reading `src[0]`; still evaluate
        // DPP16 `row_mask`/`bank_mask`/`bound_ctrl` so write-masked lanes clear their compare bit.
        let dummy = ctx.b.const_u32(0);
        let _ = apply_dpp_src0(ctx, inst, 0, dummy);
    }

    let active = ctx.effective_write_active();
    if is_cmpx {
        let new_act = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, pred));
        ctx.write_active(new_act);
        // On RDNA2 (GFX10+), `v_cmpx_*` writes ONLY `EXEC` (no SGPR dst).
        if !inst.dst.is_none()
            && !matches!(
                inst.dst.kind(),
                vk_rdna_decode::OperandKind::SpecialReg {
                    reg: vk_rdna_decode::SpecialReg::ExecLo
                        | vk_rdna_decode::SpecialReg::ExecHi
                        | vk_rdna_decode::SpecialReg::Exec,
                    ..
                }
            )
        {
            let mask: LaneMask = ctx
                .wave
                .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, pred, active);
            ctx.write_op_mask(inst.dst, mask);
        }
    } else {
        let mask = ctx
            .wave
            .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, pred, active);
        let dst = if !inst.dst.is_none() {
            inst.dst
        } else {
            default_vcc_op(ctx.key.program_wave)
        };
        ctx.write_op_mask(dst, mask);
    }

    Ok(Some(()))
}

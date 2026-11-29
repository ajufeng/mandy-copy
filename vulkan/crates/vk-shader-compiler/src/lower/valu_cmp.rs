//! Vector comparison lowering (`v_cmp_*` and `v_cmpx_*` for f16/f32/f64/i32/u32/i64/u64).

use vk_rdna_decode::{MachineInst, Opcode, ValuMods};
use vk_spv_ir::{InstFlags, Op, ValueId};

use super::LowerCtx;
use super::valu_f16::read_valu_src_f16;
use super::valu_f64::read_valu_src_f64;
use super::valu_helpers::{default_vcc_op, read_valu_src_f32, read_valu_src_u32};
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
    I32(IntCmp),
    U32(IntCmp),
    I64(IntCmp),
    U64(IntCmp),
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

/// Lowers `v_cmp_*` and `v_cmpx_*` (f16/f32/f64/i32/u32/i64/u64). Returns `Ok(Some(()))` if handled.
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
    };

    let active = ctx.read_active();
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

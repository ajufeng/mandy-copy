//! Float64 (`f64`) VALU lowering and exact RDNA2 64-bit float operand decoding.
//!
//! RDNA2 f64 operand rules (verified against `tests/semantic/fixtures/f64_literals.asm`):
//! - 32-bit literal supplies bits `63:32` (`lo = 0`).
//! - Inline float constants (`0.5..=1/(2*pi)`) are binary64 constants.
//! - Inline integers (`-16..=64`) are sign-extended to 64 bits.
//! - Register pairs `(lo, hi)` are packed via `GLSL.std.450 PackDouble2x32` (zero `Int64` needed!).

use vk_rdna_decode::{
    MachineInst, Opcode, Operand, OperandKind, ValuMods, inline_const_i32,
};
use vk_spv_ir::{GlslOp, InstFlags, Op, StructMember, ValueId};

use super::LowerCtx;
use crate::error::CompileError;

fn inline_const_f64_bits(code: u8) -> Option<u64> {
    match code {
        240 => Some(0.5f64.to_bits()),
        241 => Some((-0.5f64).to_bits()),
        242 => Some(1.0f64.to_bits()),
        243 => Some((-1.0f64).to_bits()),
        244 => Some(2.0f64.to_bits()),
        245 => Some((-2.0f64).to_bits()),
        246 => Some(4.0f64.to_bits()),
        247 => Some((-4.0f64).to_bits()),
        248 => Some((1.0f64 / std::f64::consts::TAU).to_bits()),
        _ => None,
    }
}

/// Reads an `f64` VALU source operand with exact RDNA2 literal/inline-constant semantics and
/// `abs`/`neg` input modifiers.
pub(crate) fn read_valu_src_f64(
    ctx: &mut LowerCtx<'_>,
    op: Operand,
    mods: ValuMods,
    idx: u8,
) -> ValueId {
    let f64_ty = ctx.b.ty_f64();
    let mut val = match op.kind() {
        OperandKind::InlineConst { code } => {
            let bits = if let Some(iv) = inline_const_i32(code) {
                (iv as i64) as u64
            } else {
                inline_const_f64_bits(code).unwrap_or(0)
            };
            ctx.b.const_f64_bits(bits)
        }
        OperandKind::LiteralIdx { idx: lit_idx } => {
            let lit = ctx
                .program
                .literals
                .get(lit_idx as usize)
                .copied()
                .unwrap_or(0);
            ctx.b.const_f64_bits(u64::from(lit) << 32)
        }
        _ => {
            let (lo, hi) = ctx.read_op_pair(op);
            let u32_ty = ctx.b.ty_u32();
            let v2u_ty = ctx.b.ty_vec(u32_ty, 2);
            let pair = ctx.b.composite_construct(v2u_ty, &[lo, hi]);
            ctx.b
                .glsl(f64_ty, GlslOp::PackDouble2x32, &[pair], InstFlags::NONE)
        }
    };
    if ((mods.abs >> idx) & 1) != 0 {
        val = ctx.b.glsl(f64_ty, GlslOp::FAbs, &[val], InstFlags::NONE);
    }
    if ((mods.neg >> idx) & 1) != 0 {
        val = ctx.b.emit_val(f64_ty, InstFlags::NONE, Op::FNegate(val));
    }
    val
}

/// Reads an `f64` VALU source operand as raw `(lo: u32, hi: u32)` bits (with `abs`/`neg` applied
/// directly to the sign bit of `hi`), avoiding `Float64`/`Int64` capabilities for `v_cmp_class_f64`.
pub(crate) fn read_valu_src_f64_bits(
    ctx: &mut LowerCtx<'_>,
    op: Operand,
    mods: ValuMods,
    idx: u8,
) -> (ValueId, ValueId) {
    let u32_ty = ctx.b.ty_u32();
    let (lo, mut hi) = match op.kind() {
        OperandKind::InlineConst { code } => {
            let bits = if let Some(iv) = inline_const_i32(code) {
                (iv as i64) as u64
            } else {
                inline_const_f64_bits(code).unwrap_or(0)
            };
            (
                ctx.b.const_u32((bits & 0xFFFF_FFFF) as u32),
                ctx.b.const_u32((bits >> 32) as u32),
            )
        }
        OperandKind::LiteralIdx { idx: lit_idx } => {
            let lit = ctx
                .program
                .literals
                .get(lit_idx as usize)
                .copied()
                .unwrap_or(0);
            (ctx.b.const_u32(0), ctx.b.const_u32(lit))
        }
        _ => ctx.read_op_pair(op),
    };
    if ((mods.abs >> idx) & 1) != 0 {
        let mask = ctx.b.const_u32(0x7FFF_FFFF);
        hi = ctx.b.bitwise_and(hi, mask);
    }
    if ((mods.neg >> idx) & 1) != 0 {
        let sign = ctx.b.const_u32(0x8000_0000);
        hi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(hi, sign));
    }
    (lo, hi)
}

/// Applies `ValuMods` `omod`/`clamp` to an `f64` result and writes `(lo, hi)` to `dst`.
pub(crate) fn write_valu_dst_f64(
    ctx: &mut LowerCtx<'_>,
    dst: Operand,
    mut val: ValueId,
    mods: ValuMods,
) {
    let f64_ty = ctx.b.ty_f64();
    match mods.omod {
        1 => {
            let c = ctx.b.const_f64_bits(2.0f64.to_bits());
            val = ctx.b.fmul_no_contraction(val, c);
        }
        2 => {
            let c = ctx.b.const_f64_bits(4.0f64.to_bits());
            val = ctx.b.fmul_no_contraction(val, c);
        }
        3 => {
            let c = ctx.b.const_f64_bits(0.5f64.to_bits());
            val = ctx.b.fmul_no_contraction(val, c);
        }
        _ => {}
    }
    if mods.clamp {
        let bool_ty = ctx.b.ty_bool();
        let c0 = ctx.b.const_f64_bits(0.0f64.to_bits());
        let c1 = ctx.b.const_f64_bits(1.0f64.to_bits());
        // DX10_CLAMP=1: replace NaN with +0.0 before GLSL.std.450 FClamp.
        let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(val));
        let safe = ctx.b.select(is_nan, c0, val);
        val = ctx.b.glsl(
            f64_ty,
            GlslOp::FClamp,
            &[safe, c0, c1],
            InstFlags::NO_CONTRACTION,
        );
    }
    let u32_ty = ctx.b.ty_u32();
    let v2u_ty = ctx.b.ty_vec(u32_ty, 2);
    let pair = ctx
        .b
        .glsl(v2u_ty, GlslOp::UnpackDouble2x32, &[val], InstFlags::NONE);
    let lo = ctx.b.composite_extract(u32_ty, pair, &[0]);
    let hi = ctx.b.composite_extract(u32_ty, pair, &[1]);
    ctx.write_op_u32_offset(dst, 0, lo);
    ctx.write_op_u32_offset(dst, 1, hi);
}

/// Lowers Float64 (`f64`) VALU arithmetic, rounding, transcendental, frexp, and conversion ops.
/// Returns `Ok(true)` if handled.
pub(crate) fn try_lower_valu_f64(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mods: ValuMods,
) -> Result<bool, CompileError> {
    let f64_ty = ctx.b.ty_f64();
    let f32_ty = ctx.b.ty_f32();
    let i32_ty = ctx.b.ty_i32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        Opcode::VAddF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let b = read_valu_src_f64(ctx, inst.src[1], mods, 1);
            let r = ctx.b.fadd_no_contraction(a, b);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VMulF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let b = read_valu_src_f64(ctx, inst.src[1], mods, 1);
            let r = ctx.b.fmul_no_contraction(a, b);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VFmaF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let b = read_valu_src_f64(ctx, inst.src[1], mods, 1);
            let c = read_valu_src_f64(ctx, inst.src[2], mods, 2);
            let r = ctx
                .b
                .glsl(f64_ty, GlslOp::Fma, &[a, b, c], InstFlags::NO_CONTRACTION);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VMinF64 | Opcode::VMaxF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let b = read_valu_src_f64(ctx, inst.src[1], mods, 1);
            let gop = if inst.opcode == Opcode::VMinF64 {
                GlslOp::NMin
            } else {
                GlslOp::NMax
            };
            let r = ctx.b.glsl(f64_ty, gop, &[a, b], InstFlags::NO_CONTRACTION);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VCvtF32F64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let r = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FConvert(a));
            ctx.write_f32_mod(inst.dst, r, mods);
        }
        Opcode::VCvtF64F32 => {
            let a = super::valu_helpers::read_valu_src_f32(ctx, inst, 0, mods);
            let r = ctx
                .b
                .emit_val(f64_ty, InstFlags::NO_CONTRACTION, Op::FConvert(a));
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VCvtF64I32 => {
            let a = ctx.read_op_i32(inst.src[0]);
            let r = ctx.b.emit_val(f64_ty, InstFlags::NONE, Op::ConvertSToF(a));
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VCvtF64U32 => {
            let a = ctx.read_op_u32(inst.src[0]);
            let r = ctx.b.convert_u_to_f(f64_ty, a);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VCvtI32F64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let c0 = ctx.b.const_f64_bits(0.0f64.to_bits());
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let safe = ctx.b.select(is_nan, c0, a);
            let cmin = ctx.b.const_f64_bits((-2147483648.0f64).to_bits());
            let cmax = ctx.b.const_f64_bits((2147483647.0f64).to_bits());
            let cl = ctx
                .b
                .glsl(f64_ty, GlslOp::FClamp, &[safe, cmin, cmax], InstFlags::NONE);
            let r = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(cl));
            ctx.write_op_i32(inst.dst, r);
        }
        Opcode::VCvtU32F64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let c0 = ctx.b.const_f64_bits(0.0f64.to_bits());
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let safe = ctx.b.select(is_nan, c0, a);
            let cmax = ctx.b.const_f64_bits((4294967295.0f64).to_bits());
            let cl = ctx
                .b
                .glsl(f64_ty, GlslOp::FClamp, &[safe, c0, cmax], InstFlags::NONE);
            let r = ctx.b.convert_f_to_u(u32_ty, cl);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VFractF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let is_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(a));
            let fr = ctx
                .b
                .glsl(f64_ty, GlslOp::Fract, &[a], InstFlags::NO_CONTRACTION);
            let qnan = ctx.b.const_f64_bits(0x7FF8_0000_0000_0000);
            let r = ctx.b.select(is_inf, qnan, fr);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VTruncF64 | Opcode::VCeilF64 | Opcode::VFloorF64 | Opcode::VRndneF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let gop = match inst.opcode {
                Opcode::VTruncF64 => GlslOp::Trunc,
                Opcode::VCeilF64 => GlslOp::Ceil,
                Opcode::VFloorF64 => GlslOp::Floor,
                _ => GlslOp::RoundEven,
            };
            let r = ctx.b.glsl(f64_ty, gop, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VRcpF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let c1 = ctx.b.const_f64_bits(1.0f64.to_bits());
            let r = ctx
                .b
                .emit_val(f64_ty, InstFlags::NO_CONTRACTION, Op::FDiv(c1, a));
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VRsqF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let r = ctx
                .b
                .glsl(f64_ty, GlslOp::InverseSqrt, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VSqrtF64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let r = ctx
                .b
                .glsl(f64_ty, GlslOp::Sqrt, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f64(ctx, inst.dst, r, mods);
        }
        Opcode::VFrexpMantF64 | Opcode::VFrexpExpI32F64 => {
            let a = read_valu_src_f64(ctx, inst.src[0], mods, 0);
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let is_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(a));
            let special = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_nan, is_inf));
            let frexp_ty = ctx.b.ty_struct(
                None,
                vec![StructMember::plain(f64_ty), StructMember::plain(i32_ty)],
                false,
            );
            let st = ctx
                .b
                .glsl(frexp_ty, GlslOp::FrexpStruct, &[a], InstFlags::NONE);
            if inst.opcode == Opcode::VFrexpMantF64 {
                let mant = ctx.b.composite_extract(f64_ty, st, &[0]);
                let res = ctx.b.select(special, a, mant);
                write_valu_dst_f64(ctx, inst.dst, res, mods);
            } else {
                let exp = ctx.b.composite_extract(i32_ty, st, &[1]);
                let c0 = ctx.b.const_i32(0);
                let res = ctx.b.select(special, c0, exp);
                ctx.write_op_i32(inst.dst, res);
            }
        }
        _ => return Ok(false),
    }

    Ok(true)
}

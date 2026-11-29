//! Packed VOP3P (`v_pk_*`) and packed conversion (`v_cvt_pk_*`, `v_sat_pk_u8_i16`) VALU lowering.

use vk_rdna_decode::{MachineInst, Opcode, Operand, ValuMods};
use vk_spv_ir::{GlslOp, InstFlags, Op, ValueId};

use super::LowerCtx;
use super::valu_f16::write_valu_dst_u16;
use super::valu_helpers::{read_valu_src_f32, read_valu_src_u32};
use crate::error::CompileError;

fn read_pk_f16_pair(
    ctx: &mut LowerCtx<'_>,
    op: Operand,
    mods: ValuMods,
    idx: u8,
) -> (ValueId, ValueId) {
    let f16_ty = ctx.b.ty_f16();
    let u16_ty = ctx.b.ty_u16();
    let raw = ctx.read_op_u32_offset(op, 0, true);
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let raw_lo = ctx.b.bitwise_and(raw, c_ffff);
    let raw_hi = ctx.b.shift_right_logical(raw, c16);
    let extract = |ctx: &mut LowerCtx<'_>, pick_hi: bool, neg: bool| -> ValueId {
        let word = if pick_hi { raw_hi } else { raw_lo };
        let h_u16 = ctx.b.emit_val(u16_ty, InstFlags::NONE, Op::UConvert(word));
        let mut h = ctx.b.bitcast(f16_ty, h_u16);
        if neg {
            h = ctx.b.emit_val(f16_ty, InstFlags::NONE, Op::FNegate(h));
        }
        h
    };
    let sel_lo = ((mods.op_sel >> idx) & 1) != 0;
    let sel_hi = ((mods.op_sel_hi >> idx) & 1) != 0;
    let neg_lo = ((mods.neg >> idx) & 1) != 0;
    let neg_hi = ((mods.abs >> idx) & 1) != 0;
    (extract(ctx, sel_lo, neg_lo), extract(ctx, sel_hi, neg_hi))
}

fn write_pk_f16_pair(
    ctx: &mut LowerCtx<'_>,
    dst: Operand,
    mut lo: ValueId,
    mut hi: ValueId,
    clamp: bool,
) {
    let f16_ty = ctx.b.ty_f16();
    let u16_ty = ctx.b.ty_u16();
    let u32_ty = ctx.b.ty_u32();
    if clamp {
        let bool_ty = ctx.b.ty_bool();
        let c0 = ctx.b.const_f16_bits(0x0000);
        let c1 = ctx.b.const_f16_bits(0x3C00);
        let lo_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(lo));
        let lo_safe = ctx.b.select(lo_nan, c0, lo);
        lo = ctx.b.glsl(
            f16_ty,
            GlslOp::FClamp,
            &[lo_safe, c0, c1],
            InstFlags::NO_CONTRACTION,
        );
        let hi_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(hi));
        let hi_safe = ctx.b.select(hi_nan, c0, hi);
        hi = ctx.b.glsl(
            f16_ty,
            GlslOp::FClamp,
            &[hi_safe, c0, c1],
            InstFlags::NO_CONTRACTION,
        );
    }
    let lo_u16 = ctx.b.bitcast(u16_ty, lo);
    let hi_u16 = ctx.b.bitcast(u16_ty, hi);
    let lo_u32 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(lo_u16));
    let hi_u32 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(hi_u16));
    let c16 = ctx.b.const_u32(16);
    let hi_sh = ctx.b.shift_left(hi_u32, c16);
    let packed = ctx.b.bitwise_or(lo_u32, hi_sh);
    ctx.write_op_u32(dst, packed);
}

fn read_pk_u16_pair(
    ctx: &mut LowerCtx<'_>,
    op: Operand,
    mods: ValuMods,
    idx: u8,
) -> (ValueId, ValueId) {
    let raw = ctx.read_op_u32(op);
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let raw_lo = ctx.b.bitwise_and(raw, c_ffff);
    let raw_hi = ctx.b.shift_right_logical(raw, c16);
    let sel_lo = ((mods.op_sel >> idx) & 1) != 0;
    let sel_hi = ((mods.op_sel_hi >> idx) & 1) != 0;
    (
        if sel_lo { raw_hi } else { raw_lo },
        if sel_hi { raw_hi } else { raw_lo },
    )
}

fn write_pk_u16_pair(ctx: &mut LowerCtx<'_>, dst: Operand, lo: ValueId, hi: ValueId) {
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let lo16 = ctx.b.bitwise_and(lo, c_ffff);
    let hi16 = ctx.b.bitwise_and(hi, c_ffff);
    let hi_sh = ctx.b.shift_left(hi16, c16);
    let packed = ctx.b.bitwise_or(lo16, hi_sh);
    ctx.write_op_u32(dst, packed);
}

fn sext16_to_i32(ctx: &mut LowerCtx<'_>, u16_in_u32: ValueId) -> ValueId {
    let i32_ty = ctx.b.ty_i32();
    let c0 = ctx.b.const_u32(0);
    let c16 = ctx.b.const_u32(16);
    let vi = ctx.b.bitcast(i32_ty, u16_in_u32);
    ctx.b.emit_val(
        i32_ty,
        InstFlags::NONE,
        Op::BitFieldSExtract {
            base: vi,
            offset: c0,
            count: c16,
        },
    )
}

/// Lowers packed VOP3P (`v_pk_*`) and packed conversion (`v_cvt_pk_*`, `v_sat_pk_u8_i16`) VALU ops.
/// Returns `Ok(true)` if handled.
pub(crate) fn try_lower_valu_packed(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mods: ValuMods,
) -> Result<bool, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let f16_ty = ctx.b.ty_f16();
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        // --- Packed VOP3P F16x2 ---
        Opcode::VPkAddF16 | Opcode::VPkMulF16 | Opcode::VPkMaxF16 | Opcode::VPkMinF16 => {
            let (a0, a1) = read_pk_f16_pair(ctx, inst.src[0], mods, 0);
            let (b0, b1) = read_pk_f16_pair(ctx, inst.src[1], mods, 1);
            let apply = |ctx: &mut LowerCtx<'_>, x: ValueId, y: ValueId| -> ValueId {
                match inst.opcode {
                    Opcode::VPkAddF16 => ctx.b.fadd_no_contraction(x, y),
                    Opcode::VPkMulF16 => ctx.b.fmul_no_contraction(x, y),
                    Opcode::VPkMaxF16 => {
                        ctx.b
                            .glsl(f16_ty, GlslOp::NMax, &[x, y], InstFlags::NO_CONTRACTION)
                    }
                    _ => ctx
                        .b
                        .glsl(f16_ty, GlslOp::NMin, &[x, y], InstFlags::NO_CONTRACTION),
                }
            };
            let r0 = apply(ctx, a0, b0);
            let r1 = apply(ctx, a1, b1);
            write_pk_f16_pair(ctx, inst.dst, r0, r1, mods.clamp);
        }
        Opcode::VPkFmaF16 => {
            let (a0, a1) = read_pk_f16_pair(ctx, inst.src[0], mods, 0);
            let (b0, b1) = read_pk_f16_pair(ctx, inst.src[1], mods, 1);
            let (c0, c1) = read_pk_f16_pair(ctx, inst.src[2], mods, 2);
            let r0 = ctx
                .b
                .glsl(f16_ty, GlslOp::Fma, &[a0, b0, c0], InstFlags::NO_CONTRACTION);
            let r1 = ctx
                .b
                .glsl(f16_ty, GlslOp::Fma, &[a1, b1, c1], InstFlags::NO_CONTRACTION);
            write_pk_f16_pair(ctx, inst.dst, r0, r1, mods.clamp);
        }

        // --- Packed VOP3P 16-bit integer ---
        Opcode::VPkAddU16
        | Opcode::VPkAddI16
        | Opcode::VPkSubU16
        | Opcode::VPkSubI16
        | Opcode::VPkMulLoU16
        | Opcode::VPkMaxU16
        | Opcode::VPkMinU16
        | Opcode::VPkMaxI16
        | Opcode::VPkMinI16 => {
            let (a0, a1) = read_pk_u16_pair(ctx, inst.src[0], mods, 0);
            let (b0, b1) = read_pk_u16_pair(ctx, inst.src[1], mods, 1);
            let apply = |ctx: &mut LowerCtx<'_>, x: ValueId, y: ValueId| -> ValueId {
                match inst.opcode {
                    Opcode::VPkAddU16 => {
                        let s = ctx.b.iadd(x, y);
                        if mods.clamp {
                            let cmax = ctx.b.const_u32(0xFFFF);
                            ctx.b.glsl(u32_ty, GlslOp::UMin, &[s, cmax], InstFlags::NONE)
                        } else {
                            s
                        }
                    }
                    Opcode::VPkAddI16 => {
                        let xi = sext16_to_i32(ctx, x);
                        let yi = sext16_to_i32(ctx, y);
                        let mut s = ctx.b.iadd(xi, yi);
                        if mods.clamp {
                            let lo = ctx.b.const_i32(-32768);
                            let hi = ctx.b.const_i32(32767);
                            s = ctx.b.glsl(i32_ty, GlslOp::SClamp, &[s, lo, hi], InstFlags::NONE);
                        }
                        ctx.b.bitcast(u32_ty, s)
                    }
                    Opcode::VPkSubU16 => {
                        let d = ctx.b.isub(x, y);
                        if mods.clamp {
                            let under = ctx.b.uless_than(x, y);
                            let c0 = ctx.b.const_u32(0);
                            ctx.b.select(under, c0, d)
                        } else {
                            d
                        }
                    }
                    Opcode::VPkSubI16 => {
                        let xi = sext16_to_i32(ctx, x);
                        let yi = sext16_to_i32(ctx, y);
                        let mut d = ctx.b.isub(xi, yi);
                        if mods.clamp {
                            let lo = ctx.b.const_i32(-32768);
                            let hi = ctx.b.const_i32(32767);
                            d = ctx.b.glsl(i32_ty, GlslOp::SClamp, &[d, lo, hi], InstFlags::NONE);
                        }
                        ctx.b.bitcast(u32_ty, d)
                    }
                    Opcode::VPkMulLoU16 => ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(x, y)),
                    Opcode::VPkMaxU16 => ctx.b.glsl(u32_ty, GlslOp::UMax, &[x, y], InstFlags::NONE),
                    Opcode::VPkMinU16 => ctx.b.glsl(u32_ty, GlslOp::UMin, &[x, y], InstFlags::NONE),
                    Opcode::VPkMaxI16 => {
                        let xi = sext16_to_i32(ctx, x);
                        let yi = sext16_to_i32(ctx, y);
                        let r = ctx.b.glsl(i32_ty, GlslOp::SMax, &[xi, yi], InstFlags::NONE);
                        ctx.b.bitcast(u32_ty, r)
                    }
                    _ => {
                        let xi = sext16_to_i32(ctx, x);
                        let yi = sext16_to_i32(ctx, y);
                        let r = ctx.b.glsl(i32_ty, GlslOp::SMin, &[xi, yi], InstFlags::NONE);
                        ctx.b.bitcast(u32_ty, r)
                    }
                }
            };
            let r0 = apply(ctx, a0, b0);
            let r1 = apply(ctx, a1, b1);
            write_pk_u16_pair(ctx, inst.dst, r0, r1);
        }
        Opcode::VPkLshlrevB16 | Opcode::VPkLshrrevB16 | Opcode::VPkAshrrevI16 => {
            let (s0, s1) = read_pk_u16_pair(ctx, inst.src[0], mods, 0);
            let (v0, v1) = read_pk_u16_pair(ctx, inst.src[1], mods, 1);
            let c15 = ctx.b.const_u32(15);
            let apply = |ctx: &mut LowerCtx<'_>, sh_raw: ValueId, val: ValueId| -> ValueId {
                let sh = ctx.b.bitwise_and(sh_raw, c15);
                match inst.opcode {
                    Opcode::VPkLshlrevB16 => ctx.b.shift_left(val, sh),
                    Opcode::VPkLshrrevB16 => ctx.b.shift_right_logical(val, sh),
                    _ => {
                        let vi = sext16_to_i32(ctx, val);
                        let r = ctx
                            .b
                            .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(vi, sh));
                        ctx.b.bitcast(u32_ty, r)
                    }
                }
            };
            let r0 = apply(ctx, s0, v0);
            let r1 = apply(ctx, s1, v1);
            write_pk_u16_pair(ctx, inst.dst, r0, r1);
        }

        // --- Packed conversions ---
        Opcode::VCvtPkU8F32 => {
            let x = read_valu_src_f32(ctx, inst, 0, mods);
            let byte_idx = read_valu_src_u32(ctx, inst, 1);
            let base = ctx.read_op_u32(inst.src[2]);
            let f0 = ctx.b.const_f32(0.0);
            let f255 = ctx.b.const_f32(255.0);
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(x));
            let safe = ctx.b.select(is_nan, f0, x);
            let cl = ctx
                .b
                .glsl(f32_ty, GlslOp::FClamp, &[safe, f0, f255], InstFlags::NONE);
            let rn = ctx.b.glsl(f32_ty, GlslOp::RoundEven, &[cl], InstFlags::NONE);
            let byte_u = ctx.b.convert_f_to_u(u32_ty, rn);
            let c3 = ctx.b.const_u32(3);
            let c8 = ctx.b.const_u32(8);
            let c_ff = ctx.b.const_u32(0xFF);
            let b3 = ctx.b.bitwise_and(byte_idx, c3);
            let sh = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(b3, c8));
            let mask = ctx.b.shift_left(c_ff, sh);
            let nmask = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mask));
            let keep = ctx.b.bitwise_and(base, nmask);
            let ins = ctx.b.shift_left(byte_u, sh);
            let r = ctx.b.bitwise_or(keep, ins);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VCvtPkU16U32 | Opcode::VCvtPkI16I32 => {
            let s0 = read_valu_src_u32(ctx, inst, 0);
            let s1 = read_valu_src_u32(ctx, inst, 1);
            let sat = |ctx: &mut LowerCtx<'_>, v: ValueId| -> ValueId {
                if inst.opcode == Opcode::VCvtPkU16U32 {
                    let cmax = ctx.b.const_u32(0xFFFF);
                    ctx.b.glsl(u32_ty, GlslOp::UMin, &[v, cmax], InstFlags::NONE)
                } else {
                    let vi = ctx.b.bitcast(i32_ty, v);
                    let lo = ctx.b.const_i32(-32768);
                    let hi = ctx.b.const_i32(32767);
                    let cl = ctx
                        .b
                        .glsl(i32_ty, GlslOp::SClamp, &[vi, lo, hi], InstFlags::NONE);
                    let u = ctx.b.bitcast(u32_ty, cl);
                    let c_ffff = ctx.b.const_u32(0xFFFF);
                    ctx.b.bitwise_and(u, c_ffff)
                }
            };
            let h0 = sat(ctx, s0);
            let h1 = sat(ctx, s1);
            write_pk_u16_pair(ctx, inst.dst, h0, h1);
        }
        Opcode::VCvtPknormI16F32 | Opcode::VCvtPknormU16F32 => {
            let a = read_valu_src_f32(ctx, inst, 0, mods);
            let b = read_valu_src_f32(ctx, inst, 1, mods);
            let signed = inst.opcode == Opcode::VCvtPknormI16F32;
            let cvt = |ctx: &mut LowerCtx<'_>, x: ValueId| -> ValueId {
                let f0 = ctx.b.const_f32(0.0);
                let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(x));
                let safe = ctx.b.select(is_nan, f0, x);
                if signed {
                    let fm1 = ctx.b.const_f32(-1.0);
                    let f1 = ctx.b.const_f32(1.0);
                    let fscale = ctx.b.const_f32(32767.0);
                    let cl = ctx
                        .b
                        .glsl(f32_ty, GlslOp::FClamp, &[safe, fm1, f1], InstFlags::NONE);
                    let sc = ctx.b.fmul_no_contraction(cl, fscale);
                    let rn = ctx.b.glsl(f32_ty, GlslOp::RoundEven, &[sc], InstFlags::NONE);
                    let si = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(rn));
                    ctx.b.bitcast(u32_ty, si)
                } else {
                    let f1 = ctx.b.const_f32(1.0);
                    let fscale = ctx.b.const_f32(65535.0);
                    let cl = ctx
                        .b
                        .glsl(f32_ty, GlslOp::FClamp, &[safe, f0, f1], InstFlags::NONE);
                    let sc = ctx.b.fmul_no_contraction(cl, fscale);
                    let rn = ctx.b.glsl(f32_ty, GlslOp::RoundEven, &[sc], InstFlags::NONE);
                    ctx.b.convert_f_to_u(u32_ty, rn)
                }
            };
            let h0 = cvt(ctx, a);
            let h1 = cvt(ctx, b);
            write_pk_u16_pair(ctx, inst.dst, h0, h1);
        }
        Opcode::VSatPkU8I16 => {
            let x = read_valu_src_u32(ctx, inst, 0);
            let c0_i = ctx.b.const_i32(0);
            let c255_i = ctx.b.const_i32(255);
            let c8 = ctx.b.const_u32(8);
            let c16 = ctx.b.const_u32(16);
            let lo_i = sext16_to_i32(ctx, x);
            let x_hi = ctx.b.shift_right_logical(x, c16);
            let hi_i = sext16_to_i32(ctx, x_hi);
            let b0_i = ctx
                .b
                .glsl(i32_ty, GlslOp::SClamp, &[lo_i, c0_i, c255_i], InstFlags::NONE);
            let b1_i = ctx
                .b
                .glsl(i32_ty, GlslOp::SClamp, &[hi_i, c0_i, c255_i], InstFlags::NONE);
            let b0 = ctx.b.bitcast(u32_ty, b0_i);
            let b1 = ctx.b.bitcast(u32_ty, b1_i);
            let b1_sh = ctx.b.shift_left(b1, c8);
            let packed = ctx.b.bitwise_or(b0, b1_sh);
            write_valu_dst_u16(ctx, inst, packed, mods);
        }
        _ => return Ok(false),
    }

    Ok(true)
}

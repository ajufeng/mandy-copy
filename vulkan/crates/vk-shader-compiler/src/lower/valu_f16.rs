//! Scalar Float16 (`f16`) and 16-bit integer VALU lowering (with full VOP3 `op_sel` & SDWA support).

use vk_rdna_decode::{ExtMod, MachineInst, Opcode, ValuMods};
use vk_spv_ir::{GlslOp, InstFlags, Op, ValueId};

use super::LowerCtx;
use super::valu_helpers::{apply_dpp_src0, apply_sdwa_dst, apply_sdwa_src};
use crate::error::CompileError;

/// Reads a 16-bit `f16` source lane, respecting DPP16/DPP8 (`src[0]`), `ExtMod::Sdwa`,
/// and VOP3 `op_sel`/`abs`/`neg`.
pub(crate) fn read_valu_src_f16(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    idx: usize,
    mods: ValuMods,
) -> ValueId {
    let mut raw = ctx.read_op_u32_offset(inst.src[idx], 0, true);
    raw = apply_dpp_src0(ctx, inst, idx, raw);
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let half = if let Some(ExtMod::Sdwa {
        src0_sel,
        src1_sel,
        ..
    }) = ctx.program.ext_mod(inst).copied()
    {
        let sel = if idx == 0 { src0_sel } else { src1_sel };
        raw = apply_sdwa_src(ctx, raw, sel, false);
        ctx.b.bitwise_and(raw, c_ffff)
    } else if ((mods.op_sel >> idx) & 1) != 0 {
        ctx.b.shift_right_logical(raw, c16)
    } else {
        ctx.b.bitwise_and(raw, c_ffff)
    };
    let u16_ty = ctx.b.ty_u16();
    let f16_ty = ctx.b.ty_f16();
    let h_u16 = ctx.b.emit_val(u16_ty, InstFlags::NONE, Op::UConvert(half));
    let mut val = ctx.b.bitcast(f16_ty, h_u16);
    if ((mods.abs >> idx) & 1) != 0 {
        val = ctx.b.glsl(f16_ty, GlslOp::FAbs, &[val], InstFlags::NONE);
    }
    if ((mods.neg >> idx) & 1) != 0 {
        val = ctx.b.emit_val(f16_ty, InstFlags::NONE, Op::FNegate(val));
    }
    val
}

/// Reads the `f16` accumulator lane of `inst.dst` for `v_fmac_f16`, matching `op_sel[3]` or SDWA `dst_sel`.
fn read_valu_dst_f16(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) -> ValueId {
    let raw = ctx.read_op_u32(inst.dst);
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let half = if let Some(ExtMod::Sdwa { dst_sel, .. }) = ctx.program.ext_mod(inst).copied() {
        let ext = apply_sdwa_src(ctx, raw, dst_sel, false);
        ctx.b.bitwise_and(ext, c_ffff)
    } else if (mods.op_sel & 0x8) != 0 {
        ctx.b.shift_right_logical(raw, c16)
    } else {
        ctx.b.bitwise_and(raw, c_ffff)
    };
    let u16_ty = ctx.b.ty_u16();
    let f16_ty = ctx.b.ty_f16();
    let h_u16 = ctx.b.emit_val(u16_ty, InstFlags::NONE, Op::UConvert(half));
    ctx.b.bitcast(f16_ty, h_u16)
}

/// Applies `omod`/`clamp` to an `f16` result and writes it respecting SDWA or VOP3 `op_sel[3]`.
pub(crate) fn write_valu_dst_f16(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mut val: ValueId,
    mods: ValuMods,
) {
    let f16_ty = ctx.b.ty_f16();
    let u16_ty = ctx.b.ty_u16();
    let u32_ty = ctx.b.ty_u32();
    match mods.omod {
        1 => {
            let c = ctx.b.const_f16_bits(0x4000); // 2.0
            val = ctx.b.fmul_no_contraction(val, c);
        }
        2 => {
            let c = ctx.b.const_f16_bits(0x4400); // 4.0
            val = ctx.b.fmul_no_contraction(val, c);
        }
        3 => {
            let c = ctx.b.const_f16_bits(0x3800); // 0.5
            val = ctx.b.fmul_no_contraction(val, c);
        }
        _ => {}
    }
    if mods.clamp {
        let bool_ty = ctx.b.ty_bool();
        let c0 = ctx.b.const_f16_bits(0x0000);
        let c1 = ctx.b.const_f16_bits(0x3C00);
        // DX10_CLAMP=1: replace NaN with +0.0 before GLSL.std.450 FClamp (whose NaN result is UB).
        let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(val));
        let safe = ctx.b.select(is_nan, c0, val);
        val = ctx
            .b
            .glsl(f16_ty, GlslOp::FClamp, &[safe, c0, c1], InstFlags::NO_CONTRACTION);
    }
    let h_u16 = ctx.b.bitcast(u16_ty, val);
    let h_u32 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(h_u16));
    write_valu_dst_u16(ctx, inst, h_u32, mods);
}

pub(crate) fn read_valu_src_u16(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    idx: usize,
    mods: ValuMods,
    signed: bool,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let c0 = ctx.b.const_u32(0);
    let c16 = ctx.b.const_u32(16);
    let raw_src = ctx.read_op_u32(inst.src[idx]);
    let r = apply_dpp_src0(ctx, inst, idx, raw_src);
    let raw = if let Some(ExtMod::Sdwa {
        src0_sel,
        src1_sel,
        src0_sext,
        src1_sext,
        ..
    }) = ctx.program.ext_mod(inst).copied()
    {
        let (sel, sext) = if idx == 0 {
            (src0_sel, src0_sext)
        } else {
            (src1_sel, src1_sext)
        };
        apply_sdwa_src(ctx, r, sel, sext)
    } else if ((mods.op_sel >> idx) & 1) != 0 {
        ctx.b.shift_right_logical(r, c16)
    } else {
        r
    };
    if signed {
        let raw_i = ctx.b.bitcast(i32_ty, raw);
        let ex = ctx.b.emit_val(
            i32_ty,
            InstFlags::NONE,
            Op::BitFieldSExtract {
                base: raw_i,
                offset: c0,
                count: c16,
            },
        );
        ctx.b.bitcast(u32_ty, ex)
    } else {
        let c_ffff = ctx.b.const_u32(0xFFFF);
        ctx.b.bitwise_and(raw, c_ffff)
    }
}

/// Writes a 16-bit value (`val` in bits 15:0) respecting SDWA or VOP3 `op_sel[3]` (preserving other half).
pub(crate) fn write_valu_dst_u16(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    val: ValueId,
    mods: ValuMods,
) {
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let lo16 = ctx.b.bitwise_and(val, c_ffff);
    if let Some(ExtMod::Sdwa {
        dst_sel,
        dst_unused,
        ..
    }) = ctx.program.ext_mod(inst).copied()
    {
        if dst_sel == 6 {
            // SDWA `dst_sel:DWORD` on a 16-bit op writes the zero-extended 16-bit result.
            ctx.write_op_u32(inst.dst, lo16);
        } else {
            let old = ctx.read_op_u32(inst.dst);
            let merged = apply_sdwa_dst(ctx, lo16, old, dst_sel, dst_unused);
            ctx.write_op_u32(inst.dst, merged);
        }
        return;
    }
    let old = ctx.read_op_u32(inst.dst);
    let merged = if (mods.op_sel & 0x8) != 0 {
        let c16 = ctx.b.const_u32(16);
        let old_lo = ctx.b.bitwise_and(old, c_ffff);
        let hi = ctx.b.shift_left(lo16, c16);
        ctx.b.bitwise_or(old_lo, hi)
    } else {
        let c_hi = ctx.b.const_u32(0xFFFF_0000);
        let old_hi = ctx.b.bitwise_and(old, c_hi);
        ctx.b.bitwise_or(old_hi, lo16)
    };
    ctx.write_op_u32(inst.dst, merged);
}

/// Lowers scalar F16 and 16-bit integer VALU ops. Returns `Ok(true)` if handled.
pub(crate) fn try_lower_valu_f16(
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
        // --- Scalar F16 arithmetic (with full SDWA & VOP3 op_sel support) ---
        Opcode::VAddF16
        | Opcode::VSubF16
        | Opcode::VSubrevF16
        | Opcode::VMulF16
        | Opcode::VMinF16
        | Opcode::VMaxF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let b = read_valu_src_f16(ctx, inst, 1, mods);
            let r = match inst.opcode {
                Opcode::VAddF16 => ctx.b.fadd_no_contraction(a, b),
                Opcode::VSubF16 => ctx
                    .b
                    .emit_val(f16_ty, InstFlags::NO_CONTRACTION, Op::FSub(a, b)),
                Opcode::VSubrevF16 => ctx
                    .b
                    .emit_val(f16_ty, InstFlags::NO_CONTRACTION, Op::FSub(b, a)),
                Opcode::VMulF16 => ctx.b.fmul_no_contraction(a, b),
                Opcode::VMinF16 => {
                    ctx.b
                        .glsl(f16_ty, GlslOp::NMin, &[a, b], InstFlags::NO_CONTRACTION)
                }
                _ => ctx
                    .b
                    .glsl(f16_ty, GlslOp::NMax, &[a, b], InstFlags::NO_CONTRACTION),
            };
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VFmaF16 | Opcode::VFmacF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let b = read_valu_src_f16(ctx, inst, 1, mods);
            let c = if inst.opcode == Opcode::VFmacF16 {
                read_valu_dst_f16(ctx, inst, mods)
            } else {
                read_valu_src_f16(ctx, inst, 2, mods)
            };
            let r = ctx
                .b
                .glsl(f16_ty, GlslOp::Fma, &[a, b, c], InstFlags::NO_CONTRACTION);
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VMin3F16 | Opcode::VMax3F16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let b = read_valu_src_f16(ctx, inst, 1, mods);
            let c = read_valu_src_f16(ctx, inst, 2, mods);
            let gop = if inst.opcode == Opcode::VMin3F16 {
                GlslOp::NMin
            } else {
                GlslOp::NMax
            };
            let t = ctx.b.glsl(f16_ty, gop, &[a, b], InstFlags::NO_CONTRACTION);
            let r = ctx.b.glsl(f16_ty, gop, &[t, c], InstFlags::NO_CONTRACTION);
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VMed3F16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let b = read_valu_src_f16(ctx, inst, 1, mods);
            let c = read_valu_src_f16(ctx, inst, 2, mods);
            let mn_ab = ctx
                .b
                .glsl(f16_ty, GlslOp::NMin, &[a, b], InstFlags::NO_CONTRACTION);
            let mx_ab = ctx
                .b
                .glsl(f16_ty, GlslOp::NMax, &[a, b], InstFlags::NO_CONTRACTION);
            let mn = ctx
                .b
                .glsl(f16_ty, GlslOp::NMin, &[mx_ab, c], InstFlags::NO_CONTRACTION);
            let r = ctx
                .b
                .glsl(f16_ty, GlslOp::NMax, &[mn_ab, mn], InstFlags::NO_CONTRACTION);
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VFractF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let is_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(a));
            let fr = ctx
                .b
                .glsl(f16_ty, GlslOp::Fract, &[a], InstFlags::NO_CONTRACTION);
            let qnan = ctx.b.const_f16_bits(0x7E00);
            let r = ctx.b.select(is_inf, qnan, fr);
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VFloorF16
        | Opcode::VCeilF16
        | Opcode::VTruncF16
        | Opcode::VRndneF16
        | Opcode::VSqrtF16
        | Opcode::VRsqF16
        | Opcode::VExpF16
        | Opcode::VLogF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let gop = match inst.opcode {
                Opcode::VFloorF16 => GlslOp::Floor,
                Opcode::VCeilF16 => GlslOp::Ceil,
                Opcode::VTruncF16 => GlslOp::Trunc,
                Opcode::VRndneF16 => GlslOp::RoundEven,
                Opcode::VSqrtF16 => GlslOp::Sqrt,
                Opcode::VRsqF16 => GlslOp::InverseSqrt,
                Opcode::VExpF16 => GlslOp::Exp2,
                _ => GlslOp::Log2,
            };
            let r = ctx.b.glsl(f16_ty, gop, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VRcpF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let c1 = ctx.b.const_f16_bits(0x3C00);
            let r = ctx
                .b
                .emit_val(f16_ty, InstFlags::NO_CONTRACTION, Op::FDiv(c1, a));
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VSinF16 | Opcode::VCosF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let af = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FConvert(a));
            let tau = ctx.b.const_f32(std::f32::consts::TAU);
            let rad = ctx.b.fmul_no_contraction(af, tau);
            let gop = if inst.opcode == Opcode::VSinF16 {
                GlslOp::Sin
            } else {
                GlslOp::Cos
            };
            let rf = ctx.b.glsl(f32_ty, gop, &[rad], InstFlags::NO_CONTRACTION);
            let r = ctx
                .b
                .emit_val(f16_ty, InstFlags::NO_CONTRACTION, Op::FConvert(rf));
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VLdexpF16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let af = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FConvert(a));
            let e_u = read_valu_src_u16(ctx, inst, 1, mods, true);
            let e_i = ctx.b.bitcast(i32_ty, e_u);
            let rf = super::valu_ext::emit_ldexp_f32(ctx, af, e_i);
            let r = ctx
                .b
                .emit_val(f16_ty, InstFlags::NO_CONTRACTION, Op::FConvert(rf));
            write_valu_dst_f16(ctx, inst, r, mods);
        }
        Opcode::VPackB32F16 => {
            let c16 = ctx.b.const_u32(16);
            let c_ffff = ctx.b.const_u32(0xFFFF);
            let c_7fff = ctx.b.const_u32(0x7FFF);
            let c_8000 = ctx.b.const_u32(0x8000);
            let mut halves = [c16; 2];
            for (i, slot) in halves.iter_mut().enumerate() {
                let raw = ctx.read_op_u32_offset(inst.src[i], 0, true);
                let mut h = if ((mods.op_sel >> i) & 1) != 0 {
                    ctx.b.shift_right_logical(raw, c16)
                } else {
                    ctx.b.bitwise_and(raw, c_ffff)
                };
                if ((mods.abs >> i) & 1) != 0 {
                    h = ctx.b.bitwise_and(h, c_7fff);
                }
                if ((mods.neg >> i) & 1) != 0 {
                    h = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(h, c_8000));
                }
                *slot = h;
            }
            let hi = ctx.b.shift_left(halves[1], c16);
            let packed = ctx.b.bitwise_or(halves[0], hi);
            ctx.write_op_u32(inst.dst, packed);
        }

        // --- 16-bit scalar conversions ---
        Opcode::VCvtU16F16 | Opcode::VCvtI16F16 => {
            let a = read_valu_src_f16(ctx, inst, 0, mods);
            let af = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FConvert(a));
            let c0 = ctx.b.const_f32(0.0);
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(af));
            let safe = ctx.b.select(is_nan, c0, af);
            let res = if inst.opcode == Opcode::VCvtU16F16 {
                let cmax = ctx.b.const_f32(65535.0);
                let cl = ctx
                    .b
                    .glsl(f32_ty, GlslOp::FClamp, &[safe, c0, cmax], InstFlags::NONE);
                ctx.b.convert_f_to_u(u32_ty, cl)
            } else {
                let cmin = ctx.b.const_f32(-32768.0);
                let cmax = ctx.b.const_f32(32767.0);
                let cl = ctx
                    .b
                    .glsl(f32_ty, GlslOp::FClamp, &[safe, cmin, cmax], InstFlags::NONE);
                let si = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(cl));
                ctx.b.bitcast(u32_ty, si)
            };
            write_valu_dst_u16(ctx, inst, res, mods);
        }
        Opcode::VCvtF16U16 | Opcode::VCvtF16I16 => {
            let signed = inst.opcode == Opcode::VCvtF16I16;
            let val = read_valu_src_u16(ctx, inst, 0, mods, signed);
            let f = if signed {
                let vi = ctx.b.bitcast(i32_ty, val);
                ctx.b.emit_val(f16_ty, InstFlags::NONE, Op::ConvertSToF(vi))
            } else {
                ctx.b.convert_u_to_f(f16_ty, val)
            };
            write_valu_dst_f16(ctx, inst, f, mods);
        }

        // --- Scalar 16-bit integer ALU ---
        Opcode::VAddNcU16
        | Opcode::VSubNcU16
        | Opcode::VMulLoU16
        | Opcode::VMinU16
        | Opcode::VMaxU16 => {
            let a = read_valu_src_u16(ctx, inst, 0, mods, false);
            let b = read_valu_src_u16(ctx, inst, 1, mods, false);
            let r = match inst.opcode {
                Opcode::VAddNcU16 => {
                    let s = ctx.b.iadd(a, b);
                    if mods.clamp {
                        let cmax = ctx.b.const_u32(0xFFFF);
                        ctx.b.glsl(u32_ty, GlslOp::UMin, &[s, cmax], InstFlags::NONE)
                    } else {
                        s
                    }
                }
                Opcode::VSubNcU16 => {
                    let d = ctx.b.isub(a, b);
                    if mods.clamp {
                        let under = ctx.b.uless_than(a, b);
                        let c0 = ctx.b.const_u32(0);
                        ctx.b.select(under, c0, d)
                    } else {
                        d
                    }
                }
                Opcode::VMulLoU16 => ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a, b)),
                Opcode::VMinU16 => ctx.b.glsl(u32_ty, GlslOp::UMin, &[a, b], InstFlags::NONE),
                _ => ctx.b.glsl(u32_ty, GlslOp::UMax, &[a, b], InstFlags::NONE),
            };
            write_valu_dst_u16(ctx, inst, r, mods);
        }
        Opcode::VMinI16 | Opcode::VMaxI16 => {
            let a_u = read_valu_src_u16(ctx, inst, 0, mods, true);
            let b_u = read_valu_src_u16(ctx, inst, 1, mods, true);
            let a = ctx.b.bitcast(i32_ty, a_u);
            let b = ctx.b.bitcast(i32_ty, b_u);
            let gop = if inst.opcode == Opcode::VMinI16 {
                GlslOp::SMin
            } else {
                GlslOp::SMax
            };
            let ri = ctx.b.glsl(i32_ty, gop, &[a, b], InstFlags::NONE);
            let r = ctx.b.bitcast(u32_ty, ri);
            write_valu_dst_u16(ctx, inst, r, mods);
        }
        Opcode::VLshlrevB16 | Opcode::VLshrrevB16 | Opcode::VAshrrevI16 => {
            let raw_sh = read_valu_src_u16(ctx, inst, 0, mods, false);
            let c15 = ctx.b.const_u32(15);
            let sh = ctx.b.bitwise_and(raw_sh, c15);
            let r = match inst.opcode {
                Opcode::VLshlrevB16 => {
                    let v = read_valu_src_u16(ctx, inst, 1, mods, false);
                    ctx.b.shift_left(v, sh)
                }
                Opcode::VLshrrevB16 => {
                    let v = read_valu_src_u16(ctx, inst, 1, mods, false);
                    ctx.b.shift_right_logical(v, sh)
                }
                _ => {
                    let v_u = read_valu_src_u16(ctx, inst, 1, mods, true);
                    let v = ctx.b.bitcast(i32_ty, v_u);
                    let ri = ctx
                        .b
                        .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(v, sh));
                    ctx.b.bitcast(u32_ty, ri)
                }
            };
            write_valu_dst_u16(ctx, inst, r, mods);
        }
        Opcode::VMadU32U16 | Opcode::VMadI32I16 => {
            let signed = inst.opcode == Opcode::VMadI32I16;
            let a = read_valu_src_u16(ctx, inst, 0, mods, signed);
            let b = read_valu_src_u16(ctx, inst, 1, mods, signed);
            let mut c = ctx.read_op_u32(inst.src[2]);
            if (mods.op_sel & 0x4) != 0 {
                let c16 = ctx.b.const_u32(16);
                c = ctx.b.shift_right_logical(c, c16);
            }
            let prod = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a, b));
            let mut r = ctx.b.iadd(prod, c);
            if mods.clamp {
                if signed {
                    let x1 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(r, prod));
                    let x2 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(r, c));
                    let both = ctx.b.bitwise_and(x1, x2);
                    let both_i = ctx.b.bitcast(i32_ty, both);
                    let c_i = ctx.b.bitcast(i32_ty, c);
                    let c0_i = ctx.b.const_i32(0);
                    let ov = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(both_i, c0_i));
                    let neg = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(c_i, c0_i));
                    let sat_min = ctx.b.const_u32(0x8000_0000);
                    let sat_max = ctx.b.const_u32(0x7FFF_FFFF);
                    let sat = ctx.b.select(neg, sat_min, sat_max);
                    r = ctx.b.select(ov, sat, r);
                } else {
                    let ov = ctx.b.uless_than(r, prod);
                    let sat = ctx.b.const_u32(u32::MAX);
                    r = ctx.b.select(ov, sat, r);
                }
            }
            if (mods.op_sel & 0x8) != 0 {
                let c16 = ctx.b.const_u32(16);
                r = ctx.b.shift_left(r, c16);
            }
            ctx.write_op_u32(inst.dst, r);
        }
        _ => return Ok(false),
    }

    Ok(true)
}

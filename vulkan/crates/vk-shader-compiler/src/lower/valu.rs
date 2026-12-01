//! Vector ALU lowering (`VOP2`, `VOP1`, `VOPC`, `VOP3`, `VOP3B`, `VOP3P` float & cross-lane ops).

use vk_rdna_decode::{MachineInst, Opcode, Operand, OperandKind, SpecialReg, ValuMods};
use vk_spv_ir::{GlslOp, InstFlags, Op, ValueId, WaveSize};

use super::LowerCtx;
use super::valu_cmp::try_lower_vcmp;
use super::valu_helpers::{
    emit_fma_f32, emit_fmul_legacy_f32, read_valu_src_f32, read_valu_src_u32, write_valu_dst_f32,
    write_valu_dst_u32,
};
use super::valu_int::try_lower_valu_int;
use crate::error::CompileError;
use crate::wave::WaveOps;

/// Lowers any `VOP2`, `VOP1`, `VOPC`, `VOP3`, `VOP3B`, or `VOP3P` instruction.
pub fn lower_valu(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    ctx.dpp_write_en = None;
    let res = lower_valu_inner(ctx, inst);
    ctx.dpp_write_en = None;
    res
}

fn lower_valu_inner(ctx: &mut LowerCtx<'_>, inst: &MachineInst) -> Result<(), CompileError> {
    let mods = inst.valu_mods();
    if try_lower_vcmp(ctx, inst, mods)?.is_some() {
        return Ok(());
    }
    if try_lower_valu_int(ctx, inst)? {
        return Ok(());
    }
    if super::valu_f16::try_lower_valu_f16(ctx, inst, mods)? {
        return Ok(());
    }
    if super::valu_packed::try_lower_valu_packed(ctx, inst, mods)? {
        return Ok(());
    }
    if super::valu_f64::try_lower_valu_f64(ctx, inst, mods)? {
        return Ok(());
    }
    if super::valu_div::try_lower_valu_div(ctx, inst, mods)? {
        return Ok(());
    }
    if super::valu_ext::try_lower_valu_ext(ctx, inst, mods)? {
        return Ok(());
    }

    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let f16_ty = ctx.b.ty_f16();

    let read_s0_u32 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_u32(ctx, inst, 0) };
    let read_s1_u32 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_u32(ctx, inst, 1) };
    let read_s0_f32 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_f32(ctx, inst, 0, mods) };
    let read_s1_f32 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_f32(ctx, inst, 1, mods) };
    let read_s2_f32 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_f32(ctx, inst, 2, mods) };

    match inst.opcode {
        Opcode::VNop => Ok(()),

        // --- Moves & Conditional Select ---
        Opcode::VMovB32 => {
            let v = read_s0_u32(ctx);
            write_valu_dst_u32(ctx, inst, v);
            Ok(())
        }
        Opcode::VCndmaskB32 => {
            let s0 = read_s0_u32(ctx);
            let s1 = read_s1_u32(ctx);
            let mask_op = if !inst.src[2].is_none() {
                inst.src[2]
            } else {
                match ctx.key.program_wave {
                    WaveSize::Wave32 => Operand::special(SpecialReg::VccLo, 1),
                    WaveSize::Wave64 => Operand::special(SpecialReg::Vcc, 2),
                }
            };
            let mask = ctx.read_op_mask(mask_op);
            let pred = ctx.wave.exec_restore(&mut ctx.b, &mut ctx.wave_state, mask);
            let res = ctx.b.select(pred, s1, s0);
            write_valu_dst_u32(ctx, inst, res);
            Ok(())
        }

        // --- Cross-Lane VALU (`readfirstlane`, `readlane`, `writelane`) ---
        Opcode::VReadfirstlaneB32 => {
            let v = ctx.read_op_u32(inst.src[0]);
            let active = ctx.read_active();
            let res = ctx
                .wave
                .readfirstlane(&mut ctx.b, &mut ctx.wave_state, v, active);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::VReadlaneB32 => {
            let v = ctx.read_op_u32(inst.src[0]);
            let lane = ctx.read_op_u32(inst.src[1]);
            let res = ctx.wave.readlane(&mut ctx.b, &mut ctx.wave_state, v, lane);
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::VWritelaneB32 => {
            let val = ctx.read_op_u32(inst.src[0]);
            let raw_lane = ctx.read_op_u32(inst.src[1]);
            let c_mask = ctx.b.const_u32(ctx.key.program_wave.lanes() - 1);
            let target_lane = ctx.b.bitwise_and(raw_lane, c_mask);
            let own_lane = ctx.wave.lane_id(&mut ctx.b, &mut ctx.wave_state);
            let is_target = ctx.b.iequal(own_lane, target_lane);
            let old = ctx.read_op_u32(inst.dst);
            let res = ctx.b.select(is_target, val, old);
            if let OperandKind::Vgpr { reg, .. } = inst.dst.kind() {
                ctx.write_vgpr_raw(reg, res);
            } else {
                ctx.write_op_u32(inst.dst, res);
            }
            Ok(())
        }

        // --- Float32 Arithmetic (with NoContraction!) ---
        Opcode::VAddF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let r = ctx.b.fadd_no_contraction(a, b);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VSubF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let r = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(a, b));
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VSubrevF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let r = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(b, a));
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VMulF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let r = ctx.b.fmul_no_contraction(a, b);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VMulLegacyF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let r = emit_fmul_legacy_f32(ctx, a, b);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VFmaF32 | Opcode::VMadF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = read_s2_f32(ctx);
            let r = emit_fma_f32(ctx, a, b, c);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VFmacF32 | Opcode::VMacF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = ctx.read_f32_mod(inst.dst, ValuMods::default(), 2);
            let r = emit_fma_f32(ctx, a, b, c);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VMadLegacyF32 | Opcode::VFmaLegacyF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = read_s2_f32(ctx);
            let prod = emit_fmul_legacy_f32(ctx, a, b);
            let r = ctx.b.fadd_no_contraction(prod, c);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VMacLegacyF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = ctx.read_f32_mod(inst.dst, ValuMods::default(), 2);
            let prod = emit_fmul_legacy_f32(ctx, a, b);
            let r = ctx.b.fadd_no_contraction(prod, c);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VMadmkF32 | Opcode::VFmamkF32 | Opcode::VMadakF32 | Opcode::VFmaakF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = read_s2_f32(ctx);
            let r = emit_fma_f32(ctx, a, b, c);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VMinF32 | Opcode::VMaxF32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let gop = if inst.opcode == Opcode::VMinF32 {
                GlslOp::NMin
            } else {
                GlslOp::NMax
            };
            let r = ctx.b.glsl(f32_ty, gop, &[a, b], InstFlags::NO_CONTRACTION);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VMin3F32 | Opcode::VMax3F32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = read_s2_f32(ctx);
            let gop = if inst.opcode == Opcode::VMin3F32 {
                GlslOp::NMin
            } else {
                GlslOp::NMax
            };
            let t = ctx.b.glsl(f32_ty, gop, &[a, b], InstFlags::NO_CONTRACTION);
            let r = ctx.b.glsl(f32_ty, gop, &[t, c], InstFlags::NO_CONTRACTION);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VMed3F32 => {
            let a = read_s0_f32(ctx);
            let b = read_s1_f32(ctx);
            let c = read_s2_f32(ctx);
            let mn_ab = ctx
                .b
                .glsl(f32_ty, GlslOp::NMin, &[a, b], InstFlags::NO_CONTRACTION);
            let mx_ab = ctx
                .b
                .glsl(f32_ty, GlslOp::NMax, &[a, b], InstFlags::NO_CONTRACTION);
            let mn = ctx
                .b
                .glsl(f32_ty, GlslOp::NMin, &[mx_ab, c], InstFlags::NO_CONTRACTION);
            let r = ctx
                .b
                .glsl(f32_ty, GlslOp::NMax, &[mn_ab, mn], InstFlags::NO_CONTRACTION);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VRcpF32 | Opcode::VRcpIflagF32 => {
            let a = read_s0_f32(ctx);
            let c1 = ctx.b.const_f32(1.0);
            let r = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FDiv(c1, a));
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VRsqF32 => {
            let a = read_s0_f32(ctx);
            let r = ctx
                .b
                .glsl(f32_ty, GlslOp::InverseSqrt, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VSqrtF32 => {
            let a = read_s0_f32(ctx);
            let r = ctx
                .b
                .glsl(f32_ty, GlslOp::Sqrt, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VExpF32 => {
            let a = read_s0_f32(ctx);
            let r = ctx
                .b
                .glsl(f32_ty, GlslOp::Exp2, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VLogF32 => {
            // RDNA2 `v_log_f32`: `log2(±0.0) = -inf`, `log2(x < 0.0) = qNaN`, `log2(x > 0.0) = log2(x)`.
            // GLSL.std.450 `Log2(x)` is undefined for `x <= 0.0`, so clamp non-positive/NaN inputs
            // to `1.0` before calling `Log2` and select the exact IEEE/RDNA2 results afterward.
            let a = read_s0_f32(ctx);
            let bool_ty = ctx.b.ty_bool();
            let f0 = ctx.b.const_f32(0.0);
            let f1 = ctx.b.const_f32(1.0);
            let neg_inf = ctx.b.const_f32(f32::NEG_INFINITY);
            let qnan = ctx.b.const_f32(f32::from_bits(0x7FC0_0000));
            let is_zero = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(a, f0));
            let is_neg = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(a, f0));
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let non_pos = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_zero, is_neg));
            let invalid = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(non_pos, is_nan));
            let safe_a = ctx.b.select(invalid, f1, a);
            let log_val = ctx
                .b
                .glsl(f32_ty, GlslOp::Log2, &[safe_a], InstFlags::NO_CONTRACTION);
            let r0 = ctx.b.select(is_zero, neg_inf, log_val);
            let is_neg_or_nan = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_neg, is_nan));
            let r = ctx.b.select(is_neg_or_nan, qnan, r0);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VSinF32 | Opcode::VCosF32 => {
            let a = read_s0_f32(ctx);
            let tau = ctx.b.const_f32(std::f32::consts::TAU);
            let rad = ctx.b.fmul_no_contraction(a, tau);
            let gop = if inst.opcode == Opcode::VSinF32 {
                GlslOp::Sin
            } else {
                GlslOp::Cos
            };
            let r = ctx.b.glsl(f32_ty, gop, &[rad], InstFlags::NO_CONTRACTION);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VFloorF32
        | Opcode::VCeilF32
        | Opcode::VTruncF32
        | Opcode::VFractF32
        | Opcode::VRndneF32 => {
            let a = read_s0_f32(ctx);
            let gop = match inst.opcode {
                Opcode::VFloorF32 => GlslOp::Floor,
                Opcode::VCeilF32 => GlslOp::Ceil,
                Opcode::VTruncF32 => GlslOp::Trunc,
                Opcode::VFractF32 => GlslOp::Fract,
                _ => GlslOp::RoundEven,
            };
            let r = ctx.b.glsl(f32_ty, gop, &[a], InstFlags::NO_CONTRACTION);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }

        // --- Conversions (f32 / f16 / i32 / u32) ---
        Opcode::VCvtF32I32 => {
            let raw = read_s0_u32(ctx);
            let a = ctx.b.bitcast(i32_ty, raw);
            let r = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(a));
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VCvtF32U32 => {
            let a = read_s0_u32(ctx);
            let r = ctx.b.convert_u_to_f(f32_ty, a);
            write_valu_dst_f32(ctx, inst, r, mods);
            Ok(())
        }
        Opcode::VCvtI32F32 => {
            let a = read_s0_f32(ctx);
            let bool_ty = ctx.b.ty_bool();
            let f0 = ctx.b.const_f32(0.0);
            let f_max = ctx.b.const_f32(2_147_483_648.0); // 2^31 (exact in f32)
            let f_min = ctx.b.const_f32(-2_147_483_648.0); // -2^31 (exact in f32)
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let ge_max = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(a, f_max));
            let le_min = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThanEqual(a, f_min));
            let oob_hi = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_nan, ge_max));
            let oob = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(oob_hi, le_min));
            let safe = ctx.b.select(oob, f0, a);
            let raw = ctx
                .b
                .emit_val(i32_ty, InstFlags::NONE, Op::ConvertFToS(safe));
            let i_zero = ctx.b.const_i32(0);
            let i_max = ctx.b.const_i32(i32::MAX);
            let i_min = ctx.b.const_i32(i32::MIN);
            let r0 = ctx.b.select(le_min, i_min, raw);
            let r1 = ctx.b.select(ge_max, i_max, r0);
            let r = ctx.b.select(is_nan, i_zero, r1);
            ctx.write_op_i32(inst.dst, r);
            Ok(())
        }
        Opcode::VCvtU32F32 => {
            let a = read_s0_f32(ctx);
            let bool_ty = ctx.b.ty_bool();
            let f0 = ctx.b.const_f32(0.0);
            let f_max = ctx.b.const_f32(4_294_967_296.0); // 2^32 (exact in f32)
            let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
            let ge_max = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(a, f_max));
            let le_zero = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThanEqual(a, f0));
            let zero_case = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_nan, le_zero));
            let oob = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(zero_case, ge_max));
            let safe = ctx.b.select(oob, f0, a);
            let raw = ctx.b.convert_f_to_u(u32_ty, safe);
            let u_zero = ctx.b.const_u32(0);
            let u_max = ctx.b.const_u32(u32::MAX);
            let r0 = ctx.b.select(ge_max, u_max, raw);
            let r = ctx.b.select(zero_case, u_zero, r0);
            ctx.write_op_u32(inst.dst, r);
            Ok(())
        }
        Opcode::VCvtF16F32 => {
            let a = read_s0_f32(ctx);
            let mut h = ctx
                .b
                .emit_val(f16_ty, InstFlags::NO_CONTRACTION, Op::FConvert(a));
            if mods.clamp {
                let bool_ty = ctx.b.ty_bool();
                let c0 = ctx.b.const_f16_bits(0x0000);
                let c1 = ctx.b.const_f16_bits(0x3C00);
                let is_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(h));
                let safe = ctx.b.select(is_nan, c0, h);
                h = ctx
                    .b
                    .glsl(f16_ty, GlslOp::NClamp, &[safe, c0, c1], InstFlags::NO_CONTRACTION);
            }
            let u16_ty = ctx.b.ty_u16();
            let h_u16 = ctx.b.bitcast(u16_ty, h);
            let h_u32 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(h_u16));
            let old = ctx.read_op_u32(inst.dst);
            let res = if (mods.op_sel & 0x8) != 0 {
                let c_ffff = ctx.b.const_u32(0xFFFF);
                let c16 = ctx.b.const_u32(16);
                let lo = ctx.b.bitwise_and(old, c_ffff);
                let hi = ctx.b.shift_left(h_u32, c16);
                ctx.b.bitwise_or(lo, hi)
            } else {
                let c_hi = ctx.b.const_u32(0xFFFF_0000);
                let hi = ctx.b.bitwise_and(old, c_hi);
                ctx.b.bitwise_or(hi, h_u32)
            };
            ctx.write_op_u32(inst.dst, res);
            Ok(())
        }
        Opcode::VCvtF32F16 => {
            let raw = ctx.read_op_u32_offset(inst.src[0], 0, true);
            let c16 = ctx.b.const_u32(16);
            let c_ffff = ctx.b.const_u32(0xFFFF);
            let half = if (mods.op_sel & 1) != 0 {
                ctx.b.shift_right_logical(raw, c16)
            } else {
                ctx.b.bitwise_and(raw, c_ffff)
            };
            let u16_ty = ctx.b.ty_u16();
            let h_u16 = ctx.b.emit_val(u16_ty, InstFlags::NONE, Op::UConvert(half));
            let mut h_f16 = ctx.b.bitcast(f16_ty, h_u16);
            if (mods.abs & 1) != 0 {
                h_f16 = ctx.b.glsl(f16_ty, GlslOp::FAbs, &[h_f16], InstFlags::NONE);
            }
            if (mods.neg & 1) != 0 {
                h_f16 = ctx.b.emit_val(f16_ty, InstFlags::NONE, Op::FNegate(h_f16));
            }
            let r = ctx
                .b
                .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FConvert(h_f16));
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }
        Opcode::VCvtPkrtzF16F32 => {
            let mut a = read_s0_f32(ctx);
            let mut b = read_s1_f32(ctx);
            if mods.clamp {
                let bool_ty = ctx.b.ty_bool();
                let f0 = ctx.b.const_f32(0.0);
                let f1 = ctx.b.const_f32(1.0);
                let na = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(a));
                let sa = ctx.b.select(na, f0, a);
                a = ctx
                    .b
                    .glsl(f32_ty, GlslOp::NClamp, &[sa, f0, f1], InstFlags::NO_CONTRACTION);
                let nb = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(b));
                let sb = ctx.b.select(nb, f0, b);
                b = ctx
                    .b
                    .glsl(f32_ty, GlslOp::NClamp, &[sb, f0, f1], InstFlags::NO_CONTRACTION);
            }
            let lo = super::mem_format_tables::f16_bits(ctx, a, true);
            let hi = super::mem_format_tables::f16_bits(ctx, b, true);
            let c16 = ctx.b.const_u32(16);
            let hi_sh = ctx.b.shift_left(hi, c16);
            let packed = ctx.b.bitwise_or(lo, hi_sh);
            ctx.write_op_u32(inst.dst, packed);
            Ok(())
        }
        Opcode::VCvtF32Ubyte0
        | Opcode::VCvtF32Ubyte1
        | Opcode::VCvtF32Ubyte2
        | Opcode::VCvtF32Ubyte3 => {
            let shift = match inst.opcode {
                Opcode::VCvtF32Ubyte0 => 0,
                Opcode::VCvtF32Ubyte1 => 8,
                Opcode::VCvtF32Ubyte2 => 16,
                _ => 24,
            };
            let raw = read_s0_u32(ctx);
            let c_sh = ctx.b.const_u32(shift);
            let c_ff = ctx.b.const_u32(0xFF);
            let shifted = ctx.b.shift_right_logical(raw, c_sh);
            let byte = ctx.b.bitwise_and(shifted, c_ff);
            let r = ctx.b.convert_u_to_f(f32_ty, byte);
            ctx.write_f32_mod(inst.dst, r, mods);
            Ok(())
        }

        _ => Err(CompileError::UnsupportedOpcode {
            pc: inst.pc,
            encoding: inst.encoding,
            opcode: inst.opcode,
        }),
    }
}

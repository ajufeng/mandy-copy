//! Extended 32/64-bit VALU lowering: bitfield mask, `v_xnor_b32`, `v_ffbh_i32`, `v_swap_b32`,
//! `v_mul_hi_*`, `v_mad_u64_u32`/`v_mad_i64_i32`, `v_xad_u32`, `v_sad_u8`/`v_msad_u8`,
//! `v_lerp_u8`, `v_cvt_off_f32_i4`, `v_div_fixup_f32`, `v_permlane16_b32`/`v_permlanex16_b32`,
//! and relative VGPR indexing (`v_movrel*` / `v_swaprel_b32`).

use vk_rdna_decode::{MachineInst, Opcode, OperandKind, ValuMods};
use vk_spv_ir::{GlslOp, InstFlags, MemoryAccess, Op, StorageClass, ValueId};

use super::LowerCtx;
use super::scalar_ops::{iadd_carry_ty, smul_hi_i32, umul_full_u32};
use super::valu_helpers::{default_vcc_op, read_valu_src_f32, read_valu_src_u32, write_valu_dst_u32};
use crate::error::CompileError;
use crate::wave::{WaveOps, extract_lane_bit};

/// Lowers extended M3 VALU opcodes. Returns `Ok(true)` if handled.
pub(crate) fn try_lower_valu_ext(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mods: ValuMods,
) -> Result<bool, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();

    match inst.opcode {
        Opcode::VClrexcp | Opcode::VPipeflush => {}

        Opcode::VBfmB32 => {
            let s0 = read_valu_src_u32(ctx, inst, 0);
            let s1 = read_valu_src_u32(ctx, inst, 1);
            let c1 = ctx.b.const_u32(1);
            let c31 = ctx.b.const_u32(31);
            let width = ctx.b.bitwise_and(s0, c31);
            let offset = ctx.b.bitwise_and(s1, c31);
            let pow = ctx.b.shift_left(c1, width);
            let mask = ctx.b.isub(pow, c1);
            let res = ctx.b.shift_left(mask, offset);
            write_valu_dst_u32(ctx, inst, res);
        }
        Opcode::VXnorB32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            let x = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b));
            let r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(x));
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VFfbhI32 => {
            let raw = read_valu_src_u32(ctx, inst, 0);
            let a = ctx.b.bitcast(i32_ty, raw);
            let msb = ctx.b.glsl(i32_ty, GlslOp::FindSMsb, &[a], InstFlags::NONE);
            let c31 = ctx.b.const_i32(31);
            let cm1 = ctx.b.const_i32(-1);
            let is_m1 = ctx.b.iequal(msb, cm1);
            let diff = ctx.b.isub(c31, msb);
            let r = ctx.b.select(is_m1, cm1, diff);
            ctx.write_op_i32(inst.dst, r);
        }
        Opcode::VSwapB32 => {
            let a = ctx.read_op_u32(inst.dst);
            let b = ctx.read_op_u32(inst.src[0]);
            ctx.write_op_u32(inst.dst, b);
            ctx.write_op_u32(inst.src[0], a);
        }
        Opcode::VMulHiU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            let (_, hi) = umul_full_u32(ctx, a, b);
            ctx.write_op_u32(inst.dst, hi);
        }
        Opcode::VMulHiI32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            let hi = smul_hi_i32(ctx, a, b);
            ctx.write_op_u32(inst.dst, hi);
        }
        Opcode::VMulHiU32U24 | Opcode::VMulHiI32I24 => {
            let s0 = read_valu_src_u32(ctx, inst, 0);
            let s1 = read_valu_src_u32(ctx, inst, 1);
            let hi = if inst.opcode == Opcode::VMulHiU32U24 {
                let mask24 = ctx.b.const_u32(0x00FF_FFFF);
                let a = ctx.b.bitwise_and(s0, mask24);
                let b = ctx.b.bitwise_and(s1, mask24);
                let (_, h) = umul_full_u32(ctx, a, b);
                h
            } else {
                let c0 = ctx.b.const_u32(0);
                let c24 = ctx.b.const_u32(24);
                let s0_i = ctx.b.bitcast(i32_ty, s0);
                let s1_i = ctx.b.bitcast(i32_ty, s1);
                let a_i = ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: s0_i,
                        offset: c0,
                        count: c24,
                    },
                );
                let b_i = ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: s1_i,
                        offset: c0,
                        count: c24,
                    },
                );
                let a = ctx.b.bitcast(u32_ty, a_i);
                let b = ctx.b.bitcast(u32_ty, b_i);
                smul_hi_i32(ctx, a, b)
            };
            write_valu_dst_u32(ctx, inst, hi);
        }
        Opcode::VMadU64U32 | Opcode::VMadI64I32 => {
            let signed = inst.opcode == Opcode::VMadI64I32;
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            let (c_lo, c_hi) = ctx.read_op_pair(inst.src[2]);
            let (p_lo, p_hi) = if signed {
                let (ulo, _) = umul_full_u32(ctx, a, b);
                (ulo, smul_hi_i32(ctx, a, b))
            } else {
                umul_full_u32(ctx, a, b)
            };
            let pair_ty = iadd_carry_ty(ctx);
            let s_lo = ctx
                .b
                .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(p_lo, c_lo));
            let r_lo = ctx.b.composite_extract(u32_ty, s_lo, &[0]);
            let cy0 = ctx.b.composite_extract(u32_ty, s_lo, &[1]);
            let s_h1 = ctx
                .b
                .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(p_hi, c_hi));
            let h1 = ctx.b.composite_extract(u32_ty, s_h1, &[0]);
            let cy1 = ctx.b.composite_extract(u32_ty, s_h1, &[1]);
            let s_h2 = ctx
                .b
                .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(h1, cy0));
            let r_hi = ctx.b.composite_extract(u32_ty, s_h2, &[0]);
            let cy2 = ctx.b.composite_extract(u32_ty, s_h2, &[1]);

            ctx.write_op_u32_offset(inst.dst, 0, r_lo);
            ctx.write_op_u32_offset(inst.dst, 1, r_hi);

            let c0 = ctx.b.const_u32(0);
            let bit64 = if signed {
                let c31 = ctx.b.const_u32(31);
                let sp = ctx.b.shift_right_logical(p_hi, c31);
                let sc = ctx.b.shift_right_logical(c_hi, c31);
                let sr = ctx.b.shift_right_logical(r_hi, c31);
                let same = ctx.b.iequal(sp, sc);
                ctx.b.select(same, sp, sr)
            } else {
                ctx.b.bitwise_or(cy1, cy2)
            };
            let flag_bool = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bit64, c0));
            let active = ctx.read_active();
            let flag_mask =
                ctx.wave
                    .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, flag_bool, active);
            let carry_dst = if !inst.dst2.is_none() {
                inst.dst2
            } else {
                default_vcc_op(ctx.key.program_wave)
            };
            ctx.write_op_mask(carry_dst, flag_mask);
        }
        Opcode::VXadU32 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            let c = ctx.read_op_u32(inst.src[2]);
            let x = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b));
            let r = ctx.b.iadd(x, c);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VSadU8 | Opcode::VMsadU8 => {
            let a = read_valu_src_u32(ctx, inst, 0);
            let b = read_valu_src_u32(ctx, inst, 1);
            let mut acc = ctx.read_op_u32(inst.src[2]);
            let c0 = ctx.b.const_u32(0);
            let c8 = ctx.b.const_u32(8);
            for lane in 0..4u32 {
                let off = ctx.b.const_u32(lane * 8);
                let ba = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldUExtract {
                        base: a,
                        offset: off,
                        count: c8,
                    },
                );
                let bb = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldUExtract {
                        base: b,
                        offset: off,
                        count: c8,
                    },
                );
                let mx = ctx.b.glsl(u32_ty, GlslOp::UMax, &[ba, bb], InstFlags::NONE);
                let mn = ctx.b.glsl(u32_ty, GlslOp::UMin, &[ba, bb], InstFlags::NONE);
                let mut diff = ctx.b.isub(mx, mn);
                if inst.opcode == Opcode::VMsadU8 {
                    let nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bb, c0));
                    diff = ctx.b.select(nz, diff, c0);
                }
                acc = ctx.b.iadd(acc, diff);
            }
            ctx.write_op_u32(inst.dst, acc);
        }
        Opcode::VLerpU8 => {
            let x = read_valu_src_u32(ctx, inst, 0);
            let y = read_valu_src_u32(ctx, inst, 1);
            let z = ctx.read_op_u32(inst.src[2]);
            let c1 = ctx.b.const_u32(1);
            let c_fe = ctx.b.const_u32(0xFEFE_FEFE);
            let c_01 = ctx.b.const_u32(0x0101_0101);
            let diff = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(x, y));
            let shared = ctx.b.bitwise_and(x, y);
            let even = ctx.b.bitwise_and(diff, c_fe);
            let half = ctx.b.shift_right_logical(even, c1);
            let rbits = ctx.b.bitwise_and(diff, z);
            let rounding = ctx.b.bitwise_and(rbits, c_01);
            let avg = ctx.b.iadd(shared, half);
            let r = ctx.b.iadd(avg, rounding);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VCvtOffF32I4 => {
            let raw = read_valu_src_u32(ctx, inst, 0);
            let raw_i = ctx.b.bitcast(i32_ty, raw);
            let c0 = ctx.b.const_u32(0);
            let c4 = ctx.b.const_u32(4);
            let i4 = ctx.b.emit_val(
                i32_ty,
                InstFlags::NONE,
                Op::BitFieldSExtract {
                    base: raw_i,
                    offset: c0,
                    count: c4,
                },
            );
            let fi = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(i4));
            let c_scale = ctx.b.const_f32(0.0625);
            let r = ctx.b.fmul_no_contraction(fi, c_scale);
            ctx.write_f32_mod(inst.dst, r, mods);
        }
        Opcode::VDivFixupF32 => {
            lower_div_fixup_f32(ctx, inst, mods);
        }
        Opcode::VCubeidF32 | Opcode::VCubescF32 | Opcode::VCubetcF32 | Opcode::VCubemaF32 => {
            lower_cube_f32(ctx, inst, mods);
        }
        Opcode::VLdexpF32 => {
            let x = read_valu_src_f32(ctx, inst, 0, mods);
            let e_raw = read_valu_src_u32(ctx, inst, 1);
            let e = ctx.b.bitcast(i32_ty, e_raw);
            let r = emit_ldexp_f32(ctx, x, e);
            ctx.write_f32_mod(inst.dst, r, mods);
        }
        Opcode::VPermlane16B32 | Opcode::VPermlanex16B32 => {
            lower_permlane16(ctx, inst, mods);
        }
        Opcode::VMovrelsB32
        | Opcode::VMovreldB32
        | Opcode::VMovrelsdB32
        | Opcode::VMovrelsd2B32
        | Opcode::VSwaprelB32 => {
            lower_relative_vgpr(ctx, inst);
        }
        _ => return Ok(false),
    }

    Ok(true)
}

fn lower_cube_f32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let x = read_valu_src_f32(ctx, inst, 0, mods);
    let y = read_valu_src_f32(ctx, inst, 1, mods);
    let z = read_valu_src_f32(ctx, inst, 2, mods);

    let ax = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[x], InstFlags::NONE);
    let ay = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[y], InstFlags::NONE);
    let az = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[z], InstFlags::NONE);

    // Major-axis priority: |z| >= |x| && |z| >= |y| -> Z; else |y| >= |x| -> Y; else X.
    let zx = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(az, ax));
    let zy = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(az, ay));
    let zmaj = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(zx, zy));
    let yx = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, ax));
    let not_z = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(zmaj));
    let ymaj = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(not_z, yx));

    let f0 = ctx.b.const_f32(0.0);
    let pick = |ctx: &mut LowerCtx<'_>, zv: ValueId, yv: ValueId, xv: ValueId| -> ValueId {
        let xy = ctx.b.select(ymaj, yv, xv);
        ctx.b.select(zmaj, zv, xy)
    };

    let r = match inst.opcode {
        Opcode::VCubemaF32 => {
            // Major axis * 2.0 (signed), returning +0.0 whenever the selected major axis is +/-0.0.
            let m = pick(ctx, z, y, x);
            let is_z = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(m, f0));
            let f2 = ctx.b.const_f32(2.0);
            let m2 = ctx.b.fmul_no_contraction(m, f2);
            ctx.b.select(is_z, f0, m2)
        }
        Opcode::VCubeidF32 => {
            let xn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(x, f0));
            let yn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(y, f0));
            let zn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(z, f0));
            let c0 = ctx.b.const_f32(0.0);
            let c1 = ctx.b.const_f32(1.0);
            let c2 = ctx.b.const_f32(2.0);
            let c3 = ctx.b.const_f32(3.0);
            let c4 = ctx.b.const_f32(4.0);
            let c5 = ctx.b.const_f32(5.0);
            let zv = ctx.b.select(zn, c5, c4);
            let yv = ctx.b.select(yn, c3, c2);
            let xv = ctx.b.select(xn, c1, c0);
            pick(ctx, zv, yv, xv)
        }
        Opcode::VCubescF32 => {
            let xn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(x, f0));
            let zn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(z, f0));
            let neg_x = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FNegate(x));
            let neg_z = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FNegate(z));
            let zv = ctx.b.select(zn, neg_x, x);
            let xv = ctx.b.select(xn, z, neg_z);
            pick(ctx, zv, x, xv)
        }
        _ => {
            // VCubetcF32: +Z/-Z -> -y, +Y -> +z, -Y -> -z, +X/-X -> -y
            let yn = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(y, f0));
            let neg_y = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FNegate(y));
            let neg_z = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FNegate(z));
            let yv = ctx.b.select(yn, neg_z, z);
            pick(ctx, neg_y, yv, neg_y)
        }
    };
    ctx.write_f32_mod(inst.dst, r, mods);
}

/// Exact single-rounded IEEE-754 `ldexp(x, e)` (`x * 2^e`) using three exact normal power-of-2
/// `FMul` steps (`e = e1 + e2 + e3`, each in `[-100, +100]`, applied `e3` -> `e2` -> `e1`).
/// Preserves `±0.0`, `±Inf`, `NaN`, subnormals, and extreme `i32` exponents with zero UB.
pub(crate) fn emit_ldexp_f32(ctx: &mut LowerCtx<'_>, x: ValueId, e_i32: ValueId) -> ValueId {
    let i32_ty = ctx.b.ty_i32();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let c_min = ctx.b.const_i32(-278);
    let c_max = ctx.b.const_i32(278);
    let c_n100 = ctx.b.const_i32(-100);
    let c_p100 = ctx.b.const_i32(100);
    let c_bias = ctx.b.const_i32(127);
    let c23 = ctx.b.const_u32(23);

    let e_cl = ctx
        .b
        .glsl(i32_ty, GlslOp::SClamp, &[e_i32, c_min, c_max], InstFlags::NONE);
    let e1 = ctx
        .b
        .glsl(i32_ty, GlslOp::SClamp, &[e_cl, c_n100, c_p100], InstFlags::NONE);
    let rem1 = ctx.b.isub(e_cl, e1);
    let e2 = ctx
        .b
        .glsl(i32_ty, GlslOp::SClamp, &[rem1, c_n100, c_p100], InstFlags::NONE);
    let e3 = ctx.b.isub(rem1, e2);

    let pow2 = |ctx: &mut LowerCtx<'_>, k: ValueId| -> ValueId {
        let biased = ctx.b.iadd(k, c_bias);
        let biased_u = ctx.b.bitcast(u32_ty, biased);
        let bits = ctx.b.shift_left(biased_u, c23);
        ctx.b.bitcast(f32_ty, bits)
    };
    let p3 = pow2(ctx, e3);
    let p2 = pow2(ctx, e2);
    let p1 = pow2(ctx, e1);

    let t1 = ctx.b.fmul_no_contraction(x, p3);
    let t2 = ctx.b.fmul_no_contraction(t1, p2);
    ctx.b.fmul_no_contraction(t2, p1)
}

fn lower_div_fixup_f32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let c_sign = ctx.b.const_u32(0x8000_0000);
    let c_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let c_min_norm = ctx.b.const_u32(0x0080_0000);
    let c_qnan = ctx.b.const_u32(0xFFC0_0000);
    let c23 = ctx.b.const_u32(23);
    let c151 = ctx.b.const_u32(151);

    let read_raw = |ctx: &mut LowerCtx<'_>, idx: usize| -> ValueId {
        let mut u = read_valu_src_u32(ctx, inst, idx);
        if ((mods.abs >> idx) & 1) != 0 {
            u = ctx.b.bitwise_and(u, c_abs);
        }
        if ((mods.neg >> idx) & 1) != 0 {
            u = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(u, c_sign));
        }
        u
    };

    let s0 = read_raw(ctx, 0);
    let s1 = read_raw(ctx, 1);
    let s2 = read_raw(ctx, 2);

    let sign_xor = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(s1, s2));
    let sign_out = ctx.b.bitwise_and(sign_xor, c_sign);
    let abs0 = ctx.b.bitwise_and(s0, c_abs);
    let abs1 = ctx.b.bitwise_and(s1, c_abs);
    let abs2 = ctx.b.bitwise_and(s2, c_abs);

    let nan0 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(abs0, c_inf));
    let nan1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(abs1, c_inf));
    let nan2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(abs2, c_inf));
    let inf1 = ctx.b.iequal(abs1, c_inf);
    let inf2 = ctx.b.iequal(abs2, c_inf);
    let zero1 = ctx.b.uless_than(abs1, c_min_norm);
    let zero2 = ctx.b.uless_than(abs2, c_min_norm);

    let e1 = ctx.b.shift_right_logical(abs1, c23);
    let e2 = ctx.b.shift_right_logical(abs2, c23);
    let e1_ge_e2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(e1, e2));
    let ediff = ctx.b.isub(e1, e2);
    let ediff_ge = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(ediff, c151));
    let exp_uf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(e1_ge_e2, ediff_ge));

    let signed_inf = ctx.b.bitwise_or(sign_out, c_inf);
    let signed_s0 = ctx.b.bitwise_or(sign_out, abs0);
    let both_zero = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(zero1, zero2));
    let both_inf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(inf1, inf2));
    let indet = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(both_zero, both_inf));
    let to_zero = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(zero2, inf1));
    let to_inf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(zero1, inf2));

    let mut r = ctx.b.select(nan0, signed_inf, signed_s0);
    r = ctx.b.select(exp_uf, sign_out, r);
    r = ctx.b.select(to_inf, signed_inf, r);
    r = ctx.b.select(to_zero, sign_out, r);
    r = ctx.b.select(indet, c_qnan, r);
    r = ctx.b.select(nan1, s1, r);
    r = ctx.b.select(nan2, s2, r);

    let rf = ctx.b.bitcast(f32_ty, r);
    ctx.write_f32_mod(inst.dst, rf, mods);
}

fn lower_permlane16(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let v = ctx.read_op_u32(inst.src[0]);
    let s1 = ctx.read_op_u32(inst.src[1]);
    let s2 = ctx.read_op_u32(inst.src[2]);
    let lane = ctx.wave.lane_id(&mut ctx.b, &mut ctx.wave_state);

    let c4 = ctx.b.const_u32(4);
    let c7 = ctx.b.const_u32(7);
    let c8 = ctx.b.const_u32(8);
    let c15 = ctx.b.const_u32(15);
    let c16 = ctx.b.const_u32(16);
    let c_half_mask = ctx.b.const_u32(0xFFFF_FFF0);

    let within = ctx.b.bitwise_and(lane, c15);
    let hi8 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(within, c8));
    let w7 = ctx.b.bitwise_and(within, c7);
    let sh = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(w7, c4));
    let nib1 = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: s1,
            offset: sh,
            count: c4,
        },
    );
    let nib2 = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: s2,
            offset: sh,
            count: c4,
        },
    );
    let nib = ctx.b.select(hi8, nib2, nib1);
    let half = ctx.b.bitwise_and(lane, c_half_mask);
    let row = if inst.opcode == Opcode::VPermlanex16B32 {
        ctx.b
            .emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(half, c16))
    } else {
        half
    };
    let src_lane = ctx.b.bitwise_or(row, nib);

    let fi = (mods.op_sel & 1) != 0;
    let bc = ((mods.op_sel >> 1) & 1) != 0;
    let active = ctx.read_active();
    let res = if fi {
        let all_on = ctx.b.const_bool(true);
        ctx.wave
            .bpermute(&mut ctx.b, &mut ctx.wave_state, v, src_lane, all_on)
    } else {
        let shuf = ctx
            .wave
            .bpermute(&mut ctx.b, &mut ctx.wave_state, v, src_lane, active);
        let exec_mask = ctx
            .wave
            .active_exec_mask(&mut ctx.b, &mut ctx.wave_state, active);
        let src_active = extract_lane_bit(&mut ctx.b, src_lane, exec_mask);
        let fallback = if bc {
            ctx.b.const_u32(0)
        } else {
            ctx.read_op_u32(inst.dst)
        };
        ctx.b.select(src_active, shuf, fallback)
    };
    ctx.write_op_u32(inst.dst, res);
}

fn ensure_vgpr_rel_arr(ctx: &mut LowerCtx<'_>) -> (ValueId, u32, u8) {
    if let Some(cached) = ctx.vgpr_rel_arr {
        return cached;
    }
    // Pre-allocate local vars ONLY for VGPRs actually referenced by stage prologue or instructions.
    let _ = ctx.read_vgpr(0);
    let mut max_used = ctx
        .vgpr_vars
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, slot)| slot.map(|_| i as u8))
        .unwrap_or(0);
    let mut has_rel_write = false;
    let mut has_rel_read = false;
    for inst in &ctx.program.insts {
        match inst.opcode {
            Opcode::VMovreldB32 => has_rel_write = true,
            Opcode::VMovrelsB32 => has_rel_read = true,
            Opcode::VMovrelsdB32 | Opcode::VMovrelsd2B32 | Opcode::VSwaprelB32 => {
                has_rel_write = true;
                has_rel_read = true;
            }
            _ => {}
        }
        for op in [inst.dst, inst.dst2, inst.src[0], inst.src[1], inst.src[2], inst.src[3]] {
            match op.kind() {
                OperandKind::Vgpr { reg, dwords } => {
                    for off in 0..dwords.max(1) {
                        let r = reg.wrapping_add(off);
                        max_used = max_used.max(r);
                        let _ = ctx.read_vgpr(r);
                    }
                }
                OperandKind::NsaSlice { .. } => {
                    if let Some(regs) = ctx.program.nsa_slice(op) {
                        let regs_copy: Vec<u8> = regs.to_vec();
                        for r in regs_copy {
                            max_used = max_used.max(r);
                            let _ = ctx.read_vgpr(r);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    // Keep 256-entry storage when both relative reads and writes exist; else bound to `max_used + 1`.
    let arr_len = if has_rel_write && has_rel_read {
        256u32
    } else {
        (u32::from(max_used) + 1).clamp(1, 256)
    };
    let u32_ty = ctx.b.ty_u32();
    let c_len = ctx.b.const_u32(arr_len);
    let arr_ty = ctx.b.ty_array(u32_ty, c_len, None);
    let zero_arr = ctx.b.const_null(arr_ty);
    let cur_func = ctx.b.current_func();
    let (_, arr) = ctx.b.module_mut().add_local_var(
        cur_func,
        arr_ty,
        Some("vgpr_rel_arr".to_string()),
        Some(zero_arr),
    );
    let entry = (arr, arr_len, max_used);
    ctx.vgpr_rel_arr = Some(entry);
    entry
}

fn sync_vgprs_to_rel_arr(
    ctx: &mut LowerCtx<'_>,
    arr: ValueId,
    min_reg: u8,
    max_reg: u8,
    include_v0: bool,
) {
    let u32_ty = ctx.b.ty_u32();
    let fn_ptr_ty = ctx.b.ty_ptr(StorageClass::Function, u32_ty);
    if include_v0 && min_reg > 0 && ctx.vgpr_vars[0].is_some() {
        let val = ctx.read_vgpr(0);
        let c0 = ctx.b.const_u32(0);
        let p = ctx.b.access_chain(fn_ptr_ty, arr, &[c0], InstFlags::NONE);
        ctx.b.store(p, val, MemoryAccess::NONE);
    }
    for r in usize::from(min_reg)..=usize::from(max_reg) {
        if ctx.vgpr_vars[r].is_some() {
            let val = ctx.read_vgpr(r as u8);
            let cr = ctx.b.const_u32(r as u32);
            let p = ctx.b.access_chain(fn_ptr_ty, arr, &[cr], InstFlags::NONE);
            ctx.b.store(p, val, MemoryAccess::NONE);
        }
    }
}

fn sync_rel_arr_to_vgprs(ctx: &mut LowerCtx<'_>, arr: ValueId, min_reg: u8, max_reg: u8) {
    let u32_ty = ctx.b.ty_u32();
    let fn_ptr_ty = ctx.b.ty_ptr(StorageClass::Function, u32_ty);
    for r in usize::from(min_reg)..=usize::from(max_reg) {
        if ctx.vgpr_vars[r].is_some() {
            let cr = ctx.b.const_u32(r as u32);
            let p = ctx.b.access_chain(fn_ptr_ty, arr, &[cr], InstFlags::NONE);
            let val = ctx.b.load(u32_ty, p, MemoryAccess::NONE, InstFlags::NONE);
            ctx.write_vgpr_raw(r as u8, val);
        }
    }
}

/// Computes bounded pointer into `vgpr_rel_arr[0..arr_len]` plus `(in_arr, in_hw_256)` predicates.
fn rel_vgpr_ptr(
    ctx: &mut LowerCtx<'_>,
    arr: ValueId,
    arr_len: u32,
    base_reg: u8,
    offset: ValueId,
) -> (ValueId, ValueId, ValueId) {
    let u32_ty = ctx.b.ty_u32();
    let fn_ptr_ty = ctx.b.ty_ptr(StorageClass::Function, u32_ty);
    let c0 = ctx.b.const_u32(0);
    // Overflow-proof bounds checks against both `arr_len` and architectural 256-VGPR limit.
    let max_off_arr = ctx.b.const_u32(arr_len.saturating_sub(u32::from(base_reg)));
    let max_off_hw = ctx.b.const_u32(256 - u32::from(base_reg));
    let c_base = ctx.b.const_u32(u32::from(base_reg));
    let in_arr = ctx.b.uless_than(offset, max_off_arr);
    let in_hw = ctx.b.uless_than(offset, max_off_hw);
    let idx = ctx.b.iadd(c_base, offset);
    let safe_idx = ctx.b.select(in_arr, idx, c0);
    let ptr = ctx
        .b
        .access_chain(fn_ptr_ty, arr, &[safe_idx], InstFlags::NONE);
    (ptr, in_arr, in_hw)
}

fn lower_relative_vgpr(ctx: &mut LowerCtx<'_>, inst: &MachineInst) {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let (arr, arr_len, max_used) = ensure_vgpr_rel_arr(ctx);

    let m0 = ctx.read_m0();
    let (m0_src, m0_dst) = if matches!(inst.opcode, Opcode::VMovrelsd2B32 | Opcode::VSwaprelB32) {
        let c_mask = ctx.b.const_u32(0x3FF);
        let c16 = ctx.b.const_u32(16);
        let lo = ctx.b.bitwise_and(m0, c_mask);
        let hi_sh = ctx.b.shift_right_logical(m0, c16);
        let hi = ctx.b.bitwise_and(hi_sh, c_mask);
        (lo, hi)
    } else {
        (m0, m0)
    };

    let d_reg = match inst.dst.kind() {
        OperandKind::Vgpr { reg, .. } => reg,
        _ => 0,
    };
    let s_reg = match inst.src[0].kind() {
        OperandKind::Vgpr { reg, .. } => reg,
        _ => 0,
    };

    if inst.opcode == Opcode::VSwaprelB32 {
        let min_r = d_reg.min(s_reg);
        sync_vgprs_to_rel_arr(ctx, arr, min_r, max_used, true);
        let (dp, d_ok, _) = rel_vgpr_ptr(ctx, arr, arr_len, d_reg, m0_dst);
        let (sp, s_ok, _) = rel_vgpr_ptr(ctx, arr, arr_len, s_reg, m0_src);
        let d_old = ctx.b.load(u32_ty, dp, MemoryAccess::NONE, InstFlags::NONE);
        let s_old = ctx.b.load(u32_ty, sp, MemoryAccess::NONE, InstFlags::NONE);
        let both_ok = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(d_ok, s_ok));
        let active = ctx.read_active();
        let do_wr = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, both_ok));
        let d_new = ctx.b.select(do_wr, s_old, d_old);
        let s_new = ctx.b.select(do_wr, d_old, s_old);
        ctx.b.store(dp, d_new, MemoryAccess::NONE);
        ctx.b.store(sp, s_new, MemoryAccess::NONE);
        sync_rel_arr_to_vgprs(ctx, arr, min_r, max_used);
        return;
    }

    let reads_rel = matches!(
        inst.opcode,
        Opcode::VMovrelsB32 | Opcode::VMovrelsdB32 | Opcode::VMovrelsd2B32
    );
    let writes_rel = matches!(
        inst.opcode,
        Opcode::VMovreldB32 | Opcode::VMovrelsdB32 | Opcode::VMovrelsd2B32
    );
    let sync_min = match (reads_rel, writes_rel) {
        (true, true) => s_reg.min(d_reg),
        (true, false) => s_reg,
        _ => d_reg,
    };
    sync_vgprs_to_rel_arr(ctx, arr, sync_min, max_used, reads_rel);

    let val = if reads_rel {
        // Per AMD RDNA2 ISA §3.6.1, an OOB (`>= 256`) relative VGPR read returns `v0` (`safe_idx = 0`),
        // while an unwritten in-range VGPR (`arr_len <= idx < 256`) reads as `0`.
        let (sp, in_arr, in_hw) = rel_vgpr_ptr(ctx, arr, arr_len, s_reg, m0_src);
        let loaded = ctx.b.load(u32_ty, sp, MemoryAccess::NONE, InstFlags::NONE);
        if arr_len < 256 {
            let not_in_arr = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(in_arr));
            let unwritten = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_hw, not_in_arr));
            let c0 = ctx.b.const_u32(0);
            ctx.b.select(unwritten, c0, loaded)
        } else {
            loaded
        }
    } else {
        ctx.read_op_u32(inst.src[0])
    };

    if writes_rel {
        let (dp, d_ok, _) = rel_vgpr_ptr(ctx, arr, arr_len, d_reg, m0_dst);
        let old = ctx.b.load(u32_ty, dp, MemoryAccess::NONE, InstFlags::NONE);
        let active = ctx.read_active();
        let do_wr = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(active, d_ok));
        let sel = ctx.b.select(do_wr, val, old);
        ctx.b.store(dp, sel, MemoryAccess::NONE);
        sync_rel_arr_to_vgprs(ctx, arr, d_reg, max_used);
    } else {
        ctx.write_op_u32(inst.dst, val);
    }
}

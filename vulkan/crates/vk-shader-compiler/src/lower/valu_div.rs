//! IEEE-754 division helpers (`v_div_scale_{f32,f64}`, `v_div_fmas_{f32,f64}`, `v_div_fixup_f64`).

use vk_rdna_decode::{MachineInst, Opcode, ValuMods};
use vk_spv_ir::{GlslOp, InstFlags, Op, ValueId};

use super::LowerCtx;
use super::valu_f64::{read_valu_src_f64, read_valu_src_f64_bits, write_valu_dst_f64};
use super::valu_helpers::{default_vcc_op, emit_fma_f32, read_valu_src_f32};
use crate::error::CompileError;
use crate::wave::WaveOps;

/// Lowers `v_div_scale_{f32,f64}`, `v_div_fmas_{f32,f64}`, and `v_div_fixup_f64`.
/// Returns `Ok(true)` if handled.
pub(crate) fn try_lower_valu_div(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    mods: ValuMods,
) -> Result<bool, CompileError> {
    match inst.opcode {
        Opcode::VDivScaleF32 => lower_div_scale_f32(ctx, inst, mods),
        Opcode::VDivScaleF64 => lower_div_scale_f64(ctx, inst, mods),
        Opcode::VDivFmasF32 => lower_div_fmas_f32(ctx, inst, mods),
        Opcode::VDivFmasF64 => lower_div_fmas_f64(ctx, inst, mods),
        Opcode::VDivFixupF64 => lower_div_fixup_f64(ctx, inst, mods),
        _ => return Ok(false),
    }
    Ok(true)
}

fn write_div_flag(ctx: &mut LowerCtx<'_>, inst: &MachineInst, flag: ValueId) {
    let active = ctx.read_active();
    let mask = ctx
        .wave
        .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, flag, active);
    let dst = if !inst.dst2.is_none() {
        inst.dst2
    } else {
        default_vcc_op(ctx.key.program_wave)
    };
    ctx.write_op_mask(dst, mask);
}

fn is_denorm_f32(ctx: &mut LowerCtx<'_>, v: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let bits = ctx.b.bitcast(u32_ty, v);
    let mask = ctx.b.const_u32(0x7FFF_FFFF);
    let mag = ctx.b.bitwise_and(bits, mask);
    let c0 = ctx.b.const_u32(0);
    let c_min = ctx.b.const_u32(0x0080_0000);
    let nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(mag, c0));
    let lt = ctx.b.uless_than(mag, c_min);
    ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(nz, lt))
}

fn exp_field_f32_i32(ctx: &mut LowerCtx<'_>, v: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bits = ctx.b.bitcast(u32_ty, v);
    let c23 = ctx.b.const_u32(23);
    let c8 = ctx.b.const_u32(8);
    let e = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: bits,
            offset: c23,
            count: c8,
        },
    );
    ctx.b.bitcast(i32_ty, e)
}

fn is_zero_f32(ctx: &mut LowerCtx<'_>, v: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let bits = ctx.b.bitcast(u32_ty, v);
    let mask = ctx.b.const_u32(0x7FFF_FFFF);
    let mag = ctx.b.bitwise_and(bits, mask);
    let c0 = ctx.b.const_u32(0);
    ctx.b.iequal(mag, c0)
}

fn lower_div_scale_f32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let s0 = read_valu_src_f32(ctx, inst, 0, mods);
    let s1 = read_valu_src_f32(ctx, inst, 1, mods);
    let s2 = read_valu_src_f32(ctx, inst, 2, mods);

    let c_one = ctx.b.const_f32(1.0);
    let up64 = ctx.b.const_f32(f32::from_bits(0x5F80_0000)); // 2^64
    let dn64 = ctx.b.const_f32(f32::from_bits(0x1F80_0000)); // 2^-64
    let qnan = ctx.b.const_f32(f32::from_bits(0x7FC0_0000));

    let s0_up = ctx.b.fmul_no_contraction(s0, up64);
    let s0_dn = ctx.b.fmul_no_contraction(s0, dn64);

    let z1 = is_zero_f32(ctx, s1);
    let z2 = is_zero_f32(ctx, s2);
    let b_zero = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(z2, z1));

    let e1 = exp_field_f32_i32(ctx, s1);
    let e2 = exp_field_f32_i32(ctx, s2);
    let gap = ctx.b.isub(e2, e1);
    let c96 = ctx.b.const_i32(96);
    let b_gap = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::SGreaterThanEqual(gap, c96));

    let b_den_s1 = is_denorm_f32(ctx, s1);

    let rcp_s1 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FDiv(c_one, s1));
    let quo_s2_s1 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FDiv(s2, s1));
    let den_rcp = is_denorm_f32(ctx, rcp_s1);
    let den_quo = is_denorm_f32(ctx, quo_s2_s1);
    let b_both_den = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(den_rcp, den_quo));

    let c23 = ctx.b.const_i32(23);
    let b_tiny_s2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::SLessThanEqual(e2, c23));

    let eq_s0_s1 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(s0, s1));
    let eq_s0_s2 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(s0, s2));
    let d_if_s1 = ctx.b.select(eq_s0_s1, s0_up, s0);
    let d_if_s2 = ctx.b.select(eq_s0_s2, s0_up, s0);
    let f_false = ctx.b.const_bool(false);
    let f_true = ctx.b.const_bool(true);

    // Reverse-priority select ladder matching the RDNA2 ISA pseudocode.
    let mut d = ctx.b.select(b_tiny_s2, s0_up, s0);
    let mut vcc = f_false;

    d = ctx.b.select(den_quo, d_if_s2, d);
    vcc = ctx.b.select(den_quo, f_true, vcc);

    d = ctx.b.select(den_rcp, s0_dn, d);
    vcc = ctx.b.select(den_rcp, f_false, vcc);

    d = ctx.b.select(b_both_den, d_if_s1, d);
    vcc = ctx.b.select(b_both_den, f_true, vcc);

    d = ctx.b.select(b_den_s1, s0_up, d);
    vcc = ctx.b.select(b_den_s1, f_false, vcc);

    d = ctx.b.select(b_gap, d_if_s1, d);
    vcc = ctx.b.select(b_gap, f_true, vcc);

    d = ctx.b.select(b_zero, qnan, d);
    vcc = ctx.b.select(b_zero, f_false, vcc);

    ctx.write_f32_mod(inst.dst, d, mods);
    write_div_flag(ctx, inst, vcc);
}

fn unpack_f64_words(ctx: &mut LowerCtx<'_>, v: ValueId) -> (ValueId, ValueId) {
    let u32_ty = ctx.b.ty_u32();
    let v2u_ty = ctx.b.ty_vec(u32_ty, 2);
    let pair = ctx
        .b
        .glsl(v2u_ty, GlslOp::UnpackDouble2x32, &[v], InstFlags::NONE);
    let lo = ctx.b.composite_extract(u32_ty, pair, &[0]);
    let hi = ctx.b.composite_extract(u32_ty, pair, &[1]);
    (lo, hi)
}

fn pack_f64_words(ctx: &mut LowerCtx<'_>, lo: ValueId, hi: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f64_ty = ctx.b.ty_f64();
    let v2u_ty = ctx.b.ty_vec(u32_ty, 2);
    let pair = ctx.b.composite_construct(v2u_ty, &[lo, hi]);
    ctx.b
        .glsl(f64_ty, GlslOp::PackDouble2x32, &[pair], InstFlags::NONE)
}

fn is_zero_f64(ctx: &mut LowerCtx<'_>, lo: ValueId, hi: ValueId) -> ValueId {
    let mask = ctx.b.const_u32(0x7FFF_FFFF);
    let mag_hi = ctx.b.bitwise_and(hi, mask);
    let orz = ctx.b.bitwise_or(mag_hi, lo);
    let c0 = ctx.b.const_u32(0);
    ctx.b.iequal(orz, c0)
}

fn is_denorm_f64(ctx: &mut LowerCtx<'_>, lo: ValueId, hi: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let mask = ctx.b.const_u32(0x7FFF_FFFF);
    let mag_hi = ctx.b.bitwise_and(hi, mask);
    let orz = ctx.b.bitwise_or(mag_hi, lo);
    let c0 = ctx.b.const_u32(0);
    let nz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(orz, c0));
    let emask = ctx.b.const_u32(0x7FF0_0000);
    let exp = ctx.b.bitwise_and(mag_hi, emask);
    let e0 = ctx.b.iequal(exp, c0);
    ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(nz, e0))
}

fn exp_field_f64_i32(ctx: &mut LowerCtx<'_>, hi: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let c20 = ctx.b.const_u32(20);
    let c11 = ctx.b.const_u32(11);
    let e = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: hi,
            offset: c20,
            count: c11,
        },
    );
    ctx.b.bitcast(i32_ty, e)
}

fn lower_div_scale_f64(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let f64_ty = ctx.b.ty_f64();
    let bool_ty = ctx.b.ty_bool();
    let s0 = read_valu_src_f64(ctx, inst.src[0], mods, 0);
    let s1 = read_valu_src_f64(ctx, inst.src[1], mods, 1);
    let s2 = read_valu_src_f64(ctx, inst.src[2], mods, 2);

    let (s1_lo, s1_hi) = unpack_f64_words(ctx, s1);
    let (s2_lo, s2_hi) = unpack_f64_words(ctx, s2);

    let c_one = ctx.b.const_f64_bits(1.0f64.to_bits());
    let up128 = ctx.b.const_f64_bits((2.0f64).powi(128).to_bits());
    let dn128 = ctx.b.const_f64_bits((2.0f64).powi(-128).to_bits());
    let qnan = ctx.b.const_f64_bits(0x7FF8_0000_0000_0000);

    let s0_up = ctx.b.fmul_no_contraction(s0, up128);
    let s0_dn = ctx.b.fmul_no_contraction(s0, dn128);

    let z1 = is_zero_f64(ctx, s1_lo, s1_hi);
    let z2 = is_zero_f64(ctx, s2_lo, s2_hi);
    let b_zero = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(z2, z1));

    let e1 = exp_field_f64_i32(ctx, s1_hi);
    let e2 = exp_field_f64_i32(ctx, s2_hi);
    let gap = ctx.b.isub(e2, e1);
    let c768 = ctx.b.const_i32(768);
    let b_gap = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::SGreaterThanEqual(gap, c768));

    let b_den_s1 = is_denorm_f64(ctx, s1_lo, s1_hi);

    let rcp_s1 = ctx
        .b
        .emit_val(f64_ty, InstFlags::NO_CONTRACTION, Op::FDiv(c_one, s1));
    let quo_s2_s1 = ctx
        .b
        .emit_val(f64_ty, InstFlags::NO_CONTRACTION, Op::FDiv(s2, s1));
    let (rcp_lo, rcp_hi) = unpack_f64_words(ctx, rcp_s1);
    let (quo_lo, quo_hi) = unpack_f64_words(ctx, quo_s2_s1);
    let den_rcp = is_denorm_f64(ctx, rcp_lo, rcp_hi);
    let den_quo = is_denorm_f64(ctx, quo_lo, quo_hi);
    let b_both_den = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(den_rcp, den_quo));

    let c53 = ctx.b.const_i32(53);
    let b_tiny_s2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::SLessThanEqual(e2, c53));

    let eq_s0_s1 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(s0, s1));
    let eq_s0_s2 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(s0, s2));
    let d_if_s1 = ctx.b.select(eq_s0_s1, s0_up, s0);
    let d_if_s2 = ctx.b.select(eq_s0_s2, s0_up, s0);
    let f_false = ctx.b.const_bool(false);
    let f_true = ctx.b.const_bool(true);

    let mut d = ctx.b.select(b_tiny_s2, s0_up, s0);
    let mut vcc = f_false;

    d = ctx.b.select(den_quo, d_if_s2, d);
    vcc = ctx.b.select(den_quo, f_true, vcc);

    d = ctx.b.select(den_rcp, s0_dn, d);
    vcc = ctx.b.select(den_rcp, f_false, vcc);

    d = ctx.b.select(b_both_den, d_if_s1, d);
    vcc = ctx.b.select(b_both_den, f_true, vcc);

    d = ctx.b.select(b_den_s1, s0_up, d);
    vcc = ctx.b.select(b_den_s1, f_false, vcc);

    d = ctx.b.select(b_gap, d_if_s1, d);
    vcc = ctx.b.select(b_gap, f_true, vcc);

    d = ctx.b.select(b_zero, qnan, d);
    vcc = ctx.b.select(b_zero, f_false, vcc);

    write_valu_dst_f64(ctx, inst.dst, d, mods);
    write_div_flag(ctx, inst, vcc);
}

fn read_vcc_lane_bool(ctx: &mut LowerCtx<'_>) -> ValueId {
    let vcc_op = default_vcc_op(ctx.key.program_wave);
    let vcc_mask = ctx.read_op_mask(vcc_op);
    ctx.wave
        .exec_restore(&mut ctx.b, &mut ctx.wave_state, vcc_mask)
}

fn lower_div_fmas_f32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let vcc_b = read_vcc_lane_bool(ctx);
    let x = read_valu_src_f32(ctx, inst, 0, mods);
    let y = read_valu_src_f32(ctx, inst, 1, mods);
    let z = read_valu_src_f32(ctx, inst, 2, mods);

    let ax = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[x], InstFlags::NONE);
    let ay = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[y], InstFlags::NONE);
    let az = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[z], InstFlags::NONE);
    let f_plain = emit_fma_f32(ctx, x, y, z);

    let c2 = ctx.b.const_f32(2.0);
    let c1 = ctx.b.const_f32(1.0);
    let p64 = ctx.b.const_f32(f32::from_bits(0x5F80_0000)); // 2^64
    let m64 = ctx.b.const_f32(f32::from_bits(0x1F80_0000)); // 2^-64
    let p32 = ctx.b.const_f32(f32::from_bits(0x4F80_0000)); // 2^32
    let m32 = ctx.b.const_f32(f32::from_bits(0x2F80_0000)); // 2^-32

    let scale_up = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(az, c2));
    let f_up = ctx.b.fmul_no_contraction(f_plain, p64);

    let gx64 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ax, p64));
    let gy1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, c1));
    let bx = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(gx64, gy1));
    let gy64 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, p64));
    let gx1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ax, c1));
    let by = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(gy64, gx1));
    let gx32 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ax, p32));
    let gy32 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, p32));
    let bxy = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(gx32, gy32));
    let b1 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(bx, by));
    let big = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(b1, bxy));

    let xm64 = ctx.b.fmul_no_contraction(x, m64);
    let ym64 = ctx.b.fmul_no_contraction(y, m64);
    let xm32 = ctx.b.fmul_no_contraction(x, m32);
    let ym32 = ctx.b.fmul_no_contraction(y, m32);
    let xs1 = ctx.b.select(by, x, xm32);
    let xs = ctx.b.select(bx, xm64, xs1);
    let ys1 = ctx.b.select(by, ym64, ym32);
    let ys = ctx.b.select(bx, y, ys1);

    let zu = ctx.b.bitcast(u32_ty, z);
    let c_mag = ctx.b.const_u32(0x7FFF_FFFF);
    let zmag = ctx.b.bitwise_and(zu, c_mag);
    let c0_u = ctx.b.const_u32(0);
    let znz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(zmag, c0_u));
    let c_thresh = ctx.b.const_u32(0x2080_0000);
    let zlt = ctx.b.uless_than(zmag, c_thresh);
    let ztiny = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(znz, zlt));
    let c_sgn = ctx.b.const_u32(0x8000_0000);
    let zsgn = ctx.b.bitwise_and(zu, c_sgn);
    let c_min_norm = ctx.b.const_u32(0x0080_0000);
    let zst_u = ctx.b.bitwise_or(zsgn, c_min_norm);
    let zst = ctx.b.bitcast(f32_ty, zst_u);
    let z_sc = ctx.b.fmul_no_contraction(z, m64);
    let zs = ctx.b.select(ztiny, zst, z_sc);

    let f_pre = emit_fma_f32(ctx, xs, ys, zs);
    let f_post = ctx.b.fmul_no_contraction(f_plain, m64);
    let f_dn = ctx.b.select(big, f_pre, f_post);
    let sc = ctx.b.select(scale_up, f_up, f_dn);
    let r = ctx.b.select(vcc_b, sc, f_plain);

    ctx.write_f32_mod(inst.dst, r, mods);
}

fn lower_div_fmas_f64(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let f64_ty = ctx.b.ty_f64();
    let bool_ty = ctx.b.ty_bool();
    let vcc_b = read_vcc_lane_bool(ctx);
    let x = read_valu_src_f64(ctx, inst.src[0], mods, 0);
    let y = read_valu_src_f64(ctx, inst.src[1], mods, 1);
    let z = read_valu_src_f64(ctx, inst.src[2], mods, 2);

    let ax = ctx.b.glsl(f64_ty, GlslOp::FAbs, &[x], InstFlags::NONE);
    let ay = ctx.b.glsl(f64_ty, GlslOp::FAbs, &[y], InstFlags::NONE);
    let az = ctx.b.glsl(f64_ty, GlslOp::FAbs, &[z], InstFlags::NONE);
    let f_plain = ctx
        .b
        .glsl(f64_ty, GlslOp::Fma, &[x, y, z], InstFlags::NO_CONTRACTION);

    let c2 = ctx.b.const_f64_bits(2.0f64.to_bits());
    let c1 = ctx.b.const_f64_bits(1.0f64.to_bits());
    let p128 = ctx.b.const_f64_bits((2.0f64).powi(128).to_bits());
    let m128 = ctx.b.const_f64_bits((2.0f64).powi(-128).to_bits());
    let p64 = ctx.b.const_f64_bits((2.0f64).powi(64).to_bits());
    let m64 = ctx.b.const_f64_bits((2.0f64).powi(-64).to_bits());

    let scale_up = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(az, c2));
    let f_up = ctx.b.fmul_no_contraction(f_plain, p128);

    let gx128 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ax, p128));
    let gy1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, c1));
    let bx = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(gx128, gy1));
    let gy128 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, p128));
    let gx1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ax, c1));
    let by = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(gy128, gx1));
    let gx64 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ax, p64));
    let gy64 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThanEqual(ay, p64));
    let bxy = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(gx64, gy64));
    let b1 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(bx, by));
    let big = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(b1, bxy));

    let xm128 = ctx.b.fmul_no_contraction(x, m128);
    let ym128 = ctx.b.fmul_no_contraction(y, m128);
    let xm64 = ctx.b.fmul_no_contraction(x, m64);
    let ym64 = ctx.b.fmul_no_contraction(y, m64);
    let xs1 = ctx.b.select(by, x, xm64);
    let xs = ctx.b.select(bx, xm128, xs1);
    let ys1 = ctx.b.select(by, ym128, ym64);
    let ys = ctx.b.select(bx, y, ys1);

    let (zlo, zhi) = unpack_f64_words(ctx, z);
    let c_mag = ctx.b.const_u32(0x7FFF_FFFF);
    let zmag_hi = ctx.b.bitwise_and(zhi, c_mag);
    let zmag_or = ctx.b.bitwise_or(zmag_hi, zlo);
    let c0_u = ctx.b.const_u32(0);
    let znz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(zmag_or, c0_u));
    let c_emask = ctx.b.const_u32(0x7FF0_0000);
    let zexp = ctx.b.bitwise_and(zhi, c_emask);
    let c_zthresh = ctx.b.const_u32(129u32 << 20);
    let zlt = ctx.b.uless_than(zexp, c_zthresh);
    let ztiny = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(znz, zlt));
    let c_sgn = ctx.b.const_u32(0x8000_0000);
    let zsgn = ctx.b.bitwise_and(zhi, c_sgn);
    let c_min_hi = ctx.b.const_u32(0x0010_0000);
    let zst_hi = ctx.b.bitwise_or(zsgn, c_min_hi);
    let zst = pack_f64_words(ctx, c0_u, zst_hi);
    let z_sc = ctx.b.fmul_no_contraction(z, m128);
    let zs = ctx.b.select(ztiny, zst, z_sc);

    let f_pre = ctx
        .b
        .glsl(f64_ty, GlslOp::Fma, &[xs, ys, zs], InstFlags::NO_CONTRACTION);
    let f_post = ctx.b.fmul_no_contraction(f_plain, m128);
    let f_dn = ctx.b.select(big, f_pre, f_post);
    let sc = ctx.b.select(scale_up, f_up, f_dn);
    let r = ctx.b.select(vcc_b, sc, f_plain);

    write_valu_dst_f64(ctx, inst.dst, r, mods);
}

fn lower_div_fixup_f64(ctx: &mut LowerCtx<'_>, inst: &MachineInst, mods: ValuMods) {
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let (lo0, hi0) = read_valu_src_f64_bits(ctx, inst.src[0], mods, 0);
    let (lo1, hi1) = read_valu_src_f64_bits(ctx, inst.src[1], mods, 1);
    let (lo2, hi2) = read_valu_src_f64_bits(ctx, inst.src[2], mods, 2);

    let cls64 = |ctx: &mut LowerCtx<'_>, lo: ValueId, hi: ValueId| -> (ValueId, ValueId, ValueId, ValueId) {
        let c_mag = ctx.b.const_u32(0x7FFF_FFFF);
        let c_exp = ctx.b.const_u32(0x7FF0_0000);
        let c_frac = ctx.b.const_u32(0x000F_FFFF);
        let c0 = ctx.b.const_u32(0);
        let mag = ctx.b.bitwise_and(hi, c_mag);
        let orz = ctx.b.bitwise_or(mag, lo);
        let iz = ctx.b.iequal(orz, c0);
        let exp_all = ctx.b.iequal(mag, c_exp);
        let loz = ctx.b.iequal(lo, c0);
        let iinf = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(exp_all, loz));
        let man_hi = ctx.b.bitwise_and(mag, c_exp);
        let exp_max = ctx.b.iequal(man_hi, c_exp);
        let frac_hi = ctx.b.bitwise_and(hi, c_frac);
        let man_or = ctx.b.bitwise_or(frac_hi, lo);
        let man_nz = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(man_or, c0));
        let inan = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(exp_max, man_nz));
        (mag, iz, iinf, inan)
    };

    let (m0, _, _, nan0) = cls64(ctx, lo0, hi0);
    let (_, z1, inf1, nan1) = cls64(ctx, lo1, hi1);
    let (_, z2, inf2, nan2) = cls64(ctx, lo2, hi2);

    let e1 = exp_field_f64_i32(ctx, hi1);
    let e2 = exp_field_f64_i32(ctx, hi2);
    let ediff = ctx.b.isub(e2, e1);
    let c_uf = ctx.b.const_i32(-1075);
    let uf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(ediff, c_uf));

    let sx = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(hi1, hi2));
    let c_sgn = ctx.b.const_u32(0x8000_0000);
    let c_exp = ctx.b.const_u32(0x7FF0_0000);
    let c_ind = ctx.b.const_u32(0xFFF8_0000);
    let z0 = ctx.b.const_u32(0);
    let sgn = ctx.b.bitwise_and(sx, c_sgn);
    let inf_hi = ctx.b.bitwise_or(sgn, c_exp);
    let norm_hi = ctx.b.bitwise_or(sgn, m0);

    let b_zz = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(z1, z2));
    let b_ii = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(inf1, inf2));
    let b_ind = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(b_zz, b_ii));
    let b_zero1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(inf1, z2));
    let b_zero = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(b_zero1, uf));
    let b_inf1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(z1, inf2));
    let b_inf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(b_inf1, nan0));

    let h1 = ctx.b.select(b_inf, inf_hi, norm_hi);
    let l1 = ctx.b.select(b_inf, z0, lo0);
    let h2 = ctx.b.select(b_zero, sgn, h1);
    let l2 = ctx.b.select(b_zero, z0, l1);
    let h3 = ctx.b.select(b_ind, c_ind, h2);
    let l3 = ctx.b.select(b_ind, z0, l2);
    let h4 = ctx.b.select(nan1, hi1, h3);
    let l4 = ctx.b.select(nan1, lo1, l3);
    let r_hi = ctx.b.select(nan2, hi2, h4);
    let r_lo = ctx.b.select(nan2, lo2, l4);

    if mods.clamp || mods.omod != 0 {
        let f = pack_f64_words(ctx, r_lo, r_hi);
        write_valu_dst_f64(ctx, inst.dst, f, mods);
    } else {
        ctx.write_op_u32_offset(inst.dst, 0, r_lo);
        ctx.write_op_u32_offset(inst.dst, 1, r_hi);
    }
}

//! VALU helper routines (DPP/SDWA source & dest, f16 lanes, legacy fmul, FMA, dot4, perm).

use vk_rdna_decode::{ExtMod, MachineInst, Operand, SpecialReg, ValuMods};
use vk_spv_ir::{FmaMode, GlslOp, InstFlags, Op, ValueId, WaveSize};

use super::LowerCtx;
use crate::wave::WaveOps;

pub(crate) fn default_vcc_op(wave: WaveSize) -> Operand {
    match wave {
        WaveSize::Wave32 => Operand::special(SpecialReg::VccLo, 1),
        WaveSize::Wave64 => Operand::special(SpecialReg::Vcc, 2),
    }
}

/// Reads a VALU `u32` source operand, applying DPP16/DPP8/SDWA when present on `src[0]`/`src[1]`.
pub(crate) fn read_valu_src_u32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, idx: usize) -> ValueId {
    let mut val = ctx.read_op_u32(inst.src[idx]);
    if let Some(ext) = ctx.program.ext_mod(inst).copied() {
        match ext {
            ExtMod::Dpp16 {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                ..
            } if idx == 0 => {
                let active = ctx.read_active();
                let (dpp_val, write_en) = ctx.wave.dpp16(
                    &mut ctx.b,
                    &mut ctx.wave_state,
                    val,
                    ctrl,
                    row_mask,
                    bank_mask,
                    bound_ctrl,
                    active,
                );
                ctx.dpp_write_en = Some(write_en);
                val = dpp_val;
            }
            ExtMod::Dpp8 { lanes, .. } if idx == 0 => {
                let active = ctx.read_active();
                val = ctx
                    .wave
                    .dpp8(&mut ctx.b, &mut ctx.wave_state, val, lanes, active);
            }
            ExtMod::Sdwa {
                src0_sel,
                src1_sel,
                src0_sext,
                src1_sext,
                ..
            } if idx <= 1 => {
                let (sel, sext) = if idx == 0 {
                    (src0_sel, src0_sext)
                } else {
                    (src1_sel, src1_sext)
                };
                val = apply_sdwa_src(ctx, val, sel, sext);
            }
            _ => {}
        }
    }
    val
}

pub(crate) fn read_valu_src_f32(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    idx: usize,
    mods: ValuMods,
) -> ValueId {
    let bits = read_valu_src_u32(ctx, inst, idx);
    let f32_ty = ctx.b.ty_f32();
    let mut val = ctx.b.bitcast(f32_ty, bits);
    if ((mods.abs >> idx) & 1) != 0 {
        val = ctx.b.glsl(f32_ty, GlslOp::FAbs, &[val], InstFlags::NONE);
    }
    if ((mods.neg >> idx) & 1) != 0 {
        val = ctx.b.emit_val(f32_ty, InstFlags::NONE, Op::FNegate(val));
    }
    val
}

pub(crate) fn write_valu_dst_u32(ctx: &mut LowerCtx<'_>, inst: &MachineInst, val: ValueId) {
    if let Some(ExtMod::Sdwa {
        dst_sel,
        dst_unused,
        ..
    }) = ctx.program.ext_mod(inst).copied()
        && dst_sel != 6
    {
        let old = ctx.read_op_u32(inst.dst);
        let merged = apply_sdwa_dst(ctx, val, old, dst_sel, dst_unused);
        ctx.write_op_u32(inst.dst, merged);
        return;
    }
    ctx.write_op_u32(inst.dst, val);
}

fn apply_sdwa_src(ctx: &mut LowerCtx<'_>, val: ValueId, sel: u8, sext: bool) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let (offset, width) = match sel {
        0 => (0, 8),
        1 => (8, 8),
        2 => (16, 8),
        3 => (24, 8),
        4 => (0, 16),
        5 => (16, 16),
        _ => return val,
    };
    let c_off = ctx.b.const_u32(offset);
    let c_w = ctx.b.const_u32(width);
    if sext {
        let vi = ctx.b.bitcast(i32_ty, val);
        let ex = ctx.b.emit_val(
            i32_ty,
            InstFlags::NONE,
            Op::BitFieldSExtract {
                base: vi,
                offset: c_off,
                count: c_w,
            },
        );
        ctx.b.bitcast(u32_ty, ex)
    } else {
        ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: val,
                offset: c_off,
                count: c_w,
            },
        )
    }
}

fn apply_sdwa_dst(
    ctx: &mut LowerCtx<'_>,
    val: ValueId,
    old: ValueId,
    dst_sel: u8,
    dst_unused: u8,
) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let (offset, width) = match dst_sel {
        0 => (0, 8),
        1 => (8, 8),
        2 => (16, 8),
        3 => (24, 8),
        4 => (0, 16),
        5 => (16, 16),
        _ => return val,
    };
    let base = if dst_unused == 2 {
        old
    } else {
        ctx.b.const_u32(0)
    };
    let c_off = ctx.b.const_u32(offset);
    let c_w = ctx.b.const_u32(width);
    ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldInsert {
            base,
            insert: val,
            offset: c_off,
            count: c_w,
        },
    )
}

pub(crate) fn read_f16_lane(ctx: &mut LowerCtx<'_>, op: Operand, mods: ValuMods, idx: u8) -> ValueId {
    let raw = ctx.read_op_u32_offset(op, 0, true);
    let c16 = ctx.b.const_u32(16);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let half = if ((mods.op_sel >> idx) & 1) != 0 {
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

pub(crate) fn write_f16_lane(ctx: &mut LowerCtx<'_>, dst: Operand, mut val: ValueId, mods: ValuMods) {
    let f16_ty = ctx.b.ty_f16();
    let u16_ty = ctx.b.ty_u16();
    let u32_ty = ctx.b.ty_u32();
    if mods.clamp {
        let c0 = ctx.b.const_f16_bits(0x0000);
        let c1 = ctx.b.const_f16_bits(0x3C00);
        val = ctx
            .b
            .glsl(f16_ty, GlslOp::FClamp, &[val, c0, c1], InstFlags::NO_CONTRACTION);
    }
    let h_u16 = ctx.b.bitcast(u16_ty, val);
    let h_u32 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(h_u16));
    let old = ctx.read_op_u32(dst);
    let merged = if (mods.op_sel & 0x8) != 0 {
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
    ctx.write_op_u32(dst, merged);
}

/// Legacy RDNA2 `v_mul_legacy_f32`: `0 * anything (incl. Inf/NaN) = +0.0`.
pub(crate) fn emit_fmul_legacy_f32(ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let c0 = ctx.b.const_f32(0.0);
    let a_zero = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(a, c0));
    let b_zero = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(b, c0));
    let either_zero = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(a_zero, b_zero));
    let prod = ctx.b.fmul_no_contraction(a, b);
    ctx.b.select(either_zero, c0, prod)
}

pub(crate) fn emit_fma_f32(ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId, c: ValueId) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    match ctx.key.fma_mode {
        FmaMode::Khr => ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FmaKHR { a, b, c }),
        FmaMode::Glsl => ctx
            .b
            .glsl(f32_ty, GlslOp::Fma, &[a, b, c], InstFlags::NO_CONTRACTION),
        FmaMode::Exact => emit_fma_exact_f32(ctx, a, b, c),
    }
}

/// Single-rounded software `fma(x, y, z)` using Boldo & Melquiond's algorithm
/// (Dekker 12-bit split product + TwoSum + round-to-odd) with `NoContraction` f32 ops.
fn emit_fma_exact_f32(ctx: &mut LowerCtx<'_>, x: ValueId, y: ValueId, z: ValueId) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let f_zero = ctx.b.const_f32(0.0);
    let one = ctx.b.const_f32(1.0);
    let up64 = ctx.b.const_f32(f32::from_bits(0x5F80_0000)); // 2^64
    let dn64 = ctx.b.const_f32(f32::from_bits(0x1F80_0000)); // 2^-64
    let up96 = ctx.b.const_f32(f32::from_bits(0x6F80_0000)); // 2^96
    let dn96 = ctx.b.const_f32(f32::from_bits(0x0F80_0000)); // 2^-96

    let mag = |ctx: &mut LowerCtx<'_>, v: ValueId| -> ValueId {
        let bits = ctx.b.bitcast(u32_ty, v);
        let mask = ctx.b.const_u32(0x7FFF_FFFF);
        ctx.b.bitwise_and(bits, mask)
    };
    let land = |ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId| -> ValueId {
        ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(a, b))
    };
    let lor = |ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId| -> ValueId {
        ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(a, b))
    };
    let above = |ctx: &mut LowerCtx<'_>, m: ValueId, k: u32| -> ValueId {
        let ck = ctx.b.const_u32(k);
        ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(m, ck))
    };
    let below = |ctx: &mut LowerCtx<'_>, m: ValueId, k: u32| -> ValueId {
        let ck = ctx.b.const_u32(k);
        ctx.b.uless_than(m, ck)
    };
    let fsub = |ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId| -> ValueId {
        ctx.b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(a, b))
    };
    let two_sum = |ctx: &mut LowerCtx<'_>, a: ValueId, b: ValueId| -> (ValueId, ValueId) {
        let s = ctx.b.fadd_no_contraction(a, b);
        let bb = fsub(ctx, s, a);
        let s_minus_bb = fsub(ctx, s, bb);
        let a_err = fsub(ctx, a, s_minus_bb);
        let b_err = fsub(ctx, b, bb);
        let e = ctx.b.fadd_no_contraction(a_err, b_err);
        (s, e)
    };

    let mx = mag(ctx, x);
    let my = mag(ctx, y);
    let mz = mag(ctx, z);
    let p0 = ctx.b.fmul_no_contraction(x, y);
    let mp0 = mag(ctx, p0);
    let p_big = above(ctx, mp0, 0x7E7F_FFFF);
    let z_big = above(ctx, mz, 0x7E7F_FFFF);
    let big = lor(ctx, p_big, z_big);
    let p_tiny = below(ctx, mp0, 0x1980_0000);
    let z_tiny = below(ctx, mz, 0x2880_0000);
    let tiny = land(ctx, p_tiny, z_tiny);
    let xsm = ctx.b.uless_than(mx, my);

    let fx_big = ctx.b.select(xsm, one, dn64);
    let fx_tiny = ctx.b.select(xsm, up96, one);
    let fx_nt = ctx.b.select(tiny, fx_tiny, one);
    let fx = ctx.b.select(big, fx_big, fx_nt);

    let fy_big = ctx.b.select(xsm, dn64, one);
    let fy_tiny = ctx.b.select(xsm, one, up96);
    let fy_nt = ctx.b.select(tiny, fy_tiny, one);
    let fy = ctx.b.select(big, fy_big, fy_nt);

    let fz_nt = ctx.b.select(tiny, up96, one);
    let fz = ctx.b.select(big, dn64, fz_nt);
    let fr_nt = ctx.b.select(tiny, dn96, one);
    let fr = ctx.b.select(big, up64, fr_nt);

    let x1 = ctx.b.fmul_no_contraction(x, fx);
    let y1 = ctx.b.fmul_no_contraction(y, fy);
    let mz_gt0 = above(ctx, mz, 0);
    let mz_lt_lo = below(ctx, mz, 0x2080_0000);
    let mz_tiny_nz = land(ctx, mz_gt0, mz_lt_lo);
    let lost = land(ctx, big, mz_tiny_nz);
    let z_bits = ctx.b.bitcast(u32_ty, z);
    let sign_mask = ctx.b.const_u32(0x8000_0000);
    let z_sign = ctx.b.bitwise_and(z_bits, sign_mask);
    let min_norm = ctx.b.const_u32(0x0080_0000);
    let zst_bits = ctx.b.bitwise_or(z_sign, min_norm);
    let zst = ctx.b.bitcast(f32_ty, zst_bits);
    let z_scaled = ctx.b.fmul_no_contraction(z, fz);
    let z1 = ctx.b.select(lost, zst, z_scaled);

    let mx1 = mag(ctx, x1);
    let my1 = mag(ctx, y1);
    let bx_lo = below(ctx, mx1, 0x0D80_0000);
    let by_hi = above(ctx, my1, 0x3580_0000);
    let bx = land(ctx, bx_lo, by_hi);
    let by_lo = below(ctx, my1, 0x0D80_0000);
    let bx_hi = above(ctx, mx1, 0x3580_0000);
    let by = land(ctx, by_lo, bx_hi);
    let sx_by = ctx.b.select(by, dn64, one);
    let sx = ctx.b.select(bx, up64, sx_by);
    let sy_by = ctx.b.select(by, up64, one);
    let sy = ctx.b.select(bx, dn64, sy_by);
    let xa = ctx.b.fmul_no_contraction(x1, sx);
    let ya = ctx.b.fmul_no_contraction(y1, sy);

    let p = ctx.b.fmul_no_contraction(xa, ya);
    let split_mask = ctx.b.const_u32(0xFFFF_F000);
    let xa_bits = ctx.b.bitcast(u32_ty, xa);
    let xh_bits = ctx.b.bitwise_and(xa_bits, split_mask);
    let xh = ctx.b.bitcast(f32_ty, xh_bits);
    let xl = fsub(ctx, xa, xh);
    let ya_bits = ctx.b.bitcast(u32_ty, ya);
    let yh_bits = ctx.b.bitwise_and(ya_bits, split_mask);
    let yh = ctx.b.bitcast(f32_ty, yh_bits);
    let yl = fsub(ctx, ya, yh);

    let xhyh = ctx.b.fmul_no_contraction(xh, yh);
    let t1 = fsub(ctx, xhyh, p);
    let xhyl = ctx.b.fmul_no_contraction(xh, yl);
    let t2 = ctx.b.fadd_no_contraction(t1, xhyl);
    let xlyh = ctx.b.fmul_no_contraction(xl, yh);
    let t3 = ctx.b.fadd_no_contraction(t2, xlyh);
    let xlyl = ctx.b.fmul_no_contraction(xl, yl);
    let pe = ctx.b.fadd_no_contraction(t3, xlyl);

    let (th, tl) = two_sum(ctx, p, z1);
    let (s, e) = two_sum(ctx, tl, pe);
    let sbits = ctx.b.bitcast(u32_ty, s);
    let ebits = ctx.b.bitcast(u32_ty, e);
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let s_lsb = ctx.b.bitwise_and(sbits, c1);
    let even = ctx.b.iequal(s_lsb, c0);
    let e_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FUnordNotEqual(e, f_zero));
    let e_ord = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(e, e));
    let inexact = land(ctx, e_nz, e_ord);
    let xored = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(sbits, ebits));
    let same = below(ctx, xored, 0x8000_0000);
    let s_inc = ctx.b.iadd(sbits, c1);
    let s_dec = ctx.b.isub(sbits, c1);
    let adj = ctx.b.select(same, s_inc, s_dec);
    let bump = land(ctx, even, inexact);
    let v_bits = ctx.b.select(bump, adj, sbits);
    let v = ctx.b.bitcast(f32_ty, v_bits);

    let v_zero = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdEqual(v, f_zero));
    let th_plus_v = ctx.b.fadd_no_contraction(th, v);
    let rs = ctx.b.select(v_zero, th, th_plus_v);

    let x_norm = above(ctx, mx, 0x007F_FFFF);
    let y_norm = above(ctx, my, 0x007F_FFFF);
    let xy_norm = land(ctx, x_norm, y_norm);
    let z_is_zero = ctx.b.iequal(mz, c0);
    let times = land(ctx, z_is_zero, xy_norm);
    let scaled_back = ctx.b.fmul_no_contraction(rs, fr);
    let rr = ctx.b.select(times, p0, scaled_back);

    let x_inf_nan = above(ctx, mx, 0x7F7F_FFFF);
    let y_inf_nan = above(ctx, my, 0x7F7F_FFFF);
    let z_inf_nan = above(ctx, mz, 0x7F7F_FFFF);
    let rr_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(rr));
    let xy_inf_nan = lor(ctx, x_inf_nan, y_inf_nan);
    let z_or_nan = lor(ctx, z_inf_nan, rr_nan);
    let special = lor(ctx, xy_inf_nan, z_or_nan);

    let g_raw = ctx
        .b
        .glsl(f32_ty, GlslOp::Fma, &[x, y, z], InstFlags::NO_CONTRACTION);
    let xy_fin = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(xy_inf_nan));
    let c_inf = ctx.b.const_u32(0x7F80_0000);
    let z_is_inf = ctx.b.iequal(mz, c_inf);
    let keep_z_inf = land(ctx, xy_fin, z_is_inf);
    let g = ctx.b.select(keep_z_inf, z, g_raw);
    ctx.b.select(special, g, rr)
}

pub(crate) fn emit_dot4_fallback(
    ctx: &mut LowerCtx<'_>,
    a: ValueId,
    b: ValueId,
    signed: bool,
) -> ValueId {
    let i32_ty = ctx.b.ty_i32();
    let u32_ty = ctx.b.ty_u32();
    let mut sum = ctx.b.const_i32(0);
    let cnt = ctx.b.const_u32(8);
    for lane in 0..4u32 {
        let off = ctx.b.const_u32(lane * 8);
        let (ba, bb) = if signed {
            let ai = ctx.b.bitcast(i32_ty, a);
            let bi = ctx.b.bitcast(i32_ty, b);
            (
                ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: ai,
                        offset: off,
                        count: cnt,
                    },
                ),
                ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: bi,
                        offset: off,
                        count: cnt,
                    },
                ),
            )
        } else {
            let au = ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: a,
                    offset: off,
                    count: cnt,
                },
            );
            let bu = ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: b,
                    offset: off,
                    count: cnt,
                },
            );
            (ctx.b.bitcast(i32_ty, au), ctx.b.bitcast(i32_ty, bu))
        };
        let prod = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::IMul(ba, bb));
        sum = ctx.b.iadd(sum, prod);
    }
    sum
}

/// RDNA2 `v_perm_b32` per-byte selector:
/// - `0..=3`: byte `sel` of `lo` (`src1`)
/// - `4..=7`: byte `sel - 4` of `hi` (`src0`)
/// - `8..=11`: replicate sign bit of half-word (`8`: `lo[15]`, `9`: `lo[31]`, `10`: `hi[15]`, `11`: `hi[31]`)
/// - `12`: `0x00`
/// - `>= 13` (`0x0D..=0xFF`): `0xFF`
pub(crate) fn perm_select_byte(
    ctx: &mut LowerCtx<'_>,
    lo: ValueId,
    hi: ValueId,
    sel: ValueId,
) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let u32_ty = ctx.b.ty_u32();
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let c8 = ctx.b.const_u32(8);
    let c13 = ctx.b.const_u32(13);
    let c15 = ctx.b.const_u32(15);
    let c31 = ctx.b.const_u32(31);
    let c_fc = ctx.b.const_u32(0xFC);
    let c255 = ctx.b.const_u32(0xFF);

    // 0..=7: byte select from {hi, lo}
    let is_hi = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(sel, c4));
    let src_word = ctx.b.select(is_hi, hi, lo);
    let k3 = ctx.b.bitwise_and(sel, c3);
    let sh = ctx.b.shift_left(k3, c3);
    let shifted = ctx.b.shift_right_logical(src_word, sh);
    let normal = ctx.b.bitwise_and(shifted, c255);

    // 8..=11: sign bit of half-word k3 in {lo[15], lo[31], hi[15], hi[31]}
    let sgn_hi_bit = ctx.b.bitwise_and(k3, c2);
    let sgn_in_lo = ctx.b.iequal(sgn_hi_bit, c0);
    let sgn_word = ctx.b.select(sgn_in_lo, lo, hi);
    let sgn_odd = ctx.b.bitwise_and(k3, c1);
    let sgn_is_31 = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sgn_odd, c0));
    let sgn_pos = ctx.b.select(sgn_is_31, c31, c15);
    let sgn_sh = ctx.b.shift_right_logical(sgn_word, sgn_pos);
    let sgn_bit = ctx.b.bitwise_and(sgn_sh, c1);
    let sgn_byte = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::IMul(sgn_bit, c255));

    let sel_hi = ctx.b.bitwise_and(sel, c_fc);
    let is_sgn = ctx.b.iequal(sel_hi, c8);
    let is_ge13 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(sel, c13));
    let const_byte = ctx.b.select(is_ge13, c255, c0);
    let hi_byte = ctx.b.select(is_sgn, sgn_byte, const_byte);
    let in_0_7 = ctx.b.uless_than(sel, c8);
    ctx.b.select(in_0_7, normal, hi_byte)
}

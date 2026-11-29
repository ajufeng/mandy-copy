//! Exact round-toward-zero (RTZ) f32 arithmetic helpers (`f32_sub_rtz` via TwoSum,
//! `f32_mul_rtz` via Dekker split) used by BVH4 BOX16/BOX32 slab intersection.

use vk_spv_ir::{InstFlags, Op, ValueId};

use super::LowerCtx;

fn f32_step_toward_zero(ctx: &mut LowerCtx<'_>, r: ValueId, step: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let c1 = ctx.b.const_u32(1);
    let bits = ctx.b.bitcast(u32_ty, r);
    let dec = ctx.b.isub(bits, c1);
    let res_bits = ctx.b.select(step, dec, bits);
    ctx.b.bitcast(f32_ty, res_bits)
}

fn f32_rounded_away(ctx: &mut LowerCtx<'_>, r: ValueId, err: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let f0 = ctx.b.const_f32(0.0);
    let rp = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(r, f0));
    let rn = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(r, f0));
    let ep = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdGreaterThan(err, f0));
    let en = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(err, f0));
    let a1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(rp, en));
    let a2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(rn, ep));
    ctx.b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(a1, a2))
}

fn f32_overflowed(ctx: &mut LowerCtx<'_>, r: ValueId, x: ValueId, y: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let r_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(r));
    let x_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(x));
    let y_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(y));
    let xy_inf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(x_inf, y_inf));
    let xy_fin = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(xy_inf));
    ctx.b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(r_inf, xy_fin))
}

/// Exact RTZ subtraction `x - y` via Knuth TwoSum error-free transformation.
pub(crate) fn f32_sub_rtz(ctx: &mut LowerCtx<'_>, x: ValueId, y: ValueId) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let r = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(x, y));
    let bb = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(r, x));
    let t1 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(r, bb));
    let t2 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(x, t1));
    let t3 = ctx.b.fadd_no_contraction(y, bb);
    let err = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(t2, t3));
    let away = f32_rounded_away(ctx, r, err);
    let over = f32_overflowed(ctx, r, x, y);
    let step = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(away, over));
    f32_step_toward_zero(ctx, r, step)
}

/// Exact RTZ multiplication `x * y` via normalized mantissa Dekker split.
pub(crate) fn f32_mul_rtz(ctx: &mut LowerCtx<'_>, x: ValueId, y: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let m = ctx.b.fmul_no_contraction(x, y);

    let extract_mant = |ctx: &mut LowerCtx<'_>, v: ValueId| -> (ValueId, ValueId) {
        let b = ctx.b.bitcast(u32_ty, v);
        let c_mant = ctx.b.const_u32(0x007F_FFFF);
        let c_one = ctx.b.const_u32(0x3F80_0000);
        let c23 = ctx.b.const_u32(23);
        let c8 = ctx.b.const_u32(8);
        let c0 = ctx.b.const_u32(0);
        let c_ff = ctx.b.const_u32(0xFF);
        let k = ctx.b.bitwise_and(b, c_mant);
        let s = ctx.b.bitwise_or(k, c_one);
        let f = ctx.b.bitcast(f32_ty, s);
        let ex = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: b,
                offset: c23,
                count: c8,
            },
        );
        let nz = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(ex, c0));
        let nm = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(ex, c_ff));
        let ok = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(nz, nm));
        (f, ok)
    };

    let dekker_split = |ctx: &mut LowerCtx<'_>, v: ValueId| -> (ValueId, ValueId) {
        let c_sk = ctx.b.const_u32(0x4580_1000);
        let split_k = ctx.b.bitcast(f32_ty, c_sk);
        let c = ctx.b.fmul_no_contraction(split_k, v);
        let d = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(c, v));
        let hi = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(c, d));
        let lo = ctx
            .b
            .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(v, hi));
        (hi, lo)
    };

    let (xm, xok) = extract_mant(ctx, x);
    let (ym, yok) = extract_mant(ctx, y);
    let p = ctx.b.fmul_no_contraction(xm, ym);
    let (xh, xl) = dekker_split(ctx, xm);
    let (yh, yl) = dekker_split(ctx, ym);
    let hh = ctx.b.fmul_no_contraction(xh, yh);
    let hl = ctx.b.fmul_no_contraction(xh, yl);
    let lh = ctx.b.fmul_no_contraction(xl, yh);
    let ll = ctx.b.fmul_no_contraction(xl, yl);
    let e1 = ctx
        .b
        .emit_val(f32_ty, InstFlags::NO_CONTRACTION, Op::FSub(hh, p));
    let e2 = ctx.b.fadd_no_contraction(e1, hl);
    let e3 = ctx.b.fadd_no_contraction(e2, lh);
    let err = ctx.b.fadd_no_contraction(e3, ll);

    let f0 = ctx.b.const_f32(0.0);
    let over = f32_overflowed(ctx, m, x, y);
    let normals = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(xok, yok));
    let m_inf = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsInf(m));
    let m_fin = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(m_inf));
    let m_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdNotEqual(m, f0));
    let fin_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(m_fin, m_nz));
    let valid = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(normals, fin_nz));
    let err_neg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::FOrdLessThan(err, f0));
    let away = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(valid, err_neg));
    let step = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(away, over));
    f32_step_toward_zero(ctx, m, step)
}

//! Outlined zero-`Int64` SPIR-V helper functions for formatted `MUBUF`/`MTBUF`:
//! - `%fmt_norm_bits(m, n)`: exact `m / (2^n - 1)` quotient in 32-bit halves
//! - `%fmt_dec(fmt, words, k)`: branch-free decode with `3b9060496` dynamic `R32_UINT` channel fix
//! - `%fmt_enc_chan(mode, val, w, is_signed)`: exact single-rounded UNORM/SNORM in 32-bit halves

use smallvec::SmallVec;
use vk_spv_ir::{FuncId, GlslOp, InstFlags, Op, StructMember, ValueId};

use super::LowerCtx;
use super::mem_format_tables::{
    DEC_F16, DEC_RAW, DEC_SINT, DEC_SNORM, DEC_SSCALED, DEC_UFLOAT, DEC_UNORM, DEC_USCALED,
    ENC_F16, ENC_SINT, ENC_SNORM, ENC_UFLOAT, ENC_UINT, ENC_UNORM, ensure_fmt_desc_tab,
    ensure_fmt_norm_rep_tabs, f16_widen_bits, load_priv_u32_table, mem_f16, ufloat_decode_bits,
};

/// Right-shifts a 64-bit unsigned pair `(lo, hi)` by `shift` (`1..=63`) returning the low 32 bits.
fn shr64_pair_to_u32(ctx: &mut LowerCtx<'_>, lo: ValueId, hi: ValueId, shift: ValueId) -> ValueId {
    let bool_ty = ctx.b.ty_bool();
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let ge32 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(shift, c32));
    let s_mod = ctx.b.bitwise_and(shift, c31);
    let inv = ctx.b.isub(c32, s_mod);
    let inv_m = ctx.b.bitwise_and(inv, c31);
    let lo_part = ctx.b.shift_right_logical(lo, s_mod);
    let hi_part = ctx.b.shift_left(hi, inv_m);
    let lt32_res = ctx.b.bitwise_or(lo_part, hi_part);
    let ge32_res = ctx.b.shift_right_logical(hi, s_mod);
    ctx.b.select(ge32, ge32_res, lt32_res)
}

/// Outlines `%fmt_norm_bits(m: u32, n: u32) -> u32`: exact IEEE-754 f32 bits of `m / (2^n - 1)`
/// computed strictly in 32-bit halves (zero `Int64` capability!).
pub fn ensure_fmt_norm_fn(ctx: &mut LowerCtx<'_>) -> FuncId {
    if let Some(fid) = ctx.abi.fmt_norm_fn {
        return fid;
    }
    let (rep_lo_tab, rep_hi_tab) = ensure_fmt_norm_rep_tabs(ctx);
    let saved_fn = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let fid = ctx
        .b
        .add_function("fmt_norm_bits", u32_ty, &[u32_ty, u32_ty]);
    ctx.b.switch_to_func(fid);
    let params = ctx.b.module().func(fid).params.clone();
    let m = params[0];
    let n = params[1];

    let rep_lo = load_priv_u32_table(ctx, rep_lo_tab, n);
    let rep_hi = load_priv_u32_table(ctx, rep_hi_tab, n);

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c9 = ctx.b.const_u32(9);
    let c16 = ctx.b.const_u32(16);
    let c23 = ctx.b.const_u32(23);
    let c31 = ctx.b.const_u32(31);
    let c95 = ctx.b.const_u32(95);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c_hid = ctx.b.const_u32(0x0080_0000);
    let c_one_f = ctx.b.const_u32(0x3F80_0000);

    // Exact 16×64-bit product `t = (t_lo, t_hi)` = `m * (rep_lo | (rep_hi << 32))`.
    let r_ll = ctx.b.bitwise_and(rep_lo, c_ffff);
    let r_lh = ctx.b.shift_right_logical(rep_lo, c16);
    let p0 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(m, r_ll));
    let p1 = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(m, r_lh));
    let p1_lo = ctx.b.shift_left(p1, c16);
    let p1_hi = ctx.b.shift_right_logical(p1, c16);
    let pair_ty = ctx.b.ty_struct(
        Some("CarryPair"),
        vec![StructMember::plain(u32_ty), StructMember::plain(u32_ty)],
        false,
    );
    let add_st = ctx
        .b
        .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(p0, p1_lo));
    let t_lo = ctx.b.composite_extract(u32_ty, add_st, &[0]);
    let c_lo = ctx.b.composite_extract(u32_ty, add_st, &[1]);
    let carry_hi = ctx.b.iadd(p1_hi, c_lo);
    let m_rh = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(m, rep_hi));
    let t_hi = ctx.b.iadd(m_rh, carry_hi);

    let pi = ctx
        .b
        .glsl(i32_ty, GlslOp::FindUMsb, &[t_hi], InstFlags::NONE);
    let p = ctx.b.bitcast(u32_ty, pi);
    let s = ctx.b.iadd(p, c9);
    let s1 = ctx.b.isub(s, c1);
    let q = shr64_pair_to_u32(ctx, t_lo, t_hi, s);
    let rb = shr64_pair_to_u32(ctx, t_lo, t_hi, s1);

    let e = ctx.b.iadd(p, c95);
    let eb = ctx.b.shift_left(e, c23);
    let b0 = ctx.b.isub(q, c_hid);
    let b1 = ctx.b.iadd(eb, b0);
    let b2 = ctx.b.bitwise_and(rb, c1);
    let b3 = ctx.b.iadd(b1, b2);

    let sh = ctx.b.bitwise_and(n, c31);
    let one_sh = ctx.b.shift_left(c1, sh);
    let m1 = ctx.b.isub(one_sh, c1);
    let is_one = ctx.b.iequal(m, m1);
    let b4 = ctx.b.select(is_one, c_one_f, b3);
    let is_z = ctx.b.iequal(m, c0);
    let res = ctx.b.select(is_z, c0, b4);
    ctx.b.ret_val(res);

    ctx.b.switch_to_func(saved_fn);
    ctx.b.switch_to_block(saved_blk);
    ctx.abi.fmt_norm_fn = Some(fid);
    fid
}

/// Outlines `%fmt_dec(fmt: u32, words: v4u32, k: u32) -> u32` (branch-free across all 77 formats).
///
/// Implements the `3b9060496` dynamic `R32_UINT` format channel rule: wraps `channel` before
/// `OpBitFieldUExtract(desc, 7 + 6 * channel, 6)`, sums earlier widths, and preserves all 32 bits
/// when `wid == 32`.
pub fn ensure_fmt_dec_fn(ctx: &mut LowerCtx<'_>) -> FuncId {
    if let Some(fid) = ctx.abi.fmt_dec_fn {
        return fid;
    }
    let desc_tab = ensure_fmt_desc_tab(ctx);
    let norm_fn = ensure_fmt_norm_fn(ctx);
    let saved_fn = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let fid = ctx
        .b
        .add_function("fmt_dec", u32_ty, &[u32_ty, v4u32_ty, u32_ty]);
    ctx.b.switch_to_func(fid);
    let params = ctx.b.module().func(fid).params.clone();
    let fmt = params[0];
    let wvec = params[1];
    let k_in = params[2];

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c4 = ctx.b.const_u32(4);
    let c5 = ctx.b.const_u32(5);
    let c6 = ctx.b.const_u32(6);
    let c7 = ctx.b.const_u32(7);
    let c15 = ctx.b.const_u32(15);
    let c16 = ctx.b.const_u32(16);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let c63 = ctx.b.const_u32(63);
    let c_all = ctx.b.const_u32(u32::MAX);
    let c_sign = ctx.b.const_u32(0x8000_0000);
    let c_neg1f = ctx.b.const_u32(0xBF80_0000);
    let c0_i = ctx.b.const_i32(0);

    let words = [
        ctx.b.composite_extract(u32_ty, wvec, &[0]),
        ctx.b.composite_extract(u32_ty, wvec, &[1]),
        ctx.b.composite_extract(u32_ty, wvec, &[2]),
        ctx.b.composite_extract(u32_ty, wvec, &[3]),
    ];

    let desc = load_priv_u32_table(ctx, desc_tab, fmt);
    let mode = ctx.b.bitwise_and(desc, c15);
    let ncomp_raw = ctx.b.shift_right_logical(desc, c4);
    let ncomp = ctx.b.bitwise_and(ncomp_raw, c7);

    let mut widths = [c0; 4];
    for (i, slot) in widths.iter_mut().enumerate() {
        let sh = ctx.b.const_u32(7 + 6 * (i as u32));
        let r = ctx.b.shift_right_logical(desc, sh);
        *slot = ctx.b.bitwise_and(r, c63);
    }

    // 3b9060496 dynamic R32_UINT channel selection via OpBitFieldUExtract (never OpSelect chain!).
    let in_range = ctx.b.uless_than(k_in, c4);
    let k = ctx.b.select(in_range, k_in, c0);
    let wraps = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(k, ncomp));
    let wrapped = ctx.b.isub(k, ncomp);
    let reduced = ctx.b.select(wraps, wrapped, k);
    let multiple = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(ncomp, c1));
    let channel = ctx.b.select(multiple, reduced, c0);

    let width_bits = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::IMul(channel, c6));
    let start = ctx.b.iadd(width_bits, c7);
    let wid_raw = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: desc,
            offset: start,
            count: c6,
        },
    );

    let mut off = c0;
    for (i, &wi) in widths.iter().take(3).enumerate() {
        let ci = ctx.b.const_u32(i as u32);
        let earlier = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(channel, ci));
        let inc = ctx.b.select(earlier, wi, c0);
        off = ctx.b.iadd(off, inc);
    }

    let wid_is0 = ctx.b.iequal(wid_raw, c0);
    let wid = ctx.b.select(wid_is0, c1, wid_raw);

    let word_idx = ctx.b.shift_right_logical(off, c5);
    let mut word = words[0];
    for (i, &wi_val) in words.iter().enumerate().skip(1) {
        let ci = ctx.b.const_u32(i as u32);
        let eq = ctx.b.iequal(word_idx, ci);
        word = ctx.b.select(eq, wi_val, word);
    }

    let shift = ctx.b.bitwise_and(off, c31);
    let shifted = ctx.b.shift_right_logical(word, shift);
    let wsh = ctx.b.bitwise_and(wid, c31);
    let one_sh = ctx.b.shift_left(c1, wsh);
    let m1 = ctx.b.isub(one_sh, c1);
    let is32 = ctx.b.iequal(wid, c32);
    let mask = ctx.b.select(is32, c_all, m1);
    let raw = ctx.b.bitwise_and(shifted, mask);

    let sw = ctx.b.isub(c32, wid);
    let lsh = ctx.b.shift_left(raw, sw);
    let lsh_i = ctx.b.bitcast(i32_ty, lsh);
    let si = ctx
        .b
        .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(lsh_i, sw));
    let sv = ctx.b.bitcast(u32_ty, si);

    let fr = ctx
        .b
        .emit_val(f32_ty, InstFlags::NONE, Op::ConvertUToF(raw));
    let fs = ctx
        .b
        .emit_val(f32_ty, InstFlags::NONE, Op::ConvertSToF(si));
    let c_fraw = ctx.b.bitcast(u32_ty, fr);
    let c_fsv = ctx.b.bitcast(u32_ty, fs);

    let ab = ctx.b.glsl(i32_ty, GlslOp::SAbs, &[si], InstFlags::NONE);
    let au = ctx.b.bitcast(u32_ty, ab);
    let c_dec_snorm = ctx.b.const_u32(DEC_SNORM);
    let is_snorm = ctx.b.iequal(mode, c_dec_snorm);
    let num = ctx.b.select(is_snorm, au, raw);
    let w1 = ctx.b.isub(wid, c1);
    let n0 = ctx.b.select(is_snorm, w1, wid);
    let hi_n = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(n0, c16));
    let n2 = ctx.b.select(hi_n, c16, n0);
    let zero_n = ctx.b.iequal(n2, c0);
    let n3 = ctx.b.select(zero_n, c1, n2);
    let c_norm = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: norm_fn,
            args: SmallVec::from_slice(&[num, n3]),
        },
    );

    let neg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(si, c0_i));
    let sgn = ctx.b.bitwise_or(c_norm, c_sign);
    let signed_norm = ctx.b.select(neg, sgn, c_norm);
    let lim = ctx.b.shift_left(c1, w1);
    let is_not_min = ctx.b.uless_than(au, lim);
    let c_snorm = ctx.b.select(is_not_min, signed_norm, c_neg1f);

    let c_f16 = f16_widen_bits(ctx, raw);
    let c_ufloat = ufloat_decode_bits(ctx, raw, wid);

    let mut res = c0;
    for (kind, cand) in [
        (DEC_UFLOAT, c_ufloat),
        (DEC_F16, c_f16),
        (DEC_SNORM, c_snorm),
        (DEC_UNORM, c_norm),
        (DEC_SSCALED, c_fsv),
        (DEC_USCALED, c_fraw),
        (DEC_SINT, sv),
        (DEC_RAW, raw),
    ] {
        let ck = ctx.b.const_u32(kind);
        let eq = ctx.b.iequal(mode, ck);
        res = ctx.b.select(eq, cand, res);
    }
    ctx.b.ret_val(res);

    ctx.b.switch_to_func(saved_fn);
    ctx.b.switch_to_block(saved_blk);
    ctx.abi.fmt_dec_fn = Some(fid);
    fid
}

/// Outlines `%fmt_enc_chan(mode: u32, val: u32, w: u32, is_signed: bool) -> u32`
/// (exact single-rounded UNORM/SNORM in 32-bit halves — zero `Int64`!, UINT/SINT clamp, F16 RTZ, UFLOAT).
pub fn ensure_fmt_enc_chan_fn(ctx: &mut LowerCtx<'_>) -> FuncId {
    if let Some(fid) = ctx.abi.fmt_enc_fn {
        return fid;
    }
    let saved_fn = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let fid = ctx.b.add_function(
        "fmt_enc_chan",
        u32_ty,
        &[u32_ty, u32_ty, u32_ty, bool_ty],
    );
    ctx.b.switch_to_func(fid);
    let params = ctx.b.module().func(fid).params.clone();
    let mode = params[0];
    let val = params[1];
    let w = params[2];
    let is_signed = params[3];

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c11 = ctx.b.const_u32(11);
    let c16 = ctx.b.const_u32(16);
    let c23 = ctx.b.const_u32(23);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let c110 = ctx.b.const_u32(110);
    let c126 = ctx.b.const_u32(126);
    let c150 = ctx.b.const_u32(150);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let c_small = ctx.b.const_u32(0x3700_0000);
    let c_one_f = ctx.b.const_u32(0x3F80_0000);
    let c_mant = ctx.b.const_u32(0x007F_FFFF);
    let c_hid = ctx.b.const_u32(0x0080_0000);

    let w_is0 = ctx.b.iequal(w, c0);
    let w_nz = ctx.b.select(w_is0, c1, w);
    let w_lo = ctx.b.bitwise_and(w_nz, c31);
    let wm1 = ctx.b.isub(w_nz, c1);
    let wm1_lo = ctx.b.bitwise_and(wm1, c31);

    let u_one = ctx.b.shift_left(c1, w_lo);
    let u_max = ctx.b.isub(u_one, c1);
    let c_uint = ctx
        .b
        .glsl(u32_ty, GlslOp::UMin, &[val, u_max], InstFlags::NONE);

    let s_half = ctx.b.shift_left(c1, wm1_lo);
    let s_hi_u = ctx.b.isub(s_half, c1);
    let s_lo_u = ctx.b.isub(c0, s_half);
    let val_i = ctx.b.bitcast(i32_ty, val);
    let s_lo_i = ctx.b.bitcast(i32_ty, s_lo_u);
    let s_hi_i = ctx.b.bitcast(i32_ty, s_hi_u);
    let s_clamped =
        ctx.b
            .glsl(i32_ty, GlslOp::SClamp, &[val_i, s_lo_i, s_hi_i], InstFlags::NONE);
    let c_sint = ctx.b.bitcast(u32_ty, s_clamped);

    let nw = ctx.b.select(is_signed, wm1_lo, w_lo);
    let n_one = ctx.b.shift_left(c1, nw);
    let scale = ctx.b.isub(n_one, c1);

    let sign = ctx.b.shift_right_logical(val, c31);
    let neg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sign, c0));
    let a = ctx.b.bitwise_and(val, c_abs);
    let small = ctx.b.uless_than(a, c_small);
    let ge1 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(a, c_one_f));
    let exp = ctx.b.shift_right_logical(a, c23);
    let ec = ctx
        .b
        .glsl(u32_ty, GlslOp::UMax, &[exp, c110], InstFlags::NONE);
    let ec2 = ctx
        .b
        .glsl(u32_ty, GlslOp::UMin, &[ec, c126], InstFlags::NONE);
    let shift = ctx.b.isub(c150, ec2);
    let sh1 = ctx.b.isub(shift, c1);

    let mant = ctx.b.bitwise_and(a, c_mant);
    let m = ctx.b.bitwise_or(mant, c_hid);
    let m_lo = ctx.b.bitwise_and(m, c_ffff);
    let m_hi = ctx.b.shift_right_logical(m, c16);
    let p0 = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::IMul(m_lo, scale));
    let p1 = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::IMul(m_hi, scale));
    let p1_lo = ctx.b.shift_left(p1, c16);
    let p1_hi = ctx.b.shift_right_logical(p1, c16);
    let pair_ty = ctx.b.ty_struct(
        Some("CarryPair"),
        vec![StructMember::plain(u32_ty), StructMember::plain(u32_ty)],
        false,
    );
    let st0 = ctx
        .b
        .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(p0, p1_lo));
    let prod_lo = ctx.b.composite_extract(u32_ty, st0, &[0]);
    let c0_carry = ctx.b.composite_extract(u32_ty, st0, &[1]);
    let prod_hi = ctx.b.iadd(p1_hi, c0_carry);

    let sh1_ge32 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(sh1, c32));
    let sh1_m = ctx.b.bitwise_and(sh1, c31);
    let bit_sh = ctx.b.shift_left(c1, sh1_m);
    let half_lo = ctx.b.select(sh1_ge32, c0, bit_sh);
    let half_hi = ctx.b.select(sh1_ge32, bit_sh, c0);
    let st1 = ctx
        .b
        .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(prod_lo, half_lo));
    let sum_lo = ctx.b.composite_extract(u32_ty, st1, &[0]);
    let c1_carry = ctx.b.composite_extract(u32_ty, st1, &[1]);
    let hi_tmp = ctx.b.iadd(prod_hi, half_hi);
    let sum_hi = ctx.b.iadd(hi_tmp, c1_carry);

    let q = shr64_pair_to_u32(ctx, sum_lo, sum_hi, shift);
    let mag1 = ctx.b.select(small, c0, q);
    let mag = ctx.b.select(ge1, scale, mag1);
    let nmag = ctx.b.isub(c0, mag);
    let neg_val = ctx.b.select(is_signed, nmag, c0);
    let c_norm = ctx.b.select(neg, neg_val, mag);

    let val_f = ctx.b.bitcast(f32_ty, val);
    let c_f16 = mem_f16(ctx, val_f);

    let is11 = ctx.b.iequal(w_nz, c11);
    let c130 = ctx.b.const_u32(130);
    let c131 = ctx.b.const_u32(131);
    let c17 = ctx.b.const_u32(17);
    let c18 = ctx.b.const_u32(18);
    let c_3f = ctx.b.const_u32(0x3F);
    let c_1f = ctx.b.const_u32(0x1F);
    let c_max11 = ctx.b.const_u32((30 << 6) | 0x3F);
    let c_max10 = ctx.b.const_u32((30 << 5) | 0x1F);
    let c_inf11 = ctx.b.const_u32(31 << 6);
    let c_inf10 = ctx.b.const_u32(31 << 5);
    let c_bias112 = ctx.b.const_u32(112 << 23);
    let c_inf_f = ctx.b.const_u32(0x7F80_0000);
    let c_big_f = ctx.b.const_u32(0x4780_0000);
    let c_norm_f = ctx.b.const_u32(0x3880_0000);

    let sh_base = ctx.b.select(is11, c130, c131);
    let sh_m = ctx.b.select(is11, c17, c18);
    let mmask = ctx.b.select(is11, c_3f, c_1f);
    let max_fin = ctx.b.select(is11, c_max11, c_max10);
    let inf_b = ctx.b.select(is11, c_inf11, c_inf10);

    let sh0 = ctx.b.isub(sh_base, exp);
    let shc = ctx
        .b
        .glsl(u32_ty, GlslOp::UMin, &[sh0, c31], InstFlags::NONE);
    let dn = ctx.b.shift_right_logical(m, shc);
    let nr0 = ctx.b.isub(a, c_bias112);
    let nr = ctx.b.shift_right_logical(nr0, sh_m);
    let nm = ctx.b.shift_right_logical(a, sh_m);
    let nm1 = ctx.b.bitwise_and(nm, mmask);
    let nz = ctx.b.iequal(nm1, c0);
    let nmant = ctx.b.select(nz, c1, nm1);
    let nanb = ctx.b.bitwise_or(nmant, inf_b);
    let isnan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThan(a, c_inf_f));
    let isinf = ctx.b.iequal(a, c_inf_f);
    let big = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(a, c_big_f));
    let norm = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::UGreaterThanEqual(a, c_norm_f),
    );
    let r0 = ctx.b.select(norm, nr, dn);
    let r1 = ctx.b.select(big, max_fin, r0);
    let r2 = ctx.b.select(isinf, inf_b, r1);
    let r3 = ctx.b.select(isnan, nanb, r2);
    let not_nan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(isnan));
    let neg_non_nan = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(neg, not_nan));
    let c_ufloat = ctx.b.select(neg_non_nan, c0, r3);

    let mut res = val;
    for (kind, cand) in [
        (ENC_UINT, c_uint),
        (ENC_SINT, c_sint),
        (ENC_UNORM, c_norm),
        (ENC_SNORM, c_norm),
        (ENC_F16, c_f16),
        (ENC_UFLOAT, c_ufloat),
    ] {
        let ck = ctx.b.const_u32(kind);
        let eq = ctx.b.iequal(mode, ck);
        res = ctx.b.select(eq, cand, res);
    }
    ctx.b.ret_val(res);

    ctx.b.switch_to_func(saved_fn);
    ctx.b.switch_to_block(saved_blk);
    ctx.abi.fmt_enc_fn = Some(fid);
    fid
}

//! Outlined module-level helper `OpFunction` emitters (`%fmt_load_eval[_coh]` and
//! `%fmt_store_eval[_coh]`) for formatted `MUBUF` / `MTBUF` buffer loads and stores.

use smallvec::SmallVec;
use vk_spv_ir::{FuncId, InstFlags, Op, Scope, SelectionControl, ValueId};

use super::LowerCtx;
use super::mem::{addr_plus_u64, combine_addr_guard, psb_load_u32, psb_store_u32};
use super::mem_bounds::check_buf_bounds_dyn;
use super::mem_format_fns::{ensure_fmt_dec_fn, ensure_fmt_enc_chan_fn};
use super::mem_format_tables::{
    ENC_I32, ENC_SINT, ENC_SNORM, ENC_U32, ENC_UINT, ENC_UNORM, ensure_fmt_desc_tab,
    ensure_fmt_enc_tab, ensure_fmt_size_tab, float_fmt_masks, load_priv_u32_table,
    test_fmt_bitmask,
};
use super::mem_vmem_ext::emit_atomic_masked_rmw_cas;

/// Outlines `%fmt_load_eval[_coh]_c{1..4}` taking `(base_lo, base_hi, off_lo, off_hi, tot_lo,
/// tot_hi, w3, fixed_fmt_arg, act_buf)` and returning `v4u32` (with channels `0..ncomp` decoded
/// and swizzled, and unused upper channels `>= ncomp` set to `0`).
/// `fixed_fmt_arg == 0` selects dynamic MUBUF format from `w3[18:12]`; `0x80 | ff` selects MTBUF.
pub(crate) fn ensure_fmt_load_fn(ctx: &mut LowerCtx<'_>, glc_dlc: bool, ncomp: u8) -> FuncId {
    let slot = usize::from(glc_dlc);
    let nc = ncomp.clamp(1, 4);
    let nc_slot = usize::from(nc - 1);
    if let Some(fid) = ctx.abi.fmt_load_fns[slot][nc_slot] {
        return fid;
    }
    let size_tab = ensure_fmt_size_tab(ctx);
    let desc_tab = ensure_fmt_desc_tab(ctx);
    let dec_fn = ensure_fmt_dec_fn(ctx);

    let saved_fn = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let name = if glc_dlc {
        format!("fmt_load_eval_coh_c{nc}")
    } else {
        format!("fmt_load_eval_c{nc}")
    };
    let fid = ctx.b.add_function(
        &name,
        v4u32_ty,
        &[
            u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, bool_ty,
        ],
    );
    ctx.b.switch_to_func(fid);
    let params = ctx.b.module().func(fid).params.clone();
    let base_addr = ctx.pack_u64(params[0], params[1]);
    let off64 = ctx.pack_u64(params[2], params[3]);
    let total_bytes64 = ctx.pack_u64(params[4], params[5]);
    let w3 = params[6];
    let fixed_fmt_arg = params[7];
    let act_buf = params[8];

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let c7 = ctx.b.const_u32(7);
    let c8 = ctx.b.const_u32(8);
    let c12 = ctx.b.const_u32(12);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let c7f = ctx.b.const_u32(0x7F);
    let c80 = ctx.b.const_u32(0x80);
    let c_true = ctx.b.const_bool(true);

    let vsharp_fmt = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: w3,
            offset: c12,
            count: c7,
        },
    );
    let mtbuf_bit = ctx.b.bitwise_and(fixed_fmt_arg, c80);
    let is_mtbuf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(mtbuf_bit, c0));
    let ff = ctx.b.bitwise_and(fixed_fmt_arg, c7f);
    let fmt = ctx.b.select(is_mtbuf, ff, vsharp_fmt);

    let elem_size = load_priv_u32_table(ctx, size_tab, fmt);
    let vsharp_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(vsharp_fmt, c0));
    let bound_ok = ctx.b.select(is_mtbuf, vsharp_nz, c_true);
    let known = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(elem_size, c0));
    let eb = check_buf_bounds_dyn(ctx, off64, total_bytes64, elem_size);
    let b0 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(bound_ok, known));
    let mut in_b = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(b0, eb));

    // MTBUF ignores V# DST_SEL and uses identity X000/XY00/XYZ0/XYZW for its format's ncomp.
    let desc = load_priv_u32_table(ctx, desc_tab, fmt);
    let ncomp_sh = ctx.b.shift_right_logical(desc, c4);
    let fmt_ncomp = ctx.b.bitwise_and(ncomp_sh, c7);
    let mut id_sel = c0;
    for (nc, sel_word) in [(1u32, 0x004u32), (2, 0x02C), (3, 0x1AC), (4, 0xFAC)] {
        let cnc = ctx.b.const_u32(nc);
        let eq = ctx.b.iequal(fmt_ncomp, cnc);
        let sw = ctx.b.const_u32(sel_word);
        id_sel = ctx.b.select(eq, sw, id_sel);
    }
    let d3_eff = ctx.b.select(is_mtbuf, id_sel, w3);

    // Align address down to dword boundary and compute bit shift for mid-dword elements.
    let alo = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::UConvert(base_addr));
    let b3 = ctx.b.bitwise_and(alo, c3);
    let bsh = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(b3, c8));
    let b3_64 = ctx.zext_u32_to_u64(b3);
    let aligned = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(base_addr, b3_64));

    // Two-byte typed loads at odd effective addresses read as out-of-bounds.
    let low_bit = ctx.b.bitwise_and(alo, c1);
    let even = ctx.b.iequal(low_bit, c0);
    let not_2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(elem_size, c2));
    let align_ok = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(not_2, even));
    in_b = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(in_b, align_ok));

    let sum1 = ctx.b.iadd(b3, elem_size);
    let sum3 = ctx.b.iadd(sum1, c3);
    let need = ctx.b.shift_right_logical(sum3, c2);
    let full_in_b = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));

    let mut raw_words = [c0; 5];
    if ctx.key.address_guard {
        for (i, slot) in raw_words.iter_mut().enumerate() {
            let ci = ctx.b.const_u32(i as u32);
            let need_i = ctx.b.uless_than(ci, need);
            let ok_i = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(full_in_b, need_i));
            let a_i = addr_plus_u64(ctx, aligned, (i as u64) * 4);
            *slot = psb_load_u32(ctx, a_i, Some(ok_i), glc_dlc);
        }
    } else {
        // Coalesce all 5 dword loads under ONE `if (full_in_b)` diamond: whenever `full_in_b` is
        // true, `elem_size >= 1` so `need >= 1` and `aligned` (dword 0) is guaranteed valid. For
        // dwords `i = 1..5`, redirect `i >= need` reads to `aligned` and select `0`, avoiding
        // 4 extra branches per call site (8 blocks/call after driver inlining).
        let hdr_blk = ctx.b.current_block();
        let body_blk = ctx.b.create_block(Some("fmt_ld_ok"));
        let merge_blk = ctx.b.create_block(Some("fmt_ld_end"));
        ctx.b.set_lane_divergent_guard(body_blk, true);
        ctx.b.selection_merge(merge_blk, SelectionControl::None);
        ctx.b.branch_cond(full_in_b, body_blk, merge_blk);

        ctx.b.switch_to_block(body_blk);
        let mut loaded = [c0; 5];
        loaded[0] = psb_load_u32(ctx, aligned, None, glc_dlc);
        for (i, slot) in loaded.iter_mut().enumerate().skip(1) {
            let ci = ctx.b.const_u32(i as u32);
            let need_i = ctx.b.uless_than(ci, need);
            let delta_c = ctx.b.const_u32((i as u32) * 4);
            let delta_u32 = ctx.b.select(need_i, delta_c, c0);
            let delta_u64 = ctx.zext_u32_to_u64(delta_u32);
            let safe_a = ctx
                .b
                .emit_val(u64_ty, InstFlags::NONE, Op::IAdd(aligned, delta_u64));
            let raw_i = psb_load_u32(ctx, safe_a, None, glc_dlc);
            *slot = ctx.b.select(need_i, raw_i, c0);
        }
        ctx.b.branch(merge_blk);

        ctx.b.switch_to_block(merge_blk);
        for i in 0..5usize {
            raw_words[i] = ctx.b.phi(u32_ty, &[(loaded[i], body_blk), (c0, hdr_blk)]);
        }
    }

    let mut packed = [c0; 4];
    let bsh_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bsh, c0));
    let w1sh0 = ctx.b.isub(c32, bsh);
    let w1sh = ctx.b.bitwise_and(w1sh0, c31);
    for i in 0..4usize {
        let lo_s = ctx.b.shift_right_logical(raw_words[i], bsh);
        let hi_s = ctx.b.shift_left(raw_words[i + 1], w1sh);
        let merged = ctx.b.bitwise_or(lo_s, hi_s);
        packed[i] = ctx.b.select(bsh_nz, merged, raw_words[i]);
    }
    let wvec = ctx.b.composite_construct(v4u32_ty, &packed);

    let is_float_dst1 = test_fmt_bitmask(ctx, fmt, float_fmt_masks());
    let is_int_fmt = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_float_dst1));
    let c_one_f = ctx.b.const_u32(0x3F80_0000);
    let dst1 = ctx.b.select(is_int_fmt, c1, c_one_f);

    let mut outs = [c0; 4];
    for (c, out_slot) in outs.iter_mut().enumerate().take(usize::from(nc)) {
        let off = ctx.b.const_u32(3 * (c as u32));
        let sel = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: d3_eff,
                offset: off,
                count: c3,
            },
        );
        let k = ctx.b.isub(sel, c4);
        let dec = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::FunctionCall {
                func: dec_fn,
                args: SmallVec::from_slice(&[fmt, wvec, k]),
            },
        );
        let cb = ctx.b.select(full_in_b, dec, c0);
        let is_one_sel = ctx.b.iequal(sel, c1);
        let s1 = ctx.b.select(is_one_sel, dst1, c0);
        let picked = ctx.b.uless_than(k, c4);
        *out_slot = ctx.b.select(picked, cb, s1);
    }
    let res = ctx.b.composite_construct(v4u32_ty, &outs);
    ctx.b.ret_val(res);

    ctx.b.switch_to_func(saved_fn);
    ctx.b.switch_to_block(saved_blk);
    ctx.abi.fmt_load_fns[slot][nc_slot] = Some(fid);
    fid
}

/// Outlines `%fmt_store_eval[_coh]` taking `(base_lo, base_hi, off_lo, off_hi, tot_lo, tot_hi,
/// w3, fixed_fmt_arg, act_buf, fc_v4, ic_v4, sic_v4) -> void`.
pub(crate) fn ensure_fmt_store_fn(ctx: &mut LowerCtx<'_>, glc_dlc: bool) -> FuncId {
    let slot = usize::from(glc_dlc);
    if let Some(fid) = ctx.abi.fmt_store_fns[slot] {
        return fid;
    }
    let size_tab = ensure_fmt_size_tab(ctx);
    let enc_tab = ensure_fmt_enc_tab(ctx);
    let enc_chan_fn = ensure_fmt_enc_chan_fn(ctx);

    let saved_fn = ctx.b.current_func();
    let saved_blk = ctx.b.current_block();

    let void_ty = ctx.b.ty_void();
    let u32_ty = ctx.b.ty_u32();
    let f32_ty = ctx.b.ty_f32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let name = if glc_dlc {
        "fmt_store_eval_coh"
    } else {
        "fmt_store_eval"
    };
    let fid = ctx.b.add_function(
        name,
        void_ty,
        &[
            u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, u32_ty, bool_ty, v4u32_ty,
            v4u32_ty, v4u32_ty,
        ],
    );
    ctx.b.switch_to_func(fid);
    let params = ctx.b.module().func(fid).params.clone();
    let base_addr = ctx.pack_u64(params[0], params[1]);
    let off64 = ctx.pack_u64(params[2], params[3]);
    let total_bytes64 = ctx.pack_u64(params[4], params[5]);
    let w3 = params[6];
    let fixed_fmt_arg = params[7];
    let act_buf = params[8];
    let fc_v4 = params[9];
    let ic_v4 = params[10];
    let sic_v4 = params[11];

    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let c5 = ctx.b.const_u32(5);
    let c6 = ctx.b.const_u32(6);
    let c7 = ctx.b.const_u32(7);
    let c12 = ctx.b.const_u32(12);
    let c15 = ctx.b.const_u32(15);
    let c24 = ctx.b.const_u32(24);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let c63 = ctx.b.const_u32(63);
    let c7f = ctx.b.const_u32(0x7F);
    let c80 = ctx.b.const_u32(0x80);
    let c_ff = ctx.b.const_u32(0xFF);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c_all = ctx.b.const_u32(u32::MAX);
    let c_true = ctx.b.const_bool(true);

    let vsharp_fmt = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: w3,
            offset: c12,
            count: c7,
        },
    );
    let mtbuf_bit = ctx.b.bitwise_and(fixed_fmt_arg, c80);
    let is_mtbuf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(mtbuf_bit, c0));
    let not_mtbuf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_mtbuf));
    let ff = ctx.b.bitwise_and(fixed_fmt_arg, c7f);
    let fmt = ctx.b.select(is_mtbuf, ff, vsharp_fmt);

    let elem_size = load_priv_u32_table(ctx, size_tab, fmt);
    let vsharp_nz = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(vsharp_fmt, c0));
    let bound_ok = ctx.b.select(is_mtbuf, vsharp_nz, c_true);
    let known = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(elem_size, c0));
    let eb = check_buf_bounds_dyn(ctx, off64, total_bytes64, elem_size);
    let b0 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(bound_ok, known));
    let in_b = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(b0, eb));

    let mut fc = [c0; 4];
    let mut ic = [c0; 4];
    let mut signed_ic = [c0; 4];
    let mut normalized = [c0; 4];
    for c in 0..4usize {
        fc[c] = ctx.b.composite_extract(u32_ty, fc_v4, &[c as u32]);
        ic[c] = ctx.b.composite_extract(u32_ty, ic_v4, &[c as u32]);
        signed_ic[c] = ctx.b.composite_extract(u32_ty, sic_v4, &[c as u32]);
        let fv = ctx.b.bitcast(f32_ty, fc[c]);
        let isnan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(fv));
        normalized[c] = ctx.b.select(isnan, c0, fc[c]);
    }

    // BGRA swap (0xF2E) and 2-component COMP_SWAP apply to MUBUF only; MTBUF ignores V# DST_SEL.
    let c_fff = ctx.b.const_u32(0xFFF);
    let c_f2e = ctx.b.const_u32(0xF2E);
    let sels = ctx.b.bitwise_and(w3, c_fff);
    let bgra_raw = ctx.b.iequal(sels, c_f2e);
    let is_bgra_sel = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(not_mtbuf, bgra_raw));
    let red = ctx.b.select(is_bgra_sel, normalized[2], normalized[0]);
    let blue = ctx.b.select(is_bgra_sel, normalized[0], normalized[2]);
    let unorm_view = [red, normalized[1], blue, normalized[3]];

    let sx = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: w3,
            offset: c0,
            count: c3,
        },
    );
    let sy = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: w3,
            offset: c3,
            count: c3,
        },
    );
    let sz = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: w3,
            offset: c6,
            count: c3,
        },
    );
    let sy_reg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(sy, c4));
    let sz_reg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(sz, c4));
    let sz_const = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(sz_reg));
    let use_y_mubuf = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(sy_reg, sz_const));
    let use_y = ctx.b.select(is_mtbuf, c_true, use_y_mubuf);
    let sx_ne4 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sx, c4));
    let yz_reg = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(sy_reg, sz_reg));
    let rev2_raw = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(sx_ne4, yz_reg));
    let rev2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(not_mtbuf, rev2_raw));
    let mut swiz2 = |arr: [ValueId; 4]| -> [ValueId; 2] {
        let sec = ctx.b.select(use_y, arr[1], arr[3]);
        let a0 = ctx.b.select(rev2, sec, arr[0]);
        let a1 = ctx.b.select(rev2, arr[0], sec);
        [a0, a1]
    };
    let norm2 = swiz2(normalized);
    let fc2 = swiz2(fc);
    let ic2 = swiz2(ic);
    let sic2 = swiz2(signed_ic);

    let desc = load_priv_u32_table(ctx, enc_tab, fmt);
    let mode = ctx.b.bitwise_and(desc, c15);
    let ncomp_raw = ctx.b.shift_right_logical(desc, c4);
    let fmt_ncomp = ctx.b.bitwise_and(ncomp_raw, c7);
    let bgra_bit = ctx.b.shift_right_logical(desc, c31);
    let is_bgra = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(bgra_bit, c0));
    let is_two = ctx.b.iequal(fmt_ncomp, c2);

    let mut widths = [c0; 4];
    for (i, slot) in widths.iter_mut().enumerate() {
        let sh = ctx.b.const_u32(7 + 6 * (i as u32));
        let r = ctx.b.shift_right_logical(desc, sh);
        *slot = ctx.b.bitwise_and(r, c63);
    }
    let mut offsets = [c0; 4];
    for i in 1..4usize {
        offsets[i] = ctx.b.iadd(offsets[i - 1], widths[i - 1]);
    }

    let c_unorm = ctx.b.const_u32(ENC_UNORM);
    let c_snorm = ctx.b.const_u32(ENC_SNORM);
    let c_u32 = ctx.b.const_u32(ENC_U32);
    let c_uint = ctx.b.const_u32(ENC_UINT);
    let c_i32 = ctx.b.const_u32(ENC_I32);
    let c_sint = ctx.b.const_u32(ENC_SINT);

    let is_unorm = ctx.b.iequal(mode, c_unorm);
    let is_snorm = ctx.b.iequal(mode, c_snorm);
    let is_norm = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_unorm, is_snorm));
    let is_u32 = ctx.b.iequal(mode, c_u32);
    let is_uint = ctx.b.iequal(mode, c_uint);
    let is_int_u = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_u32, is_uint));
    let is_i32 = ctx.b.iequal(mode, c_i32);
    let is_sint = ctx.b.iequal(mode, c_sint);
    let is_int_s = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(is_i32, is_sint));

    let mut words = [c0; 4];
    let chan_dwords: [&[usize]; 4] = [&[0], &[0, 1], &[0, 1, 2], &[0, 1, 3]];
    for c in 0..4usize {
        let ns0 = ctx.b.select(is_bgra, unorm_view[c], normalized[c]);
        let (ns, fs, us, ss) = if c < 2 {
            (
                ctx.b.select(is_two, norm2[c], ns0),
                ctx.b.select(is_two, fc2[c], fc[c]),
                ctx.b.select(is_two, ic2[c], ic[c]),
                ctx.b.select(is_two, sic2[c], signed_ic[c]),
            )
        } else {
            (ns0, fc[c], ic[c], signed_ic[c])
        };
        let s0 = ctx.b.select(is_norm, ns, fs);
        let s1 = ctx.b.select(is_int_u, us, s0);
        let src = ctx.b.select(is_int_s, ss, s1);

        let field = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::FunctionCall {
                func: enc_chan_fn,
                args: SmallVec::from_slice(&[mode, src, widths[c], is_snorm]),
            },
        );
        let cc = ctx.b.const_u32(c as u32);
        let active_c = ctx.b.uless_than(cc, fmt_ncomp);
        let w32 = ctx.b.iequal(widths[c], c32);
        let wlo = ctx.b.bitwise_and(widths[c], c31);
        let one_w = ctx.b.shift_left(c1, wlo);
        let m1 = ctx.b.isub(one_w, c1);
        let mask = ctx.b.select(w32, c_all, m1);
        let masked = ctx.b.bitwise_and(field, mask);
        let bo = ctx.b.bitwise_and(offsets[c], c31);
        let shifted = ctx.b.shift_left(masked, bo);
        let contrib = ctx.b.select(active_c, shifted, c0);
        if c == 0 {
            words[0] = contrib;
        } else {
            let wi = ctx.b.shift_right_logical(offsets[c], c5);
            for &j in chan_dwords[c] {
                let cj = ctx.b.const_u32(j as u32);
                let hit = ctx.b.iequal(wi, cj);
                let part = ctx.b.select(hit, contrib, c0);
                words[j] = ctx.b.bitwise_or(words[j], part);
            }
        }
    }

    let full_ok = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(act_buf, in_b));

    for (k, &w) in words.iter().enumerate() {
        let thresh = ctx.b.const_u32(4 * (k as u32 + 1));
        let big = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(elem_size, thresh));
        let ok_k = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(full_ok, big));
        let a_k = addr_plus_u64(ctx, base_addr, (k as u64) * 4);
        psb_store_u32(ctx, a_k, w, Some(ok_k), glc_dlc);
    }

    // Sub-dword (1- or 2-byte) element: race-free atomic CAS loop into dword-aligned address.
    let sm1 = ctx.b.isub(elem_size, c1);
    let is_small = ctx.b.uless_than(sm1, c2);
    let alo = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::UConvert(base_addr));
    let low_bit = ctx.b.bitwise_and(alo, c1);
    let even = ctx.b.iequal(low_bit, c0);
    let not_2 = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(elem_size, c2));
    let align_ok = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(not_2, even));
    let small_ok = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(is_small, align_ok));
    let do_small = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(full_ok, small_ok));
    let lo3 = ctx.b.bitwise_and(alo, c3);
    let lo3_64 = ctx.zext_u32_to_u64(lo3);
    let aligned = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(base_addr, lo3_64));
    let small_guard = combine_addr_guard(ctx, aligned, Some(do_small)).unwrap_or(do_small);

    let sm_blk = ctx.b.create_block(Some("fmtst_sub"));
    let end_blk = ctx.b.create_block(Some("fmtst_sub_end"));
    ctx.b.set_lane_divergent_guard(sm_blk, true);
    ctx.b.selection_merge(end_blk, SelectionControl::None);
    ctx.b.branch_cond(small_guard, sm_blk, end_blk);

    ctx.b.switch_to_block(sm_blk);
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;
    let sh8 = ctx.b.shift_left(lo3, c3);
    let sh24 = ctx.b.bitwise_and(sh8, c24);
    let is_one = ctx.b.iequal(elem_size, c1);
    let mk = ctx.b.select(is_one, c_ff, c_ffff);
    let mks = ctx.b.shift_left(mk, sh24);
    let val_m = ctx.b.bitwise_and(words[0], mk);
    let vs = ctx.b.shift_left(val_m, sh24);
    let ptr_st = ctx.b.emit_val(
        ctx.abi.psb_u32_ptr_ty,
        InstFlags::NONE,
        Op::ConvertUToPtr(aligned),
    );
    let elem_ptr = ctx
        .b
        .access_chain(ctx.abi.psb_u32_elem_ptr_ty, ptr_st, &[c0], InstFlags::NONE);
    emit_atomic_masked_rmw_cas(ctx, elem_ptr, Scope::Device, mks, vs);
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
    ctx.b.ret();

    ctx.b.switch_to_func(saved_fn);
    ctx.b.switch_to_block(saved_blk);
    ctx.abi.fmt_store_fns[slot] = Some(fid);
    fid
}

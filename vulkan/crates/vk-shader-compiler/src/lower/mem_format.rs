//! Formatted `MUBUF` (`buffer_{load,store}_format_*`) and `MTBUF` (`tbuffer_{load,store}_format_*`)
//! lowering with `SQ_RSRC_BUF.TYPE == 0` guard, `sext48`, element-size bounds checking,
//! mid-dword alignment/shifting, `DST_SEL` swizzle, D16 packing/unpacking, BGRA / 2-component
//! swap, and atomic sub-dword RMW for 1/2-byte stores.

use smallvec::SmallVec;
use vk_rdna_decode::{Encoding, MachineInst, Opcode};
use vk_spv_ir::{GlslOp, InstFlags, MemorySemantics, Op, Scope, SelectionControl, ValueId};

use super::LowerCtx;
use super::mem::{addr_plus_u64, combine_addr_guard, psb_load_u32, psb_store_u32};
use super::mem_format_fns::{ensure_fmt_dec_fn, ensure_fmt_enc_chan_fn};
use super::mem_format_tables::{
    ENC_I32, ENC_SINT, ENC_SNORM, ENC_U32, ENC_UINT, ENC_UNORM, ensure_fmt_enc_tab,
    ensure_fmt_size_tab, f16_bits, f32_fmt_masks, float_fmt_masks, format_entry,
    load_priv_u32_table, mem_f16, norm_fmt_masks, signed_int_fmt_masks, test_fmt_bitmask,
};
use crate::error::CompileError;

/// Shared pre-computed `MUBUF`/`MTBUF` address & resource-descriptor values from `lower_buffer`.
pub(crate) struct BufAddrCtx {
    pub w3: ValueId,
    pub off64: ValueId,
    pub total_bytes64: ValueId,
    pub base_addr: ValueId,
    pub act_buf: ValueId,
    pub glc_dlc: bool,
}

/// Returns `true` if `op` is any formatted `MUBUF` or `MTBUF` load/store instruction.
pub(crate) fn is_formatted_buffer_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::BufferLoadFormatX
            | Opcode::BufferLoadFormatXy
            | Opcode::BufferLoadFormatXyz
            | Opcode::BufferLoadFormatXyzw
            | Opcode::BufferLoadFormatD16X
            | Opcode::BufferLoadFormatD16Xy
            | Opcode::BufferLoadFormatD16Xyz
            | Opcode::BufferLoadFormatD16Xyzw
            | Opcode::BufferLoadFormatD16HiX
            | Opcode::BufferStoreFormatX
            | Opcode::BufferStoreFormatXy
            | Opcode::BufferStoreFormatXyz
            | Opcode::BufferStoreFormatXyzw
            | Opcode::BufferStoreFormatD16X
            | Opcode::BufferStoreFormatD16Xy
            | Opcode::BufferStoreFormatD16Xyz
            | Opcode::BufferStoreFormatD16Xyzw
            | Opcode::BufferStoreFormatD16HiX
            | Opcode::TbufferLoadFormatX
            | Opcode::TbufferLoadFormatXy
            | Opcode::TbufferLoadFormatXyz
            | Opcode::TbufferLoadFormatXyzw
            | Opcode::TbufferLoadFormatD16X
            | Opcode::TbufferLoadFormatD16Xy
            | Opcode::TbufferLoadFormatD16Xyz
            | Opcode::TbufferLoadFormatD16Xyzw
            | Opcode::TbufferStoreFormatX
            | Opcode::TbufferStoreFormatXy
            | Opcode::TbufferStoreFormatXyz
            | Opcode::TbufferStoreFormatXyzw
            | Opcode::TbufferStoreFormatD16X
            | Opcode::TbufferStoreFormatD16Xy
            | Opcode::TbufferStoreFormatD16Xyz
            | Opcode::TbufferStoreFormatD16Xyzw
    )
}

fn fmt_op_info(op: Opcode) -> (bool, u8, bool, bool) {
    let name = op.name();
    let is_store = name.contains("_store_");
    let is_d16 = name.contains("_d16_");
    let is_d16_hi = name.contains("_d16_hi_");
    let ncomp = match name.rsplit('_').next().unwrap_or("x") {
        "x" => 1u8,
        "xy" => 2,
        "xyz" => 3,
        _ => 4,
    };
    (is_store, ncomp, is_d16, is_d16_hi)
}

/// Lowers any formatted `MUBUF` or `MTBUF` load/store instruction.
pub(crate) fn lower_formatted_buffer(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    buf: &BufAddrCtx,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let (is_store, ncomp, is_d16, is_d16_hi) = fmt_op_info(inst.opcode);
    let fixed_fmt = if inst.encoding == Encoding::Mtbuf {
        let raw = flags.mtbuf_format & 0x7F;
        // Hardware default for MTBUF format field 0 is invalid; 1..=77 are valid GFX10 formats.
        Some(raw)
    } else {
        None
    };

    if is_store {
        lower_fmt_store(ctx, inst, buf, ncomp, is_d16, is_d16_hi, fixed_fmt)
    } else {
        lower_fmt_load(ctx, inst, buf, ncomp, is_d16, is_d16_hi, fixed_fmt)
    }
}

/// Checks element-level bounds: `off64 + elem_size <= total_bytes64` (wrapping-safe via
/// `elem_size <= total_bytes64 && off64 <= total_bytes64 - elem_size`).
fn check_elem_bounds(
    ctx: &mut LowerCtx<'_>,
    off64: ValueId,
    total_bytes64: ValueId,
    elem_size_u32: ValueId,
) -> ValueId {
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let sz64 = ctx.zext_u32_to_u64(elem_size_u32);
    let fits = ctx.b.emit_val(
        bool_ty,
        InstFlags::NONE,
        Op::ULessThanEqual(sz64, total_bytes64),
    );
    let lim = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(total_bytes64, sz64));
    let in_lim = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::ULessThanEqual(off64, lim));
    ctx.b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(fits, in_lim))
}

fn lower_fmt_load(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    buf: &BufAddrCtx,
    ncomp: u8,
    is_d16: bool,
    is_d16_hi: bool,
    fixed_fmt: Option<u8>,
) -> Result<(), CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let c0 = ctx.b.const_u32(0);
    let c1 = ctx.b.const_u32(1);
    let c2 = ctx.b.const_u32(2);
    let c3 = ctx.b.const_u32(3);
    let c4 = ctx.b.const_u32(4);
    let c7 = ctx.b.const_u32(7);
    let c8 = ctx.b.const_u32(8);
    let c12 = ctx.b.const_u32(12);
    let c16 = ctx.b.const_u32(16);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);

    let vsharp_fmt = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: buf.w3,
            offset: c12,
            count: c7,
        },
    );

    let size_tab = ensure_fmt_size_tab(ctx);
    let (fmt, elem_size, mut in_b, d3_eff) = if let Some(ff) = fixed_fmt {
        let bound = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(vsharp_fmt, c0));
        let entry = format_entry(ff);
        let sz_val = entry.map_or(0u32, |e| u32::from(e.size));
        let sz = ctx.b.const_u32(sz_val);
        let known = ctx.b.const_bool(sz_val != 0);
        let eb = check_elem_bounds(ctx, buf.off64, buf.total_bytes64, sz);
        let b1 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(bound, known));
        let b2 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(b1, eb));
        // MTBUF ignores V# DST_SEL and uses identity X000/XY00/XYZ0/XYZW for its channel count.
        let nc_fmt = entry.map_or(0usize, |e| usize::from(e.ncomp));
        let mut id_sel = 0u32;
        for c in 0..nc_fmt {
            id_sel |= (4 + c as u32) << (3 * c as u32);
        }
        (ctx.b.const_u32(u32::from(ff)), sz, b2, ctx.b.const_u32(id_sel))
    } else {
        let sz = load_priv_u32_table(ctx, size_tab, vsharp_fmt);
        let known = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sz, c0));
        let eb = check_elem_bounds(ctx, buf.off64, buf.total_bytes64, sz);
        let b1 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(known, eb));
        (vsharp_fmt, sz, b1, buf.w3)
    };

    // Align address down to dword boundary and compute bit shift for mid-dword elements.
    let alo = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::UConvert(buf.base_addr));
    let b3 = ctx.b.bitwise_and(alo, c3);
    let bsh = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(b3, c8));
    let b3_64 = ctx.zext_u32_to_u64(b3);
    let aligned = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(buf.base_addr, b3_64));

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
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(buf.act_buf, in_b));

    let mut raw_words = [c0; 5];
    for (i, slot) in raw_words.iter_mut().enumerate() {
        let ci = ctx.b.const_u32(i as u32);
        let need_i = ctx.b.uless_than(ci, need);
        let ok_i = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(full_in_b, need_i));
        let a_i = addr_plus_u64(ctx, aligned, (i as u64) * 4);
        *slot = psb_load_u32(ctx, a_i, Some(ok_i), buf.glc_dlc);
    }

    // Shift the 5-dword window down by `bsh` so dword 0 starts at the element's first byte.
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

    let dec_fn = ensure_fmt_dec_fn(ctx);
    let is_float_dst1 = test_fmt_bitmask(ctx, fmt, float_fmt_masks());
    let is_int_fmt = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_float_dst1));
    let c_one_f = ctx.b.const_u32(0x3F80_0000);
    let dst1 = ctx.b.select(is_int_fmt, c1, c_one_f);

    let mut outs = [c0; 4];
    for (c, out_slot) in outs.iter_mut().enumerate().take(usize::from(ncomp)) {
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
        let r = ctx.b.select(picked, cb, s1);
        *out_slot = r;
        if !is_d16 {
            ctx.write_op_u32_offset(inst.dst, c as u8, r);
        }
    }

    if is_d16 {
        let is_signed = test_fmt_bitmask(ctx, fmt, signed_int_fmt_masks());
        let is_norm = test_fmt_bitmask(ctx, fmt, norm_fmt_masks());
        let is_f32 = test_fmt_bitmask(ctx, fmt, f32_fmt_masks());
        let mut i = 0usize;
        while i < usize::from(ncomp) {
            let reg_off = (i / 2) as u8;
            let lo = outs[i];
            let il = d16_int_half(ctx, lo, is_signed);
            let fl = d16_norm_f16(ctx, lo, is_norm, is_f32);
            if i + 1 == usize::from(ncomp) {
                let half = ctx.b.select(is_int_fmt, il, fl);
                let old = ctx.read_op_u32_offset(inst.dst, reg_off, false);
                let bit_pos = if is_d16_hi { c16 } else { c0 };
                let ins = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldInsert {
                        base: old,
                        insert: half,
                        offset: bit_pos,
                        count: c16,
                    },
                );
                ctx.write_op_u32_offset(inst.dst, reg_off, ins);
            } else {
                let hi = outs[i + 1];
                let ih = d16_int_half(ctx, hi, is_signed);
                let fh = d16_norm_f16(ctx, hi, is_norm, is_f32);
                let ih_s = ctx.b.shift_left(ih, c16);
                let pi = ctx.b.bitwise_or(il, ih_s);
                let fh_s = ctx.b.shift_left(fh, c16);
                let pf = ctx.b.bitwise_or(fl, fh_s);
                let r = ctx.b.select(is_int_fmt, pi, pf);
                ctx.write_op_u32_offset(inst.dst, reg_off, r);
            }
            i += 2;
        }
    }
    Ok(())
}

fn d16_int_half(ctx: &mut LowerCtx<'_>, word: ValueId, is_signed: ValueId) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let uns = ctx
        .b
        .glsl(u32_ty, GlslOp::UMin, &[word, c_ffff], InstFlags::NONE);
    let wi = ctx.b.bitcast(i32_ty, word);
    let c_min = ctx.b.const_i32(-32768);
    let c_max = ctx.b.const_i32(32767);
    let scl = ctx
        .b
        .glsl(i32_ty, GlslOp::SClamp, &[wi, c_min, c_max], InstFlags::NONE);
    let su = ctx.b.bitcast(u32_ty, scl);
    let s16 = ctx.b.bitwise_and(su, c_ffff);
    ctx.b.select(is_signed, s16, uns)
}

fn d16_norm_f16(
    ctx: &mut LowerCtx<'_>,
    bits: ValueId,
    is_norm: ValueId,
    is_f32: ValueId,
) -> ValueId {
    let f32_ty = ctx.b.ty_f32();
    let bool_ty = ctx.b.ty_bool();
    let f = ctx.b.bitcast(f32_ty, bits);
    let h_rne = f16_bits(ctx, f, false);
    let h_rtz = mem_f16(ctx, f);
    let h = ctx.b.select(is_f32, h_rtz, h_rne);

    // Exact D16_NORM_HALFWAY correction (0x3F7FF000 & 0x3F7FB000): step 1 ulp toward zero.
    let c_abs = ctx.b.const_u32(0x7FFF_FFFF);
    let c_hw0 = ctx.b.const_u32(0x3F7F_F000);
    let c_hw1 = ctx.b.const_u32(0x3F7F_B000);
    let c1 = ctx.b.const_u32(1);
    let mag = ctx.b.bitwise_and(bits, c_abs);
    let a = ctx.b.iequal(mag, c_hw0);
    let b = ctx.b.iequal(mag, c_hw1);
    let hit = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(a, b));
    let both = ctx
        .b
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(hit, is_norm));
    let dn = ctx.b.isub(h, c1);
    ctx.b.select(both, dn, h)
}

#[allow(clippy::too_many_arguments)]
fn lower_fmt_store(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    buf: &BufAddrCtx,
    ncomp: u8,
    is_d16: bool,
    is_d16_hi: bool,
    fixed_fmt: Option<u8>,
) -> Result<(), CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let u64_ty = ctx.b.ty_u64();
    let bool_ty = ctx.b.ty_bool();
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
    let c16 = ctx.b.const_u32(16);
    let c24 = ctx.b.const_u32(24);
    let c31 = ctx.b.const_u32(31);
    let c32 = ctx.b.const_u32(32);
    let c63 = ctx.b.const_u32(63);
    let c_ff = ctx.b.const_u32(0xFF);
    let c_ffff = ctx.b.const_u32(0xFFFF);
    let c_all = ctx.b.const_u32(u32::MAX);

    let vsharp_fmt = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: buf.w3,
            offset: c12,
            count: c7,
        },
    );

    let size_tab = ensure_fmt_size_tab(ctx);
    let (fmt, elem_size, in_b) = if let Some(ff) = fixed_fmt {
        let bound = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(vsharp_fmt, c0));
        let sz_val = format_entry(ff).map_or(0u32, |e| u32::from(e.size));
        let sz = ctx.b.const_u32(sz_val);
        let known = ctx.b.const_bool(sz_val != 0);
        let eb = check_elem_bounds(ctx, buf.off64, buf.total_bytes64, sz);
        let b1 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(bound, known));
        let b2 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(b1, eb));
        (ctx.b.const_u32(u32::from(ff)), sz, b2)
    } else {
        let sz = load_priv_u32_table(ctx, size_tab, vsharp_fmt);
        let known = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sz, c0));
        let eb = check_elem_bounds(ctx, buf.off64, buf.total_bytes64, sz);
        let b1 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(known, eb));
        (vsharp_fmt, sz, b1)
    };

    // Read source components (vdata is in `inst.dst2` for MUBUF/MTBUF stores).
    let mut fc = [c0; 4];
    let mut ic = [c0; 4];
    let mut signed_ic = [c0; 4];
    let mut normalized = [c0; 4];
    for c in 0..usize::from(ncomp) {
        let (f_bits, i_bits, s_bits) = if is_d16 {
            let r = ctx.read_op_u32_offset(inst.dst2, (c / 2) as u8, false);
            let hi_half = is_d16_hi || (c % 2 == 1);
            let off = if hi_half { c16 } else { c0 };
            let iv = ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: r,
                    offset: off,
                    count: c16,
                },
            );
            let r_i = ctx.b.bitcast(i32_ty, r);
            let sv_i = ctx.b.emit_val(
                i32_ty,
                InstFlags::NONE,
                Op::BitFieldSExtract {
                    base: r_i,
                    offset: off,
                    count: c16,
                },
            );
            let sv = ctx.b.bitcast(u32_ty, sv_i);
            let v2 = ctx
                .b
                .glsl(v2f32_ty, GlslOp::UnpackHalf2x16, &[iv], InstFlags::NONE);
            let fv = ctx.b.composite_extract(f32_ty, v2, &[0]);
            (ctx.b.bitcast(u32_ty, fv), iv, sv)
        } else {
            let u = ctx.read_op_u32_offset(inst.dst2, c as u8, false);
            (u, u, u)
        };
        fc[c] = f_bits;
        ic[c] = i_bits;
        signed_ic[c] = s_bits;
        let fv = ctx.b.bitcast(f32_ty, f_bits);
        let isnan = ctx.b.emit_val(bool_ty, InstFlags::NONE, Op::IsNan(fv));
        normalized[c] = ctx.b.select(isnan, c0, f_bits);
    }

    // BGRA swap (B8G8R8A8 / A2R10G10B10 with V# selectors Z,Y,X,W == 0xF2E) applies to MUBUF
    // only; MTBUF ignores V# DST_SEL (consistent with lower_fmt_load).
    let unorm_view = if fixed_fmt.is_none() {
        let c_fff = ctx.b.const_u32(0xFFF);
        let c_f2e = ctx.b.const_u32(0xF2E);
        let sels = ctx.b.bitwise_and(buf.w3, c_fff);
        let is_bgra_sel = ctx.b.iequal(sels, c_f2e);
        let red = ctx.b.select(is_bgra_sel, normalized[2], normalized[0]);
        let blue = ctx.b.select(is_bgra_sel, normalized[0], normalized[2]);
        [red, normalized[1], blue, normalized[3]]
    } else {
        normalized
    };

    // 2-component MUBUF COMP_SWAP inferred from DST_SEL_X/Y/Z.
    let (norm2, fc2, ic2, sic2) = if fixed_fmt.is_none() {
        let sx = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: buf.w3,
                offset: c0,
                count: c3,
            },
        );
        let sy = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: buf.w3,
                offset: c3,
                count: c3,
            },
        );
        let sz = ctx.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::BitFieldUExtract {
                base: buf.w3,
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
        let use_y = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(sy_reg, sz_const));
        let sx_ne4 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(sx, c4));
        let yz_reg = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalOr(sy_reg, sz_reg));
        let rev2 = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(sx_ne4, yz_reg));
        let mut swiz2 = |arr: [ValueId; 4]| -> [ValueId; 2] {
            let sec = ctx.b.select(use_y, arr[1], arr[3]);
            let a0 = ctx.b.select(rev2, sec, arr[0]);
            let a1 = ctx.b.select(rev2, arr[0], sec);
            [a0, a1]
        };
        (
            swiz2(normalized),
            swiz2(fc),
            swiz2(ic),
            swiz2(signed_ic),
        )
    } else {
        (
            [normalized[0], normalized[1]],
            [fc[0], fc[1]],
            [ic[0], ic[1]],
            [signed_ic[0], signed_ic[1]],
        )
    };

    // Encode all 4 channels via table-driven `%fmt_enc_tab` + `%fmt_enc_chan`.
    let enc_tab = ensure_fmt_enc_tab(ctx);
    let enc_chan_fn = ensure_fmt_enc_chan_fn(ctx);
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
        .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(buf.act_buf, in_b));

    // Store whole dwords (`elem_size >= 4 * (k + 1)`).
    for (k, &w) in words.iter().enumerate() {
        let thresh = ctx.b.const_u32(4 * (k as u32 + 1));
        let big = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::UGreaterThanEqual(elem_size, thresh));
        let ok_k = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(full_ok, big));
        let a_k = addr_plus_u64(ctx, buf.base_addr, (k as u64) * 4);
        psb_store_u32(ctx, a_k, w, Some(ok_k), buf.glc_dlc);
    }

    // Sub-dword (1- or 2-byte) element: atomic AND + OR into dword-aligned address so neighbours survive.
    // Two-byte typed stores at odd effective addresses are treated as out-of-bounds (matching lower_fmt_load).
    let sm1 = ctx.b.isub(elem_size, c1);
    let is_small = ctx.b.uless_than(sm1, c2);
    let alo = ctx
        .b
        .emit_val(u32_ty, InstFlags::NONE, Op::UConvert(buf.base_addr));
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
        .emit_val(u64_ty, InstFlags::NONE, Op::ISub(buf.base_addr, lo3_64));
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
    let inv = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mks));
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
    let _ = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicAnd {
            ptr: elem_ptr,
            scope: Scope::Device,
            semantics: MemorySemantics::NONE,
            value: inv,
        },
    );
    let _ = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicOr {
            ptr: elem_ptr,
            scope: Scope::Device,
            semantics: MemorySemantics::NONE,
            value: vs,
        },
    );
    ctx.b.branch(end_blk);

    ctx.b.switch_to_block(end_blk);
    Ok(())
}

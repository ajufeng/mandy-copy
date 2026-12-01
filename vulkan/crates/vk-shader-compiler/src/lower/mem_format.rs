//! Formatted `MUBUF` (`buffer_{load,store}_format_*`) and `MTBUF` (`tbuffer_{load,store}_format_*`)
//! lowering dispatch, D16 packing/unpacking, and calls to outlined module helpers in `mem_format_ops`.

use smallvec::SmallVec;
use vk_rdna_decode::{Encoding, MachineInst, Opcode};
use vk_spv_ir::{GlslOp, InstFlags, Op, ValueId};

use super::LowerCtx;
use super::mem_format_ops::{ensure_fmt_load_fn, ensure_fmt_store_fn};
use super::mem_format_tables::{
    f16_bits, f32_fmt_masks, float_fmt_masks, mem_f16, norm_fmt_masks, signed_int_fmt_masks,
    test_fmt_bitmask,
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

/// Splits a `U64` value into `(lo: U32, hi: U32)` so outlined helpers never take `U64` params
/// (preserving 100% `lower_addr64` zero-`Int64` elimination).
fn unpack_u64(ctx: &mut LowerCtx<'_>, v64: ValueId) -> (ValueId, ValueId) {
    let u32_ty = ctx.b.ty_u32();
    let u64_ty = ctx.b.ty_u64();
    let c32 = ctx.b.const_u32(32);
    let lo = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(v64));
    let hi64 = ctx
        .b
        .emit_val(u64_ty, InstFlags::NONE, Op::ShiftRightLogical(v64, c32));
    let hi = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::UConvert(hi64));
    (lo, hi)
}

/// Lowers any formatted `MUBUF` or `MTBUF` load/store instruction via shared outlined helpers.
pub(crate) fn lower_formatted_buffer(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
    buf: &BufAddrCtx,
) -> Result<(), CompileError> {
    let flags = inst.mem_flags();
    let (is_store, ncomp, is_d16, is_d16_hi) = fmt_op_info(inst.opcode);
    let fixed_fmt = if inst.encoding == Encoding::Mtbuf {
        Some(flags.mtbuf_format & 0x7F)
    } else {
        None
    };

    if is_store {
        ctx.record_buffer_write_vsharp(inst.src[1]);
        lower_fmt_store(ctx, inst, buf, ncomp, is_d16, is_d16_hi, fixed_fmt)
    } else {
        lower_fmt_load(ctx, inst, buf, ncomp, is_d16, is_d16_hi, fixed_fmt)
    }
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
    ctx.uses_psb = true;
    if buf.glc_dlc {
        ctx.has_coherent_mem_op = true;
    }
    let u32_ty = ctx.b.ty_u32();
    let bool_ty = ctx.b.ty_bool();
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);

    let load_fn = ensure_fmt_load_fn(ctx, buf.glc_dlc, ncomp);
    let (base_lo, base_hi) = unpack_u64(ctx, buf.base_addr);
    let (off_lo, off_hi) = unpack_u64(ctx, buf.off64);
    let (tot_lo, tot_hi) = unpack_u64(ctx, buf.total_bytes64);
    let ff_arg = ctx
        .b
        .const_u32(fixed_fmt.map_or(0u32, |ff| 0x80 | u32::from(ff)));
    let out_vec = ctx.b.emit_val(
        v4u32_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: load_fn,
            args: SmallVec::from_slice(&[
                base_lo,
                base_hi,
                off_lo,
                off_hi,
                tot_lo,
                tot_hi,
                buf.w3,
                ff_arg,
                buf.act_buf,
            ]),
        },
    );

    let mut outs = [ctx.b.const_u32(0); 4];
    for (c, out_slot) in outs.iter_mut().enumerate().take(usize::from(ncomp)) {
        let r = ctx.b.composite_extract(u32_ty, out_vec, &[c as u32]);
        *out_slot = r;
        if !is_d16 {
            ctx.write_op_u32_offset(inst.dst, c as u8, r);
        }
    }

    if is_d16 {
        let c0 = ctx.b.const_u32(0);
        let c7 = ctx.b.const_u32(7);
        let c12 = ctx.b.const_u32(12);
        let c16 = ctx.b.const_u32(16);
        let fmt = if let Some(ff) = fixed_fmt {
            ctx.b.const_u32(u32::from(ff))
        } else {
            ctx.b.emit_val(
                u32_ty,
                InstFlags::NONE,
                Op::BitFieldUExtract {
                    base: buf.w3,
                    offset: c12,
                    count: c7,
                },
            )
        };
        let is_float_dst1 = test_fmt_bitmask(ctx, fmt, float_fmt_masks());
        let is_int_fmt = ctx
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(is_float_dst1));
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
    ctx.uses_psb = true;
    ctx.has_mem_write = true;
    ctx.has_coherent_mem_op = true;

    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let f32_ty = ctx.b.ty_f32();
    let v2f32_ty = ctx.b.ty_vec(f32_ty, 2);
    let v4u32_ty = ctx.b.ty_vec(u32_ty, 4);
    let c0 = ctx.b.const_u32(0);
    let c16 = ctx.b.const_u32(16);

    let mut fc = [c0; 4];
    let mut ic = [c0; 4];
    let mut signed_ic = [c0; 4];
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
    }

    let fc_v4 = ctx.b.composite_construct(v4u32_ty, &fc);
    let ic_v4 = ctx.b.composite_construct(v4u32_ty, &ic);
    let sic_v4 = ctx.b.composite_construct(v4u32_ty, &signed_ic);

    let store_fn = ensure_fmt_store_fn(ctx, buf.glc_dlc);
    let (base_lo, base_hi) = unpack_u64(ctx, buf.base_addr);
    let (off_lo, off_hi) = unpack_u64(ctx, buf.off64);
    let (tot_lo, tot_hi) = unpack_u64(ctx, buf.total_bytes64);
    let ff_arg = ctx
        .b
        .const_u32(fixed_fmt.map_or(0u32, |ff| 0x80 | u32::from(ff)));

    let void_ty = ctx.b.ty_void();
    let _ = ctx.b.emit_val(
        void_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: store_fn,
            args: SmallVec::from_slice(&[
                base_lo,
                base_hi,
                off_lo,
                off_hi,
                tot_lo,
                tot_hi,
                buf.w3,
                ff_arg,
                buf.act_buf,
                fc_v4,
                ic_v4,
                sic_v4,
            ]),
        },
    );
    Ok(())
}

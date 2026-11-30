//! Integer, bitwise, bitfield, carry, and integer dot-product VALU lowering.

use vk_rdna_decode::{Encoding, MachineInst, Opcode};
use vk_spv_ir::{GlslOp, InstFlags, Op, ValueId};

use super::LowerCtx;
use super::scalar_ops::{
    iadd_carry_ty, shift_left_64_pair, shift_right_arith_64_pair, shift_right_logical_64_pair,
};
use super::valu_helpers::{
    default_vcc_op, emit_dot4_fallback, perm_select_byte, read_valu_src_u32, write_valu_dst_u32,
};
use crate::error::CompileError;
use crate::wave::WaveOps;

/// Lowers integer, bitwise, carry, bitfield, and VOP3P `dot4` VALU instructions.
/// Returns `Ok(true)` if handled.
pub(crate) fn try_lower_valu_int(
    ctx: &mut LowerCtx<'_>,
    inst: &MachineInst,
) -> Result<bool, CompileError> {
    let u32_ty = ctx.b.ty_u32();
    let i32_ty = ctx.b.ty_i32();
    let bool_ty = ctx.b.ty_bool();
    let read_s0 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_u32(ctx, inst, 0) };
    let read_s1 = |ctx: &mut LowerCtx<'_>| -> ValueId { read_valu_src_u32(ctx, inst, 1) };

    let mods = inst.valu_mods();
    match inst.opcode {
        Opcode::VAddNcU32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let r = if mods.clamp {
                let pair_ty = iadd_carry_ty(ctx);
                let st = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(a, b));
                let sum = ctx.b.composite_extract(u32_ty, st, &[0]);
                let carry = ctx.b.composite_extract(u32_ty, st, &[1]);
                let c0 = ctx.b.const_u32(0);
                let cmax = ctx.b.const_u32(u32::MAX);
                let ovf = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(carry, c0));
                ctx.b.select(ovf, cmax, sum)
            } else {
                ctx.b.iadd(a, b)
            };
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VSubNcU32 | Opcode::VSubrevNcU32 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let (lhs, rhs) = if inst.opcode == Opcode::VSubrevNcU32 {
                (s1, s0)
            } else {
                (s0, s1)
            };
            let r = if mods.clamp {
                let c0 = ctx.b.const_u32(0);
                if lhs == rhs {
                    c0
                } else {
                    let under = ctx.b.uless_than(lhs, rhs);
                    let diff = ctx.b.isub(lhs, rhs);
                    ctx.b.select(under, c0, diff)
                }
            } else {
                ctx.b.isub(lhs, rhs)
            };
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VAddCoU32 | Opcode::VAddCoCiU32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let pair_ty = iadd_carry_ty(ctx);
            let st1 = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(a, b));
            let s1 = ctx.b.composite_extract(u32_ty, st1, &[0]);
            let c1 = ctx.b.composite_extract(u32_ty, st1, &[1]);
            let (sum, carry_u32) = if inst.opcode == Opcode::VAddCoCiU32 {
                let cin_op = if !inst.src[2].is_none() {
                    inst.src[2]
                } else {
                    default_vcc_op(ctx.key.program_wave)
                };
                let cin_mask = ctx.read_op_mask(cin_op);
                let cin_bool = ctx
                    .wave
                    .exec_restore(&mut ctx.b, &mut ctx.wave_state, cin_mask);
                let c_one = ctx.b.const_u32(1);
                let c_zero = ctx.b.const_u32(0);
                let cin = ctx.b.select(cin_bool, c_one, c_zero);
                let st2 = ctx
                    .b
                    .emit_val(pair_ty, InstFlags::NONE, Op::IAddCarry(s1, cin));
                let s2 = ctx.b.composite_extract(u32_ty, st2, &[0]);
                let c2 = ctx.b.composite_extract(u32_ty, st2, &[1]);
                (s2, ctx.b.bitwise_or(c1, c2))
            } else {
                (s1, c1)
            };
            ctx.write_op_u32(inst.dst, sum);
            let c0 = ctx.b.const_u32(0);
            let carry_bool = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(carry_u32, c0));
            let active = ctx.read_active();
            let carry_mask =
                ctx.wave
                    .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, carry_bool, active);
            let carry_dst = if !inst.dst2.is_none() {
                inst.dst2
            } else {
                default_vcc_op(ctx.key.program_wave)
            };
            ctx.write_op_mask(carry_dst, carry_mask);
        }
        Opcode::VSubCoU32
        | Opcode::VSubCoCiU32
        | Opcode::VSubrevCoU32
        | Opcode::VSubrevCoCiU32 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let (a, b) = if matches!(inst.opcode, Opcode::VSubrevCoU32 | Opcode::VSubrevCoCiU32) {
                (s1, s0)
            } else {
                (s0, s1)
            };
            let pair_ty = iadd_carry_ty(ctx);
            // Guard AMD Windows LLPC crash on `OpISubBorrow %x %x` (docs/design.md:379).
            let (d1, b1) = if a == b {
                let c0 = ctx.b.const_u32(0);
                (c0, c0)
            } else {
                let st1 = ctx.b.emit_val(pair_ty, InstFlags::NONE, Op::ISubBorrow(a, b));
                (
                    ctx.b.composite_extract(u32_ty, st1, &[0]),
                    ctx.b.composite_extract(u32_ty, st1, &[1]),
                )
            };
            let has_ci = matches!(inst.opcode, Opcode::VSubCoCiU32 | Opcode::VSubrevCoCiU32);
            let (diff, borrow_u32) = if has_ci {
                let bin_op = if !inst.src[2].is_none() {
                    inst.src[2]
                } else {
                    default_vcc_op(ctx.key.program_wave)
                };
                let bin_mask = ctx.read_op_mask(bin_op);
                let bin_bool = ctx
                    .wave
                    .exec_restore(&mut ctx.b, &mut ctx.wave_state, bin_mask);
                let c_one = ctx.b.const_u32(1);
                let c_zero = ctx.b.const_u32(0);
                let bin = ctx.b.select(bin_bool, c_one, c_zero);
                let (d2, b2) = if d1 == bin {
                    (c_zero, c_zero)
                } else {
                    let st2 = ctx
                        .b
                        .emit_val(pair_ty, InstFlags::NONE, Op::ISubBorrow(d1, bin));
                    (
                        ctx.b.composite_extract(u32_ty, st2, &[0]),
                        ctx.b.composite_extract(u32_ty, st2, &[1]),
                    )
                };
                (d2, ctx.b.bitwise_or(b1, b2))
            } else {
                (d1, b1)
            };
            ctx.write_op_u32(inst.dst, diff);
            let c0 = ctx.b.const_u32(0);
            let borrow_bool = ctx
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(borrow_u32, c0));
            let active = ctx.read_active();
            let borrow_mask =
                ctx.wave
                    .cmp_to_mask(&mut ctx.b, &mut ctx.wave_state, borrow_bool, active);
            let carry_dst = if !inst.dst2.is_none() {
                inst.dst2
            } else {
                default_vcc_op(ctx.key.program_wave)
            };
            ctx.write_op_mask(carry_dst, borrow_mask);
        }
        Opcode::VMulLoU32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a, b));
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VMulU32U24 | Opcode::VMadU32U24 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let mask24 = ctx.b.const_u32(0x00FF_FFFF);
            let a = ctx.b.bitwise_and(s0, mask24);
            let b = ctx.b.bitwise_and(s1, mask24);
            let mut r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(a, b));
            if inst.opcode == Opcode::VMadU32U24 {
                let c = ctx.read_op_u32(inst.src[2]);
                r = ctx.b.iadd(r, c);
            }
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VMulI32I24 | Opcode::VMadI32I24 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let a_i = ctx.b.bitcast(i32_ty, s0);
            let b_i = ctx.b.bitcast(i32_ty, s1);
            let c0 = ctx.b.const_u32(0);
            let c24 = ctx.b.const_u32(24);
            let a24 = ctx.b.emit_val(
                i32_ty,
                InstFlags::NONE,
                Op::BitFieldSExtract {
                    base: a_i,
                    offset: c0,
                    count: c24,
                },
            );
            let b24 = ctx.b.emit_val(
                i32_ty,
                InstFlags::NONE,
                Op::BitFieldSExtract {
                    base: b_i,
                    offset: c0,
                    count: c24,
                },
            );
            let mut r = ctx.b.emit_val(i32_ty, InstFlags::NONE, Op::IMul(a24, b24));
            if inst.opcode == Opcode::VMadI32I24 {
                let c_i = ctx.read_op_i32(inst.src[2]);
                r = ctx.b.iadd(r, c_i);
            }
            ctx.write_op_i32(inst.dst, r);
        }
        Opcode::VAndB32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let r = ctx.b.bitwise_and(a, b);
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VOrB32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let r = ctx.b.bitwise_or(a, b);
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VXorB32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b));
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VNotB32 => {
            let a = read_s0(ctx);
            let r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(a));
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VBfrevB32 => {
            let a = read_s0(ctx);
            let r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitReverse(a));
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VAndOrB32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let c = ctx.read_op_u32(inst.src[2]);
            let t = ctx.b.bitwise_and(a, b);
            let r = ctx.b.bitwise_or(t, c);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VOr3B32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let c = ctx.read_op_u32(inst.src[2]);
            let t = ctx.b.bitwise_or(a, b);
            let r = ctx.b.bitwise_or(t, c);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VXor3B32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let c = ctx.read_op_u32(inst.src[2]);
            let t = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(a, b));
            let r = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(t, c));
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VAdd3U32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let c = ctx.read_op_u32(inst.src[2]);
            let t = ctx.b.iadd(a, b);
            let r = ctx.b.iadd(t, c);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VLshlAddU32 => {
            let a = read_s0(ctx);
            let raw_sh = read_s1(ctx);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let c = ctx.read_op_u32(inst.src[2]);
            let t = ctx.b.shift_left(a, sh);
            let r = ctx.b.iadd(t, c);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VAddLshlU32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let raw_sh = ctx.read_op_u32(inst.src[2]);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let t = ctx.b.iadd(a, b);
            let r = ctx.b.shift_left(t, sh);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VLshlOrB32 => {
            let a = read_s0(ctx);
            let raw_sh = read_s1(ctx);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let c = ctx.read_op_u32(inst.src[2]);
            let t = ctx.b.shift_left(a, sh);
            let r = ctx.b.bitwise_or(t, c);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VLshlrevB32 | Opcode::VLshrrevB32 => {
            let raw_sh = read_s0(ctx);
            let val = read_s1(ctx);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let r = if inst.opcode == Opcode::VLshlrevB32 {
                ctx.b.shift_left(val, sh)
            } else {
                ctx.b.shift_right_logical(val, sh)
            };
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VAshrrevI32 => {
            let raw_sh = read_s0(ctx);
            let raw_val = read_s1(ctx);
            let c31 = ctx.b.const_u32(31);
            let sh = ctx.b.bitwise_and(raw_sh, c31);
            let val = ctx.b.bitcast(i32_ty, raw_val);
            let r = ctx
                .b
                .emit_val(i32_ty, InstFlags::NONE, Op::ShiftRightArithmetic(val, sh));
            let r_u = ctx.b.bitcast(u32_ty, r);
            write_valu_dst_u32(ctx, inst, r_u);
        }
        Opcode::VLshlrevB64 | Opcode::VLshrrevB64 | Opcode::VAshrrevI64 => {
            let raw_sh = read_s0(ctx);
            let (lo, hi) = ctx.read_op_pair(inst.src[1]);
            let c63 = ctx.b.const_u32(63);
            let sh = ctx.b.bitwise_and(raw_sh, c63);
            let (rlo, rhi) = match inst.opcode {
                Opcode::VLshlrevB64 => shift_left_64_pair(ctx, lo, hi, sh),
                Opcode::VLshrrevB64 => shift_right_logical_64_pair(ctx, lo, hi, sh),
                _ => shift_right_arith_64_pair(ctx, lo, hi, sh),
            };
            ctx.write_op_u32_offset(inst.dst, 0, rlo);
            ctx.write_op_u32_offset(inst.dst, 1, rhi);
        }
        Opcode::VMinU32 | Opcode::VMaxU32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let gop = if inst.opcode == Opcode::VMinU32 {
                GlslOp::UMin
            } else {
                GlslOp::UMax
            };
            let r = ctx.b.glsl(u32_ty, gop, &[a, b], InstFlags::NONE);
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VMinI32 | Opcode::VMaxI32 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let a = ctx.b.bitcast(i32_ty, s0);
            let b = ctx.b.bitcast(i32_ty, s1);
            let gop = if inst.opcode == Opcode::VMinI32 {
                GlslOp::SMin
            } else {
                GlslOp::SMax
            };
            let r = ctx.b.glsl(i32_ty, gop, &[a, b], InstFlags::NONE);
            let r_u = ctx.b.bitcast(u32_ty, r);
            write_valu_dst_u32(ctx, inst, r_u);
        }
        Opcode::VMin3U32 | Opcode::VMax3U32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let c = ctx.read_op_u32(inst.src[2]);
            let gop = if inst.opcode == Opcode::VMin3U32 {
                GlslOp::UMin
            } else {
                GlslOp::UMax
            };
            let t = ctx.b.glsl(u32_ty, gop, &[a, b], InstFlags::NONE);
            let r = ctx.b.glsl(u32_ty, gop, &[t, c], InstFlags::NONE);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VMin3I32 | Opcode::VMax3I32 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let a = ctx.b.bitcast(i32_ty, s0);
            let b = ctx.b.bitcast(i32_ty, s1);
            let c = ctx.read_op_i32(inst.src[2]);
            let gop = if inst.opcode == Opcode::VMin3I32 {
                GlslOp::SMin
            } else {
                GlslOp::SMax
            };
            let t = ctx.b.glsl(i32_ty, gop, &[a, b], InstFlags::NONE);
            let r = ctx.b.glsl(i32_ty, gop, &[t, c], InstFlags::NONE);
            ctx.write_op_i32(inst.dst, r);
        }
        Opcode::VMed3U32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let c = ctx.read_op_u32(inst.src[2]);
            let mn_ab = ctx.b.glsl(u32_ty, GlslOp::UMin, &[a, b], InstFlags::NONE);
            let mx_ab = ctx.b.glsl(u32_ty, GlslOp::UMax, &[a, b], InstFlags::NONE);
            let mn = ctx.b.glsl(u32_ty, GlslOp::UMin, &[mx_ab, c], InstFlags::NONE);
            let r = ctx.b.glsl(u32_ty, GlslOp::UMax, &[mn_ab, mn], InstFlags::NONE);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VMed3I32 => {
            let s0 = read_s0(ctx);
            let s1 = read_s1(ctx);
            let a = ctx.b.bitcast(i32_ty, s0);
            let b = ctx.b.bitcast(i32_ty, s1);
            let c = ctx.read_op_i32(inst.src[2]);
            let mn_ab = ctx.b.glsl(i32_ty, GlslOp::SMin, &[a, b], InstFlags::NONE);
            let mx_ab = ctx.b.glsl(i32_ty, GlslOp::SMax, &[a, b], InstFlags::NONE);
            let mn = ctx.b.glsl(i32_ty, GlslOp::SMin, &[mx_ab, c], InstFlags::NONE);
            let r = ctx.b.glsl(i32_ty, GlslOp::SMax, &[mn_ab, mn], InstFlags::NONE);
            ctx.write_op_i32(inst.dst, r);
        }
        Opcode::VBfeU32 | Opcode::VBfeI32 => {
            let base = read_s0(ctx);
            let raw_off = read_s1(ctx);
            let raw_w = ctx.read_op_u32(inst.src[2]);
            let c0 = ctx.b.const_u32(0);
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let offset = ctx.b.bitwise_and(raw_off, c31);
            let width = ctx.b.bitwise_and(raw_w, c31);
            let rem = ctx.b.isub(c32, offset);
            let count = ctx.b.glsl(u32_ty, GlslOp::UMin, &[width, rem], InstFlags::NONE);
            let is_zero = ctx.b.iequal(width, c0);
            let res = if inst.opcode == Opcode::VBfeU32 {
                let ext = ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::BitFieldUExtract {
                        base,
                        offset,
                        count,
                    },
                );
                ctx.b.select(is_zero, c0, ext)
            } else {
                let base_i = ctx.b.bitcast(i32_ty, base);
                let ext = ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::BitFieldSExtract {
                        base: base_i,
                        offset,
                        count,
                    },
                );
                let ext_u = ctx.b.bitcast(u32_ty, ext);
                ctx.b.select(is_zero, c0, ext_u)
            };
            ctx.write_op_u32(inst.dst, res);
        }
        Opcode::VBfiB32 => {
            let mask = read_s0(ctx);
            let a = read_s1(ctx);
            let b = ctx.read_op_u32(inst.src[2]);
            let not_m = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(mask));
            let p1 = ctx.b.bitwise_and(mask, a);
            let p2 = ctx.b.bitwise_and(not_m, b);
            let r = ctx.b.bitwise_or(p1, p2);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VAlignbitB32 | Opcode::VAlignbyteB32 => {
            let hi = read_s0(ctx);
            let lo = read_s1(ctx);
            let raw_s = ctx.read_op_u32(inst.src[2]);
            let c0 = ctx.b.const_u32(0);
            let c32 = ctx.b.const_u32(32);
            let sh = if inst.opcode == Opcode::VAlignbitB32 {
                let c31 = ctx.b.const_u32(31);
                ctx.b.bitwise_and(raw_s, c31)
            } else {
                let c3 = ctx.b.const_u32(3);
                let bsh = ctx.b.bitwise_and(raw_s, c3);
                ctx.b.shift_left(bsh, c3)
            };
            let c31 = ctx.b.const_u32(31);
            let is_z = ctx.b.iequal(sh, c0);
            let inv_raw = ctx.b.isub(c32, sh);
            let inv = ctx.b.bitwise_and(inv_raw, c31);
            let lo_r = ctx.b.shift_right_logical(lo, sh);
            let hi_l = ctx.b.shift_left(hi, inv);
            let shifted = ctx.b.bitwise_or(lo_r, hi_l);
            let r = ctx.b.select(is_z, lo, shifted);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VPermB32 => {
            let hi = read_s0(ctx);
            let lo = read_s1(ctx);
            let sel = ctx.read_op_u32(inst.src[2]);
            let c_ff = ctx.b.const_u32(0xFF);
            let mut acc = ctx.b.const_u32(0);
            for byte_idx in 0..4u32 {
                let c_sh = ctx.b.const_u32(byte_idx * 8);
                let sh_sel = ctx.b.shift_right_logical(sel, c_sh);
                let s_byte = ctx.b.bitwise_and(sh_sel, c_ff);
                let picked = perm_select_byte(ctx, lo, hi, s_byte);
                let placed = ctx.b.shift_left(picked, c_sh);
                acc = ctx.b.bitwise_or(acc, placed);
            }
            ctx.write_op_u32(inst.dst, acc);
        }
        Opcode::VBcntU32B32 => {
            let a = read_s0(ctx);
            let b = read_s1(ctx);
            let cnt = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(a));
            let r = ctx.b.iadd(cnt, b);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VMbcntLoU32B32 | Opcode::VMbcntHiU32B32 => {
            let mask = read_s0(ctx);
            let acc = read_s1(ctx);
            let lane = ctx.wave.lane_id(&mut ctx.b, &mut ctx.wave_state);
            let c0 = ctx.b.const_u32(0);
            let c1 = ctx.b.const_u32(1);
            let c31 = ctx.b.const_u32(31);
            let c32 = ctx.b.const_u32(32);
            let c_all = ctx.b.const_u32(u32::MAX);
            let below_mask = if inst.opcode == Opcode::VMbcntLoU32B32 {
                let inrange = ctx.b.uless_than(lane, c32);
                let sh = ctx.b.bitwise_and(lane, c31);
                let one_sh = ctx.b.shift_left(c1, sh);
                let m1 = ctx.b.isub(one_sh, c1);
                ctx.b.select(inrange, m1, c_all)
            } else {
                let rel = ctx.b.isub(lane, c32);
                let inrange = ctx.b.uless_than(rel, c32);
                let sh = ctx.b.bitwise_and(rel, c31);
                let one_sh = ctx.b.shift_left(c1, sh);
                let m1 = ctx.b.isub(one_sh, c1);
                let hi_mask = ctx.b.select(inrange, m1, c0);
                let lt32 = ctx.b.uless_than(lane, c32);
                ctx.b.select(lt32, c0, hi_mask)
            };
            let masked = ctx.b.bitwise_and(mask, below_mask);
            let cnt = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::BitCount(masked));
            let r = ctx.b.iadd(cnt, acc);
            write_valu_dst_u32(ctx, inst, r);
        }
        Opcode::VFfblB32 => {
            let a = read_s0(ctx);
            let r = ctx.b.glsl(u32_ty, GlslOp::FindILsb, &[a], InstFlags::NONE);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VFfbhU32 => {
            let a = read_s0(ctx);
            let msb = ctx.b.glsl(u32_ty, GlslOp::FindUMsb, &[a], InstFlags::NONE);
            let c0 = ctx.b.const_u32(0);
            let c31 = ctx.b.const_u32(31);
            let c_max = ctx.b.const_u32(u32::MAX);
            let is_z = ctx.b.iequal(a, c0);
            let lz = ctx.b.isub(c31, msb);
            let r = ctx.b.select(is_z, c_max, lz);
            ctx.write_op_u32(inst.dst, r);
        }
        Opcode::VDot4I32I8 | Opcode::VDot4cI32I8 => {
            let mods = inst.valu_mods();
            if inst.encoding == Encoding::Vop3p
                && (mods.neg != 0
                    || mods.abs != 0
                    || (mods.op_sel & 4) != 0
                    || (mods.op_sel_hi & 4) == 0)
            {
                return Err(CompileError::UnsupportedOpcode {
                    pc: inst.pc,
                    encoding: inst.encoding,
                    opcode: inst.opcode,
                });
            }
            let mut a = read_s0(ctx);
            let mut b = read_s1(ctx);
            if inst.encoding == Encoding::Vop3p {
                a = dot4_select_halves(ctx, a, (mods.op_sel & 1) != 0, (mods.op_sel_hi & 1) != 0);
                b = dot4_select_halves(
                    ctx,
                    b,
                    ((mods.op_sel >> 1) & 1) != 0,
                    ((mods.op_sel_hi >> 1) & 1) != 0,
                );
            }
            let c = if inst.opcode == Opcode::VDot4cI32I8 {
                ctx.read_op_i32(inst.dst)
            } else {
                ctx.read_op_i32(inst.src[2])
            };
            let dot = if ctx.key.integer_dot_fallback {
                emit_dot4_fallback(ctx, a, b, true)
            } else {
                let a_i = ctx.b.bitcast(i32_ty, a);
                let b_i = ctx.b.bitcast(i32_ty, b);
                ctx.b.emit_val(
                    i32_ty,
                    InstFlags::NONE,
                    Op::SDot {
                        a: a_i,
                        b: b_i,
                        packed_format: Some(0),
                    },
                )
            };
            let mut res = ctx.b.iadd(dot, c);
            if mods.clamp {
                // `dot` is in [-65024, +65536] (always fits in i32), so signed overflow in `c + dot`
                // occurs iff `c` and `dot` share a sign bit and `res` has the opposite sign bit.
                let c_u = ctx.b.bitcast(u32_ty, c);
                let dot_u = ctx.b.bitcast(u32_ty, dot);
                let res_u = ctx.b.bitcast(u32_ty, res);
                let same_x = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(c_u, dot_u));
                let not_same = ctx.b.emit_val(u32_ty, InstFlags::NONE, Op::Not(same_x));
                let diff_sum = ctx
                    .b
                    .emit_val(u32_ty, InstFlags::NONE, Op::BitwiseXor(c_u, res_u));
                let ov_bits = ctx.b.bitwise_and(not_same, diff_sum);
                let sign_mask = ctx.b.const_u32(0x8000_0000);
                let ov_sign = ctx.b.bitwise_and(ov_bits, sign_mask);
                let c0_u = ctx.b.const_u32(0);
                let is_ov = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(ov_sign, c0_u));
                let c0_i = ctx.b.const_i32(0);
                let c_neg = ctx
                    .b
                    .emit_val(bool_ty, InstFlags::NONE, Op::SLessThan(c, c0_i));
                let sat_min = ctx.b.const_i32(i32::MIN);
                let sat_max = ctx.b.const_i32(i32::MAX);
                let sat = ctx.b.select(c_neg, sat_min, sat_max);
                res = ctx.b.select(is_ov, sat, res);
            }
            ctx.write_op_i32(inst.dst, res);
        }
        Opcode::VDot4U32U8 => {
            let mods = inst.valu_mods();
            if inst.encoding == Encoding::Vop3p
                && (mods.neg != 0
                    || mods.abs != 0
                    || (mods.op_sel & 4) != 0
                    || (mods.op_sel_hi & 4) == 0)
            {
                return Err(CompileError::UnsupportedOpcode {
                    pc: inst.pc,
                    encoding: inst.encoding,
                    opcode: inst.opcode,
                });
            }
            let mut a = read_s0(ctx);
            let mut b = read_s1(ctx);
            if inst.encoding == Encoding::Vop3p {
                a = dot4_select_halves(ctx, a, (mods.op_sel & 1) != 0, (mods.op_sel_hi & 1) != 0);
                b = dot4_select_halves(
                    ctx,
                    b,
                    ((mods.op_sel >> 1) & 1) != 0,
                    ((mods.op_sel_hi >> 1) & 1) != 0,
                );
            }
            let c = ctx.read_op_u32(inst.src[2]);
            let dot = if ctx.key.integer_dot_fallback {
                let d_i = emit_dot4_fallback(ctx, a, b, false);
                ctx.b.bitcast(u32_ty, d_i)
            } else {
                ctx.b.emit_val(
                    u32_ty,
                    InstFlags::NONE,
                    Op::UDot {
                        a,
                        b,
                        packed_format: Some(0),
                    },
                )
            };
            let mut res = ctx.b.iadd(dot, c);
            if mods.clamp {
                // `dot` is in [0, 260100], so unsigned overflow in `c + dot` occurs iff `res < c`.
                let is_ov = ctx.b.uless_than(res, c);
                let c_max = ctx.b.const_u32(u32::MAX);
                res = ctx.b.select(is_ov, c_max, res);
            }
            ctx.write_op_u32(inst.dst, res);
        }
        _ => return Ok(false),
    }

    Ok(true)
}

/// Assembles a VOP3P `v_dot4_*` input dword from 16-bit halves selected by `op_sel` (`lo_half`)
/// and `op_sel_hi` (`hi_half`); identity when `(!lo_half, hi_half)` (default `[0, 1]`).
fn dot4_select_halves(
    ctx: &mut LowerCtx<'_>,
    x: ValueId,
    lo_half: bool,
    hi_half: bool,
) -> ValueId {
    if !lo_half && hi_half {
        return x;
    }
    let u32_ty = ctx.b.ty_u32();
    let c0 = ctx.b.const_u32(0);
    let c16 = ctx.b.const_u32(16);
    let lo = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: x,
            offset: if lo_half { c16 } else { c0 },
            count: c16,
        },
    );
    let hi = ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldUExtract {
            base: x,
            offset: if hi_half { c16 } else { c0 },
            count: c16,
        },
    );
    ctx.b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::BitFieldInsert {
            base: lo,
            insert: hi,
            offset: c16,
            count: c16,
        },
    )
}

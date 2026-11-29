//! Vector ALU RDNA2 decoders (`VOP2`, `VOP1`, `VOPC`, `VOP3`, `VOP3B`, `VOP3P`, `VINTRP`,
//! plus `DPP16`, `DPP8`, and `SDWA`).

use crate::decode_scalar::{decode_sreg, decode_src};
use crate::inst::{ExtMod, MachineInst, NO_EXT, Operand, SpecialReg, ValuMods};
use crate::opcode::{Encoding, Mcpu, Opcode, OpSpec, op_flags};
use crate::tables_valu::{self, lookup};
use crate::{DecodeCtx, DecodeError};

#[inline]
fn vcc_op(wave32: bool) -> Operand {
    if wave32 {
        Operand::special(SpecialReg::VccLo, 1)
    } else {
        Operand::special(SpecialReg::Vcc, 2)
    }
}

#[inline]
fn exec_op(wave32: bool) -> Operand {
    if wave32 {
        Operand::special(SpecialReg::ExecLo, 1)
    } else {
        Operand::special(SpecialReg::Exec, 2)
    }
}

/// Decode a `w0[31] == 0` instruction (`VOP1`, `VOPC`, or `VOP2`, including DPP16/DPP8/SDWA/literal).
pub(crate) fn decode_valu32(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
) -> Result<MachineInst, DecodeError> {
    let hi7 = w0 >> 25;
    match hi7 {
        0x3F => decode_vop1(ctx, pc, w0),
        0x3E => decode_vopc(ctx, pc, w0),
        _ => decode_vop2(ctx, pc, w0),
    }
}

struct ExtDecode {
    s0: Operand,
    s1: Operand,
    mods: ValuMods,
    ext_idx: u32,
    sdwa_cmp_dst: Option<Operand>,
}

fn decode_dpp_or_sdwa(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    src0_tag: u16,
    vsrc1: u8,
    is_vopc: bool,
) -> Result<ExtDecode, DecodeError> {
    let w1 = ctx.read_u32(pc, 4)?;
    let src0_reg = (w1 & 0xFF) as u8;
    match src0_tag {
        0xFA => {
            // DPP16
            let ctrl = ((w1 >> 8) & 0x1FF) as u16;
            let fi = ((w1 >> 18) & 1) != 0;
            let bound_ctrl = ((w1 >> 19) & 1) != 0;
            let neg = (((w1 >> 20) & 1) | (((w1 >> 22) & 1) << 1)) as u8;
            let abs = (((w1 >> 21) & 1) | (((w1 >> 23) & 1) << 1)) as u8;
            let bank_mask = ((w1 >> 24) & 0xF) as u8;
            let row_mask = ((w1 >> 28) & 0xF) as u8;
            if is_vopc
                && !ctx.opts.allow_partial_vopc_dpp
                && (row_mask != 0xF || bank_mask != 0xF || !bound_ctrl)
            {
                return Err(DecodeError::UnsupportedPartialVopcDpp { pc });
            }
            let ext_idx = ctx.push_ext(ExtMod::Dpp16 {
                ctrl,
                row_mask,
                bank_mask,
                bound_ctrl,
                fi,
            });
            Ok(ExtDecode {
                s0: Operand::vgpr(src0_reg, 1),
                s1: Operand::vgpr(vsrc1, 1),
                mods: ValuMods {
                    abs,
                    neg,
                    is_dpp16: true,
                    ..ValuMods::default()
                },
                ext_idx,
                sdwa_cmp_dst: None,
            })
        }
        0xE9 | 0xEA => {
            // DPP8 (0xE9 = fi:0, 0xEA = fi:1)
            let mut lanes = [0u8; 8];
            for (i, slot) in lanes.iter_mut().enumerate() {
                *slot = ((w1 >> (8 + 3 * i)) & 7) as u8;
            }
            let ext_idx = ctx.push_ext(ExtMod::Dpp8 {
                lanes,
                fi: src0_tag == 0xEA,
            });
            Ok(ExtDecode {
                s0: Operand::vgpr(src0_reg, 1),
                s1: Operand::vgpr(vsrc1, 1),
                mods: ValuMods {
                    is_dpp8: true,
                    ..ValuMods::default()
                },
                ext_idx,
                sdwa_cmp_dst: None,
            })
        }
        _ => {
            // SDWA (0xF9)
            let dst_sel = ((w1 >> 8) & 7) as u8;
            let dst_unused = ((w1 >> 11) & 3) as u8;
            let clamp = !is_vopc && ((w1 >> 13) & 1) != 0;
            let omod = if is_vopc { 0 } else { ((w1 >> 14) & 3) as u8 };
            let src0_sel = ((w1 >> 16) & 7) as u8;
            let src0_sext = ((w1 >> 19) & 1) != 0;
            let src0_neg = ((w1 >> 20) & 1) != 0;
            let src0_abs = ((w1 >> 21) & 1) != 0;
            let s0_is_sgpr = ((w1 >> 23) & 1) != 0;
            let src1_sel = ((w1 >> 24) & 7) as u8;
            let src1_sext = ((w1 >> 27) & 1) != 0;
            let src1_neg = ((w1 >> 28) & 1) != 0;
            let src1_abs = ((w1 >> 29) & 1) != 0;
            let s1_is_sgpr = ((w1 >> 31) & 1) != 0;

            let s0 = if s0_is_sgpr {
                decode_src(pc, u16::from(src0_reg), 1, None)?
            } else {
                Operand::vgpr(src0_reg, 1)
            };
            let s1 = if s1_is_sgpr {
                decode_src(pc, u16::from(vsrc1), 1, None)?
            } else {
                Operand::vgpr(vsrc1, 1)
            };
            let sdwa_cmp_dst = if is_vopc && ((w1 >> 15) & 1) != 0 {
                let sdst = ((w1 >> 8) & 0x7F) as u8;
                Some(decode_sreg(sdst, if ctx.wave32() { 1 } else { 2 }))
            } else {
                None
            };
            let ext_idx = ctx.push_ext(ExtMod::Sdwa {
                dst_sel: if is_vopc { 6 } else { dst_sel },
                dst_unused: if is_vopc { 0 } else { dst_unused },
                src0_sel,
                src1_sel,
                src0_sext,
                src1_sext,
            });
            Ok(ExtDecode {
                s0,
                s1,
                mods: ValuMods {
                    abs: u8::from(src0_abs) | (u8::from(src1_abs) << 1),
                    neg: u8::from(src0_neg) | (u8::from(src1_neg) << 1),
                    clamp,
                    omod,
                    is_sdwa: true,
                    ..ValuMods::default()
                },
                ext_idx,
                sdwa_cmp_dst,
            })
        }
    }
}

fn decode_vop1(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 9) & 0xFF) as u16;
    let vdst = ((w0 >> 17) & 0xFF) as u8;
    let src0 = (w0 & 0x1FF) as u16;
    let (opcode, spec) = lookup(tables_valu::VOP1, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Vop1,
        raw_opcode: opc,
    })?;

    if matches!(opcode, Opcode::VNop | Opcode::VClrexcp | Opcode::VPipeflush) {
        return Ok(MachineInst {
            pc,
            len_bytes: 4,
            encoding: Encoding::Vop1,
            opcode,
            dst: Operand::NONE,
            dst2: Operand::NONE,
            src: [Operand::NONE; 4],
            aux: 0,
            ext_idx: NO_EXT,
        });
    }

    let wave32 = ctx.wave32();
    let dst_w = OpSpec::resolve_width(spec.dst, wave32);
    let dst = if (spec.flags & op_flags::DST_SGPR) != 0 {
        decode_sreg(vdst & 0x7F, 1)
    } else if (spec.flags & op_flags::HAS_DST) != 0 {
        Operand::vgpr(vdst, dst_w)
    } else {
        Operand::NONE
    };

    if matches!(src0, 0xF9 | 0xFA | 0xE9 | 0xEA) {
        let ext = decode_dpp_or_sdwa(ctx, pc, src0, 0, false)?;
        let mut mods = ext.mods;
        mods.abs &= 1;
        mods.neg &= 1;
        return Ok(MachineInst {
            pc,
            len_bytes: 8,
            encoding: Encoding::Vop1,
            opcode,
            dst,
            dst2: Operand::NONE,
            src: [ext.s0, Operand::NONE, Operand::NONE, Operand::NONE],
            aux: mods.to_aux(),
            ext_idx: ext.ext_idx,
        });
    }

    let (lit_idx, len_bytes) = if src0 == 0xFF {
        let lit = ctx.read_u32(pc, 4)?;
        (Some(ctx.push_literal(lit)), 8)
    } else {
        (None, 4)
    };
    let s0 = if (spec.flags & op_flags::HAS_SRC0) != 0 {
        decode_src(pc, src0, OpSpec::resolve_width(spec.src0, wave32), lit_idx)?
    } else {
        Operand::NONE
    };

    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Vop1,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [s0, Operand::NONE, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

fn decode_vopc(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 17) & 0xFF) as u16;
    let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
    let src0 = (w0 & 0x1FF) as u16;
    let (opcode, spec) = lookup(tables_valu::VOPC, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Vopc,
        raw_opcode: opc,
    })?;
    let wave32 = ctx.wave32();
    let is_cmpx = (spec.flags & op_flags::IS_CMPX) != 0;

    if matches!(src0, 0xF9 | 0xFA | 0xE9 | 0xEA) {
        let ext = decode_dpp_or_sdwa(ctx, pc, src0, vsrc1, true)?;
        let dst = if is_cmpx {
            exec_op(wave32)
        } else {
            ext.sdwa_cmp_dst.unwrap_or_else(|| vcc_op(wave32))
        };
        return Ok(MachineInst {
            pc,
            len_bytes: 8,
            encoding: Encoding::Vopc,
            opcode,
            dst,
            dst2: Operand::NONE,
            src: [ext.s0, ext.s1, Operand::NONE, Operand::NONE],
            aux: ext.mods.to_aux(),
            ext_idx: ext.ext_idx,
        });
    }

    let (lit_idx, len_bytes) = if src0 == 0xFF {
        let lit = ctx.read_u32(pc, 4)?;
        (Some(ctx.push_literal(lit)), 8)
    } else {
        (None, 4)
    };
    let s0 = decode_src(pc, src0, OpSpec::resolve_width(spec.src0, wave32), lit_idx)?;
    let s1 = Operand::vgpr(vsrc1, OpSpec::resolve_width(spec.src1, wave32));
    let dst = if is_cmpx {
        exec_op(wave32)
    } else {
        vcc_op(wave32)
    };

    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Vopc,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [s0, s1, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

fn decode_vop2(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 25) & 0x3F) as u16;
    let vdst = ((w0 >> 17) & 0xFF) as u8;
    let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
    let src0 = (w0 & 0x1FF) as u16;
    let (mut opcode, spec) = lookup(tables_valu::VOP2, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Vop2,
        raw_opcode: opc,
    })?;
    if opc == 0x06 && ctx.opts.mcpu == Mcpu::Gfx1013 {
        opcode = Opcode::VMacLegacyF32;
    }

    let wave32 = ctx.wave32();
    let dst = Operand::vgpr(vdst, OpSpec::resolve_width(spec.dst, wave32));
    let dst2 = if (spec.flags & op_flags::HAS_VCC_OUT) != 0 {
        vcc_op(wave32)
    } else {
        Operand::NONE
    };
    let vcc_in = if (spec.flags & op_flags::HAS_VCC_IN) != 0 {
        vcc_op(wave32)
    } else {
        Operand::NONE
    };

    if matches!(src0, 0xF9 | 0xFA | 0xE9 | 0xEA) && !opcode.is_vop2_mk() && !opcode.is_vop2_ak() {
        let ext = decode_dpp_or_sdwa(ctx, pc, src0, vsrc1, false)?;
        return Ok(MachineInst {
            pc,
            len_bytes: 8,
            encoding: Encoding::Vop2,
            opcode,
            dst,
            dst2,
            src: [ext.s0, ext.s1, vcc_in, Operand::NONE],
            aux: ext.mods.to_aux(),
            ext_idx: ext.ext_idx,
        });
    }

    let mandatory_lit = opcode.is_vop2_mk() || opcode.is_vop2_ak();
    let (lit_idx, len_bytes) = if src0 == 0xFF || mandatory_lit {
        let lit = ctx.read_u32(pc, 4)?;
        (Some(ctx.push_literal(lit)), 8)
    } else {
        (None, 4)
    };
    let s0 = decode_src(pc, src0, OpSpec::resolve_width(spec.src0, wave32), lit_idx)?;
    let s1 = Operand::vgpr(vsrc1, OpSpec::resolve_width(spec.src1, wave32));
    let src = if opcode.is_vop2_mk() {
        [s0, Operand::literal_idx(lit_idx.unwrap_or(0)), s1, Operand::NONE]
    } else if opcode.is_vop2_ak() {
        [s0, s1, Operand::literal_idx(lit_idx.unwrap_or(0)), Operand::NONE]
    } else {
        [s0, s1, vcc_in, Operand::NONE]
    };

    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Vop2,
        opcode,
        dst,
        dst2,
        src,
        aux: 0,
        ext_idx: NO_EXT,
    })
}

/// Decode a `VOP3` or `VOP3B` instruction (`w0[31:26] == 0x35`, 64-bit + optional 32-bit literal).
pub(crate) fn decode_vop3(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 16) & 0x3FF) as u16;
    let vdst = (w0 & 0xFF) as u8;
    let clamp = ((w0 >> 15) & 1) != 0;
    let src0 = (w1 & 0x1FF) as u16;
    let src1 = ((w1 >> 9) & 0x1FF) as u16;
    let src2 = ((w1 >> 18) & 0x1FF) as u16;
    let omod = ((w1 >> 27) & 3) as u8;
    let neg = ((w1 >> 29) & 7) as u8;

    let (is_vop3b, mut opcode, spec) = if let Some((op, sp)) = lookup(tables_valu::VOP3B, opc) {
        (true, op, sp)
    } else if let Some((op, sp)) = lookup(tables_valu::VOP3, opc) {
        (false, op, sp)
    } else {
        return Err(DecodeError::UnknownOpcode {
            pc,
            encoding: Encoding::Vop3,
            raw_opcode: opc,
        });
    };

    if ctx.opts.mcpu == Mcpu::Gfx1013 {
        if opc == 0x140 {
            opcode = Opcode::VMadLegacyF32;
        } else if opc == 0x106 {
            opcode = Opcode::VMacLegacyF32;
        }
    }

    let sdst = ((w0 >> 8) & 0x7F) as u8;
    let abs = if is_vop3b { 0 } else { ((w0 >> 8) & 7) as u8 };
    let op_sel = if is_vop3b { 0 } else { ((w0 >> 11) & 0xF) as u8 };

    let is_interp_vop3 = matches!(opc, 0x200 | 0x201 | 0x202 | 0x342 | 0x343 | 0x35A);
    let src_codes = [src0, src1, src2];
    let nsrc = usize::from(spec.nsrc).min(3);
    // Literal word follows iff any *used* non-interp source field == 0xFF.
    let uses_lit = (0..nsrc).any(|i| {
        if is_interp_vop3 && (i == 0 || (opc == 0x202 && i == 1)) {
            false
        } else {
            src_codes[i] == 0xFF
        }
    });
    let (lit_idx, len_bytes) = if uses_lit {
        let lit = ctx.read_u32(pc, 8)?;
        (Some(ctx.push_literal(lit)), 12)
    } else {
        (None, 8)
    };

    let wave32 = ctx.wave32();
    let lanes = if wave32 { 1 } else { 2 };
    let dst = if opc < 0x100 {
        if (spec.flags & op_flags::IS_CMPX) != 0 {
            exec_op(wave32)
        } else {
            decode_sreg(vdst & 0x7F, lanes)
        }
    } else if (spec.flags & op_flags::DST_SGPR) != 0 {
        decode_sreg(vdst & 0x7F, 1)
    } else if (spec.flags & op_flags::HAS_DST) != 0 {
        Operand::vgpr(vdst, OpSpec::resolve_width(spec.dst, wave32))
    } else {
        Operand::NONE
    };

    let dst2 = if is_vop3b {
        decode_sreg(sdst, lanes)
    } else {
        Operand::NONE
    };

    let widths = [spec.src0, spec.src1, spec.src2];
    let mut src = [Operand::NONE; 4];
    for i in 0..nsrc {
        src[i] = if is_interp_vop3 && i == 0 {
            let high = matches!(opc, 0x342 | 0x343 | 0x35A) && ((src0 >> 8) & 1) != 0;
            Operand::attr((src0 & 0x3F) as u8, ((src0 >> 6) & 3) as u8, high)
        } else if opc == 0x202 && i == 1 {
            Operand::interp_param((src1 & 3) as u8)
        } else {
            decode_src(
                pc,
                src_codes[i],
                OpSpec::resolve_width(widths[i], wave32),
                lit_idx,
            )?
        };
    }

    let mods = ValuMods {
        abs,
        neg,
        clamp,
        omod,
        op_sel,
        op_sel_hi: 0,
        is_dpp16: false,
        is_dpp8: false,
        is_sdwa: false,
    };

    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: if is_vop3b { Encoding::Vop3b } else { Encoding::Vop3 },
        opcode,
        dst,
        dst2,
        src,
        aux: mods.to_aux(),
        ext_idx: NO_EXT,
    })
}

/// Decode a `VOP3P` packed instruction (`w0[31:26] == 0x33`, 64-bit + optional 32-bit literal).
pub(crate) fn decode_vop3p(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 16) & 0x7F) as u16;
    let vdst = (w0 & 0xFF) as u8;
    let neg_hi = ((w0 >> 8) & 7) as u8;
    let op_sel = ((w0 >> 11) & 7) as u8;
    let op_sel_hi_2 = ((w0 >> 14) & 1) as u8;
    let clamp = ((w0 >> 15) & 1) != 0;
    let src0 = (w1 & 0x1FF) as u16;
    let src1 = ((w1 >> 9) & 0x1FF) as u16;
    let src2 = ((w1 >> 18) & 0x1FF) as u16;
    let op_sel_hi = (((w1 >> 27) & 3) as u8) | (op_sel_hi_2 << 2);
    let neg_lo = ((w1 >> 29) & 7) as u8;

    let (opcode, spec) = lookup(tables_valu::VOP3P, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Vop3p,
        raw_opcode: opc,
    })?;

    let src_codes = [src0, src1, src2];
    let nsrc = usize::from(spec.nsrc).min(3);
    let uses_lit = (0..nsrc).any(|i| src_codes[i] == 0xFF);
    let (lit_idx, len_bytes) = if uses_lit {
        let lit = ctx.read_u32(pc, 8)?;
        (Some(ctx.push_literal(lit)), 12)
    } else {
        (None, 8)
    };

    let wave32 = ctx.wave32();
    let dst = Operand::vgpr(vdst, OpSpec::resolve_width(spec.dst, wave32));
    let widths = [spec.src0, spec.src1, spec.src2];
    let mut src = [Operand::NONE; 4];
    for i in 0..nsrc {
        src[i] = decode_src(
            pc,
            src_codes[i],
            OpSpec::resolve_width(widths[i], wave32),
            lit_idx,
        )?;
    }

    // For VOP3P: `abs` holds `neg_hi` (which is `abs` on `v_fma_mix*`) and `neg` holds `neg_lo` (`neg` on `v_fma_mix*`).
    let mods = ValuMods {
        abs: neg_hi,
        neg: neg_lo,
        clamp,
        omod: 0,
        op_sel,
        op_sel_hi,
        is_dpp16: false,
        is_dpp8: false,
        is_sdwa: false,
    };

    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Vop3p,
        opcode,
        dst,
        dst2: Operand::NONE,
        src,
        aux: mods.to_aux(),
        ext_idx: NO_EXT,
    })
}

/// Decode a 32-bit `VINTRP` instruction (`w0[31:26] == 0x32`).
pub fn decode_vintrp(pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 16) & 3) as u16;
    let vdst = ((w0 >> 18) & 0xFF) as u8;
    let attr = ((w0 >> 10) & 0x3F) as u8;
    let chan = ((w0 >> 8) & 3) as u8;
    let vsrc = (w0 & 0xFF) as u8;

    let (opcode, _) = lookup(tables_valu::VINTRP, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Vintrp,
        raw_opcode: opc,
    })?;

    // Normalized to match VOP3 interp layout: `src[0] = Attr`, `src[1] = vsrc / InterpParam`.
    let attr_op = Operand::attr(attr, chan, false);
    let src1_op = if opcode == Opcode::VInterpMovF32 {
        Operand::interp_param(vsrc & 3)
    } else {
        Operand::vgpr(vsrc, 1)
    };

    Ok(MachineInst {
        pc,
        len_bytes: 4,
        encoding: Encoding::Vintrp,
        opcode,
        dst: Operand::vgpr(vdst, 1),
        dst2: Operand::NONE,
        src: [attr_op, src1_op, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

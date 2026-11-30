//! Scalar RDNA2 instruction decoders (`SOP2`, `SOP1`, `SOPC`, `SOPK`, `SOPP`, `SMEM`)
//! and shared scalar/source operand decoding helpers.

use crate::inst::{MachineInst, MemFlags, NO_EXT, Operand, SpecialReg};
use crate::opcode::{Encoding, Opcode, OpSpec, op_flags};
use crate::tables_scalar::{self, lookup};
use crate::{DecodeCtx, DecodeError};

/// Decode a 7-bit scalar register code (`0..=127`) with width `dwords`.
#[inline]
pub fn decode_sreg(code: u8, dwords: u8) -> Operand {
    debug_assert!(code <= 127);
    let dw = dwords.max(1);
    match code & 0x7F {
        0..=105 => Operand::sgpr(code & 0x7F, dw),
        106 => Operand::special(
            if dw == 2 {
                SpecialReg::Vcc
            } else {
                SpecialReg::VccLo
            },
            dw,
        ),
        107 => Operand::special(SpecialReg::VccHi, 1),
        108..=123 => Operand::special(SpecialReg::ttmp((code & 0x7F) - 108), dw),
        124 => Operand::special(SpecialReg::M0, 1),
        125 => Operand::special(SpecialReg::Null, 1),
        126 => Operand::special(
            if dw == 2 {
                SpecialReg::Exec
            } else {
                SpecialReg::ExecLo
            },
            dw,
        ),
        _ => Operand::special(SpecialReg::ExecHi, 1),
    }
}

/// Decode a 9-bit RDNA2 source operand (`0..=511`).
#[inline]
pub fn decode_src(
    pc: u32,
    code: u16,
    dwords: u8,
    lit_idx: Option<u32>,
) -> Result<Operand, DecodeError> {
    let dw = dwords.max(1);
    match code {
        0..=127 => Ok(decode_sreg(code as u8, dw)),
        128..=208 | 240..=248 => Ok(Operand::inline_const(code as u8)),
        235 => Ok(Operand::special(SpecialReg::SharedBase, 1)),
        236 => Ok(Operand::special(SpecialReg::SharedLimit, 1)),
        237 => Ok(Operand::special(SpecialReg::PrivateBase, 1)),
        238 => Ok(Operand::special(SpecialReg::PrivateLimit, 1)),
        239 => Ok(Operand::special(SpecialReg::PopsExitingWaveId, 1)),
        251 => Ok(Operand::special(SpecialReg::VccZ, 1)),
        252 => Ok(Operand::special(SpecialReg::ExecZ, 1)),
        253 => Ok(Operand::special(SpecialReg::Scc, 1)),
        254 => Ok(Operand::special(SpecialReg::LdsDirect, 1)),
        255 => lit_idx
            .map(Operand::literal_idx)
            .ok_or(DecodeError::InvalidOperand { pc, code }),
        256..=511 => Ok(Operand::vgpr((code - 256) as u8, dw)),
        _ => Err(DecodeError::InvalidOperand { pc, code }),
    }
}

/// Decode a scalar ALU instruction (`w0[31:30] == 0b10`: `SOP1`, `SOPC`, `SOPP`, `SOPK`, `SOP2`).
pub(crate) fn decode_salu(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
) -> Result<MachineInst, DecodeError> {
    let hi9 = w0 >> 23;
    match hi9 {
        0x17D => decode_sop1(ctx, pc, w0),
        0x17E => decode_sopc(ctx, pc, w0),
        0x17F => decode_sopp(pc, w0),
        _ if (w0 >> 28) == 0xB => decode_sopk(ctx, pc, w0),
        _ => decode_sop2(ctx, pc, w0),
    }
}

fn decode_sop1(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 8) & 0xFF) as u16;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let ssrc0 = (w0 & 0xFF) as u16;
    let (opcode, spec) = lookup(tables_scalar::SOP1, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Sop1,
        raw_opcode: opc,
    })?;
    let wave32 = ctx.wave32();
    let has_src0 = (spec.flags & op_flags::HAS_SRC0) != 0;
    let (lit_idx, len_bytes) = if has_src0 && ssrc0 == 0xFF {
        let lit = ctx.read_u32(pc, 4)?;
        (Some(ctx.push_literal(lit)), 8)
    } else {
        (None, 4)
    };
    let dst = if (spec.flags & op_flags::HAS_DST) != 0 {
        decode_sreg(sdst, OpSpec::resolve_width(spec.dst, wave32))
    } else {
        Operand::NONE
    };
    let s0 = if has_src0 {
        decode_src(pc, ssrc0, OpSpec::resolve_width(spec.src0, wave32), lit_idx)?
    } else {
        Operand::NONE
    };
    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Sop1,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [s0, Operand::NONE, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

fn decode_sopc(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 16) & 0x7F) as u16;
    let ssrc0 = (w0 & 0xFF) as u16;
    let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
    let (opcode, spec) = lookup(tables_scalar::SOPC, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Sopc,
        raw_opcode: opc,
    })?;
    let wave32 = ctx.wave32();
    let (lit_idx, len_bytes) = if ssrc0 == 0xFF || ssrc1 == 0xFF {
        let lit = ctx.read_u32(pc, 4)?;
        (Some(ctx.push_literal(lit)), 8)
    } else {
        (None, 4)
    };
    let s0 = decode_src(pc, ssrc0, OpSpec::resolve_width(spec.src0, wave32), lit_idx)?;
    let s1 = decode_src(pc, ssrc1, OpSpec::resolve_width(spec.src1, wave32), lit_idx)?;
    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Sopc,
        opcode,
        dst: Operand::NONE,
        dst2: Operand::NONE,
        src: [s0, s1, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

fn decode_sopp(pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 16) & 0x7F) as u16;
    let simm16 = (w0 & 0xFFFF) as u16;
    let (opcode, _) = lookup(tables_scalar::SOPP, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Sopp,
        raw_opcode: opc,
    })?;
    let s0 = if opcode.is_sopp_no_operand() {
        Operand::NONE
    } else if opcode.is_sopp_branch() {
        Operand::imm16(simm16, true)
    } else {
        Operand::imm16(simm16, false)
    };
    Ok(MachineInst {
        pc,
        len_bytes: 4,
        encoding: Encoding::Sopp,
        opcode,
        dst: Operand::NONE,
        dst2: Operand::NONE,
        src: [s0, Operand::NONE, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

fn decode_sopk(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 23) & 0x1F) as u16;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let simm16 = (w0 & 0xFFFF) as u16;
    let (opcode, spec) = lookup(tables_scalar::SOPK, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Sopk,
        raw_opcode: opc,
    })?;
    let wave32 = ctx.wave32();

    // `s_setreg_imm32_b32` (opc 0x15) always carries a trailing 32-bit literal (8 bytes).
    if opcode == Opcode::SSetregImm32B32 {
        let lit = ctx.read_u32(pc, 4)?;
        let lit_idx = ctx.push_literal(lit);
        return Ok(MachineInst {
            pc,
            len_bytes: 8,
            encoding: Encoding::Sopk,
            opcode,
            dst: Operand::NONE,
            dst2: Operand::NONE,
            src: [
                Operand::imm16(simm16, false),
                Operand::literal_idx(lit_idx),
                Operand::NONE,
                Operand::NONE,
            ],
            aux: 0,
            ext_idx: NO_EXT,
        });
    }

    let (dst, s0, s1) = match opcode {
        Opcode::SSetregB32 => (
            Operand::NONE,
            Operand::imm16(simm16, false),
            decode_sreg(sdst, 1),
        ),
        Opcode::SGetregB32 => (
            decode_sreg(sdst, 1),
            Operand::imm16(simm16, false),
            Operand::NONE,
        ),
        Opcode::SWaitcntVscnt
        | Opcode::SWaitcntVmcnt
        | Opcode::SWaitcntExpcnt
        | Opcode::SWaitcntLgkmcnt => (
            Operand::NONE,
            decode_sreg(sdst, 1),
            Operand::imm16(simm16, false),
        ),
        Opcode::SCmpkEqI32
        | Opcode::SCmpkLgI32
        | Opcode::SCmpkGtI32
        | Opcode::SCmpkGeI32
        | Opcode::SCmpkLtI32
        | Opcode::SCmpkLeI32
        | Opcode::SCmpkEqU32
        | Opcode::SCmpkLgU32
        | Opcode::SCmpkGtU32
        | Opcode::SCmpkGeU32
        | Opcode::SCmpkLtU32
        | Opcode::SCmpkLeU32 => (
            Operand::NONE,
            decode_sreg(sdst, 1),
            Operand::imm16(simm16, opcode.is_sopk_signed_imm()),
        ),
        Opcode::SCallB64 => (
            decode_sreg(sdst, 2),
            Operand::imm16(simm16, true),
            Operand::NONE,
        ),
        Opcode::SVersion => (
            Operand::NONE,
            Operand::imm16(simm16, false),
            Operand::NONE,
        ),
        _ => {
            let dst_op = if (spec.flags & op_flags::HAS_DST) != 0 {
                decode_sreg(sdst, OpSpec::resolve_width(spec.dst, wave32))
            } else {
                Operand::NONE
            };
            (
                dst_op,
                Operand::imm16(simm16, opcode.is_sopk_signed_imm()),
                Operand::NONE,
            )
        }
    };

    Ok(MachineInst {
        pc,
        len_bytes: 4,
        encoding: Encoding::Sopk,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [s0, s1, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

fn decode_sop2(ctx: &mut DecodeCtx<'_>, pc: u32, w0: u32) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 23) & 0x7F) as u16;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let ssrc1 = ((w0 >> 8) & 0xFF) as u16;
    let ssrc0 = (w0 & 0xFF) as u16;
    let (opcode, spec) = lookup(tables_scalar::SOP2, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Sop2,
        raw_opcode: opc,
    })?;
    let wave32 = ctx.wave32();
    let (lit_idx, len_bytes) = if ssrc0 == 0xFF || ssrc1 == 0xFF {
        let lit = ctx.read_u32(pc, 4)?;
        (Some(ctx.push_literal(lit)), 8)
    } else {
        (None, 4)
    };
    let dst = decode_sreg(sdst, OpSpec::resolve_width(spec.dst, wave32));
    let s0 = decode_src(pc, ssrc0, OpSpec::resolve_width(spec.src0, wave32), lit_idx)?;
    let s1 = decode_src(pc, ssrc1, OpSpec::resolve_width(spec.src1, wave32), lit_idx)?;
    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Sop2,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [s0, s1, Operand::NONE, Operand::NONE],
        aux: 0,
        ext_idx: NO_EXT,
    })
}

/// Decode an `SMEM` instruction (`w0[31:26] == 0x3D`, 64-bit).
///
/// Enforces exact RDNA2 `SBASE` and 21-bit offset rules:
/// - `w0[5:0] == 53` decodes `sbase = 106` (`vcc` 2-dword pair) for `s_load*`/non-buffer ops,
///   and is rejected on 4-dword `s_buffer_*` ops.
/// - `off21 = w1[20:0]` is **unsigned** for `s_buffer_*` and **signed** for `s_load*`/non-buffer ops.
pub(crate) fn decode_smem(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let sbase_field = (w0 & 0x3F) as u8;
    let sbase = sbase_field << 1;
    let sdata = ((w0 >> 6) & 0x7F) as u8;
    let dlc = ((w0 >> 14) & 1) != 0;
    let glc = ((w0 >> 16) & 1) != 0;
    let opc = ((w0 >> 18) & 0xFF) as u16;
    let off21 = w1 & 0x1F_FFFF;
    let soff = ((w1 >> 25) & 0x7F) as u8;

    let (opcode, spec) = lookup(tables_scalar::SMEM, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Smem,
        raw_opcode: opc,
    })?;

    let is_buffer = (spec.flags & op_flags::IS_BUFFER) != 0;
    let is_store = (spec.flags & op_flags::IS_STORE) != 0;
    let is_atomic = (spec.flags & op_flags::IS_ATOMIC) != 0;
    let is_probe = matches!(opcode, Opcode::SAtcProbe | Opcode::SAtcProbeBuffer);

    let sbase_op = if (spec.flags & op_flags::HAS_SRC0) != 0 {
        // 4-dword buffer V# rejects vcc (53), ttmp14..15 (61, only 2 dw), m0 (62), and exec (63);
        // 2-dword pointer base rejects 1-dword m0 (62).
        if (is_buffer && (sbase_field == 53 || sbase_field >= 61))
            || (!is_buffer && sbase_field == 62)
        {
            return Err(DecodeError::InvalidSmemBase { pc, sbase_field });
        }
        decode_sreg(sbase, OpSpec::resolve_width(spec.src0, ctx.wave32()))
    } else {
        Operand::NONE
    };

    let (soff_op, imm21_op) = if (spec.flags & op_flags::HAS_SRC1) != 0 {
        (decode_sreg(soff, 1), Operand::imm21(off21, !is_buffer))
    } else {
        (Operand::NONE, Operand::NONE)
    };

    let data_w = OpSpec::resolve_width(spec.dst, ctx.wave32());
    let (dst, data_src) = if (spec.flags & op_flags::HAS_DST) == 0 {
        (Operand::NONE, Operand::NONE)
    } else if is_probe {
        (Operand::NONE, Operand::imm16(u16::from(sdata), false))
    } else if is_store {
        (Operand::NONE, decode_sreg(sdata, data_w))
    } else if is_atomic {
        let reg = decode_sreg(sdata, data_w);
        (if glc { reg } else { Operand::NONE }, reg)
    } else {
        (decode_sreg(sdata, data_w), Operand::NONE)
    };

    let flags = MemFlags {
        glc: !is_probe && glc,
        dlc: !is_probe && dlc,
        ..MemFlags::default()
    };

    Ok(MachineInst {
        pc,
        len_bytes: 8,
        encoding: Encoding::Smem,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [sbase_op, soff_op, imm21_op, data_src],
        aux: flags.to_aux(),
        ext_idx: NO_EXT,
    })
}

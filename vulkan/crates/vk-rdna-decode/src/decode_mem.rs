//! Memory and export RDNA2 instruction decoders (`DS`, `FLAT`, `GLOBAL`, `SCRATCH`,
//! `MUBUF`, `MTBUF`, `MIMG` with NSA & BVH4, and `EXP`).

use crate::decode_scalar::{decode_sreg, decode_src};
use crate::inst::{ExtMod, MachineInst, MemFlags, NO_EXT, Operand, SpecialReg};
use crate::opcode::{Encoding, Opcode, OpSpec, op_flags};
use crate::tables_mem::{self, lookup};
use crate::{DecodeCtx, DecodeError};

/// Decode a `DS` instruction (`w0[31:26] == 0x36`, 64-bit).
pub(crate) fn decode_ds(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 18) & 0xFF) as u16;
    let offset0 = (w0 & 0xFF) as u8;
    let offset1 = ((w0 >> 8) & 0xFF) as u8;
    let gds = ((w0 >> 17) & 1) != 0;
    let addr = (w1 & 0xFF) as u8;
    let data0 = ((w1 >> 8) & 0xFF) as u8;
    let data1 = ((w1 >> 16) & 0xFF) as u8;
    let vdst = ((w1 >> 24) & 0xFF) as u8;

    let (opcode, spec) = lookup(tables_mem::DS, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Ds,
        raw_opcode: opc,
    })?;

    let wave32 = ctx.wave32();
    let dst = if (spec.flags & op_flags::HAS_DST) != 0 {
        Operand::vgpr(vdst, OpSpec::resolve_width(spec.dst, wave32))
    } else {
        Operand::NONE
    };
    let s0 = if (spec.flags & op_flags::HAS_SRC0) != 0 {
        Operand::vgpr(addr, OpSpec::resolve_width(spec.src0, wave32))
    } else {
        Operand::NONE
    };
    let s1 = if (spec.flags & op_flags::HAS_SRC1) != 0 {
        Operand::vgpr(data0, OpSpec::resolve_width(spec.src1, wave32))
    } else {
        Operand::NONE
    };
    let s2 = if (spec.flags & op_flags::HAS_SRC2) != 0 {
        Operand::vgpr(data1, OpSpec::resolve_width(spec.src2, wave32))
    } else {
        Operand::NONE
    };

    let off16 = u16::from(offset0) | (u16::from(offset1) << 8);
    let ext_idx = if (spec.flags & op_flags::IS_2ADDR) != 0 {
        ctx.push_ext(ExtMod::DsOffsets { offset0, offset1 })
    } else {
        NO_EXT
    };

    let flags = MemFlags {
        gds,
        ..MemFlags::default()
    };

    Ok(MachineInst {
        pc,
        len_bytes: 8,
        encoding: Encoding::Ds,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [s0, s1, s2, Operand::imm16(off16, false)],
        aux: flags.to_aux(),
        ext_idx,
    })
}

/// Decode a `FLAT`, `SCRATCH`, or `GLOBAL` instruction (`w0[31:26] == 0x37`, 64-bit).
///
/// Enforces:
/// - `FLAT` (`seg == 0`) offset is **unsigned 12-bit** (`0..=4095`);
///   `GLOBAL`/`SCRATCH` (`seg ∈ {1, 2}`) offset is **signed 12-bit** (`-2048..=2047`).
/// - Recognizes **both `0x7D` (`null`) and `0x7F`** as `saddr = off`.
/// - Non-`glc` atomics (and `lds` loads) set `dst = Operand::NONE`.
pub(crate) fn decode_flat(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let seg = ((w0 >> 14) & 3) as u8;
    let opc = ((w0 >> 18) & 0x7F) as u16;
    let off12 = (w0 & 0xFFF) as u16;
    let dlc = ((w0 >> 12) & 1) != 0;
    let lds = ((w0 >> 13) & 1) != 0;
    let glc = ((w0 >> 16) & 1) != 0;
    let slc = ((w0 >> 17) & 1) != 0;
    let addr = (w1 & 0xFF) as u8;
    let data = ((w1 >> 8) & 0xFF) as u8;
    let saddr = ((w1 >> 16) & 0x7F) as u8;
    let vdst = ((w1 >> 24) & 0xFF) as u8;

    let (encoding, table) = match seg {
        0 => (Encoding::Flat, tables_mem::FLAT),
        1 => (Encoding::Scratch, tables_mem::SCRATCH),
        2 => (Encoding::Global, tables_mem::GLOBAL),
        _ => {
            return Err(DecodeError::InvalidEncoding { pc, word0: w0 });
        }
    };
    let (opcode, spec) = lookup(table, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding,
        raw_opcode: opc,
    })?;

    let wave32 = ctx.wave32();
    let is_atomic = (spec.flags & op_flags::IS_ATOMIC) != 0;
    let saddr_off = saddr == 0x7D || saddr == 0x7F;

    let dst = if (spec.flags & op_flags::HAS_DST) == 0
        || (is_atomic && !glc)
        || (lds && seg != 0)
    {
        Operand::NONE
    } else {
        Operand::vgpr(vdst, OpSpec::resolve_width(spec.dst, wave32))
    };

    let addr_op = if (spec.flags & op_flags::HAS_SRC0) == 0 {
        Operand::NONE
    } else if seg == 1 && saddr != 0x7D {
        // SCRATCH uses `vaddr` only when `saddr == 0x7D` (`null`); `0x7F` (ST-mode) and SGPR `saddr` set `vaddr = off`.
        Operand::special(SpecialReg::Off, 1)
    } else {
        let aw = if seg == 0 || (seg == 2 && saddr_off) { 2 } else { 1 };
        Operand::vgpr(addr, aw)
    };

    let data_op = if (spec.flags & op_flags::HAS_SRC1) != 0 {
        Operand::vgpr(data, OpSpec::resolve_width(spec.src1, wave32))
    } else {
        Operand::NONE
    };

    let saddr_op = if seg != 0 && (spec.flags & op_flags::HAS_SADDR) != 0 {
        if saddr_off {
            Operand::special(SpecialReg::Off, 1)
        } else {
            decode_sreg(saddr, if seg == 2 { 2 } else { 1 })
        }
    } else {
        Operand::NONE
    };

    // Sign-extend 12-bit offset for GLOBAL and SCRATCH into i16 (stored in Imm16 signed).
    let off_op = if seg == 0 {
        Operand::imm16(off12, false)
    } else {
        let signed12 = ((off12 << 4) as i16) >> 4;
        Operand::imm16(signed12 as u16, true)
    };

    let flags = MemFlags {
        glc,
        slc,
        dlc,
        lds,
        ..MemFlags::default()
    };

    Ok(MachineInst {
        pc,
        len_bytes: 8,
        encoding,
        opcode,
        dst,
        dst2: Operand::NONE,
        src: [addr_op, data_op, saddr_op, off_op],
        aux: flags.to_aux(),
        ext_idx: NO_EXT,
    })
}

/// Decode an `MUBUF` instruction (`w0[31:26] == 0x38`, 64-bit).
pub(crate) fn decode_mubuf(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let opc = ((w0 >> 18) & 0xFF) as u16;
    let off12 = (w0 & 0xFFF) as u16;
    let offen = ((w0 >> 12) & 1) != 0;
    let idxen = ((w0 >> 13) & 1) != 0;
    let glc = ((w0 >> 14) & 1) != 0;
    let dlc = ((w0 >> 15) & 1) != 0;
    let lds = ((w0 >> 16) & 1) != 0;
    let vaddr = (w1 & 0xFF) as u8;
    let vdata = ((w1 >> 8) & 0xFF) as u8;
    let srsrc = (((w1 >> 16) & 0x1F) * 4) as u8;
    let slc = ((w1 >> 22) & 1) != 0;
    let tfe = ((w1 >> 23) & 1) != 0;
    let soff = ((w1 >> 24) & 0xFF) as u16;

    let (opcode, spec) = lookup(tables_mem::MUBUF, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Mubuf,
        raw_opcode: opc,
    })?;

    decode_buf_common(
        ctx,
        pc,
        Encoding::Mubuf,
        opcode,
        spec,
        BufFields {
            off12,
            offen,
            idxen,
            glc,
            slc,
            dlc,
            lds,
            tfe,
            mtbuf_format: 0,
            vaddr,
            vdata,
            srsrc,
            soff,
        },
    )
}

/// Decode an `MTBUF` instruction (`w0[31:26] == 0x3A`, 64-bit).
pub(crate) fn decode_mtbuf(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let opc = (((w0 >> 16) & 0x7) | (((w1 >> 21) & 1) << 3)) as u16;
    let off12 = (w0 & 0xFFF) as u16;
    let offen = ((w0 >> 12) & 1) != 0;
    let idxen = ((w0 >> 13) & 1) != 0;
    let glc = ((w0 >> 14) & 1) != 0;
    let dlc = ((w0 >> 15) & 1) != 0;
    let mtbuf_format = ((w0 >> 19) & 0x7F) as u8;
    let vaddr = (w1 & 0xFF) as u8;
    let vdata = ((w1 >> 8) & 0xFF) as u8;
    let srsrc = (((w1 >> 16) & 0x1F) * 4) as u8;
    let slc = ((w1 >> 22) & 1) != 0;
    let tfe = ((w1 >> 23) & 1) != 0;
    let soff = ((w1 >> 24) & 0xFF) as u16;

    let (opcode, spec) = lookup(tables_mem::MTBUF, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Mtbuf,
        raw_opcode: opc,
    })?;

    decode_buf_common(
        ctx,
        pc,
        Encoding::Mtbuf,
        opcode,
        spec,
        BufFields {
            off12,
            offen,
            idxen,
            glc,
            slc,
            dlc,
            lds: false,
            tfe,
            mtbuf_format,
            vaddr,
            vdata,
            srsrc,
            soff,
        },
    )
}

struct BufFields {
    off12: u16,
    offen: bool,
    idxen: bool,
    glc: bool,
    slc: bool,
    dlc: bool,
    lds: bool,
    tfe: bool,
    mtbuf_format: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    soff: u16,
}

fn decode_buf_common(
    ctx: &DecodeCtx<'_>,
    pc: u32,
    encoding: Encoding,
    opcode: Opcode,
    spec: OpSpec,
    f: BufFields,
) -> Result<MachineInst, DecodeError> {
    let is_store = (spec.flags & op_flags::IS_STORE) != 0;
    let is_atomic = (spec.flags & op_flags::IS_ATOMIC) != 0;
    let has_vdata = (spec.flags & op_flags::HAS_DST) != 0;
    let data_w = OpSpec::resolve_width(spec.dst, ctx.wave32()) + u8::from(f.tfe);
    let vdata_op = Operand::vgpr(f.vdata, data_w);

    let (dst, dst2) = if !has_vdata || f.lds {
        (Operand::NONE, Operand::NONE)
    } else if is_store {
        (Operand::NONE, vdata_op)
    } else if is_atomic {
        (if f.glc { vdata_op } else { Operand::NONE }, vdata_op)
    } else {
        (vdata_op, Operand::NONE)
    };

    let vaddr_op = if (spec.flags & op_flags::HAS_SRC0) == 0 {
        Operand::NONE
    } else if !f.offen && !f.idxen {
        Operand::special(SpecialReg::Off, 1)
    } else {
        Operand::vgpr(f.vaddr, if f.offen && f.idxen { 2 } else { 1 })
    };

    let srsrc_op = if (spec.flags & op_flags::HAS_SRSRC) != 0 {
        decode_sreg(f.srsrc, 4)
    } else {
        Operand::NONE
    };
    let soff_op = if (spec.flags & op_flags::HAS_SRC2) != 0 {
        decode_src(pc, f.soff, 1, None)?
    } else {
        Operand::NONE
    };
    let off_op = if has_vdata || (spec.flags & op_flags::HAS_SRSRC) != 0 {
        Operand::imm16(f.off12, false)
    } else {
        Operand::NONE
    };

    let flags = MemFlags {
        glc: f.glc,
        slc: f.slc,
        dlc: f.dlc,
        tfe: f.tfe,
        lds: f.lds,
        offen: f.offen,
        idxen: f.idxen,
        mtbuf_format: f.mtbuf_format,
        ..MemFlags::default()
    };

    Ok(MachineInst {
        pc,
        len_bytes: 8,
        encoding,
        opcode,
        dst,
        dst2,
        src: [vaddr_op, srsrc_op, soff_op, off_op],
        aux: flags.to_aux(),
        ext_idx: NO_EXT,
    })
}

/// Compute the number of logical address VGPRs for an `MIMG` instruction on GFX10/RDNA2.
pub fn mimg_addr_count(opcode: Opcode, dim: u8, a16: bool) -> u8 {
    match opcode {
        Opcode::ImageBvhIntersectRay => return if a16 { 8 } else { 11 },
        Opcode::ImageBvh64IntersectRay => return if a16 { 9 } else { 12 },
        Opcode::ImageGetResinfo => return 1,
        _ => {}
    }
    let coords: u8 = match dim {
        0 => 1,
        1 | 4 => 2,
        2 | 3 | 5 | 6 => 3,
        7 => 4,
        _ => 2,
    };
    let name = opcode.name();
    if matches!(opcode, Opcode::ImageGetLod | Opcode::ImageMsaaLoad)
        || name.starts_with("image_atomic_")
    {
        return if a16 { coords.div_ceil(2) } else { coords };
    }
    if name.starts_with("image_load") || name.starts_with("image_store") {
        let packable = coords + u8::from(name.contains("_mip"));
        return if a16 { packable.div_ceil(2) } else { packable };
    }
    let mut extra = 0u8;
    let mut has_grad = false;
    let mut is_g16 = false;
    let mut has_lod_or_cl = false;
    for part in name.split('_').skip(2) {
        match part {
            "o" | "b" | "c" => extra += 1,
            "d" | "cd" => has_grad = true,
            "g16" => is_g16 = true,
            "l" | "cl" => has_lod_or_cl = true,
            _ => {}
        }
    }
    let packable = coords + u8::from(has_lod_or_cl);
    let mut addr = extra + if a16 { packable.div_ceil(2) } else { packable };
    if has_grad {
        let grad_coords: u8 = match dim {
            0 | 4 => 1,
            2 => 3,
            _ => 2,
        };
        addr += if is_g16 {
            (grad_coords + 1) & !1
        } else {
            2 * grad_coords
        };
    }
    addr
}

/// Compute the number of data VGPRs for an `MIMG` instruction on GFX10/RDNA2.
pub fn mimg_data_count(opcode: Opcode, dmask: u8, d16: bool, tfe: bool) -> u8 {
    if opcode.is_bvh_intersect() {
        return 4;
    }
    let name = opcode.name();
    if name.starts_with("image_atomic_") {
        let n = if name.contains("cmpswap") {
            if dmask == 0xF { 4 } else { 2 }
        } else if matches!(dmask, 1 | 3 | 15) {
            dmask.count_ones() as u8
        } else if name.ends_with("_x2") {
            2
        } else {
            1
        };
        return n + u8::from(tfe);
    }
    let mut n = if name.starts_with("image_gather4") {
        4
    } else {
        (dmask & 0xF).count_ones().max(1) as u8
    };
    if d16 {
        n = n.div_ceil(2);
    }
    n + u8::from(tfe)
}

/// Decode an `MIMG` instruction (`w0[31:26] == 0x3C`, 64-bit + `0..=3` NSA dwords).
pub(crate) fn decode_mimg(
    ctx: &mut DecodeCtx<'_>,
    pc: u32,
    w0: u32,
    w1: u32,
) -> Result<MachineInst, DecodeError> {
    let nsa_dwords = ((w0 >> 1) & 3) as u8;
    let dim = ((w0 >> 3) & 7) as u8;
    let dlc = ((w0 >> 7) & 1) != 0;
    let dmask = ((w0 >> 8) & 0xF) as u8;
    let unorm = ((w0 >> 12) & 1) != 0;
    let glc = ((w0 >> 13) & 1) != 0;
    let r128 = ((w0 >> 15) & 1) != 0;
    let tfe = ((w0 >> 16) & 1) != 0;
    let lwe = ((w0 >> 17) & 1) != 0;
    let opc = (((w0 >> 18) & 0x7F) | ((w0 & 1) << 7)) as u16;
    let slc = ((w0 >> 25) & 1) != 0;

    let vaddr0 = (w1 & 0xFF) as u8;
    let vdata = ((w1 >> 8) & 0xFF) as u8;
    let srsrc = (((w1 >> 16) & 0x1F) * 4) as u8;
    let ssamp = (((w1 >> 21) & 0x1F) * 4) as u8;
    let a16 = ((w1 >> 30) & 1) != 0;
    let d16 = ((w1 >> 31) & 1) != 0;

    let (opcode, spec) = lookup(tables_mem::MIMG, opc).ok_or(DecodeError::UnknownOpcode {
        pc,
        encoding: Encoding::Mimg,
        raw_opcode: opc,
    })?;

    let len_bytes = 8 + 4 * nsa_dwords;
    if (pc as usize)
        .checked_add(usize::from(len_bytes))
        .is_none_or(|end| end > ctx.code.len())
    {
        return Err(DecodeError::TruncatedInstruction {
            pc,
            need: len_bytes,
            avail: ctx.code.len().saturating_sub(pc as usize),
        });
    }

    let n_addr = mimg_addr_count(opcode, dim, a16);
    let vaddr_op = if nsa_dwords > 0 {
        let extra = &ctx.code[pc as usize + 8..pc as usize + usize::from(len_bytes)];
        let count = usize::from(n_addr.saturating_sub(1)).min(extra.len());
        let start = ctx.push_nsa_vgprs(vaddr0, &extra[..count]);
        Operand::nsa_slice(start, (1 + count) as u8)
    } else {
        Operand::vgpr(vaddr0, n_addr)
    };

    let n_data = mimg_data_count(opcode, dmask, d16, tfe);
    let vdata_op = Operand::vgpr(vdata, n_data);
    let is_store = (spec.flags & op_flags::IS_STORE) != 0;
    let is_atomic = (spec.flags & op_flags::IS_ATOMIC) != 0;
    let (dst, data_src) = if is_store {
        (Operand::NONE, vdata_op)
    } else if is_atomic {
        (if glc { vdata_op } else { Operand::NONE }, vdata_op)
    } else {
        (vdata_op, Operand::NONE)
    };

    // BVH intersect ops take a 4-SGPR descriptor (`SReg_128_XNULL`); all other MIMG ops take 8 SGPRs.
    let rsrc_w = if opcode.is_bvh_intersect() { 4 } else { 8 };
    let srsrc_op = decode_sreg(srsrc, rsrc_w);
    let dst2 = if (spec.flags & op_flags::HAS_SSAMP) != 0 {
        decode_sreg(ssamp, 4)
    } else {
        Operand::NONE
    };

    let flags = MemFlags {
        glc,
        slc,
        dlc,
        tfe,
        lwe,
        unorm,
        a16,
        d16,
        r128,
        dim,
        dmask,
        nsa_dwords,
        ..MemFlags::default()
    };

    Ok(MachineInst {
        pc,
        len_bytes,
        encoding: Encoding::Mimg,
        opcode,
        dst,
        dst2,
        src: [vaddr_op, srsrc_op, data_src, Operand::NONE],
        aux: flags.to_aux(),
        ext_idx: NO_EXT,
    })
}

/// Decode an `EXP` instruction (`w0[31:26] == 0x3E`, 64-bit).
pub fn decode_exp(pc: u32, w0: u32, w1: u32) -> MachineInst {
    let en = (w0 & 0xF) as u8;
    let tgt = ((w0 >> 4) & 0x3F) as u8;
    let compr = ((w0 >> 10) & 1) != 0;
    let done = ((w0 >> 11) & 1) != 0;
    let vm = ((w0 >> 12) & 1) != 0;

    let vsrcs = [
        (w1 & 0xFF) as u8,
        ((w1 >> 8) & 0xFF) as u8,
        ((w1 >> 16) & 0xFF) as u8,
        ((w1 >> 24) & 0xFF) as u8,
    ];

    let mut src = [Operand::special(SpecialReg::Off, 1); 4];
    if compr {
        if (en & 0x3) != 0 {
            let v = Operand::vgpr(vsrcs[0], 1);
            src[0] = v;
            src[1] = v;
        }
        if (en & 0xC) != 0 {
            let v = Operand::vgpr(vsrcs[1], 1);
            src[2] = v;
            src[3] = v;
        }
    } else {
        for i in 0..4 {
            if ((en >> i) & 1) != 0 {
                src[i] = Operand::vgpr(vsrcs[i], 1);
            }
        }
    }

    let flags = MemFlags {
        compr,
        done,
        vm,
        ..MemFlags::default()
    };

    MachineInst {
        pc,
        len_bytes: 8,
        encoding: Encoding::Exp,
        opcode: Opcode::Exp,
        dst: Operand::NONE,
        dst2: Operand::export_target(tgt, en),
        src,
        aux: flags.to_aux(),
        ext_idx: NO_EXT,
    }
}

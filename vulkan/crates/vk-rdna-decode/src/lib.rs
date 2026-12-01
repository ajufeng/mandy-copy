//! Direct binary RDNA2 (GFX10.1 / GFX10.3 / gfx1013) ISA decoder and Xbox DXBC/FSSM/FSPX
//! container parser for the Leonida Rust Vulkan shader recompiler.
//!
//! Zero `unsafe` code, zero external runtime tools, zero per-instruction heap allocations.

#![forbid(unsafe_code)]

pub mod blob_a;
pub mod blob_b;
pub mod container;
mod container_fssm;
pub mod decode_mem;
pub mod decode_scalar;
pub mod decode_valu;
pub mod dxbc;
pub mod formats;
pub mod inst;
pub mod opcode;
pub mod tables_mem;
pub mod tables_scalar;
pub mod tables_valu;
mod tables_valu_vop3;

use std::collections::{BTreeMap, HashSet};
use thiserror::Error;

pub use blob_a::{
    BlendRegisters, DepthRasterRegisters, decode_blob_a_blend, decode_blob_a_depth_raster,
    decode_blob_a_ps_input_addr, effective_cb_target_mask, mrt_nibble,
};
pub use blob_b::{BlobBInputElement, BlobBState, decode_blob_b};
pub use container::{
    CODE_END_UNSET, ComponentType, ContainerError, DB_DEPTH_BEFORE_SHADER,
    DB_DEPTH_STENCIL_EXPORT_MASK, DxbcContainer, DxbcPart, ExportPatch, FourCC,
    PalStageDescriptor, ProducerOutputRecord, ProgramHeader, PsInputRecord, Psv0Info,
    PsvSigElement, RdefInfo, Sfi0Flags, ShaderStage, SignatureElement, VsInputRecord, WaveSize,
    fssm_db_shader_control, fssm_pal_stages, fssm_wave_size, parse_fssm_programs,
    parse_fspx_compute_parts, parse_fspx_program, parse_programs, parse_psv0, parse_rdef,
    parse_sfi0, parse_shex_shdr_stage, parse_signature, strip_native_rdna2_prologue,
};
pub use formats::{gfx10_format_name, mtbuf_format_name};
pub use inst::{
    DsSwizzleMode, ExportTargetKind, ExtMod, HwReg, MachineInst, MemFlags, NO_EXT, Operand,
    OperandKind, SendMsg, SpecialReg, ValuMods, WaitCnt, inline_const_f16_bits, inline_const_f32,
    inline_const_i32,
};
pub use opcode::{Encoding, Mcpu, OpSpec, Opcode};

/// Errors produced while decoding an RDNA2 binary code stream.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DecodeError {
    #[error("code length {len} is not a multiple of 4 bytes")]
    UnalignedCode { len: usize },
    #[error("code length {len} exceeds 32-bit PC address space")]
    CodeTooLarge { len: usize },
    #[error("truncated instruction at pc {pc:#x}: need {need} bytes, only {avail} available")]
    TruncatedInstruction { pc: u32, need: u8, avail: usize },
    #[error("unrecognized RDNA2 encoding at pc {pc:#x} (word0={word0:#010x})")]
    InvalidEncoding { pc: u32, word0: u32 },
    #[error("unknown opcode {raw_opcode:#x} in encoding {encoding:?} at pc {pc:#x}")]
    UnknownOpcode {
        pc: u32,
        encoding: Encoding,
        raw_opcode: u16,
    },
    #[error("invalid source operand code {code} at pc {pc:#x}")]
    InvalidOperand { pc: u32, code: u16 },
    #[error("invalid SMEM sbase field {sbase_field} for buffer load/store at pc {pc:#x}")]
    InvalidSmemBase { pc: u32, sbase_field: u8 },
    #[error("unsupported partial-write VOPC DPP compare at pc {pc:#x}")]
    UnsupportedPartialVopcDpp { pc: u32 },
    #[error("branch at pc {pc:#x} targets out-of-bounds offset {target}")]
    BranchTargetOutOfBounds { pc: u32, target: i64 },
    #[error("branch target at pc {pc:#x} lands inside an existing instruction")]
    MidInstructionBranch { pc: u32 },
    #[error("compressed integer color export mrt{mrt} at pc {pc:#x} does not match patchable pkrtz epilogue")]
    UnpatchableCompressedIntExport { pc: u32, mrt: u8 },
    #[error(transparent)]
    Container(#[from] ContainerError),
}

/// Decoder configuration controlling wave width, GFX10 sub-target aliases, and strictness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeOptions {
    pub wave_size: WaveSize,
    pub mcpu: Mcpu,
    /// When `false` (default), refuses partial-write VOPC DPP16 compares (`row_mask != 0xF || bank_mask != 0xF || !bound_ctrl`).
    pub allow_partial_vopc_dpp: bool,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self {
            wave_size: WaveSize::Wave32,
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        }
    }
}

/// Flat-arena decoded RDNA2 program (zero per-instruction heap allocations).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DecodedProgram {
    pub insts: Vec<MachineInst>,
    pub literals: Vec<u32>,
    pub nsa_vgprs: Vec<u8>,
    pub ext_mods: Vec<ExtMod>,
}

impl DecodedProgram {
    /// Resolve a `LiteralIdx` operand to its 32-bit immediate value.
    #[inline]
    pub fn literal(&self, op: Operand) -> Option<u32> {
        op.literal_u32(&self.literals)
    }

    /// Resolve an `NsaSlice` operand to its slice of VGPR register numbers.
    #[inline]
    pub fn nsa_slice(&self, op: Operand) -> Option<&[u8]> {
        match op.kind() {
            OperandKind::NsaSlice { start, len } => {
                let s = start as usize;
                self.nsa_vgprs.get(s..s.checked_add(usize::from(len))?)
            }
            _ => None,
        }
    }

    /// Look up the out-of-line [`ExtMod`] for an instruction, if present.
    #[inline]
    pub fn ext_mod(&self, inst: &MachineInst) -> Option<&ExtMod> {
        inst.ext_mod(&self.ext_mods)
    }
}

/// Internal decode context accumulating side-table literals, NSA slices, and extended modifiers.
pub(crate) struct DecodeCtx<'a> {
    pub(crate) code: &'a [u8],
    pub(crate) opts: DecodeOptions,
    pub(crate) literals: Vec<u32>,
    pub(crate) nsa_vgprs: Vec<u8>,
    pub(crate) ext_mods: Vec<ExtMod>,
}

impl<'a> DecodeCtx<'a> {
    fn new(code: &'a [u8], opts: DecodeOptions) -> Self {
        Self {
            code,
            opts,
            literals: Vec::new(),
            nsa_vgprs: Vec::new(),
            ext_mods: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn wave32(&self) -> bool {
        self.opts.wave_size.is_wave32()
    }

    #[inline]
    pub(crate) fn read_u32(&self, inst_pc: u32, byte_off: u32) -> Result<u32, DecodeError> {
        let start = (inst_pc as usize)
            .checked_add(byte_off as usize)
            .ok_or(DecodeError::TruncatedInstruction {
                pc: inst_pc,
                need: (byte_off + 4) as u8,
                avail: 0,
            })?;
        let end = start.checked_add(4).ok_or(DecodeError::TruncatedInstruction {
            pc: inst_pc,
            need: (byte_off + 4) as u8,
            avail: 0,
        })?;
        let b = self
            .code
            .get(start..end)
            .ok_or(DecodeError::TruncatedInstruction {
                pc: inst_pc,
                need: (byte_off + 4) as u8,
                avail: self.code.len().saturating_sub(inst_pc as usize),
            })?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub(crate) fn push_literal(&mut self, lit: u32) -> u32 {
        let idx = self.literals.len() as u32;
        self.literals.push(lit);
        idx
    }

    #[inline]
    pub(crate) fn push_nsa_vgprs(&mut self, vaddr0: u8, extra: &[u8]) -> u32 {
        let start = self.nsa_vgprs.len() as u32;
        self.nsa_vgprs.push(vaddr0);
        self.nsa_vgprs.extend_from_slice(extra);
        start
    }

    #[inline]
    pub(crate) fn push_ext(&mut self, ext: ExtMod) -> u32 {
        let idx = self.ext_mods.len() as u32;
        self.ext_mods.push(ext);
        idx
    }
}

fn decode_one(ctx: &mut DecodeCtx<'_>, pc: u32) -> Result<MachineInst, DecodeError> {
    let w0 = ctx.read_u32(pc, 0)?;
    if (w0 >> 31) == 0 {
        return decode_valu::decode_valu32(ctx, pc, w0);
    }
    if (w0 >> 30) == 0b10 {
        return decode_scalar::decode_salu(ctx, pc, w0);
    }
    let hi6 = w0 >> 26;
    if hi6 == 0x32 {
        return decode_valu::decode_vintrp(pc, w0);
    }
    let w1 = ctx.read_u32(pc, 4)?;
    match hi6 {
        0x33 => decode_valu::decode_vop3p(ctx, pc, w0, w1),
        0x35 => decode_valu::decode_vop3(ctx, pc, w0, w1),
        0x36 => decode_mem::decode_ds(ctx, pc, w0, w1),
        0x37 => decode_mem::decode_flat(ctx, pc, w0, w1),
        0x38 => decode_mem::decode_mubuf(ctx, pc, w0, w1),
        0x3A => decode_mem::decode_mtbuf(ctx, pc, w0, w1),
        0x3C => decode_mem::decode_mimg(ctx, pc, w0, w1),
        0x3D => decode_scalar::decode_smem(ctx, pc, w0, w1),
        0x3E => Ok(decode_mem::decode_exp(pc, w0, w1)),
        _ => Err(DecodeError::InvalidEncoding { pc, word0: w0 }),
    }
}

/// Decode a raw RDNA2 machine-code slice linearly from offset `0` to `code.len()`.
pub fn decode_linear(code: &[u8], opts: DecodeOptions) -> Result<DecodedProgram, DecodeError> {
    if !code.len().is_multiple_of(4) {
        return Err(DecodeError::UnalignedCode { len: code.len() });
    }
    if code.len() > u32::MAX as usize {
        return Err(DecodeError::CodeTooLarge { len: code.len() });
    }
    let mut ctx = DecodeCtx::new(code, opts);
    let mut insts = Vec::with_capacity(code.len() / 4);
    let mut pc = 0u32;
    while (pc as usize) < code.len() {
        let inst = decode_one(&mut ctx, pc)?;
        pc = inst.next_pc();
        insts.push(inst);
    }
    Ok(DecodedProgram {
        insts,
        literals: ctx.literals,
        nsa_vgprs: ctx.nsa_vgprs,
        ext_mods: ctx.ext_mods,
    })
}

enum Flow {
    Next,
    Stop,
    Jump(u32),
    Branch(u32),
}

fn control_flow(
    inst: &MachineInst,
    code_len: usize,
    found: &BTreeMap<u32, MachineInst>,
    literals: &[u32],
) -> Result<Flow, DecodeError> {
    let next = inst.next_pc();
    let resolve_rel16 = || -> Result<u32, DecodeError> {
        let delta = i64::from(inst.src[0].imm_i32().unwrap_or(0)) * 4;
        let target = i64::from(next) + delta;
        if target < 0 || target as usize >= code_len || (target % 4) != 0 {
            return Err(DecodeError::BranchTargetOutOfBounds {
                pc: inst.pc,
                target,
            });
        }
        Ok(target as u32)
    };
    match inst.opcode {
        op if op.is_endpgm() => Ok(Flow::Stop),
        Opcode::SSethalt if (inst.src[0].imm_i32().unwrap_or(0) & 1) != 0 => Ok(Flow::Stop),
        Opcode::SBranch => Ok(Flow::Jump(resolve_rel16()?)),
        op if op.is_sopp_branch() => Ok(Flow::Branch(resolve_rel16()?)),
        Opcode::SCallB64 => Ok(Flow::Branch(resolve_rel16()?)),
        Opcode::SSetpcB64 => match resolve_pc_relative_iter(
            inst,
            found.range(..inst.pc).rev().map(|(_, i)| i),
            literals,
        ) {
            Some(target) => {
                if target < 0 || target as usize >= code_len || (target % 4) != 0 {
                    return Err(DecodeError::BranchTargetOutOfBounds {
                        pc: inst.pc,
                        target,
                    });
                }
                Ok(Flow::Jump(target as u32))
            }
            None => Ok(Flow::Stop),
        },
        Opcode::SSwappcB64 => match resolve_pc_relative_iter(
            inst,
            found.range(..inst.pc).rev().map(|(_, i)| i),
            literals,
        ) {
            Some(target) if target >= 0 && (target as usize) < code_len && (target % 4) == 0 => {
                Ok(Flow::Branch(target as u32))
            }
            _ => Ok(Flow::Next),
        },
        _ => Ok(Flow::Next),
    }
}

/// Extract a 32-bit unsigned constant from a `LiteralIdx` or integer `InlineConst` operand.
#[inline]
fn scalar_const_u32(op: Operand, literals: &[u32]) -> Option<u32> {
    if let Some(lit) = op.literal_u32(literals) {
        Some(lit)
    } else {
        op.imm_i32().map(|v| v as u32)
    }
}

/// Match `dst == reg` and extract the constant operand from `(s(reg), imm)` (or `(imm, s(reg))` if commutative).
fn match_reg_const_op(
    inst: &MachineInst,
    reg: u8,
    commutative: bool,
    literals: &[u32],
) -> Option<u32> {
    if !matches!(inst.dst.kind(), OperandKind::Sgpr { reg: d, dwords: 1 } if d == reg) {
        return None;
    }
    let s0_is_reg = matches!(inst.src[0].kind(), OperandKind::Sgpr { reg: r, dwords: 1 } if r == reg);
    let s1_is_reg = matches!(inst.src[1].kind(), OperandKind::Sgpr { reg: r, dwords: 1 } if r == reg);
    if s0_is_reg {
        scalar_const_u32(inst.src[1], literals)
    } else if commutative && s1_is_reg {
        scalar_const_u32(inst.src[0], literals)
    } else {
        None
    }
}

/// Returns `true` if operand `op` writes SGPR `reg` or `reg + 1`.
fn op_writes_sgpr_pair(op: Operand, reg: u8) -> bool {
    match op.kind() {
        OperandKind::Sgpr { reg: d, dwords } => {
            let d_end = u16::from(d) + u16::from(dwords.max(1));
            let r0 = u16::from(reg);
            let r1 = r0 + 1;
            (u16::from(d) <= r0 && r0 < d_end) || (u16::from(d) <= r1 && r1 < d_end)
        }
        _ => false,
    }
}

/// Conservative check for whether an instruction can overwrite `SCC` (only SALU ops can write `SCC`).
fn inst_may_write_scc(inst: &MachineInst) -> bool {
    matches!(
        inst.encoding,
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk
    ) && !matches!(
        inst.opcode,
        Opcode::SMovB32
            | Opcode::SMovB64
            | Opcode::SMovkI32
            | Opcode::SCmovB32
            | Opcode::SCmovB64
            | Opcode::SCmovkI32
            | Opcode::SCselectB32
            | Opcode::SCselectB64
            | Opcode::SMulI32
            | Opcode::SMulkI32
            | Opcode::SGetpcB64
            | Opcode::SWaitcntVscnt
            | Opcode::SWaitcntVmcnt
            | Opcode::SWaitcntExpcnt
            | Opcode::SWaitcntLgkmcnt
    )
}

/// Resolve a PC-relative target for `s_setpc_b64` or `s_swappc_b64` computed from
/// `s_getpc_b64 s[r:r+1]` + `s_add/sub_u32 sr, sr, lo` (+ optional `s_addc/subb_u32 s(r+1), s(r+1), hi`),
/// enforcing strict program order (`getpc` -> `add/sub` -> `addc/subb` with no `SCC` clobber between
/// low and high ops, and rejecting carry/borrow ops without a preceding low op).
fn resolve_pc_relative_iter<'a>(
    target_inst: &MachineInst,
    prevs: impl Iterator<Item = &'a MachineInst>,
    literals: &[u32],
) -> Option<i64> {
    if !matches!(target_inst.opcode, Opcode::SSetpcB64 | Opcode::SSwappcB64) {
        return None;
    }
    let OperandKind::Sgpr {
        reg: mut r,
        dwords: 2,
    } = target_inst.src[0].kind()
    else {
        return None;
    };
    let mut cur_pc = target_inst.pc;
    let mut lo_imm: Option<u32> = None;
    let mut hi_imm: Option<u32> = None;
    let mut is_sub: Option<bool> = None;

    for prev in prevs.take(24) {
        if prev.next_pc() != cur_pc {
            break;
        }
        cur_pc = prev.pc;
        if prev.opcode == Opcode::SBranch
            || prev.opcode.is_sopp_branch()
            || prev.opcode.is_endpgm()
            || matches!(
                prev.opcode,
                Opcode::SSetpcB64 | Opcode::SSwappcB64 | Opcode::SCallB64
            )
        {
            break;
        }
        if prev.opcode == Opcode::SMovB64
            && lo_imm.is_none()
            && hi_imm.is_none()
            && matches!(prev.dst.kind(), OperandKind::Sgpr { reg: d, dwords: 2 } if d == r)
            && let OperandKind::Sgpr {
                reg: src_r,
                dwords: 2,
            } = prev.src[0].kind()
        {
            r = src_r;
            continue;
        }
        if prev.opcode == Opcode::SGetpcB64
            && matches!(prev.dst.kind(), OperandKind::Sgpr { reg: d, dwords: 2 } if d == r)
        {
            // Never accept s_addc_u32/s_subb_u32 without a preceding s_add_u32/s_sub_u32!
            if hi_imm.is_some() && lo_imm.is_none() {
                return None;
            }
            let lo = lo_imm.unwrap_or(0);
            let hi = hi_imm.unwrap_or(0);
            let mut k = i64::from(lo);
            if hi == 0xFFFF_FFFF {
                k -= 1i64 << 32;
            } else if hi != 0 {
                return None;
            }
            if is_sub.unwrap_or(false) {
                k = -k;
            }
            return Some(i64::from(prev.next_pc()) + k);
        }
        let Some(hi_reg) = r.checked_add(1) else {
            break;
        };
        // Walking backward: `s_addc`/`s_subb` MUST be seen BEFORE `s_add`/`s_sub` (so it executes AFTER).
        if hi_imm.is_none()
            && lo_imm.is_none()
            && matches!(prev.opcode, Opcode::SAddcU32 | Opcode::SSubbU32)
        {
            let sub = prev.opcode == Opcode::SSubbU32;
            if let Some(v) = match_reg_const_op(prev, hi_reg, !sub, literals) {
                hi_imm = Some(v);
                is_sub = Some(sub);
                continue;
            }
        }
        if lo_imm.is_none() && matches!(prev.opcode, Opcode::SAddU32 | Opcode::SSubU32) {
            let sub = prev.opcode == Opcode::SSubU32;
            if is_sub.is_none_or(|s| s == sub)
                && let Some(v) = match_reg_const_op(prev, r, !sub, literals)
            {
                lo_imm = Some(v);
                is_sub = Some(sub);
                continue;
            }
        }
        // Any intervening SCC-writing op between `s_add`/`s_sub` and `s_addc`/`s_subb` clobbers carry/borrow.
        if hi_imm.is_some() && lo_imm.is_none() && inst_may_write_scc(prev) {
            break;
        }
        if op_writes_sgpr_pair(prev.dst, r) || op_writes_sgpr_pair(prev.dst2, r) {
            break;
        }
    }
    None
}

/// Resolve a PC-relative target for `insts[idx]` (`s_setpc_b64` or `s_swappc_b64`) in a decoded slice.
pub fn resolve_pc_relative_target(
    insts: &[MachineInst],
    idx: usize,
    literals: &[u32],
) -> Option<i64> {
    let target_inst = insts.get(idx)?;
    resolve_pc_relative_iter(target_inst, insts[..idx].iter().rev(), literals)
}

/// Decode every RDNA2 instruction reachable from offset `0`, sorted by `pc`.
///
/// Skips unreachable constant tables embedded after `s_endpgm*`/`s_code_end`, resolves far jumps,
/// and rejects mid-instruction branch targets or fall-through into undecodable bytes.
pub fn decode_reachable(code: &[u8], opts: DecodeOptions) -> Result<DecodedProgram, DecodeError> {
    if !code.len().is_multiple_of(4) {
        return Err(DecodeError::UnalignedCode { len: code.len() });
    }
    if code.len() > u32::MAX as usize {
        return Err(DecodeError::CodeTooLarge { len: code.len() });
    }
    if code.is_empty() {
        return Ok(DecodedProgram::default());
    }
    let mut ctx = DecodeCtx::new(code, opts);
    let mut found: BTreeMap<u32, MachineInst> = BTreeMap::new();
    let mut pending = vec![0u32];

    while let Some(mut pc) = pending.pop() {
        while !found.contains_key(&pc) {
            if (pc as usize) >= code.len() {
                return Err(DecodeError::TruncatedInstruction {
                    pc,
                    need: 4,
                    avail: 0,
                });
            }
            let inst = decode_one(&mut ctx, pc)?;
            let next = inst.next_pc();
            let flow = control_flow(&inst, code.len(), &found, &ctx.literals)?;
            found.insert(pc, inst);
            match flow {
                Flow::Next => pc = next,
                Flow::Stop => break,
                Flow::Jump(target) => pc = target,
                Flow::Branch(target) => {
                    pending.push(target);
                    pc = next;
                }
            }
        }
    }

    let insts: Vec<MachineInst> = found.into_values().collect();
    for pair in insts.windows(2) {
        if pair[0].next_pc() > pair[1].pc {
            return Err(DecodeError::MidInstructionBranch { pc: pair[1].pc });
        }
    }

    Ok(DecodedProgram {
        insts,
        literals: ctx.literals,
        nsa_vgprs: ctx.nsa_vgprs,
        ext_mods: ctx.ext_mods,
    })
}

fn match_clean_pkrtz(ins: &MachineInst, dst_reg: u8) -> Option<(Operand, Operand)> {
    if ins.opcode != Opcode::VCvtPkrtzF16F32 || ins.aux != 0 || ins.ext_idx != NO_EXT {
        return None;
    }
    if !matches!(ins.dst.kind(), OperandKind::Vgpr { reg, dwords: 1 } if reg == dst_reg) {
        return None;
    }
    Some((ins.src[0], ins.src[1]))
}

/// Pre-CFG integer `SV_Target` export unpatcher for pixel shaders (`tools/rdna2spirv.py:19464`).
///
/// On Xbox RDNA2, colour exports are packed: `exp mrtK` writes the **K-th declared `SV_Target`**
/// in `OSG1` (sorted by `semantic_index`), not necessarily `SV_TargetK`. For every integer
/// (`ComponentType::Uint` or `Sint`) target, matches Xbox's strict adjacent FP16
/// `v_cvt_pkrtz_f16_f32` + `exp mrtK ... compr` epilogue (verifying no modifiers, no `r0 == r1`
/// or cross-pair clobber, and no branch targets landing between `pkrtz` and `exp`), replaces the
/// bypassed `pkrtz` ops with `s_nop 0` (preserving PCs), and rewrites `exp mrtK` to uncompressed
/// mode masked by `OSG1.mask`.
///
/// Returns `Err(DecodeError::UnpatchableCompressedIntExport)` if a compressed integer `exp mrtK`
/// does not match the patchable epilogue.
pub fn unpatch_int_mrt_exports(
    prog: &mut DecodedProgram,
    osg1: &[SignatureElement],
) -> Result<(), DecodeError> {
    // Packed OSG1 SV_Target table (deduplicated & sorted by semantic_index).
    let mut targets: Vec<(u32, ComponentType, u8)> = Vec::new();
    for elem in osg1 {
        if elem.system_value == 64 && elem.semantic_index < 8 {
            if let Some(existing) = targets.iter_mut().find(|t| t.0 == elem.semantic_index) {
                existing.2 |= elem.mask & 0xF;
            } else {
                targets.push((elem.semantic_index, elem.component_type, elem.mask & 0xF));
            }
        }
    }
    targets.sort_by_key(|t| t.0);
    if !targets
        .iter()
        .any(|t| matches!(t.1, ComponentType::Uint | ComponentType::Sint))
    {
        return Ok(());
    }

    // Collect all branch target PCs (direct SOPP/s_call_b64 + far jumps) to reject mid-epilogue entries.
    let mut branch_targets: HashSet<u32> = HashSet::new();
    for (idx, br) in prog.insts.iter().enumerate() {
        if br.opcode.is_sopp_branch() || br.opcode == Opcode::SCallB64 {
            let delta = i64::from(br.src[0].imm_i32().unwrap_or(0)) * 4;
            if let Ok(t) = u32::try_from(i64::from(br.next_pc()) + delta) {
                branch_targets.insert(t);
            }
        } else if matches!(br.opcode, Opcode::SSetpcB64 | Opcode::SSwappcB64)
            && let Some(t) = resolve_pc_relative_target(&prog.insts, idx, &prog.literals)
            && let Ok(t32) = u32::try_from(t)
        {
            branch_targets.insert(t32);
        }
    }

    let off_op = Operand::special(SpecialReg::Off, 1);
    for idx in 0..prog.insts.len() {
        let exp = prog.insts[idx];
        if exp.opcode != Opcode::Exp {
            continue;
        }
        let flags = exp.mem_flags();
        if !flags.compr {
            continue;
        }
        let OperandKind::ExportTarget { target, .. } = exp.dst2.kind() else {
            continue;
        };
        let ExportTargetKind::Mrt(k) = ExportTargetKind::from_raw(target) else {
            continue;
        };
        let Some(&(_, ctype, mask)) = targets.get(k as usize) else {
            continue;
        };
        if !matches!(ctype, ComponentType::Uint | ComponentType::Sint) {
            continue;
        }

        let err = || DecodeError::UnpatchableCompressedIntExport {
            pc: exp.pc,
            mrt: k,
        };
        let OperandKind::Vgpr { reg: r0, dwords: 1 } = exp.src[0].kind() else {
            return Err(err());
        };
        let (raw, nop_idxs): ([Operand; 4], smallvec::SmallVec<[usize; 2]>) =
            if exp.src[2] != off_op {
                let OperandKind::Vgpr { reg: r1, dwords: 1 } = exp.src[2].kind() else {
                    return Err(err());
                };
                if r0 == r1 || idx < 2 {
                    return Err(err());
                }
                let m0 = match_clean_pkrtz(&prog.insts[idx - 2], r0).ok_or_else(err)?;
                let m1 = match_clean_pkrtz(&prog.insts[idx - 1], r1).ok_or_else(err)?;
                let clobbers_r0 = |op: Operand| {
                    matches!(op.kind(), OperandKind::Vgpr { reg, dwords: 1 } if reg == r0)
                };
                if clobbers_r0(m1.0) || clobbers_r0(m1.1) {
                    return Err(err());
                }
                ([m0.0, m0.1, m1.0, m1.1], smallvec::smallvec![idx - 2, idx - 1])
            } else if idx >= 1
                && let Some(m0) = match_clean_pkrtz(&prog.insts[idx - 1], r0)
            {
                ([m0.0, m0.1, off_op, off_op], smallvec::smallvec![idx - 1])
            } else if idx >= 2
                && prog.insts[idx - 1].opcode == Opcode::SNop
                && let Some(m0) = match_clean_pkrtz(&prog.insts[idx - 2], r0)
            {
                ([m0.0, m0.1, off_op, off_op], smallvec::smallvec![idx - 2])
            } else {
                return Err(err());
            };

        let first_nop = nop_idxs[0];
        if (first_nop + 1..=idx).any(|j| branch_targets.contains(&prog.insts[j].pc)) {
            return Err(err());
        }

        let mut masked = [off_op; 4];
        for c in 0..4 {
            if ((mask >> c) & 1) != 0 {
                masked[c] = raw[c];
            }
        }
        for ni in nop_idxs {
            let old = prog.insts[ni];
            prog.insts[ni] = MachineInst {
                pc: old.pc,
                len_bytes: old.len_bytes,
                encoding: Encoding::Sopp,
                opcode: Opcode::SNop,
                dst: Operand::NONE,
                dst2: Operand::NONE,
                src: [Operand::imm16(0, false), Operand::NONE, Operand::NONE, Operand::NONE],
                aux: 0,
                ext_idx: NO_EXT,
            };
        }
        let mut new_flags = flags;
        new_flags.compr = false;
        prog.insts[idx].dst2 = Operand::export_target(target, mask);
        prog.insts[idx].src = masked;
        prog.insts[idx].aux = new_flags.to_aux();
    }
    Ok(())
}

/// Inspects a raw native RDNA2 shader blob (after stripping any 24/36-byte hardware NOP prologue)
/// and returns `(wave_size, uses_swappc)`:
/// - `wave_size`: [`WaveSize::Wave64`] if any reachable instruction uses strict Wave64 markers
///   (`exec_hi` in `dst`/`dst2`/`src[0..4]`, `s_*_saveexec_b64`, `s_*_wrexec_b64`, or
///   `v_mbcnt_hi_u32_b32`), otherwise [`WaveSize::Wave32`].
/// - `uses_swappc`: `true` if any reachable instruction is `s_swappc_b64` (separate fetch shader).
pub fn inspect_native_shader(code: &[u8]) -> (WaveSize, bool) {
    let body = strip_native_rdna2_prologue(code);
    let Ok(prog) = decode_reachable(
        body,
        DecodeOptions {
            wave_size: WaveSize::Wave32,
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        },
    ) else {
        return (WaveSize::Wave32, false);
    };
    let mut is_wave64 = false;
    let mut uses_swappc = false;
    for inst in &prog.insts {
        if inst.opcode == Opcode::SSwappcB64 {
            uses_swappc = true;
        }
        if matches!(
            inst.opcode,
            Opcode::SAndSaveexecB64
                | Opcode::SOrSaveexecB64
                | Opcode::SXorSaveexecB64
                | Opcode::SAndn2SaveexecB64
                | Opcode::SOrn2SaveexecB64
                | Opcode::SNandSaveexecB64
                | Opcode::SNorSaveexecB64
                | Opcode::SXnorSaveexecB64
                | Opcode::SAndn1SaveexecB64
                | Opcode::SOrn1SaveexecB64
                | Opcode::SAndn1WrexecB64
                | Opcode::SAndn2WrexecB64
                | Opcode::VMbcntHiU32B32
        ) {
            is_wave64 = true;
        }
        let ops = [
            inst.dst,
            inst.dst2,
            inst.src[0],
            inst.src[1],
            inst.src[2],
            inst.src[3],
        ];
        for op in ops {
            if matches!(
                op.kind(),
                OperandKind::SpecialReg {
                    reg: SpecialReg::ExecHi,
                    ..
                }
            ) {
                is_wave64 = true;
            }
        }
    }
    let wave = if is_wave64 {
        WaveSize::Wave64
    } else {
        WaveSize::Wave32
    };
    (wave, uses_swappc)
}

/// Detects the compiled [`WaveSize`] of a raw native RDNA2 shader blob (after stripping any
/// 24/36-byte hardware NOP prologue). Defaults to [`WaveSize::Wave32`].
pub fn detect_native_wave_size(code: &[u8]) -> WaveSize {
    inspect_native_shader(code).0
}

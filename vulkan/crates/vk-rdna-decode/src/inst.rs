//! Compact, `Copy` RDNA2 machine instruction and operand representation.
//!
//! Every decoded instruction fits in an exact 40-byte [`MachineInst`] (<= 48 B target) stored
//! contiguously in a flat `Vec<MachineInst>` with zero per-instruction heap allocations.
//! Out-of-line 32-bit literals, NSA address VGPR lists, and extended modifiers (DPP16/DPP8/SDWA/DS)
//! live in flat side tables on [`crate::DecodedProgram`].

use crate::opcode::{Encoding, Opcode};

/// Special (non-GPR) RDNA2 scalar and control registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpecialReg {
    VccLo = 0,
    VccHi = 1,
    Vcc = 2,
    ExecLo = 3,
    ExecHi = 4,
    Exec = 5,
    M0 = 6,
    Null = 7,
    Scc = 8,
    VccZ = 9,
    ExecZ = 10,
    LdsDirect = 11,
    Off = 12,
    SharedBase = 13,
    SharedLimit = 14,
    PrivateBase = 15,
    Ttmp0 = 16,
    Ttmp1 = 17,
    Ttmp2 = 18,
    Ttmp3 = 19,
    Ttmp4 = 20,
    Ttmp5 = 21,
    Ttmp6 = 22,
    Ttmp7 = 23,
    Ttmp8 = 24,
    Ttmp9 = 25,
    Ttmp10 = 26,
    Ttmp11 = 27,
    Ttmp12 = 28,
    Ttmp13 = 29,
    Ttmp14 = 30,
    Ttmp15 = 31,
    PrivateLimit = 32,
    PopsExitingWaveId = 33,
}

impl SpecialReg {
    /// Construct a `Ttmp0..=Ttmp15` register from its 0..=15 index.
    #[inline]
    pub const fn ttmp(idx: u8) -> Self {
        match idx & 0xF {
            0 => Self::Ttmp0,
            1 => Self::Ttmp1,
            2 => Self::Ttmp2,
            3 => Self::Ttmp3,
            4 => Self::Ttmp4,
            5 => Self::Ttmp5,
            6 => Self::Ttmp6,
            7 => Self::Ttmp7,
            8 => Self::Ttmp8,
            9 => Self::Ttmp9,
            10 => Self::Ttmp10,
            11 => Self::Ttmp11,
            12 => Self::Ttmp12,
            13 => Self::Ttmp13,
            14 => Self::Ttmp14,
            _ => Self::Ttmp15,
        }
    }

    #[inline]
    const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::VccLo,
            1 => Self::VccHi,
            2 => Self::Vcc,
            3 => Self::ExecLo,
            4 => Self::ExecHi,
            5 => Self::Exec,
            6 => Self::M0,
            7 => Self::Null,
            8 => Self::Scc,
            9 => Self::VccZ,
            10 => Self::ExecZ,
            11 => Self::LdsDirect,
            12 => Self::Off,
            13 => Self::SharedBase,
            14 => Self::SharedLimit,
            15 => Self::PrivateBase,
            16..=31 => Self::ttmp(v - 16),
            32 => Self::PrivateLimit,
            33 => Self::PopsExitingWaveId,
            _ => Self::Null,
        }
    }

    /// Canonical AMD assembly register name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VccLo => "vcc_lo",
            Self::VccHi => "vcc_hi",
            Self::Vcc => "vcc",
            Self::ExecLo => "exec_lo",
            Self::ExecHi => "exec_hi",
            Self::Exec => "exec",
            Self::M0 => "m0",
            Self::Null => "null",
            Self::Scc => "src_scc",
            Self::VccZ => "src_vccz",
            Self::ExecZ => "src_execz",
            Self::LdsDirect => "src_lds_direct",
            Self::Off => "off",
            Self::SharedBase => "src_shared_base",
            Self::SharedLimit => "src_shared_limit",
            Self::PrivateBase => "src_private_base",
            Self::PrivateLimit => "src_private_limit",
            Self::PopsExitingWaveId => "src_pops_exiting_wave_id",
            Self::Ttmp0 => "ttmp0",
            Self::Ttmp1 => "ttmp1",
            Self::Ttmp2 => "ttmp2",
            Self::Ttmp3 => "ttmp3",
            Self::Ttmp4 => "ttmp4",
            Self::Ttmp5 => "ttmp5",
            Self::Ttmp6 => "ttmp6",
            Self::Ttmp7 => "ttmp7",
            Self::Ttmp8 => "ttmp8",
            Self::Ttmp9 => "ttmp9",
            Self::Ttmp10 => "ttmp10",
            Self::Ttmp11 => "ttmp11",
            Self::Ttmp12 => "ttmp12",
            Self::Ttmp13 => "ttmp13",
            Self::Ttmp14 => "ttmp14",
            Self::Ttmp15 => "ttmp15",
        }
    }
}

/// Decoded EXP target classification (`EXP` word 0 bits `[9:4]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExportTargetKind {
    Mrt(u8),
    Mrtz,
    Null,
    Pos(u8),
    Prim,
    Param(u8),
    Unknown(u8),
}

impl ExportTargetKind {
    #[inline]
    pub const fn from_raw(tgt: u8) -> Self {
        match tgt {
            0..=7 => Self::Mrt(tgt),
            8 => Self::Mrtz,
            9 => Self::Null,
            12..=16 => Self::Pos(tgt - 12),
            20 => Self::Prim,
            32..=63 => Self::Param(tgt - 32),
            other => Self::Unknown(other),
        }
    }
}

/// 4-byte packed operand (`Copy`, zero heap allocations).
///
/// Tag lives in bits `[31:28]`, payload in bits `[27:0]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Operand(u32);

const TAG_SHIFT: u32 = 28;
const TAG_NONE: u32 = 0;
const TAG_SGPR: u32 = 1;
const TAG_VGPR: u32 = 2;
const TAG_SPECIAL: u32 = 3;
const TAG_INLINE_CONST: u32 = 4;
const TAG_LITERAL_IDX: u32 = 5;
const TAG_IMM16: u32 = 6;
const TAG_IMM21: u32 = 7;
const TAG_ATTR: u32 = 8;
const TAG_NSA_SLICE: u32 = 9;
const TAG_EXPORT_TARGET: u32 = 10;
const TAG_INTERP_PARAM: u32 = 11;

/// Unpacked semantic view of an [`Operand`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OperandKind {
    None,
    /// Scalar general-purpose register range (`reg` in `0..=105`, `dwords` in `1..=16`).
    /// Note: if `reg + dwords > 106` (LLVM VCCTuple), upper slots alias `vcc_lo`/`vcc_hi`.
    Sgpr { reg: u8, dwords: u8 },
    /// Vector general-purpose register range (`reg` in `0..=255`, `dwords` in `1..=16`).
    Vgpr { reg: u8, dwords: u8 },
    /// Special scalar/control register (`vcc`, `exec`, `m0`, `null`, `scc`, `off`, `ttmp*`).
    SpecialReg { reg: SpecialReg, dwords: u8 },
    /// Inline constant code (`128..=192` -> `0..=64`, `193..=208` -> `-1..=-16`, `240..=248` -> float/f16/int16).
    InlineConst { code: u8 },
    /// Index into [`crate::DecodedProgram::literals`] for a 32-bit literal constant.
    LiteralIdx { idx: u32 },
    /// 16-bit immediate (SOPK/SOPP/FLAT/GLOBAL/SCRATCH/MUBUF/MTBUF).
    Imm16 { val: u16, signed: bool },
    /// 21-bit SMEM immediate offset (signed for `s_load*`, unsigned for `s_buffer_load*`).
    Imm21 { val: u32, signed: bool },
    /// Interpolation attribute (`attr`, channel `0..=3`, `high` half for f16 VOP3 interp).
    Attr { attr: u8, chan: u8, high: bool },
    /// Slice of non-sequential address VGPRs in [`crate::DecodedProgram::nsa_vgprs`].
    NsaSlice { start: u32, len: u8 },
    /// EXP target (`tgt` 6-bit, `en` 4-bit enable mask).
    ExportTarget { target: u8, en: u8 },
    /// `v_interp_mov_f32` parameter selector (`0 = p10`, `1 = p20`, `2 = p0`).
    InterpParam(u8),
}

impl Default for Operand {
    #[inline]
    fn default() -> Self {
        Self::NONE
    }
}

impl Operand {
    pub const NONE: Self = Self(TAG_NONE << TAG_SHIFT);

    #[inline]
    pub const fn sgpr(reg: u8, dwords: u8) -> Self {
        Self((TAG_SGPR << TAG_SHIFT) | ((dwords as u32) << 8) | (reg as u32))
    }

    #[inline]
    pub const fn vgpr(reg: u8, dwords: u8) -> Self {
        Self((TAG_VGPR << TAG_SHIFT) | ((dwords as u32) << 8) | (reg as u32))
    }

    #[inline]
    pub const fn special(reg: SpecialReg, dwords: u8) -> Self {
        Self((TAG_SPECIAL << TAG_SHIFT) | ((dwords as u32) << 8) | (reg as u32))
    }

    #[inline]
    pub const fn inline_const(code: u8) -> Self {
        Self((TAG_INLINE_CONST << TAG_SHIFT) | (code as u32))
    }

    #[inline]
    pub const fn literal_idx(idx: u32) -> Self {
        debug_assert!(idx < (1 << 28));
        Self((TAG_LITERAL_IDX << TAG_SHIFT) | (idx & 0x0FFF_FFFF))
    }

    #[inline]
    pub const fn imm16(val: u16, signed: bool) -> Self {
        Self((TAG_IMM16 << TAG_SHIFT) | ((signed as u32) << 16) | (val as u32))
    }

    #[inline]
    pub const fn imm21(raw21: u32, signed: bool) -> Self {
        Self((TAG_IMM21 << TAG_SHIFT) | ((signed as u32) << 21) | (raw21 & 0x1F_FFFF))
    }

    #[inline]
    pub const fn attr(attr: u8, chan: u8, high: bool) -> Self {
        Self(
            (TAG_ATTR << TAG_SHIFT)
                | ((high as u32) << 16)
                | (((chan & 3) as u32) << 8)
                | ((attr & 0x3F) as u32),
        )
    }

    #[inline]
    pub const fn nsa_slice(start: u32, len: u8) -> Self {
        debug_assert!(start < (1 << 20));
        Self((TAG_NSA_SLICE << TAG_SHIFT) | ((len as u32) << 20) | (start & 0xF_FFFF))
    }

    #[inline]
    pub const fn export_target(target: u8, en: u8) -> Self {
        Self((TAG_EXPORT_TARGET << TAG_SHIFT) | (((en & 0xF) as u32) << 8) | ((target & 0x3F) as u32))
    }

    #[inline]
    pub const fn interp_param(param: u8) -> Self {
        Self((TAG_INTERP_PARAM << TAG_SHIFT) | (param as u32))
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        (self.0 >> TAG_SHIFT) == TAG_NONE
    }

    #[inline]
    pub const fn kind(self) -> OperandKind {
        let payload = self.0 & 0x0FFF_FFFF;
        match self.0 >> TAG_SHIFT {
            TAG_SGPR => OperandKind::Sgpr {
                reg: (payload & 0xFF) as u8,
                dwords: ((payload >> 8) & 0xFF) as u8,
            },
            TAG_VGPR => OperandKind::Vgpr {
                reg: (payload & 0xFF) as u8,
                dwords: ((payload >> 8) & 0xFF) as u8,
            },
            TAG_SPECIAL => OperandKind::SpecialReg {
                reg: SpecialReg::from_u8((payload & 0xFF) as u8),
                dwords: ((payload >> 8) & 0xFF) as u8,
            },
            TAG_INLINE_CONST => OperandKind::InlineConst {
                code: (payload & 0xFF) as u8,
            },
            TAG_LITERAL_IDX => OperandKind::LiteralIdx { idx: payload },
            TAG_IMM16 => OperandKind::Imm16 {
                val: (payload & 0xFFFF) as u16,
                signed: ((payload >> 16) & 1) != 0,
            },
            TAG_IMM21 => OperandKind::Imm21 {
                val: payload & 0x1F_FFFF,
                signed: ((payload >> 21) & 1) != 0,
            },
            TAG_ATTR => OperandKind::Attr {
                attr: (payload & 0x3F) as u8,
                chan: ((payload >> 8) & 3) as u8,
                high: ((payload >> 16) & 1) != 0,
            },
            TAG_NSA_SLICE => OperandKind::NsaSlice {
                start: payload & 0xF_FFFF,
                len: ((payload >> 20) & 0xFF) as u8,
            },
            TAG_EXPORT_TARGET => OperandKind::ExportTarget {
                target: (payload & 0x3F) as u8,
                en: ((payload >> 8) & 0xF) as u8,
            },
            TAG_INTERP_PARAM => OperandKind::InterpParam((payload & 0xFF) as u8),
            _ => OperandKind::None,
        }
    }

    /// Sign- or zero-extended integer value for `Imm16`, `Imm21`, or integer `InlineConst`.
    #[inline]
    pub const fn imm_i32(self) -> Option<i32> {
        match self.kind() {
            OperandKind::Imm16 { val, signed } => {
                if signed {
                    Some(val as i16 as i32)
                } else {
                    Some(val as i32)
                }
            }
            OperandKind::Imm21 { val, signed } => {
                if signed {
                    Some(((val << 11) as i32) >> 11)
                } else {
                    Some(val as i32)
                }
            }
            OperandKind::InlineConst { code } => inline_const_i32(code),
            _ => None,
        }
    }

    /// Resolve a 32-bit literal value using the program's literal table.
    #[inline]
    pub fn literal_u32(self, literals: &[u32]) -> Option<u32> {
        match self.kind() {
            OperandKind::LiteralIdx { idx } => literals.get(idx as usize).copied(),
            _ => None,
        }
    }
}

impl std::fmt::Debug for Operand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.kind(), f)
    }
}

/// Decode an RDNA2 integer inline constant code (`128..=192` -> `0..=64`, `193..=208` -> `-1..=-16`).
#[inline]
pub const fn inline_const_i32(code: u8) -> Option<i32> {
    match code {
        128..=192 => Some((code - 128) as i32),
        193..=208 => Some(-((code - 192) as i32)),
        _ => None,
    }
}

/// Decode an RDNA2 float inline constant code (`240..=248`) as `f32`.
#[inline]
pub const fn inline_const_f32(code: u8) -> Option<f32> {
    match code {
        240 => Some(0.5),
        241 => Some(-0.5),
        242 => Some(1.0),
        243 => Some(-1.0),
        244 => Some(2.0),
        245 => Some(-2.0),
        246 => Some(4.0),
        247 => Some(-4.0),
        248 => Some(0.159_154_94), // 1 / (2 * pi)
        _ => None,
    }
}

/// Decode an RDNA2 inline constant code (`240..=248`) as IEEE-754 binary16 bits (used for 16-bit integer/f16 operands).
#[inline]
pub const fn inline_const_f16_bits(code: u8) -> Option<u16> {
    match code {
        240 => Some(0x3800), // 0.5
        241 => Some(0xB800), // -0.5
        242 => Some(0x3C00), // 1.0
        243 => Some(0xBC00), // -1.0
        244 => Some(0x4000), // 2.0
        245 => Some(0xC000), // -2.0
        246 => Some(0x4400), // 4.0
        247 => Some(0xC400), // -4.0
        248 => Some(0x3118), // 1 / (2 * pi)
        _ => None,
    }
}

/// Packed VALU modifiers stored in [`MachineInst::aux`] for VOP1/VOP2/VOPC/VOP3/VOP3B/VOP3P.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ValuMods {
    /// Bit `i` = abs on `src[i]` (for VOP3P: `neg_hi` bits, or `abs` on `v_fma_mix*`).
    pub abs: u8,
    /// Bit `i` = neg on `src[i]` (for VOP3P: `neg_lo` bits, or `neg` on `v_fma_mix*`).
    pub neg: u8,
    /// Output clamp (`[0, 1]` for float, saturate for int).
    pub clamp: bool,
    /// Output modifier: `0` = none, `1` = `mul:2`, `2` = `mul:4`, `3` = `div:2`.
    pub omod: u8,
    /// VOP3 4-bit `op_sel` (`[s0,s1,s2,dst]`, or `[FI, BOUND_CTRL]` on `v_permlane16*`); VOP3P 3-bit `op_sel`.
    pub op_sel: u8,
    /// VOP3P 3-bit `op_sel_hi`.
    pub op_sel_hi: u8,
    pub is_dpp16: bool,
    pub is_dpp8: bool,
    pub is_sdwa: bool,
}

impl ValuMods {
    #[inline]
    pub const fn to_aux(self) -> u32 {
        ((self.abs & 0x7) as u32)
            | (((self.neg & 0x7) as u32) << 3)
            | ((self.clamp as u32) << 6)
            | (((self.omod & 0x3) as u32) << 7)
            | (((self.op_sel & 0xF) as u32) << 9)
            | (((self.op_sel_hi & 0x7) as u32) << 13)
            | ((self.is_dpp16 as u32) << 16)
            | ((self.is_dpp8 as u32) << 17)
            | ((self.is_sdwa as u32) << 18)
    }

    #[inline]
    pub const fn from_aux(aux: u32) -> Self {
        Self {
            abs: (aux & 0x7) as u8,
            neg: ((aux >> 3) & 0x7) as u8,
            clamp: ((aux >> 6) & 1) != 0,
            omod: ((aux >> 7) & 0x3) as u8,
            op_sel: ((aux >> 9) & 0xF) as u8,
            op_sel_hi: ((aux >> 13) & 0x7) as u8,
            is_dpp16: ((aux >> 16) & 1) != 0,
            is_dpp8: ((aux >> 17) & 1) != 0,
            is_sdwa: ((aux >> 18) & 1) != 0,
        }
    }
}

/// Packed memory / export flags stored in [`MachineInst::aux`] for SMEM/MUBUF/MTBUF/MIMG/FLAT/GLOBAL/SCRATCH/DS/EXP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MemFlags {
    pub glc: bool,
    pub slc: bool,
    pub dlc: bool,
    pub tfe: bool,
    pub lwe: bool,
    pub unorm: bool,
    pub a16: bool,
    pub d16: bool,
    pub r128: bool,
    pub lds: bool,
    pub offen: bool,
    pub idxen: bool,
    pub gds: bool,
    pub compr: bool,
    pub done: bool,
    pub vm: bool,
    /// MIMG `dim` (3-bit `SQ_RSRC_IMG_*`).
    pub dim: u8,
    /// MIMG `dmask` (4-bit channel mask).
    pub dmask: u8,
    /// MIMG NSA extra dword count (`0..=3`; non-zero means NSA addressing).
    pub nsa_dwords: u8,
    /// MTBUF 7-bit data format code (mutually exclusive with MIMG `dim`/`dmask`).
    pub mtbuf_format: u8,
}

impl MemFlags {
    #[inline]
    pub const fn is_nsa(self) -> bool {
        self.nsa_dwords > 0
    }

    #[inline]
    pub const fn to_aux(self) -> u32 {
        let low = (self.glc as u32)
            | ((self.slc as u32) << 1)
            | ((self.dlc as u32) << 2)
            | ((self.tfe as u32) << 3)
            | ((self.lwe as u32) << 4)
            | ((self.unorm as u32) << 5)
            | ((self.a16 as u32) << 6)
            | ((self.d16 as u32) << 7)
            | ((self.r128 as u32) << 8)
            | ((self.lds as u32) << 9)
            | ((self.offen as u32) << 10)
            | ((self.idxen as u32) << 11)
            | ((self.gds as u32) << 12)
            | ((self.compr as u32) << 13)
            | ((self.done as u32) << 14)
            | ((self.vm as u32) << 15);
        if self.mtbuf_format != 0 {
            low | (((self.mtbuf_format & 0x7F) as u32) << 16)
        } else {
            low | (((self.dim & 0x7) as u32) << 16)
                | (((self.dmask & 0xF) as u32) << 19)
                | (((self.nsa_dwords & 0x3) as u32) << 23)
        }
    }

    #[inline]
    pub const fn from_aux(aux: u32, encoding: Encoding) -> Self {
        let is_mtbuf = matches!(encoding, Encoding::Mtbuf);
        Self {
            glc: (aux & 1) != 0,
            slc: ((aux >> 1) & 1) != 0,
            dlc: ((aux >> 2) & 1) != 0,
            tfe: ((aux >> 3) & 1) != 0,
            lwe: ((aux >> 4) & 1) != 0,
            unorm: ((aux >> 5) & 1) != 0,
            a16: ((aux >> 6) & 1) != 0,
            d16: ((aux >> 7) & 1) != 0,
            r128: ((aux >> 8) & 1) != 0,
            lds: ((aux >> 9) & 1) != 0,
            offen: ((aux >> 10) & 1) != 0,
            idxen: ((aux >> 11) & 1) != 0,
            gds: ((aux >> 12) & 1) != 0,
            compr: ((aux >> 13) & 1) != 0,
            done: ((aux >> 14) & 1) != 0,
            vm: ((aux >> 15) & 1) != 0,
            dim: if is_mtbuf { 0 } else { ((aux >> 16) & 0x7) as u8 },
            dmask: if is_mtbuf { 0 } else { ((aux >> 19) & 0xF) as u8 },
            nsa_dwords: if is_mtbuf { 0 } else { ((aux >> 23) & 0x3) as u8 },
            mtbuf_format: if is_mtbuf { ((aux >> 16) & 0x7F) as u8 } else { 0 },
        }
    }
}

/// Extended modifier payload referenced by [`MachineInst::ext_idx`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExtMod {
    Dpp16 {
        ctrl: u16,
        row_mask: u8,
        bank_mask: u8,
        bound_ctrl: bool,
        fi: bool,
    },
    Dpp8 {
        lanes: [u8; 8],
        fi: bool,
    },
    Sdwa {
        dst_sel: u8,
        dst_unused: u8,
        src0_sel: u8,
        src1_sel: u8,
        src0_sext: bool,
        src1_sext: bool,
    },
    DsOffsets {
        offset0: u8,
        offset1: u8,
    },
}

/// Decoded `ds_swizzle_b32` 16-bit offset mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DsSwizzleMode {
    /// Bitmask mode (`bit 15 == 0`): `(lane & and_mask) | or_mask ^ xor_mask`.
    Bitmask { and_mask: u8, or_mask: u8, xor_mask: u8 },
    /// Quad-permutation mode (`(offset & 0xFF00) == 0x8000`): 4 lane selects `0..=3`.
    QuadPerm([u8; 4]),
    /// Raw/unrecognized high-bit mode.
    Raw(u16),
}

impl DsSwizzleMode {
    #[inline]
    pub const fn decode(offset16: u16) -> Self {
        if (offset16 & 0x8000) == 0 {
            Self::Bitmask {
                and_mask: (offset16 & 0x1F) as u8,
                or_mask: ((offset16 >> 5) & 0x1F) as u8,
                xor_mask: ((offset16 >> 10) & 0x1F) as u8,
            }
        } else if (offset16 & 0xFF00) == 0x8000 {
            Self::QuadPerm([
                (offset16 & 3) as u8,
                ((offset16 >> 2) & 3) as u8,
                ((offset16 >> 4) & 3) as u8,
                ((offset16 >> 6) & 3) as u8,
            ])
        } else {
            Self::Raw(offset16)
        }
    }
}

/// Decoded GFX10 `s_waitcnt` immediate (`vmcnt`, `expcnt`, `lgkmcnt`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitCnt {
    pub vmcnt: u8,
    pub expcnt: u8,
    pub lgkmcnt: u8,
}

impl WaitCnt {
    #[inline]
    pub const fn decode(simm16: u16) -> Self {
        Self {
            vmcnt: ((simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4)) as u8,
            expcnt: ((simm16 >> 4) & 0x7) as u8,
            lgkmcnt: ((simm16 >> 8) & 0x3F) as u8,
        }
    }
}

/// Decoded `hwreg(id, offset, size)` immediate used by `s_getreg_b32`, `s_setreg_b32`, and `s_setreg_imm32_b32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HwReg {
    pub id: u8,
    pub offset: u8,
    pub size: u8,
}

impl HwReg {
    #[inline]
    pub const fn decode(simm16: u16) -> Self {
        Self {
            id: (simm16 & 0x3F) as u8,
            offset: ((simm16 >> 6) & 0x1F) as u8,
            size: (((simm16 >> 11) & 0x1F) + 1) as u8,
        }
    }
}

/// Decoded `s_sendmsg` / `s_sendmsghalt` immediate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SendMsg {
    pub msg_id: u8,
    pub op: u8,
    pub stream: u8,
}

impl SendMsg {
    pub const MSG_GS: u8 = 2;
    pub const MSG_GS_DONE: u8 = 3;
    pub const MSG_GS_ALLOC_REQ: u8 = 9;

    #[inline]
    pub const fn decode(simm16: u16) -> Self {
        Self {
            msg_id: (simm16 & 0xF) as u8,
            op: ((simm16 >> 4) & 0x7) as u8,
            stream: ((simm16 >> 8) & 0x3) as u8,
        }
    }
}

/// Sentinel indicating [`MachineInst::ext_idx`] has no out-of-line [`ExtMod`].
pub const NO_EXT: u32 = u32::MAX;

/// Fixed 40-byte decoded RDNA2 machine instruction (`Copy`, zero heap allocation).
///
/// ## Per-Encoding Operand Slot Contract
/// - **SALU / VALU**: `dst` = primary result (or `NONE` for compares/stores), `dst2` = carry-out
///   (`VOP3B` `sdst` or `VOP2` `vcc`), `src[0..3]` = source operands (including implicit `vcc` in).
/// - **VINTRP & VOP3 interp**: `dst` = `vdst`, `src[0]` = `Attr`, `src[1]` = `vsrc` or `InterpParam`,
///   `src[2]` = optional third VGPR (`v_interp_p1lv_f16` / `v_interp_p2_f16`).
/// - **SMEM**: `dst` = `sdata` (loads / `glc` atomics; `NONE` for stores / non-`glc` atomics),
///   `src = [sbase, soff, Imm21, store_or_atomic_sdata]`.
/// - **MUBUF / MTBUF**: `dst` = `vdata` (loads / `glc` atomics; `NONE` for stores / non-`glc` atomics / `lds`),
///   `dst2` = input `vdata` (stores & atomics; `NONE` for loads), `src = [vaddr, srsrc, soffset, Imm16(off12)]`.
/// - **MIMG**: `dst` = `vdata` (loads / samples / BVH / `glc` atomics; `NONE` for stores / non-`glc` atomics),
///   `dst2` = `ssamp` (sampled ops; `NONE` otherwise), `src = [vaddr_or_nsa, srsrc, store_or_atomic_vdata, NONE]`.
/// - **FLAT / GLOBAL / SCRATCH**: `dst` = `vdst` (loads / `glc` atomics; `NONE` for stores / non-`glc` atomics / `lds`),
///   `src = [vaddr, data, saddr, Imm16(off12)]`.
/// - **DS**: `dst` = `vdst`, `src = [addr, data0, data1, Imm16(off16)]` (`ext_idx` holds `DsOffsets` for 2-addr ops).
/// - **EXP**: `dst` = `NONE`, `dst2` = `ExportTarget(tgt, en)`, `src[0..4]` = 4 export channels (`Vgpr` or `Off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineInst {
    /// Byte offset of this instruction from the start of the code stream.
    pub pc: u32,
    /// Encoded instruction length in bytes (`4`, `8`, `12`, `16`, or `20`).
    pub len_bytes: u8,
    /// Hardware encoding family.
    pub encoding: Encoding,
    /// Dense typed RDNA2 opcode.
    pub opcode: Opcode,
    /// Primary written destination (`Operand::NONE` when the instruction does not write a register).
    pub dst: Operand,
    /// Secondary slot (`VOP3B`/`VOP2` carry-out, `MUBUF`/`MTBUF` store/atomic `vdata`, `MIMG` `ssamp`, or `EXP` target).
    pub dst2: Operand,
    /// Up to 4 inline source operands.
    pub src: [Operand; 4],
    /// Encoding-specific packed flags (see [`ValuMods`] and [`MemFlags`]).
    pub aux: u32,
    /// Index into [`crate::DecodedProgram::ext_mods`], or [`NO_EXT`] (`u32::MAX`).
    pub ext_idx: u32,
}

// Compile-time size invariant: exact 40 bytes (<= 48 B budget).
const _: () = assert!(std::mem::size_of::<MachineInst>() == 40);
const _: () = assert!(std::mem::size_of::<Operand>() == 4);

impl MachineInst {
    /// Unpack VALU modifiers from [`Self::aux`].
    #[inline]
    pub const fn valu_mods(&self) -> ValuMods {
        ValuMods::from_aux(self.aux)
    }

    /// Unpack memory/export flags from [`Self::aux`].
    #[inline]
    pub const fn mem_flags(&self) -> MemFlags {
        MemFlags::from_aux(self.aux, self.encoding)
    }

    /// Look up the optional out-of-line [`ExtMod`] for this instruction.
    #[inline]
    pub fn ext_mod<'a>(&self, ext_mods: &'a [ExtMod]) -> Option<&'a ExtMod> {
        if self.ext_idx == NO_EXT {
            None
        } else {
            ext_mods.get(self.ext_idx as usize)
        }
    }

    /// Next sequential PC immediately following this instruction.
    #[inline]
    pub const fn next_pc(&self) -> u32 {
        self.pc.wrapping_add(self.len_bytes as u32)
    }
}

//! Zero-panic DXBC, FSSM, and FSPX shader container & metadata parser.
//!
//! Supports:
//! - DXBC containers (`DXIL` with `XDAT`/`XBCH` zlib-compressed `FSSM`, direct `FSSM`, `ACCC`/`FSPX`,
//!   `SHEX`/`SHDR`, `PSV0`, `ISG1`/`OSG1`/`PSG1`, `RDEF`, `SFI0`).
//! - Bare `FSSM` v`0x101` blobs (including PAL stage descriptors at `0x100`, PS input tables,
//!   `DB_SHADER_CONTROL` at `E + 0x138`, VS/MS outputs, PS export patches, and post-code binding tables).
//! - Bare `FSPX` v1 compute blobs.

use std::borrow::Cow;
use smallvec::SmallVec;
use thiserror::Error;

pub use crate::blob_a::{
    BlendRegisters, DepthRasterRegisters, STATE_A_TAG, decode_blob_a_blend,
    decode_blob_a_depth_raster, effective_cb_target_mask, mrt_nibble, state_a_shift,
};
pub use crate::dxbc::{
    ComponentType, DxbcContainer, DxbcPart, FourCC, Psv0Info, PsvSigElement, RdefInfo, Sfi0Flags,
    SignatureElement, parse_psv0, parse_rdef, parse_sfi0, parse_shex_shdr_stage, parse_signature,
};

/// Errors produced while parsing DXBC, FSSM, or FSPX shader containers.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ContainerError {
    #[error("input does not start with a recognized DXBC, FSSM, or FSPX magic")]
    UnrecognizedMagic,
    #[error("container or header truncated: {0}")]
    Truncated(&'static str),
    #[error("malformed container structure: {0}")]
    Malformed(&'static str),
    #[error("unsupported container version: {what} ({version:#x})")]
    UnsupportedVersion { what: &'static str, version: u32 },
    #[error("zlib decompression failed for XBCH payload")]
    ZlibFailed,
}

/// Logical / hardware shader stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShaderStage {
    Vs,
    Ps,
    Gs,
    Hs,
    Ds,
    Cs,
    Ms,
    Ls,
    Es,
    As,
}

impl ShaderStage {
    /// Short lowercase stage name (`"vs"`, `"ps"`, `"cs"`, `"ms"`, etc.).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Vs => "vs",
            Self::Ps => "ps",
            Self::Gs => "gs",
            Self::Hs => "hs",
            Self::Ds => "ds",
            Self::Cs => "cs",
            Self::Ms => "ms",
            Self::Ls => "ls",
            Self::Es => "es",
            Self::As => "as",
        }
    }

    /// Map a `PSV0` `PSVRuntimeInfo1::ShaderStage` byte to [`ShaderStage`].
    #[inline]
    pub const fn from_psv0(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Ps),
            1 => Some(Self::Vs),
            2 => Some(Self::Gs),
            3 => Some(Self::Hs),
            4 => Some(Self::Ds),
            5 => Some(Self::Cs),
            13 => Some(Self::Ms),
            14 => Some(Self::As),
            _ => None,
        }
    }

    /// Map a `SHEX`/`SHDR` version token upper 16-bit program type to [`ShaderStage`].
    #[inline]
    pub const fn from_dxbc_program_type(prog_type: u16) -> Option<Self> {
        match prog_type {
            0 | 0xFFFF => Some(Self::Ps),
            1 | 0xFFFE => Some(Self::Vs),
            2 | 0x4753 => Some(Self::Gs),
            3 | 0x4853 => Some(Self::Hs),
            4 | 0x4453 => Some(Self::Ds),
            5 | 0x4353 => Some(Self::Cs),
            _ => None,
        }
    }
}

/// Compiled RDNA2 wave width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WaveSize {
    Wave32 = 32,
    Wave64 = 64,
}

impl WaveSize {
    #[inline]
    pub const fn lanes(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn is_wave32(self) -> bool {
        matches!(self, Self::Wave32)
    }
}

// ---- FSSM & FSPX constants ----

pub const CODE_END_UNSET: u64 = 0xDEAD_BEEF_DEAD_BEEF;
pub const DB_DEPTH_BEFORE_SHADER: u32 = 1 << 12;
pub const DB_DEPTH_STENCIL_EXPORT_MASK: u32 = 0x7;

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0D;

const FSSM_HEADER: usize = 0x10;
const FSSM_PS_SLOT_FILE_OFFSET: usize = FSSM_HEADER + 0x30;
const FSSM_WAVE_FLAGS_OFFSET: usize = 0xD4;
const FSSM_RECORD_SIZE: u64 = 0x54;
const FSSM_FLAG_WAVE32: u32 = 1 << 5;
const PS_DB_SHADER_CONTROL: usize = 0x138;

const PAL_TABLE_OFFSET: usize = 0x100;
const PAL_RECORD_SIZE: usize = 0x88;
const PAL_TAG_MASK: u64 = 0xFFFF_FFFF_FFFF_0000;
const PAL_TAG: u64 = 0x0000_00C0_0002_0000;
const PAL_MAX_RECORDS: usize = 16;

/// One PAL hardware stage descriptor at FSSM `+0x100 + 0x88 * index`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PalStageDescriptor {
    pub index: u8,
    pub offset: usize,
    pub api_id: u8,
    pub hardware_id: u8,
    pub api_stage: Option<ShaderStage>,
}

/// FSSM pixel-shader input record (`E + 0x24`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PsInputRecord {
    pub usage: u8,
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub row2: u8,
    pub slot: u8,
    pub flags: u8,
}

impl PsInputRecord {
    #[inline]
    pub const fn is_flat(&self) -> bool {
        (self.flags & 0x01) != 0
    }
    #[inline]
    pub const fn is_interp(&self) -> bool {
        (self.flags & 0x02) != 0
    }
    #[inline]
    pub const fn is_fp16(&self) -> bool {
        (self.flags & 0x08) != 0
    }
    #[inline]
    pub const fn is_pack2(&self) -> bool {
        (self.flags & 0x10) != 0
    }
}

/// FSSM vertex-shader input record (`E + 0x24`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VsInputRecord {
    pub usage: u8,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// FSSM VS/MS output record (`E + 0xC8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProducerOutputRecord {
    pub usage: u8,
    pub row: u8,
    pub param: u8,
    pub flags: u8,
}

impl ProducerOutputRecord {
    #[inline]
    pub const fn is_per_primitive(&self) -> bool {
        (self.param & 0x80) != 0
    }
    #[inline]
    pub const fn param_index(&self) -> u8 {
        self.param & 0x7F
    }
    #[inline]
    pub const fn is_fp16(&self) -> bool {
        (self.flags & 0x01) != 0
    }
    #[inline]
    pub const fn is_pack2(&self) -> bool {
        (self.flags & 0x02) != 0
    }
}

/// Full 32-bit (`SPI_SHADER_32_ABGR`, slot 9) PS export patch from FSSM `E + 0x14C`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    pub offset_dwords: u32,
    pub words: SmallVec<[u32; 10]>,
}

/// Extracted metadata and RDNA2 machine code for one shader program.
#[derive(Clone, Debug)]
pub struct ProgramHeader<'a> {
    pub stage: ShaderStage,
    pub wave_size: WaveSize,
    /// Declared LDS allocation in bytes:
    /// - Compute: `((COMPUTE_PGM_RSRC2[23:15]) * 128) * 4` (= `LDS_SIZE * 512` B; `LDS_SIZE * 128` dwords)
    /// - Mesh: `PSV0.shared_memory_bytes` (when non-zero) or FSSM `record + 0x4C`
    pub lds_bytes: u32,
    pub user_sgprs: u8,
    pub vgpr_count: u16,
    pub sgpr_count: u16,
    /// Pixel shader `DB_SHADER_CONTROL` at `E + 0x138` (bit 12 = `DEPTH_BEFORE_SHADER`, bits `0..2` = depth/stencil export).
    pub db_shader_control: Option<u32>,
    /// Pixel shader `SPI_PS_INPUT_ADDR` at `E + 0x134`.
    pub spi_ps_input_addr: Option<u32>,
    pub compute_rsrc1: Option<u32>,
    pub compute_rsrc2: Option<u32>,
    pub num_threads: [u32; 3],
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub mesh_topology: u8,
    pub clip_cntl: u32,
    pub ps_inputs: Vec<PsInputRecord>,
    pub vs_inputs: Vec<VsInputRecord>,
    pub producer_outputs: Vec<ProducerOutputRecord>,
    pub export_patches: Vec<ExportPatch>,
    pub isg1: Vec<SignatureElement>,
    pub osg1: Vec<SignatureElement>,
    pub psg1: Vec<SignatureElement>,
    pub psv0: Option<Psv0Info>,
    pub rdef: Option<RdefInfo>,
    pub sfi0: Option<Sfi0Flags>,
    /// True for Xbox native pipeline-library vertex shaders whose inlined fetch expects the
    /// vertex-buffer `V#` table pointer in `s[0:1]`, `BaseVertex` in `s2`, and `BaseInstance` in `s3`.
    pub inline_vb_table_abi: bool,
    pub code: Cow<'a, [u8]>,
}

impl<'a> ProgramHeader<'a> {
    /// Raw RDNA2 machine code byte slice.
    #[inline]
    pub fn code(&self) -> &[u8] {
        &self.code
    }

    /// Declared LDS allocation in 32-bit dwords (`RSRC2.LDS_SIZE * 128` on CS).
    #[inline]
    pub const fn lds_dwords(&self) -> u32 {
        self.lds_bytes.div_ceil(4)
    }

    /// True if `DB_SHADER_CONTROL` has `DEPTH_BEFORE_SHADER` (bit 12) set and no depth/stencil export.
    #[inline]
    pub const fn early_depth(&self) -> bool {
        match self.db_shader_control {
            Some(v) => (v & DB_DEPTH_BEFORE_SHADER) != 0 && (v & DB_DEPTH_STENCIL_EXPORT_MASK) == 0,
            None => false,
        }
    }

    /// True if `DB_SHADER_CONTROL` enables any depth or stencil export (bits `0..2`).
    #[inline]
    pub const fn exports_depth_or_stencil(&self) -> bool {
        match self.db_shader_control {
            Some(v) => (v & DB_DEPTH_STENCIL_EXPORT_MASK) != 0,
            None => false,
        }
    }
}

/// Safely read `DB_SHADER_CONTROL` from a raw FSSM blob (`E + 0x138`, where `E = 0x10 + rec + 0x54`).
///
/// Strictly guards `rec < 0x38 || rec == CODE_END_UNSET` and checks all arithmetic for overflow
/// and bounds against `blob.len()`.
pub fn fssm_db_shader_control(blob: &[u8]) -> Option<u32> {
    if blob.len() < FSSM_PS_SLOT_FILE_OFFSET + 8 || &blob[0..4] != b"FSSM" {
        return None;
    }
    let rec = u64_at(blob, FSSM_PS_SLOT_FILE_OFFSET).ok()?;
    if rec < 0x38 || rec == CODE_END_UNSET {
        return None;
    }
    let at_u64 = (FSSM_HEADER as u64)
        .checked_add(rec)?
        .checked_add(FSSM_RECORD_SIZE)?
        .checked_add(PS_DB_SHADER_CONTROL as u64)?;
    let at = usize::try_from(at_u64).ok()?;
    u32_at(blob, at).ok()
}

/// Read the compiled wave size from a raw FSSM blob's header flags word at `+0xD4` bit 5.
pub fn fssm_wave_size(blob: &[u8]) -> Option<WaveSize> {
    if blob.len() < FSSM_WAVE_FLAGS_OFFSET + 4 || &blob[0..4] != b"FSSM" {
        return None;
    }
    let flags = u32_at(blob, FSSM_WAVE_FLAGS_OFFSET).ok()?;
    Some(if (flags & FSSM_FLAG_WAVE32) != 0 {
        WaveSize::Wave32
    } else {
        WaveSize::Wave64
    })
}

/// Read PAL stage descriptors at FSSM offset `0x100` (stride `0x88`).
pub fn fssm_pal_stages(blob: &[u8]) -> Vec<PalStageDescriptor> {
    if blob.len() < PAL_TABLE_OFFSET + 8 || &blob[0..4] != b"FSSM" {
        return Vec::new();
    }
    let mut out = Vec::new();
    for index in 0..PAL_MAX_RECORDS {
        let offset = PAL_TABLE_OFFSET + PAL_RECORD_SIZE * index;
        let Ok(tag) = u64_at(blob, offset) else { break };
        if tag == 0 || (tag & PAL_TAG_MASK) != PAL_TAG {
            break;
        }
        let api_id = ((tag >> 8) & 0xFF) as u8;
        let hardware_id = (tag & 0xFF) as u8;
        let api_stage = match api_id {
            0 => Some(ShaderStage::Vs),
            1 => Some(ShaderStage::Ps),
            2 => Some(ShaderStage::Gs),
            3 => Some(ShaderStage::Cs),
            6 => Some(ShaderStage::Ms),
            _ => None,
        };
        out.push(PalStageDescriptor {
            index: index as u8,
            offset,
            api_id,
            hardware_id,
            api_stage,
        });
    }
    out
}

/// Parse one or more [`ProgramHeader`]s from a DXBC container, a bare FSSM blob, or a bare FSPX blob.
pub fn parse_programs(data: &[u8]) -> Result<Vec<ProgramHeader<'_>>, ContainerError> {
    if data.len() < 4 {
        return Err(ContainerError::Truncated("magic"));
    }
    match &data[0..4] {
        b"DXBC" => parse_dxbc_programs(data),
        b"FSSM" => parse_fssm_programs(data, false),
        b"FSPX" => Ok(vec![parse_fspx_program(data)?]),
        _ => Err(ContainerError::UnrecognizedMagic),
    }
}

fn parse_dxbc_programs(data: &[u8]) -> Result<Vec<ProgramHeader<'_>>, ContainerError> {
    let dxbc = DxbcContainer::parse(data)?;
    let isg1 = dxbc
        .part(FourCC::ISG1)
        .map(|p| parse_signature(p.data))
        .transpose()?
        .unwrap_or_default();
    let osg1 = dxbc
        .part(FourCC::OSG1)
        .map(|p| parse_signature(p.data))
        .transpose()?
        .unwrap_or_default();
    let psg1 = dxbc
        .part(FourCC::PSG1)
        .map(|p| parse_signature(p.data))
        .transpose()?
        .unwrap_or_default();
    let psv0 = dxbc
        .part(FourCC::PSV0)
        .map(|p| parse_psv0(p.data))
        .transpose()?;
    let rdef = dxbc
        .part(FourCC::RDEF)
        .map(|p| parse_rdef(p.data))
        .transpose()?;
    let sfi0 = dxbc.part(FourCC::SFI0).and_then(|p| parse_sfi0(p.data));

    let mut programs = Vec::new();
    if let Some(fssm_part) = dxbc.part(FourCC::FSSM) {
        programs.extend(parse_fssm_programs(fssm_part.data, false)?);
    }
    if let Some(accc) = dxbc.part(FourCC::ACCC)
        && accc.data.starts_with(b"FSPX")
    {
        programs.push(parse_fspx_program(accc.data)?);
    }
    if let Some(dxil) = dxbc.part(FourCC::DXIL)
        && dxil.data.get(XDAT_OFFSET..XDAT_OFFSET + 4) == Some(b"XDAT")
    {
        let count = u32_at(dxil.data, XDAT_OFFSET + 4)? as usize;
        if count > MAX_XDAT_ENTRIES {
            return Err(ContainerError::Malformed("implausible XDAT entry count"));
        }
        for i in 0..count {
            let at = XDAT_OFFSET + 12 + 12 * i;
            if u32_at(dxil.data, at)? != KIND_NATIVE {
                continue;
            }
            let off = u32_at(dxil.data, at + 4)? as u64;
            let len = u32_at(dxil.data, at + 8)? as u64;
            let blob = slice_u64(dxil.data, off, len)
                .ok_or(ContainerError::Truncated("XDAT native entry"))?;
            let inflated = unpack_xbch(blob)?;
            programs.extend(parse_fssm_owned(&inflated)?);
        }
    }

    // If the DXBC has only SHEX/SHDR (no native FSSM/FSPX), return a metadata-only header with empty native code.
    if programs.is_empty() {
        let stage = dxbc
            .part(FourCC::SHEX)
            .and_then(|p| parse_shex_shdr_stage(p.data))
            .or_else(|| dxbc.part(FourCC::SHDR).and_then(|p| parse_shex_shdr_stage(p.data)))
            .or_else(|| psv0.as_ref().and_then(|p| p.stage))
            .or_else(|| rdef.and_then(|r| r.stage));
        if let Some(stage) = stage {
            programs.push(ProgramHeader {
                stage,
                wave_size: WaveSize::Wave64,
                lds_bytes: psv0.as_ref().map_or(0, |p| p.shared_memory_bytes),
                user_sgprs: 0,
                vgpr_count: 0,
                sgpr_count: 0,
                db_shader_control: None,
                spi_ps_input_addr: None,
                compute_rsrc1: None,
                compute_rsrc2: None,
                num_threads: psv0.as_ref().map_or([0; 3], |p| p.num_threads),
                max_vertices: psv0.as_ref().map_or(0, |p| u32::from(p.max_vertices)),
                max_primitives: psv0.as_ref().map_or(0, |p| u32::from(p.max_primitives)),
                mesh_topology: psv0.as_ref().map_or(0, |p| p.mesh_topology),
                clip_cntl: 0,
                ps_inputs: Vec::new(),
                vs_inputs: Vec::new(),
                producer_outputs: Vec::new(),
                export_patches: Vec::new(),
                isg1: Vec::new(),
                osg1: Vec::new(),
                psg1: Vec::new(),
                psv0: None,
                rdef: None,
                sfi0: None,
                inline_vb_table_abi: false,
                code: Cow::Borrowed(&[]),
            });
        }
    }

    // Attach DXBC-level metadata (`ISG1`, `OSG1`, `PSG1`, `PSV0`, `RDEF`, `SFI0`) to each program.
    for prog in &mut programs {
        prog.isg1 = isg1.clone();
        prog.osg1 = osg1.clone();
        prog.psg1 = psg1.clone();
        prog.psv0 = psv0.clone();
        prog.rdef = rdef;
        prog.sfi0 = sfi0;
        if prog.stage == ShaderStage::Ms
            && let Some(p) = &psv0
        {
            if p.shared_memory_bytes > 0 {
                prog.lds_bytes = p.shared_memory_bytes;
            }
            if p.num_threads != [0; 3] {
                prog.num_threads = p.num_threads;
            }
        }
    }
    Ok(programs)
}

pub use crate::container_fssm::{
    parse_fssm_programs, parse_fspx_compute_parts, parse_fspx_program, strip_native_rdna2_prologue,
};
use crate::container_fssm::{parse_fssm_owned, unpack_xbch};

#[inline]
pub(crate) fn u16_at(data: &[u8], at: usize) -> Result<u16, ContainerError> {
    let end = at.checked_add(2).ok_or(ContainerError::Malformed("offset overflow"))?;
    let b = data.get(at..end).ok_or(ContainerError::Truncated("u16"))?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

#[inline]
pub(crate) fn u32_at(data: &[u8], at: usize) -> Result<u32, ContainerError> {
    let end = at.checked_add(4).ok_or(ContainerError::Malformed("offset overflow"))?;
    let b = data.get(at..end).ok_or(ContainerError::Truncated("u32"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
pub(crate) fn u64_at(data: &[u8], at: usize) -> Result<u64, ContainerError> {
    let end = at.checked_add(8).ok_or(ContainerError::Malformed("offset overflow"))?;
    let b = data.get(at..end).ok_or(ContainerError::Truncated("u64"))?;
    Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
}

#[inline]
pub(crate) fn slice_u64(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let count = usize::try_from(len).ok()?;
    data.get(start..start.checked_add(count)?)
}

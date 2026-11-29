//! Zero-panic DXBC container and metadata chunk parsers (`ISG1`/`OSG1`/`PSG1`, `PSV0`,
//! `RDEF`, `SFI0`, `SHEX`/`SHDR`).

use crate::container::{ContainerError, ShaderStage, u16_at, u32_at, u64_at};

/// 4-byte DXBC chunk tag.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct FourCC(pub [u8; 4]);

impl FourCC {
    pub const DXIL: Self = Self(*b"DXIL");
    pub const SHEX: Self = Self(*b"SHEX");
    pub const SHDR: Self = Self(*b"SHDR");
    pub const FSSM: Self = Self(*b"FSSM");
    pub const ACCC: Self = Self(*b"ACCC");
    pub const PSV0: Self = Self(*b"PSV0");
    pub const ISG1: Self = Self(*b"ISG1");
    pub const OSG1: Self = Self(*b"OSG1");
    pub const PSG1: Self = Self(*b"PSG1");
    pub const RDEF: Self = Self(*b"RDEF");
    pub const SFI0: Self = Self(*b"SFI0");
    pub const RTS0: Self = Self(*b"RTS0");
    pub const STAT: Self = Self(*b"STAT");
    pub const HASH: Self = Self(*b"HASH");
    pub const PRIV: Self = Self(*b"PRIV");
}

impl std::fmt::Display for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for &b in &self.0 {
            let c = if b.is_ascii_graphic() { b as char } else { '.' };
            write!(f, "{c}")?;
        }
        Ok(())
    }
}

impl std::fmt::Debug for FourCC {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FourCC(\"{self}\")")
    }
}

/// One FourCC-tagged chunk inside a DXBC container.
#[derive(Clone, Copy, Debug)]
pub struct DxbcPart<'a> {
    pub fourcc: FourCC,
    pub offset: usize,
    pub data: &'a [u8],
}

/// Parsed DXBC container referencing slices of the input buffer.
#[derive(Clone, Debug)]
pub struct DxbcContainer<'a> {
    pub digest: [u8; 16],
    pub version: (u16, u16),
    pub parts: Vec<DxbcPart<'a>>,
}

const DXBC_HEADER_SIZE: usize = 0x20;
const MAX_DXBC_PARTS: usize = 256;
const MAX_SIG_ELEMENTS: usize = 256;

impl<'a> DxbcContainer<'a> {
    /// Parse a DXBC container safely without panicking on truncated or malformed inputs.
    pub fn parse(data: &'a [u8]) -> Result<Self, ContainerError> {
        if data.len() < DXBC_HEADER_SIZE || &data[0..4] != b"DXBC" {
            return Err(ContainerError::UnrecognizedMagic);
        }
        let mut digest = [0u8; 16];
        digest.copy_from_slice(&data[4..20]);
        let version = (u16_at(data, 0x14)?, u16_at(data, 0x16)?);
        let total = u32_at(data, 0x18)? as usize;
        if total < DXBC_HEADER_SIZE || total > data.len() {
            return Err(ContainerError::Malformed("DXBC total size out of range"));
        }
        let data = &data[..total];
        let count = u32_at(data, 0x1C)? as usize;
        if count > MAX_DXBC_PARTS {
            return Err(ContainerError::Malformed("implausible DXBC part count"));
        }
        let table_end = DXBC_HEADER_SIZE
            .checked_add(
                count
                    .checked_mul(4)
                    .ok_or(ContainerError::Malformed("part table overflow"))?,
            )
            .ok_or(ContainerError::Malformed("part table overflow"))?;
        if table_end > data.len() {
            return Err(ContainerError::Truncated("DXBC part offset table"));
        }
        let mut parts = Vec::with_capacity(count);
        for i in 0..count {
            let offset = u32_at(data, DXBC_HEADER_SIZE + 4 * i)? as usize;
            let hdr_end = offset
                .checked_add(8)
                .ok_or(ContainerError::Malformed("part offset overflow"))?;
            let hdr = data
                .get(offset..hdr_end)
                .ok_or(ContainerError::Truncated("DXBC part header"))?;
            let fourcc = FourCC([hdr[0], hdr[1], hdr[2], hdr[3]]);
            let size = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            let body_end = hdr_end
                .checked_add(size)
                .ok_or(ContainerError::Malformed("part size overflow"))?;
            let body = data
                .get(hdr_end..body_end)
                .ok_or(ContainerError::Truncated("DXBC part body"))?;
            parts.push(DxbcPart {
                fourcc,
                offset,
                data: body,
            });
        }
        Ok(Self {
            digest,
            version,
            parts,
        })
    }

    /// Return the first part matching `fourcc`, if present.
    pub fn part(&self, fourcc: FourCC) -> Option<&DxbcPart<'a>> {
        self.parts.iter().find(|p| p.fourcc == fourcc)
    }
}

/// D3D signature register component type (`D3D_REGISTER_COMPONENT_TYPE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentType {
    Uint,
    Sint,
    Float,
    Unknown(u32),
}

impl ComponentType {
    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            1 => Self::Uint,
            2 => Self::Sint,
            3 => Self::Float,
            other => Self::Unknown(other),
        }
    }
}

/// One element of a DXBC `ISG1`, `OSG1`, or `PSG1` signature chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignatureElement {
    pub stream: u32,
    pub semantic: String,
    pub semantic_index: u32,
    pub system_value: u32,
    pub component_type: ComponentType,
    pub register: u32,
    pub mask: u8,
    pub rw_mask: u8,
}

/// Parse a DXBC `ISG1`, `OSG1`, or `PSG1` signature chunk (32-byte element records).
pub fn parse_signature(data: &[u8]) -> Result<Vec<SignatureElement>, ContainerError> {
    if data.len() < 8 {
        return Err(ContainerError::Truncated("signature header"));
    }
    let count = u32_at(data, 0)? as usize;
    let first_off = u32_at(data, 4)? as usize;
    if count > MAX_SIG_ELEMENTS {
        return Err(ContainerError::Malformed("implausible signature element count"));
    }
    if first_off < 8 {
        return Err(ContainerError::Malformed("signature element offset < 8"));
    }
    let elems_end = first_off
        .checked_add(
            count
                .checked_mul(32)
                .ok_or(ContainerError::Malformed("signature overflow"))?,
        )
        .ok_or(ContainerError::Malformed("signature overflow"))?;
    if elems_end > data.len() {
        return Err(ContainerError::Truncated("signature element table"));
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = first_off + 32 * i;
        let stream = u32_at(data, base)?;
        let name_off = u32_at(data, base + 4)? as usize;
        let semantic_index = u32_at(data, base + 8)?;
        let system_value = u32_at(data, base + 12)?;
        let ctype = u32_at(data, base + 16)?;
        let register = u32_at(data, base + 20)?;
        let mask = data[base + 24];
        let rw_mask = data[base + 25];
        if name_off < elems_end || name_off >= data.len() {
            return Err(ContainerError::Malformed(
                "signature semantic name offset out of bounds",
            ));
        }
        let rest = &data[name_off..];
        let nul = rest
            .iter()
            .position(|&b| b == 0)
            .ok_or(ContainerError::Malformed("unterminated signature semantic name"))?;
        let semantic = String::from_utf8_lossy(&rest[..nul]).into_owned();
        out.push(SignatureElement {
            stream,
            semantic,
            semantic_index,
            system_value,
            component_type: ComponentType::from_raw(ctype),
            register,
            mask,
            rw_mask,
        });
    }
    Ok(out)
}

/// One input signature element from `PSV0` (carries D3D interpolation mode).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsvSigElement {
    pub rows: u8,
    pub start_row: u8,
    pub cols: u8,
    pub start_col: u8,
    pub kind: u8,
    pub component_type: u8,
    pub interp_mode: u8,
    pub name: String,
}

/// Parsed `PSV0` pipeline state validation chunk.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Psv0Info {
    pub stage: Option<ShaderStage>,
    pub shared_memory_bytes: u32,
    pub max_vertices: u16,
    pub max_primitives: u16,
    pub mesh_topology: u8,
    pub num_threads: [u32; 3],
    pub uses_view_id: bool,
    pub resource_count: u32,
    pub input_elements: Vec<PsvSigElement>,
}

/// Parse a `PSV0` chunk safely.
pub fn parse_psv0(data: &[u8]) -> Result<Psv0Info, ContainerError> {
    if data.len() < 4 {
        return Err(ContainerError::Truncated("PSV0 runtime info size"));
    }
    let rt_size = u32_at(data, 0)? as usize;
    let rt_end = 4usize
        .checked_add(rt_size)
        .ok_or(ContainerError::Malformed("PSV0 runtime info overflow"))?;
    let rt = data
        .get(4..rt_end)
        .ok_or(ContainerError::Truncated("PSV0 runtime info"))?;
    let mut info = Psv0Info::default();
    if rt.len() >= 26 {
        info.stage = ShaderStage::from_psv0(rt[24]);
        info.uses_view_id = rt[25] != 0;
    }
    if info.stage == Some(ShaderStage::Ms) && rt.len() >= 48 {
        info.shared_memory_bytes = u32_at(rt, 0)?;
        info.max_vertices = u16_at(rt, 12)?;
        info.max_primitives = u16_at(rt, 14)?;
        info.mesh_topology = rt[27];
        info.num_threads = [u32_at(rt, 36)?, u32_at(rt, 40)?, u32_at(rt, 44)?];
    } else if info.stage == Some(ShaderStage::Cs) && rt.len() >= 48 {
        info.num_threads = [u32_at(rt, 36)?, u32_at(rt, 40)?, u32_at(rt, 44)?];
    }

    let mut pos = rt_end;
    if pos.checked_add(4).is_some_and(|e| e <= data.len()) {
        let resources = u32_at(data, pos)?;
        info.resource_count = resources;
        pos += 4;
        if resources > 0 {
            if pos.checked_add(4).is_none_or(|e| e > data.len()) {
                return Ok(info);
            }
            let bind_size = u32_at(data, pos)? as usize;
            pos += 4;
            let skip = bind_size
                .checked_mul(resources as usize)
                .ok_or(ContainerError::Malformed("PSV0 binding table overflow"))?;
            pos = pos
                .checked_add(skip)
                .ok_or(ContainerError::Malformed("PSV0 binding table overflow"))?;
            if pos > data.len() {
                return Err(ContainerError::Truncated("PSV0 resource bindings"));
            }
        }
        if pos.checked_add(4).is_some_and(|e| e <= data.len()) {
            let str_size = u32_at(data, pos)? as usize;
            pos += 4;
            let str_end = pos
                .checked_add(str_size)
                .ok_or(ContainerError::Malformed("PSV0 string table overflow"))?;
            let heap = data
                .get(pos..str_end)
                .ok_or(ContainerError::Truncated("PSV0 string table"))?;
            pos = str_end;
            if pos.checked_add(4).is_some_and(|e| e <= data.len()) {
                let sem_cnt = u32_at(data, pos)? as usize;
                pos += 4;
                let sem_skip = sem_cnt
                    .checked_mul(4)
                    .ok_or(ContainerError::Malformed("PSV0 semantic index overflow"))?;
                pos = pos
                    .checked_add(sem_skip)
                    .ok_or(ContainerError::Malformed("PSV0 semantic index overflow"))?;
                if pos.checked_add(4).is_some_and(|e| e <= data.len()) && rt.len() >= 32 {
                    let esz = u32_at(data, pos)? as usize;
                    pos += 4;
                    let elem_count = rt[28] as usize;
                    if esz >= 16 && elem_count <= MAX_SIG_ELEMENTS {
                        let arr_end = pos.saturating_add(elem_count.saturating_mul(esz));
                        if arr_end <= data.len() {
                            for i in 0..elem_count {
                                let b = &data[pos + i * esz..pos + (i + 1) * esz];
                                let noff = u32_at(b, 0)? as usize;
                                let name = if noff > 0 && noff < heap.len() {
                                    let tail = &heap[noff..];
                                    let end =
                                        tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
                                    String::from_utf8_lossy(&tail[..end]).into_owned()
                                } else {
                                    String::new()
                                };
                                info.input_elements.push(PsvSigElement {
                                    rows: b[8],
                                    start_row: b[9],
                                    cols: b[10] & 0xF,
                                    start_col: (b[10] >> 4) & 0x3,
                                    kind: b[11],
                                    component_type: b[12],
                                    interp_mode: b[13],
                                    name,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(info)
}

/// Parsed `RDEF` chunk header summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdefInfo {
    pub cbuffer_count: u32,
    pub resource_count: u32,
    pub target_version_major: u8,
    pub target_version_minor: u8,
    pub program_type: u16,
    pub stage: Option<ShaderStage>,
}

/// Parse a DXBC `RDEF` chunk header safely.
pub fn parse_rdef(data: &[u8]) -> Result<RdefInfo, ContainerError> {
    if data.len() < 20 {
        return Err(ContainerError::Truncated("RDEF header"));
    }
    let cbuffer_count = u32_at(data, 0)?;
    let resource_count = u32_at(data, 8)?;
    let target_version_minor = data[16];
    let target_version_major = data[17];
    let program_type = u16_at(data, 18)?;
    Ok(RdefInfo {
        cbuffer_count,
        resource_count,
        target_version_major,
        target_version_minor,
        program_type,
        stage: ShaderStage::from_dxbc_program_type(program_type),
    })
}

/// Parsed `SFI0` (Shader Feature Info) 64-bit flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sfi0Flags {
    pub raw: u64,
    pub resource_heap_directly_indexed: bool,
    pub sampler_heap_directly_indexed: bool,
}

const SFI0_RESOURCE_HEAP: u64 = 1 << 25;
const SFI0_SAMPLER_HEAP: u64 = 1 << 26;

/// Parse an `SFI0` chunk if at least 8 bytes are present.
pub fn parse_sfi0(data: &[u8]) -> Option<Sfi0Flags> {
    let raw = u64_at(data, 0).ok()?;
    Some(Sfi0Flags {
        raw,
        resource_heap_directly_indexed: (raw & SFI0_RESOURCE_HEAP) != 0,
        sampler_heap_directly_indexed: (raw & SFI0_SAMPLER_HEAP) != 0,
    })
}

/// Extract [`ShaderStage`] from a DXBC `SHEX` or `SHDR` version token.
pub fn parse_shex_shdr_stage(data: &[u8]) -> Option<ShaderStage> {
    let ver = u32_at(data, 0).ok()?;
    ShaderStage::from_dxbc_program_type(((ver >> 16) & 0xFFFF) as u16)
}

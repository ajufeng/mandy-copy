//! Bare `FSSM` v`0x101`, `FSPX` v1, and `XBCH` zlib payload parsers.

use std::borrow::Cow;
use smallvec::SmallVec;

use crate::container::{
    CODE_END_UNSET, ContainerError, ExportPatch, ProducerOutputRecord, ProgramHeader,
    PsInputRecord, ShaderStage, VsInputRecord, WaveSize, slice_u64, u16_at, u32_at, u64_at,
};

const MAX_XDAT_ENTRIES: usize = 64;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const MAX_UNPACKED: u64 = 16 << 20;

const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
const FSSM_RECORD_SIZE: u64 = 0x54;
const FSSM_RECORD_FLAGS: usize = 0x14;
const FSSM_FLAG_WAVE32: u32 = 1 << 5;
const FSSM_RECORD_LDS: usize = 0x4C;
const FSSM_RECORD_REGS: usize = 0x50;

const FSSM_SLOTS: [(ShaderStage, usize); 8] = [
    (ShaderStage::Ls, 0x08),
    (ShaderStage::Hs, 0x10),
    (ShaderStage::Es, 0x18),
    (ShaderStage::Gs, 0x20),
    (ShaderStage::Vs, 0x28),
    (ShaderStage::Ps, 0x30),
    (ShaderStage::Ms, 0x48),
    (ShaderStage::Cs, 0x60),
];

const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14C;
const PATCH_SLOT_DWORDS: usize = 10;
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;

const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xC4;
const VS_OUTPUTS: usize = 0xC8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;

const FSPX_VERSION: u32 = 1;
const FSPX_HEADER: usize = 0x10;
const FSPX_PACKET: u32 = 0;
const FSPX_CODE: u32 = 6;
const FSPX_METADATA: u32 = 7;
const FSPX_PACKET_THREADS: usize = 0x0C;
const FSPX_PACKET_FLAGS: usize = 0x12;
const FSPX_PACKET_WAVE32: u16 = 1 << 4;
const FSPX_PACKET_RSRC1: usize = 0x14;
const FSPX_PACKET_RSRC2: usize = 0x18;

const FSPX_PROLOGUE_LONG_BYTES: usize = 36;
const FSPX_PROLOGUE_SHORT_BYTES: usize = 24;
const FSPX_PROLOGUE_VOP3_OPCODE: u32 = 0xD580;
/// Matches the measured `word1` pattern across both FSPX (`0x03FE0100`) and FSSM/pipeline-library
/// (`0x03FE0000` / `0x03FF0000`, `docs/fssm_crosscheck.md`) 12-byte hardware NOP records.
const FSPX_PROLOGUE_LITERAL_MASK: u32 = 0xFFFE_0000;
const FSPX_PROLOGUE_LITERAL_VAL: u32 = 0x03FE_0000;

/// Strips the 36-byte (3-record) or 24-byte (2-record) hardware no-op VOP3 opcode `0x180`
/// hash-carrier prologue from raw native RDNA2 / FSPX shader code (`docs/fspx.md`).
///
/// Returns `code` unchanged when no matching prologue is present.
pub fn strip_native_rdna2_prologue(code: &[u8]) -> &[u8] {
    let word_at = |idx: usize| -> Option<u32> {
        let off = idx.checked_mul(4)?;
        let s = code.get(off..off.checked_add(4)?)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    if code.len() >= FSPX_PROLOGUE_LONG_BYTES
        && let (Some(w0), Some(w3), Some(w6)) = (word_at(0), word_at(3), word_at(6))
        && (w0 >> 16) == FSPX_PROLOGUE_VOP3_OPCODE
        && (w3 >> 16) == FSPX_PROLOGUE_VOP3_OPCODE
        && (w6 >> 16) == FSPX_PROLOGUE_VOP3_OPCODE
    {
        return &code[FSPX_PROLOGUE_LONG_BYTES..];
    }
    if code.len() >= FSPX_PROLOGUE_SHORT_BYTES
        && let (Some(w0), Some(w1), Some(w3), Some(w4)) =
            (word_at(0), word_at(1), word_at(3), word_at(4))
        && (w0 >> 16) == FSPX_PROLOGUE_VOP3_OPCODE
        && (w1 & FSPX_PROLOGUE_LITERAL_MASK) == FSPX_PROLOGUE_LITERAL_VAL
        && (w3 >> 16) == FSPX_PROLOGUE_VOP3_OPCODE
        && (w4 & FSPX_PROLOGUE_LITERAL_MASK) == FSPX_PROLOGUE_LITERAL_VAL
    {
        return &code[FSPX_PROLOGUE_SHORT_BYTES..];
    }
    code
}

/// Parses a split FSPX / Xbox native compute PSO `(kind0 dispatch state, kind6 code)` pair
/// (DeviceX slot 67 `DeserializeComputePipelineStateX`), stripping any 24/36-byte hardware NOP
/// prologue from `kind6`.
pub fn parse_fspx_compute_parts<'a>(
    packet: &[u8],
    code: &'a [u8],
) -> Result<ProgramHeader<'a>, ContainerError> {
    let flags = u16_at(packet, FSPX_PACKET_FLAGS)?;
    let wave_size = if (flags & FSPX_PACKET_WAVE32) != 0 {
        WaveSize::Wave32
    } else {
        WaveSize::Wave64
    };
    let rsrc1 = u32_at(packet, FSPX_PACKET_RSRC1)?;
    let rsrc2 = u32_at(packet, FSPX_PACKET_RSRC2)?;
    let granules = (rsrc1 & 0x3F) + 1;
    let vgpr_count = (granules * if wave_size.is_wave32() { 8 } else { 4 }).min(256) as u16;
    let num_threads = [
        u32::from(u16_at(packet, FSPX_PACKET_THREADS)?),
        u32::from(u16_at(packet, FSPX_PACKET_THREADS + 2)?),
        u32::from(u16_at(packet, FSPX_PACKET_THREADS + 4)?),
    ];
    let body = strip_native_rdna2_prologue(code);
    Ok(ProgramHeader {
        stage: ShaderStage::Cs,
        wave_size,
        lds_bytes: ((rsrc2 >> 15) & 0x1FF) * 512,
        user_sgprs: ((rsrc2 >> 1) & 0x1F) as u8,
        vgpr_count,
        sgpr_count: 0,
        db_shader_control: None,
        spi_ps_input_addr: None,
        compute_rsrc1: Some(rsrc1),
        compute_rsrc2: Some(rsrc2),
        num_threads,
        max_vertices: 0,
        max_primitives: 0,
        mesh_topology: 0,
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
        code: Cow::Borrowed(body),
    })
}

pub(crate) fn parse_fssm_owned(fssm: &[u8]) -> Result<Vec<ProgramHeader<'static>>, ContainerError> {
    let borrowed = parse_fssm_programs(fssm, true)?;
    Ok(borrowed
        .into_iter()
        .map(|p| ProgramHeader {
            code: Cow::Owned(p.code.into_owned()),
            ..p
        })
        .collect())
}

/// Parse all stage programs inside a raw `FSSM` v`0x101` blob.
pub fn parse_fssm_programs(
    fssm: &[u8],
    force_owned: bool,
) -> Result<Vec<ProgramHeader<'_>>, ContainerError> {
    if fssm.len() < FSSM_HEADER || &fssm[0..4] != b"FSSM" {
        return Err(ContainerError::UnrecognizedMagic);
    }
    let version = u32_at(fssm, 4)?;
    if version != FSSM_VERSION {
        return Err(ContainerError::UnsupportedVersion {
            what: "FSSM",
            version,
        });
    }
    let payload_len = u64_at(fssm, 8)?;
    let payload = &fssm[FSSM_HEADER..];
    if payload_len != payload.len() as u64 {
        return Err(ContainerError::Malformed(
            "FSSM payload size disagrees with buffer length",
        ));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(ContainerError::Malformed(
            "unexpected FSSM graphics slot count",
        ));
    }

    let mut out = Vec::new();
    for (stage, slot_off) in FSSM_SLOTS {
        let rec_off = u64_at(payload, slot_off)?;
        if rec_off == CODE_END_UNSET {
            continue;
        }
        if rec_off < 0x38 {
            return Err(ContainerError::Malformed(
                "FSSM stage record offset below 0x38",
            ));
        }
        let record = slice_u64(payload, rec_off, FSSM_RECORD_SIZE)
            .ok_or(ContainerError::Truncated("FSSM stage record"))?;
        let code_off = u64_at(record, 0)?;
        let code_len = u64_at(record, 8)?;
        let code_slice = slice_u64(payload, code_off, code_len)
            .ok_or(ContainerError::Truncated("FSSM machine code"))?;
        let flags = u32_at(record, FSSM_RECORD_FLAGS)?;
        let wave_size = if (flags & FSSM_FLAG_WAVE32) != 0 {
            WaveSize::Wave32
        } else {
            WaveSize::Wave64
        };
        let regs = u32_at(record, FSSM_RECORD_REGS)?;
        let vgpr_count = (regs & 0x3FF) as u16;
        let sgpr_count = ((regs >> 20) & 0xFF) as u16;
        if vgpr_count > 256 {
            return Err(ContainerError::Malformed("implausible FSSM VGPR count"));
        }
        let stage_base = usize::try_from(
            rec_off
                .checked_add(FSSM_RECORD_SIZE)
                .ok_or(ContainerError::Malformed("FSSM stage offset overflow"))?,
        )
        .map_err(|_| ContainerError::Malformed("FSSM stage offset overflow"))?;
        let stage_data = payload
            .get(stage_base..)
            .ok_or(ContainerError::Truncated("FSSM stage data"))?;

        let mut hdr = ProgramHeader {
            stage,
            wave_size,
            lds_bytes: 0,
            user_sgprs: 0,
            vgpr_count,
            sgpr_count,
            db_shader_control: None,
            spi_ps_input_addr: None,
            compute_rsrc1: None,
            compute_rsrc2: None,
            num_threads: [0; 3],
            max_vertices: 0,
            max_primitives: 0,
            mesh_topology: 0,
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
            code: if force_owned {
                Cow::Owned(code_slice.to_vec())
            } else {
                Cow::Borrowed(code_slice)
            },
        };

        match stage {
            ShaderStage::Ps => {
                hdr.ps_inputs = parse_ps_inputs(stage_data)?;
                hdr.spi_ps_input_addr = Some(u32_at(stage_data, PS_INPUT_ADDR)?);
                hdr.db_shader_control = Some(u32_at(stage_data, PS_DB_SHADER_CONTROL)?);
                hdr.export_patches = parse_export_patches(stage_data, code_slice.len())?;
            }
            ShaderStage::Vs => {
                hdr.vs_inputs = parse_vs_inputs(stage_data)?;
                hdr.producer_outputs = parse_producer_outputs(stage_data)?;
            }
            ShaderStage::Cs => {
                let rsrc2 = u32_at(stage_data, CS_RSRC2)?;
                hdr.compute_rsrc2 = Some(rsrc2);
                hdr.user_sgprs = ((rsrc2 >> 1) & 0x1F) as u8;
                // COMPUTE_PGM_RSRC2.LDS_SIZE [23:15] is in 128-dword (512-byte) granules.
                hdr.lds_bytes = ((rsrc2 >> 15) & 0x1FF) * 512;
                hdr.num_threads = [
                    u32_at(stage_data, CS_THREADS)?,
                    u32_at(stage_data, CS_THREADS + 4)?,
                    u32_at(stage_data, CS_THREADS + 8)?,
                ];
            }
            ShaderStage::Ms => {
                hdr.producer_outputs = parse_producer_outputs(stage_data)?;
                hdr.clip_cntl = u32_at(stage_data, MS_CLIP_CNTL)?;
                let info = stage_data
                    .get(MS_INFO..MS_INFO + 8)
                    .ok_or(ContainerError::Truncated("FSSM mesh info"))?;
                hdr.num_threads = [u32::from(u16::from_le_bytes([info[0], info[1]])), 1, 1];
                hdr.max_vertices = u32::from(u16::from_le_bytes([info[2], info[3]]));
                hdr.max_primitives = u32::from(u16::from_le_bytes([info[4], info[5]]));
                hdr.user_sgprs = info[6];
                hdr.mesh_topology = info[7];
                hdr.lds_bytes = u32_at(record, FSSM_RECORD_LDS)?;
            }
            _ => {}
        }
        out.push(hdr);
    }
    Ok(out)
}

fn parse_ps_inputs(data: &[u8]) -> Result<Vec<PsInputRecord>, ContainerError> {
    let slice = semantic_slice(data, PS_INPUTS, 8, PS_INPUT_COUNT)?;
    Ok(slice
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInputRecord {
            usage: e[0],
            row: e[1],
            mask: e[2] & 0xF,
            attr: e[3],
            row2: e[5],
            slot: e[6],
            flags: e[7],
        })
        .collect())
}

fn parse_vs_inputs(data: &[u8]) -> Result<Vec<VsInputRecord>, ContainerError> {
    let slice = semantic_slice(data, VS_INPUTS, 5, VS_INPUT_COUNT)?;
    Ok(slice
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInputRecord {
            usage: e[0],
            row: e[1],
            mask: e[2] & 0xF,
            vgpr: e[3],
        })
        .collect())
}

fn parse_producer_outputs(data: &[u8]) -> Result<Vec<ProducerOutputRecord>, ContainerError> {
    let slice = semantic_slice(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?;
    Ok(slice
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| ProducerOutputRecord {
            usage: e[0],
            row: e[1],
            param: e[2],
            flags: e[5],
        })
        .collect())
}

fn semantic_slice(
    data: &[u8],
    at: usize,
    stride: usize,
    count_at: usize,
) -> Result<&[u8], ContainerError> {
    let count = u32_at(data, count_at)?;
    if count > MAX_SEMANTICS {
        return Err(ContainerError::Malformed("implausible FSSM semantic count"));
    }
    let len = stride
        .checked_mul(count as usize)
        .ok_or(ContainerError::Malformed("FSSM semantic table overflow"))?;
    let end = at
        .checked_add(len)
        .ok_or(ContainerError::Malformed("FSSM semantic table overflow"))?;
    data.get(at..end)
        .ok_or(ContainerError::Truncated("FSSM semantic table"))
}

fn parse_export_patches(
    data: &[u8],
    code_len: usize,
) -> Result<Vec<ExportPatch>, ContainerError> {
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    if size > PATCH_SLOT_DWORDS {
        return Err(ContainerError::Malformed(
            "implausible FSSM export patch size",
        ));
    }
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset_dwords = u32_at(data, at)?;
        if offset_dwords == u32::MAX {
            continue;
        }
        let end_bytes = (offset_dwords as usize)
            .checked_add(size)
            .and_then(|d| d.checked_mul(4))
            .ok_or(ContainerError::Malformed("export patch offset overflow"))?;
        if end_bytes > code_len {
            return Err(ContainerError::Malformed("export patch outside code"));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let mut words = SmallVec::with_capacity(size);
        for i in 0..size {
            words.push(u32_at(data, full + 4 * i)?);
        }
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset_dwords,
            words,
        });
    }
    Ok(patches)
}

/// Parse an `FSPX` v1 compute program (used in `ACCC` DXBC parts).
pub fn parse_fspx_program(part: &[u8]) -> Result<ProgramHeader<'_>, ContainerError> {
    if part.len() < FSPX_HEADER || &part[0..4] != b"FSPX" {
        return Err(ContainerError::UnrecognizedMagic);
    }
    let version = u32_at(part, 4)?;
    if version != FSPX_VERSION {
        return Err(ContainerError::UnsupportedVersion {
            what: "FSPX",
            version,
        });
    }
    let count = u32_at(part, 8)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(ContainerError::Malformed("implausible FSPX entry count"));
    }
    let find_entry = |kind: u32| -> Result<&[u8], ContainerError> {
        for i in 0..count {
            let at = FSPX_HEADER + 16 * i;
            if u32_at(part, at)? == kind {
                let off = u64::from(u32_at(part, at + 4)?);
                let len = u64::from(u32_at(part, at + 8)?);
                return slice_u64(part, off, len)
                    .ok_or(ContainerError::Truncated("FSPX entry data"));
            }
        }
        Err(ContainerError::Malformed("required FSPX entry missing"))
    };
    let packet = find_entry(FSPX_PACKET)?;
    let code = find_entry(FSPX_CODE)?;
    let meta = find_entry(FSPX_METADATA)?;
    if u64::from(u32_at(meta, 8)?).checked_mul(4) != Some(code.len() as u64) {
        return Err(ContainerError::Malformed(
            "FSPX code length disagrees with metadata",
        ));
    }
    parse_fspx_compute_parts(packet, code)
}

pub(crate) fn unpack_xbch(blob: &[u8]) -> Result<Vec<u8>, ContainerError> {
    if blob.len() < XBCH_HEADER || &blob[0..4] != b"XBCH" {
        return Err(ContainerError::Malformed("native blob lacks XBCH magic"));
    }
    let version = u32_at(blob, 4)?;
    if version != XBCH_VERSION {
        return Err(ContainerError::UnsupportedVersion {
            what: "XBCH",
            version,
        });
    }
    let packed = u64_at(blob, 8)?;
    let unpacked = u64_at(blob, 16)?;
    if unpacked > MAX_UNPACKED {
        return Err(ContainerError::Malformed("implausible XBCH unpacked size"));
    }
    let stream = slice_u64(blob, XBCH_HEADER as u64, packed)
        .ok_or(ContainerError::Truncated("XBCH compressed stream"))?;
    inflate_zlib_exact(stream, unpacked as usize).ok_or(ContainerError::ZlibFailed)
}

/// Incremental zlib inflater that never eagerly allocates untrusted declared sizes.
fn inflate_zlib_exact(source: &[u8], expected: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::new();
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == expected {
            let mut extra = [0u8; 1];
            let status = state
                .decompress(&source[in_pos..], &mut extra, zlib_rs::InflateFlush::NoFlush)
                .ok()?;
            return (status == zlib_rs::Status::StreamEnd
                && state.total_out() as usize == expected)
                .then_some(out);
        }
        if out_pos == out.len() {
            let next_len = if out.is_empty() {
                expected.min(source.len().saturating_mul(4).max(4096))
            } else {
                out.len().saturating_mul(2).min(expected)
            };
            out.resize(next_len, 0);
        }
        let status = state
            .decompress(
                &source[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return (next_out == expected).then_some(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
        }
    }
}

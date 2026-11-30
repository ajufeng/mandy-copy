//! Clean-room RDNA2 -> SPIR-V 1.5 shader recompiler for the Rust Vulkan runtime.
//!
//! Pipeline stages:
//! 1. **Stage 1 (`cfg`)**: Basic-block CFG discovery, dominance/SCC analysis, structurization,
//!    and pre-lowering [`ScheduleMode`] selection.
//! 2. **Stage 2 (`abi`)**: Resource & stage ABI layout (`Full160` vs `TailUbo128`, Bindless Set 0
//!    `0..=29`, Workgroup LDS with unconditional CS & MS OOB bounds, float controls, stage I/O).
//! 3. **Stage 3 (`lower` + `wave`)**: Typed SSA lowering with 4 isolated capability-driven wave
//!    modules (`native`, `split_halves`, `emulated_xbuf`, `graphics_partition`).
//! 4. **Stage 4 (`passes`)**: Strictly ordered IR passes (`vmm_coherency` BEFORE `lower_addr64`,
//!    then `peephole_dce`).
//! 5. **Stage 5–6**: Mandatory `vk_spv_ir::verify_module` + `vk_spv_emit::emit_module` +
//!    `vk_spv_emit::verify_spirv_words` on every compiled shader.

#![forbid(unsafe_code)]

pub mod abi;
mod abi_bindless;
mod abi_mesh;
pub mod cfg;
mod cfg_struct;
pub mod error;
pub mod lower;
pub mod passes;
pub mod specialize;
mod specialize_depth;
pub mod stage_link;
pub mod wave;

use vk_rdna_decode::{
    DecodeOptions, DecodedProgram, Mcpu, ProgramHeader, ShaderStage as DecodeStage,
    WaveSize as DecodeWaveSize, decode_reachable, parse_programs, strip_native_rdna2_prologue,
    unpatch_int_mrt_exports,
};
use vk_spv_emit::{EmitOptions, constants::cap, emit_module_with_meta};
use vk_spv_ir::{
    ExecutionMode, SPEC_ID_LITERAL_SAMPLER_BASE, ScheduleMode, ShaderStage, SpecKeyDigest,
    SpecializationKey, TargetCaps, WaveLoweringMode, WaveSize, blake3_hash,
};

pub use abi::ProgramMeta;
pub use error::CompileError;
pub use stage_link::{F16_HALF_TOP, StageLinkEntry, StageLinkMap, compute_stage_link_map};

/// Statically traced buffer write slots for runtime CPU write-back gating.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BufferWriteSlots {
    /// No buffer writes (`empty`) or sorted root user-SGPR byte offsets.
    Static(Vec<u32>),
    /// Contains global/flat writes or dynamically constructed V# buffer writes.
    Dynamic,
}

/// Metadata summary describing the compiled SPIR-V shader artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderManifest {
    pub stage: ShaderStage,
    pub program_wave: WaveSize,
    pub wave_mode: WaveLoweringMode,
    pub schedule_mode: ScheduleMode,
    pub lds_bytes: u32,
    pub upgraded_to_vmm: bool,
    pub writes_buffer: bool,
    pub reads_glc_buffer: bool,
    pub addr64_lowered: bool,
    pub uses_int64: bool,
    pub uses_tail_ubo: bool,
    pub early_depth: bool,
    pub literal_samplers: Vec<[u32; 4]>,
    pub literal_sampler_spec_base: u32,
    pub buffer_write_slots: BufferWriteSlots,
    pub warnings: Vec<String>,
}

/// Verified, deterministic binary SPIR-V 1.5 shader artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledShader {
    pub spirv: Vec<u32>,
    pub spec_digest: SpecKeyDigest,
    pub spirv_blake3: [u8; 32],
    pub manifest: ShaderManifest,
}

/// Compiles a decoded RDNA2 program under `key` using default metadata derived from `key` and CFG.
pub fn compile_program(
    program: &DecodedProgram,
    key: &SpecializationKey,
) -> Result<CompiledShader, CompileError> {
    let cfg = cfg::CfgAnalysis::build(program, key)?;
    let meta = ProgramMeta::from_key_and_cfg(key, &cfg);
    compile_internal(program, &cfg, meta, key)
}

/// Compiles a decoded RDNA2 program with explicit container [`ProgramHeader`] metadata.
pub fn compile_program_with_header(
    program: &DecodedProgram,
    header: &ProgramHeader<'_>,
    key: &SpecializationKey,
) -> Result<CompiledShader, CompileError> {
    let cfg = cfg::CfgAnalysis::build(program, key)?;
    let meta = ProgramMeta::from_header(header, key, &cfg);
    compile_internal(program, &cfg, meta, key)
}

/// Compiles a decoded RDNA2 program with a cross-stage [`StageLinkMap`].
pub fn compile_program_with_link_map(
    program: &DecodedProgram,
    key: &SpecializationKey,
    link_map: StageLinkMap,
) -> Result<CompiledShader, CompileError> {
    let cfg = cfg::CfgAnalysis::build(program, key)?;
    let mut meta = ProgramMeta::from_key_and_cfg(key, &cfg);
    meta.stage_link = Some(link_map);
    compile_internal(program, &cfg, meta, key)
}

/// Compiles a decoded RDNA2 program with both a [`ProgramHeader`] and cross-stage [`StageLinkMap`].
pub fn compile_program_with_header_and_link_map(
    program: &DecodedProgram,
    header: &ProgramHeader<'_>,
    key: &SpecializationKey,
    link_map: StageLinkMap,
) -> Result<CompiledShader, CompileError> {
    let cfg = cfg::CfgAnalysis::build(program, key)?;
    let mut meta = ProgramMeta::from_header(header, key, &cfg);
    meta.stage_link = Some(link_map);
    compile_internal(program, &cfg, meta, key)
}

/// Decodes and compiles either a DXBC/FSSM/FSPX container blob or raw RDNA2 machine code bytes.
///
/// - When `bytes` begins with a recognized container magic (`DXBC`, `FSSM`, `FSPX`), parses the
///   first shader program's header & code automatically (and runs `unpatch_int_mrt_exports` on PS).
/// - Otherwise treats `bytes` as raw RDNA2 machine code using `header` and/or `key_override`
///   (defaulting to Compute Wave32 if neither is supplied).
pub fn compile_bytes(
    bytes: &[u8],
    caps: &TargetCaps,
    header: Option<&ProgramHeader<'_>>,
    key_override: Option<&SpecializationKey>,
) -> Result<CompiledShader, CompileError> {
    caps.validate()?;

    let is_container = bytes.len() >= 4
        && matches!(&bytes[0..4], b"DXBC" | b"FSSM" | b"FSPX");

    if is_container && header.is_none() {
        let progs = parse_programs(bytes)?;
        let hdr = progs.first().ok_or(CompileError::EmptyProgram)?;
        return compile_container_program(hdr, caps, key_override);
    }

    let (stage, wave, decode_wave) = if let Some(hdr) = header {
        let st = map_stage(hdr.stage).ok_or_else(|| {
            CompileError::IncompatibleSpecialization(format!(
                "unsupported hardware shader stage {:?}",
                hdr.stage
            ))
        })?;
        (st, map_wave(hdr.wave_size), hdr.wave_size)
    } else if let Some(k) = key_override {
        (k.stage, k.program_wave, unmap_wave(k.program_wave))
    } else {
        (ShaderStage::Compute, WaveSize::Wave32, DecodeWaveSize::Wave32)
    };

    let key = match key_override {
        Some(k) => k.clone(),
        None => caps.default_specialization_key(stage, wave),
    };
    key.validate(caps)?;

    let code_body = strip_native_rdna2_prologue(bytes);
    let mut decoded = decode_reachable(
        code_body,
        DecodeOptions {
            wave_size: decode_wave,
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        },
    )?;
    if let Some(hdr) = header {
        if stage == ShaderStage::Fragment && !hdr.osg1.is_empty() {
            unpatch_int_mrt_exports(&mut decoded, &hdr.osg1)?;
        }
        compile_program_with_header(&decoded, hdr, &key)
    } else {
        compile_program(&decoded, &key)
    }
}

/// Decodes and compiles ALL shader programs (`0..N`) inside a multi-program DXBC/FSSM/FSPX container.
///
/// Unlike [`compile_bytes`] (which returns only program 0 for single-shader call sites), this
/// returns every program contained in the blob in container order.
pub fn compile_container_all(
    bytes: &[u8],
    caps: &TargetCaps,
    key_override: Option<&SpecializationKey>,
) -> Result<Vec<CompiledShader>, CompileError> {
    caps.validate()?;
    let progs = parse_programs(bytes)?;
    if progs.is_empty() {
        return Err(CompileError::EmptyProgram);
    }
    let mut out = Vec::with_capacity(progs.len());
    for hdr in &progs {
        out.push(compile_container_program(hdr, caps, key_override)?);
    }
    Ok(out)
}

fn compile_container_program(
    hdr: &ProgramHeader<'_>,
    caps: &TargetCaps,
    key_override: Option<&SpecializationKey>,
) -> Result<CompiledShader, CompileError> {
    let stage = map_stage(hdr.stage).ok_or_else(|| {
        CompileError::IncompatibleSpecialization(format!(
            "unsupported hardware shader stage {:?}",
            hdr.stage
        ))
    })?;
    let wave = map_wave(hdr.wave_size);
    let key = match key_override {
        Some(k) => k.clone(),
        None => caps.default_specialization_key(stage, wave),
    };
    key.validate(caps)?;

    let code_body = strip_native_rdna2_prologue(hdr.code());
    let mut decoded = decode_reachable(
        code_body,
        DecodeOptions {
            wave_size: hdr.wave_size,
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        },
    )?;
    if stage == ShaderStage::Fragment && !hdr.osg1.is_empty() {
        unpatch_int_mrt_exports(&mut decoded, &hdr.osg1)?;
    }
    compile_program_with_header(&decoded, hdr, &key)
}

fn compile_internal(
    program: &DecodedProgram,
    cfg: &cfg::CfgAnalysis,
    meta: ProgramMeta,
    key: &SpecializationKey,
) -> Result<CompiledShader, CompileError> {
    let lds_bytes = meta.lds_bytes;

    // Stage 2 + Stage 3: ABI layout + Typed SSA lowering.
    let mut ctx = lower::LowerCtx::new(program, cfg, key, meta)?;
    ctx.lower_program()?;
    let has_coherent_mem_op = ctx.has_coherent_mem_op;
    // Preserve exact slot ordering matching `SPEC_ID_LITERAL_SAMPLER_BASE + i` (pre-sorted in `LowerCtx::new`).
    let literal_samplers = std::mem::take(&mut ctx.literal_samplers);
    let mut buf_write_slots = std::mem::take(&mut ctx.buf_write_slots);
    let buf_write_dynamic = ctx.buf_write_dynamic;
    let warnings = std::mem::take(&mut ctx.warnings);
    let mut module = ctx.b.finish();

    // Stage 3.5: Native IR specializations (OMSetSampleMaskX, D24/D16 OpSpecConstant, --hdr-clamp, --nan-scrub).
    specialize::run_specializations(&mut module, key)?;

    // Stage 4: Mandatory ordered IR passes (vmm_coherency -> lower_addr64 -> peephole_dce).
    let pass_summary = passes::run_all_passes(&mut module, key, has_coherent_mem_op);
    let uses_tail_ubo = module.globals.iter().any(|g| {
        g.storage_class == vk_spv_ir::StorageClass::Uniform
            && g.decorations.descriptor_set == Some(1)
            && g.decorations.binding == Some(0)
    });
    let early_depth = module
        .execution_modes
        .contains(&ExecutionMode::EarlyFragmentTests);
    let buffer_write_slots = if !pass_summary.vmm.writes_buffer {
        BufferWriteSlots::Static(Vec::new())
    } else if buf_write_dynamic || buf_write_slots.is_empty() {
        BufferWriteSlots::Dynamic
    } else {
        buf_write_slots.sort_unstable();
        buf_write_slots.dedup();
        BufferWriteSlots::Static(buf_write_slots)
    };

    // Stage 5–6: Single-pass mandatory IR verification + metadata collection + binary SPIR-V 1.5
    // emission + in-process §2.4 binary verification (zero redundant passes!).
    let (spirv, emitted_meta) = emit_module_with_meta(
        &module,
        EmitOptions {
            emit_debug_names: false,
            verify_ir: true,
            verify_binary: true,
        },
    )?;
    let uses_int64 = emitted_meta.capabilities.contains(&cap::INT64);

    // Deterministic BLAKE3 digest of the emitted SPIR-V binary words.
    let mut raw_bytes = Vec::with_capacity(spirv.len() * 4);
    for &w in &spirv {
        raw_bytes.extend_from_slice(&w.to_le_bytes());
    }
    let spirv_blake3 = blake3_hash(&raw_bytes);

    tracing::trace!(
        stage = ?key.stage,
        wave_mode = ?key.wave_mode,
        schedule_mode = ?cfg.schedule_mode,
        spirv_words = spirv.len(),
        upgraded_to_vmm = pass_summary.vmm.upgraded_to_vmm,
        addr64_lowered = pass_summary.addr64_lowered,
        uses_int64,
        "compiled RDNA2 shader to SPIR-V 1.5"
    );

    Ok(CompiledShader {
        spirv,
        spec_digest: key.digest(),
        spirv_blake3,
        manifest: ShaderManifest {
            stage: key.stage,
            program_wave: key.program_wave,
            wave_mode: key.wave_mode,
            schedule_mode: cfg.schedule_mode,
            lds_bytes,
            upgraded_to_vmm: pass_summary.vmm.upgraded_to_vmm,
            writes_buffer: pass_summary.vmm.writes_buffer,
            reads_glc_buffer: pass_summary.vmm.reads_glc_buffer,
            addr64_lowered: pass_summary.addr64_lowered,
            uses_int64,
            uses_tail_ubo,
            early_depth,
            literal_samplers,
            literal_sampler_spec_base: SPEC_ID_LITERAL_SAMPLER_BASE,
            buffer_write_slots,
            warnings,
        },
    })
}

fn map_stage(s: DecodeStage) -> Option<ShaderStage> {
    match s {
        DecodeStage::Vs => Some(ShaderStage::Vertex),
        DecodeStage::Ps => Some(ShaderStage::Fragment),
        DecodeStage::Cs => Some(ShaderStage::Compute),
        DecodeStage::Gs => Some(ShaderStage::Geometry),
        DecodeStage::Ms => Some(ShaderStage::Mesh),
        _ => None,
    }
}

fn map_wave(w: DecodeWaveSize) -> WaveSize {
    match w {
        DecodeWaveSize::Wave32 => WaveSize::Wave32,
        DecodeWaveSize::Wave64 => WaveSize::Wave64,
    }
}

fn unmap_wave(w: WaveSize) -> DecodeWaveSize {
    match w {
        WaveSize::Wave32 => DecodeWaveSize::Wave32,
        WaveSize::Wave64 => DecodeWaveSize::Wave64,
    }
}

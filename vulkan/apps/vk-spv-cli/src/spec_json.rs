//! JSON-RPC schema, `SpecializationKey` / `TargetCaps` / `ProgramHeader` mapping, and optional
//! `vk-spv-interp` execution & `spirv-val` verification helpers for `vk-spv-cli`.

use std::borrow::Cow;
use std::io::Write;
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use vk_rdna_decode::{DecodeOptions, Mcpu, ProgramHeader, decode_reachable, unpatch_int_mrt_exports};
use vk_shader_compiler::{CompiledShader, ShaderManifest, compile_program_with_header};
use vk_spv_interp::{
    DispatchEnv, HelperBallotPolicy, InterpConfig, InterpError, run_compute, run_fragment_quad,
};
use vk_spv_ir::{
    DepthQuantMode, PushConstantTier, ShaderStage, SpecializationKey, StageSubgroupGuarantee,
    TargetCaps, WaveLoweringMode, WaveSize,
};

use crate::asm::{
    CachedAssembler, ParsedListing, parse_listing, parse_stage_str, spirv_to_base64, spirv_to_hex,
    to_decode_stage, to_decode_wave,
};

/// JSON-RPC request accepted over stdin in `--asm-bridge` mode.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct BridgeRequest {
    #[serde(default)]
    pub id: serde_json::Value,
    #[serde(default)]
    pub cmd: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub asm: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub wave: Option<u32>,
    #[serde(default)]
    pub wave_mode: Option<String>,
    #[serde(default)]
    pub pc_tier: Option<String>,
    #[serde(default)]
    pub subgroup_size: Option<u32>,
    #[serde(default)]
    pub sample_mask_demote: Option<bool>,
    #[serde(default)]
    pub depth24_export: Option<String>,
    #[serde(default)]
    pub hdr_clamp_enabled: Option<bool>,
    #[serde(default)]
    pub nan_scrub: Option<bool>,
    #[serde(default)]
    pub address_guard: Option<bool>,
    #[serde(default)]
    pub lower_addr64: Option<bool>,
    #[serde(default)]
    pub lds_bounds: Option<bool>,
    #[serde(default)]
    pub early_depth: Option<bool>,
    #[serde(default)]
    pub f16_interp_fallback: Option<bool>,
    #[serde(default)]
    pub bary_fallback: Option<bool>,
    #[serde(default)]
    pub texel_offset_fallback: Option<bool>,
    #[serde(default)]
    pub no_ftz32: Option<bool>,
    #[serde(default)]
    pub validate: Option<bool>,
    #[serde(default)]
    pub interp_smoke: Option<bool>,
    #[serde(default)]
    pub include_words: Option<bool>,
    #[serde(default)]
    pub include_hex: Option<bool>,
}

/// Serializable manifest returned in `--asm-bridge` JSON responses.
#[derive(Clone, Debug, Serialize)]
pub struct ManifestJson {
    pub stage: String,
    pub program_wave: u32,
    pub wave_mode: String,
    pub schedule_mode: String,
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
    pub buffer_write_slots: serde_json::Value,
}

impl From<&ShaderManifest> for ManifestJson {
    fn from(m: &ShaderManifest) -> Self {
        let buffer_write_slots = match &m.buffer_write_slots {
            vk_shader_compiler::BufferWriteSlots::Static(slots) => serde_json::json!(slots),
            vk_shader_compiler::BufferWriteSlots::Dynamic => serde_json::json!("dynamic"),
        };
        Self {
            stage: format!("{:?}", m.stage),
            program_wave: m.program_wave.lanes(),
            wave_mode: format!("{:?}", m.wave_mode),
            schedule_mode: format!("{:?}", m.schedule_mode),
            lds_bytes: m.lds_bytes,
            upgraded_to_vmm: m.upgraded_to_vmm,
            writes_buffer: m.writes_buffer,
            reads_glc_buffer: m.reads_glc_buffer,
            addr64_lowered: m.addr64_lowered,
            uses_int64: m.uses_int64,
            uses_tail_ubo: m.uses_tail_ubo,
            early_depth: m.early_depth,
            literal_samplers: m.literal_samplers.clone(),
            literal_sampler_spec_base: m.literal_sampler_spec_base,
            buffer_write_slots,
        }
    }
}

/// Phase timing breakdown (milliseconds) for a `--asm-bridge` compilation.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompileTimings {
    pub llvm_mc_ms: f64,
    pub compile_ms: f64,
}

/// JSON-RPC response written to stdout (one JSON object per line).
#[derive(Clone, Debug, Serialize)]
pub struct BridgeResponse {
    pub id: serde_json::Value,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spirv_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spirv_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spirv_words: Option<Vec<u32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest: Option<ManifestJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub llvm_mc_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compile_ms: Option<f64>,
    pub diagnostics: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Builds a [`TargetCaps`] + [`SpecializationKey`] from request overrides and parsed directives.
pub fn build_key_from_request(
    req: &BridgeRequest,
    listing: &ParsedListing,
) -> Result<SpecializationKey, String> {
    let stage = if let Some(ref s) = req.stage {
        parse_stage_str(s).ok_or_else(|| format!("unknown stage `{s}`"))?
    } else {
        listing
            .stage
            .or_else(|| infer_stage_from_name(req.name.as_deref()))
            .unwrap_or(ShaderStage::Compute)
    };

    let wave = match req.wave {
        Some(64) => WaveSize::Wave64,
        Some(32) => WaveSize::Wave32,
        Some(other) => return Err(format!("invalid wave size `{other}` (expected 32 or 64)")),
        None => listing.wave_size.unwrap_or(WaveSize::Wave32),
    };

    let sg = req.subgroup_size.unwrap_or(wave.lanes());
    let mut caps = TargetCaps {
        subgroup_compute: StageSubgroupGuarantee::Exact(sg),
        subgroup_fragment: StageSubgroupGuarantee::Exact(sg),
        subgroup_geometry: StageSubgroupGuarantee::Exact(sg),
        subgroup_vertex: StageSubgroupGuarantee::Exact(sg),
        subgroup_mesh: StageSubgroupGuarantee::Exact(sg),
        ..Default::default()
    };

    if let Some(ref tier) = req.pc_tier {
        match tier.to_ascii_lowercase().as_str() {
            "full160" | "160" => caps.max_push_constants_size = 256,
            "tail_ubo128" | "128" => caps.max_push_constants_size = 128,
            other => return Err(format!("unknown pc_tier `{other}`")),
        }
    }
    if req.no_ftz32 == Some(true) {
        caps.ftz32 = false;
    }

    let mut key = caps.default_specialization_key(stage, wave);

    if let Some(ref wm) = req.wave_mode {
        key.wave_mode = match wm.to_ascii_lowercase().as_str() {
            "native" => WaveLoweringMode::Native,
            "split_halves" => WaveLoweringMode::SplitHalves,
            "emulated_xbuf" => WaveLoweringMode::EmulatedXbuf,
            "graphics_partition" => WaveLoweringMode::GraphicsPartition,
            other => return Err(format!("unknown wave_mode `{other}`")),
        };
    }
    if let Some(ref tier) = req.pc_tier {
        key.pc_tier = match tier.to_ascii_lowercase().as_str() {
            "full160" | "160" => PushConstantTier::Full160,
            "tail_ubo128" | "128" => PushConstantTier::TailUbo128,
            other => return Err(format!("unknown pc_tier `{other}`")),
        };
    }
    if let Some(v) = req.sample_mask_demote {
        key.sample_mask_demote = v;
    }
    if let Some(ref d24) = req.depth24_export {
        key.depth24_export = match d24.to_ascii_lowercase().as_str() {
            "none" | "off" => DepthQuantMode::None,
            "d24" => DepthQuantMode::D24,
            "d16" => DepthQuantMode::D16,
            other => return Err(format!("unknown depth24_export `{other}`")),
        };
    }
    if let Some(v) = req.hdr_clamp_enabled {
        key.hdr_clamp_enabled = v;
    }
    if let Some(v) = req.nan_scrub {
        key.nan_scrub = v;
    }
    if let Some(v) = req.address_guard {
        key.address_guard = v;
    }
    if let Some(v) = req.lower_addr64 {
        key.lower_addr64 = v;
    }
    if let Some(v) = req.lds_bounds {
        key.lds_bounds = v;
    }
    if let Some(v) = req.early_depth {
        key.early_depth = v;
    }
    if let Some(v) = req.f16_interp_fallback {
        key.f16_interp_fallback = v;
    }
    if let Some(v) = req.bary_fallback {
        key.bary_fallback = v;
    }
    if let Some(v) = req.texel_offset_fallback {
        key.texel_offset_fallback = v;
    }

    key.validate(&caps).map_err(|e| e.to_string())?;
    Ok(key)
}

fn infer_stage_from_name(name: Option<&str>) -> Option<ShaderStage> {
    let n = name?.to_ascii_lowercase();
    if n.starts_with("cs_") {
        Some(ShaderStage::Compute)
    } else if n.starts_with("ps_") {
        Some(ShaderStage::Fragment)
    } else if n.starts_with("vs_") {
        Some(ShaderStage::Vertex)
    } else if n.starts_with("gs_") {
        Some(ShaderStage::Geometry)
    } else if n.starts_with("ms_") {
        Some(ShaderStage::Mesh)
    } else {
        None
    }
}

/// Builds a synthetic [`ProgramHeader`] from a parsed assembly listing and resolved key.
pub fn build_header_from_listing<'a>(
    listing: &ParsedListing,
    key: &SpecializationKey,
    code: &'a [u8],
) -> ProgramHeader<'a> {
    ProgramHeader {
        stage: to_decode_stage(key.stage),
        wave_size: to_decode_wave(key.program_wave),
        lds_bytes: listing.lds_bytes.unwrap_or(0),
        user_sgprs: listing.rsrc2.map_or(32, |v| {
            let u = ((v >> 1) & 0x1F) as u8;
            if u != 0 || (v & 0x0780) != 0 { u } else { 32 }
        }),
        vgpr_count: 64,
        sgpr_count: 64,
        db_shader_control: listing.db_shader_control,
        spi_ps_input_addr: listing.spi_ps_input_addr,
        compute_rsrc1: None,
        compute_rsrc2: listing.rsrc2,
        num_threads: listing.group.unwrap_or([key.program_wave.lanes(), 1, 1]),
        max_vertices: 64,
        max_primitives: 64,
        mesh_topology: 2,
        clip_cntl: 0,
        ps_inputs: Vec::new(),
        vs_inputs: Vec::new(),
        producer_outputs: Vec::new(),
        export_patches: Vec::new(),
        isg1: listing.isg1.clone(),
        osg1: listing.osg1.clone(),
        psg1: Vec::new(),
        psv0: None,
        rdef: None,
        sfi0: None,
        inline_vb_table_abi: false,
        code: Cow::Borrowed(code),
    }
}

/// Compiles a `.s`/`.asm` listing end-to-end using `assembler`, returning compiled SPIR-V + diagnostics.
pub fn compile_asm_request(
    assembler: &mut CachedAssembler,
    req: &BridgeRequest,
) -> Result<(CompiledShader, Vec<String>), String> {
    let (compiled, diags, _) = compile_asm_request_timed(assembler, req)?;
    Ok((compiled, diags))
}

/// Compiles a `.s`/`.asm` listing end-to-end, measuring assembly (`llvm-mc` / inline `; encoding:`)
/// and Rust decode+compile durations separately.
pub fn compile_asm_request_timed(
    assembler: &mut CachedAssembler,
    req: &BridgeRequest,
) -> Result<(CompiledShader, Vec<String>, CompileTimings), String> {
    let asm_src = req
        .asm
        .as_deref()
        .ok_or_else(|| "missing `asm` field in request".to_string())?;
    let listing = parse_listing(asm_src).map_err(|e| e.to_string())?;
    let mut diags = listing.diagnostics.clone();
    let key = build_key_from_request(req, &listing)?;

    let t_asm = Instant::now();
    let code = assembler
        .assemble_listing(&listing, key.program_wave)
        .map_err(|e| e.to_string())?;
    let llvm_mc_ms = t_asm.elapsed().as_secs_f64() * 1000.0;

    let t_comp = Instant::now();
    let hdr = build_header_from_listing(&listing, &key, &code);

    let mut decoded = decode_reachable(
        &code,
        DecodeOptions {
            wave_size: to_decode_wave(key.program_wave),
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        },
    )
    .map_err(|e| e.to_string())?;

    if key.stage == ShaderStage::Fragment && !hdr.osg1.is_empty() {
        unpatch_int_mrt_exports(&mut decoded, &hdr.osg1).map_err(|e| e.to_string())?;
    }

    let compiled = compile_program_with_header(&decoded, &hdr, &key).map_err(|e| e.to_string())?;
    let compile_ms = t_comp.elapsed().as_secs_f64() * 1000.0;

    if req.validate == Some(true) {
        run_external_spirv_val(&compiled.spirv, &mut diags)?;
    }

    if req.interp_smoke == Some(true) {
        run_interp_smoke(&compiled, &mut diags)?;
    }

    Ok((
        compiled,
        diags,
        CompileTimings {
            llvm_mc_ms,
            compile_ms,
        },
    ))
}

/// Runs external `spirv-val` (if available on PATH) against both `vulkan1.2` and `vulkan1.3`.
pub fn run_external_spirv_val(words: &[u32], diags: &mut Vec<String>) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for env in ["vulkan1.2", "vulkan1.3"] {
        let spawn = Command::new("spirv-val")
            .args(["--target-env", env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn();
        let mut child = match spawn {
            Ok(c) => c,
            Err(e) => {
                diags.push(format!("spirv-val unavailable ({e}); ran in-process verify only"));
                return Ok(());
            }
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&bytes);
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("spirv-val wait failed: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "spirv-val --target-env {env} failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
    }
    diags.push("spirv-val passed (vulkan1.2 + vulkan1.3)".to_string());
    Ok(())
}

/// Runs a zero-input smoke execution through `vk-spv-interp` when requested.
pub fn run_interp_smoke(compiled: &CompiledShader, diags: &mut Vec<String>) -> Result<(), String> {
    let cfg = InterpConfig {
        subgroup_size: compiled.manifest.program_wave.lanes(),
        helper_ballot_policy: HelperBallotPolicy::StrictNonHelperZero,
        check_workgroup_races: true,
        trap_on_poison_store: true,
        ..Default::default()
    };
    let env = DispatchEnv::default();
    let res: Result<(), InterpError> = match compiled.manifest.stage {
        ShaderStage::Compute => run_compute(&compiled.spirv, &cfg, &env).map(|_| ()),
        ShaderStage::Fragment => {
            run_fragment_quad(&compiled.spirv, &cfg, &env, [false; 4]).map(|_| ())
        }
        _ => return Ok(()),
    };
    res.map_err(|e| format!("vk-spv-interp smoke failed: {e}"))?;
    diags.push("vk-spv-interp smoke passed".to_string());
    Ok(())
}

/// Converts a compiled shader result into a [`BridgeResponse`].
pub fn ok_response(
    id: serde_json::Value,
    compiled: &CompiledShader,
    diagnostics: Vec<String>,
    include_words: bool,
    include_hex: bool,
    timings: CompileTimings,
) -> BridgeResponse {
    BridgeResponse {
        id,
        ok: true,
        spirv_b64: Some(spirv_to_base64(&compiled.spirv)),
        spirv_hex: include_hex.then(|| spirv_to_hex(&compiled.spirv)),
        spirv_words: include_words.then(|| compiled.spirv.clone()),
        manifest: Some(ManifestJson::from(&compiled.manifest)),
        llvm_mc_ms: Some((timings.llvm_mc_ms * 1000.0).round() / 1000.0),
        compile_ms: Some((timings.compile_ms * 1000.0).round() / 1000.0),
        diagnostics,
        error: None,
    }
}

/// Builds an error [`BridgeResponse`] without terminating the persistent bridge loop.
pub fn err_response(id: serde_json::Value, error: String) -> BridgeResponse {
    BridgeResponse {
        id,
        ok: false,
        spirv_b64: None,
        spirv_hex: None,
        spirv_words: None,
        manifest: None,
        llvm_mc_ms: None,
        compile_ms: None,
        diagnostics: Vec::new(),
        error: Some(error),
    }
}

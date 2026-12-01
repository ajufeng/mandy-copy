//! Pure native RDNA2 stage classification, synthetic Blob B VS header generation, and
//! raw SPIR-V helpers shared by [`crate::pso_bridge::BridgePipelineHook`].

use std::borrow::Cow;

use vk_pipelines::provider::stage_link_map_is_non_trivial;
use vk_pipelines::{ShaderStageInput, dxgi_format_component_type};
use vk_rdna_decode::{
    BlobBState, DecodeOptions, Encoding, ExportTargetKind, Opcode, OperandKind, ProgramHeader,
    SendMsg, ShaderStage as DecodeStage, SignatureElement, WaveSize as DecodeWaveSize,
    decode_reachable, parse_programs, strip_native_rdna2_prologue,
};
use vk_shader_compiler::{StageLinkMap, compute_stage_link_map};
use vk_spv_ir::{ShaderStage as IrShaderStage, SpecKeyDigest, TargetCaps, WaveSize as IrWaveSize};

pub(crate) const SPIRV_MAGIC: u32 = 0x0723_0203;

pub(crate) fn is_recognized_container(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && matches!(&bytes[0..4], b"DXBC" | b"FSSM" | b"FSPX")
}

pub(crate) fn is_raw_spirv(bytes: &[u8]) -> bool {
    bytes.len() >= 20
        && bytes.len().is_multiple_of(4)
        && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC
}

/// Decodes a raw little-endian SPIR-V module directly into [`ShaderStageInput`].
pub(crate) fn decode_raw_spirv_stage(bytes: &[u8], spec_digest: SpecKeyDigest) -> Option<ShaderStageInput> {
    if !is_raw_spirv(bytes) {
        return None;
    }
    let mut words = Vec::with_capacity(bytes.len() / 4);
    let (chunks, _) = bytes.as_chunks::<4>();
    for c in chunks {
        words.push(u32::from_le_bytes(*c));
    }
    Some(ShaderStageInput::new(words, spec_digest, true))
}

/// Computes the effective guest code VA for `raw_va` after native RDNA2 prologue stripping.
#[inline]
pub(crate) fn effective_code_base(raw_va: u64, bytes: &[u8]) -> u64 {
    if raw_va == 0 {
        return 0;
    }
    if is_recognized_container(bytes) || is_raw_spirv(bytes) {
        return raw_va;
    }
    let stripped = strip_native_rdna2_prologue(bytes);
    let prologue = bytes.len().saturating_sub(stripped.len()) as u64;
    raw_va.saturating_add(prologue)
}

/// Classifies a bare native RDNA2 graphics shader blob (`Vs`, `Ms`, or `Ps`) directly from its
/// `EXP` targets, `Vintrp` instructions, and `MSG_GS_ALLOC_REQ` messages so Xbox slot-57 PSOs
/// with single-stage depth-only shaders or non-standard slot ordering bind to the exact stage.
pub(crate) fn detect_native_graphics_stage(bytes: &[u8]) -> Option<DecodeStage> {
    if bytes.is_empty() || is_recognized_container(bytes) || is_raw_spirv(bytes) {
        return None;
    }
    let code = strip_native_rdna2_prologue(bytes);
    let prog = decode_reachable(code, DecodeOptions::default()).ok()?;
    let mut saw_ms = false;
    let mut saw_vs = false;
    let mut saw_ps = false;
    for inst in &prog.insts {
        if inst.encoding == Encoding::Vintrp {
            saw_ps = true;
        }
        if matches!(inst.opcode, Opcode::SSendmsg | Opcode::SSendmsghalt)
            && let OperandKind::Imm16 { val, .. } = inst.src[0].kind()
            && SendMsg::decode(val).msg_id == SendMsg::MSG_GS_ALLOC_REQ
        {
            saw_ms = true;
        }
        if let OperandKind::ExportTarget { target, .. } = inst.dst2.kind() {
            match ExportTargetKind::from_raw(target) {
                ExportTargetKind::Prim => saw_ms = true,
                ExportTargetKind::Pos(_) | ExportTargetKind::Param(_) => saw_vs = true,
                ExportTargetKind::Mrt(_) | ExportTargetKind::Mrtz | ExportTargetKind::Null => {
                    saw_ps = true;
                }
                ExportTargetKind::Unknown(_) => {}
            }
        }
    }
    if saw_ms {
        Some(DecodeStage::Ms)
    } else if saw_vs {
        Some(DecodeStage::Vs)
    } else if saw_ps {
        Some(DecodeStage::Ps)
    } else {
        None
    }
}

pub(crate) fn map_decode_wave(w: DecodeWaveSize) -> vk_spv_ir::WaveSize {
    match w {
        DecodeWaveSize::Wave32 => vk_spv_ir::WaveSize::Wave32,
        DecodeWaveSize::Wave64 => vk_spv_ir::WaveSize::Wave64,
    }
}

/// Synthesizes a minimal native [`ProgramHeader`] for a slot-57 Vertex Shader whose input
/// signature is carried in State Blob B (`pipeline_blob`) so `s_swappc_b64` fetches every
/// declared vertex attribute (`Location(0..N)` -> `v(4 + 4*r + c)`), or uses the inline `V#`
/// table ABI (`s[0:1]`) when no fetch shader is invoked.
pub(crate) fn native_vs_header_from_blob_b<'a>(
    code: &'a [u8],
    wave_size: DecodeWaveSize,
    blob_b: &BlobBState,
    inline_vb_table_abi: bool,
) -> ProgramHeader<'a> {
    let isg1: Vec<SignatureElement> = if inline_vb_table_abi {
        Vec::new()
    } else {
        blob_b
            .elements
            .iter()
            .enumerate()
            .map(|(idx, el)| SignatureElement {
                semantic: el.name.clone(),
                semantic_index: el.semantic_index,
                system_value: 0,
                component_type: dxgi_format_component_type(el.dxgi_format),
                register: idx as u32,
                mask: 0x0F,
                rw_mask: 0x0F,
                stream: 0,
            })
            .collect()
    };
    ProgramHeader {
        stage: DecodeStage::Vs,
        wave_size,
        lds_bytes: 0,
        user_sgprs: 0,
        vgpr_count: 0,
        sgpr_count: 0,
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
        isg1,
        osg1: Vec::new(),
        psg1: Vec::new(),
        psv0: None,
        rdef: None,
        sfi0: None,
        inline_vb_table_abi,
        code: Cow::Borrowed(strip_native_rdna2_prologue(code)),
    }
}

/// Synthesizes a minimal native [`ProgramHeader`] for a slot-57 Pixel Shader carrying its
/// State Blob A `SPI_PS_INPUT_ADDR` register so the compiler populates VGPR inputs in exact
/// hardware delivery order (including `POS_FIXED_PT`, `FRONT_FACE`, `ANCILLARY`, etc.).
pub(crate) fn native_ps_header_from_blob_a<'a>(
    code: &'a [u8],
    wave_size: DecodeWaveSize,
    spi_ps_input_addr: u32,
) -> ProgramHeader<'a> {
    ProgramHeader {
        stage: DecodeStage::Ps,
        wave_size,
        lds_bytes: 0,
        user_sgprs: 0,
        vgpr_count: 0,
        sgpr_count: 0,
        db_shader_control: None,
        spi_ps_input_addr: Some(spi_ps_input_addr),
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
        code: Cow::Borrowed(strip_native_rdna2_prologue(code)),
    }
}

/// Computes a non-trivial cross-stage [`StageLinkMap`] pairing a container producer (`VS`/`MS`/`GS`)
/// with a container fragment shader (`PS`) via DXBC `OSG1`/`PSG1` -> `ISG1` semantic matching and
/// FSSM `(usage, row)` fallback.
///
/// Returns `None` when either stage is not a recognized container (`DXBC`/`FSSM`/`FSPX`) or when
/// the computed map is pure identity with no flat/fp16/per-primitive/fallback metadata (preserving
/// existing `stage_link_hash == 0` cache keys for already-identity PSOs).
pub(crate) fn compute_graphics_stage_link(
    producer_bytes: &[u8],
    producer_stage: DecodeStage,
    ps_bytes: &[u8],
    caps: &TargetCaps,
) -> Option<StageLinkMap> {
    if !is_recognized_container(producer_bytes) || !is_recognized_container(ps_bytes) {
        return None;
    }
    let prod_progs = parse_programs(producer_bytes).ok()?;
    let ps_progs = parse_programs(ps_bytes).ok()?;
    let prod_hdr = prod_progs.iter().find(|h| h.stage == producer_stage)?;
    let ps_hdr = ps_progs.iter().find(|h| h.stage == DecodeStage::Ps)?;
    let map = compute_stage_link_map(
        Some(prod_hdr),
        Some(ps_hdr),
        !caps.fragment_barycentric,
        !caps.per_vertex_khr,
    );
    stage_link_map_is_non_trivial(&map).then_some(map)
}

/// Synthesizes a Vulkan 1.3 / SPIR-V 1.5 Geometry Shader expanding Xbox `RECTLIST` 3-vertex
/// primitives into 2 triangles (6 vertices) directly from `vs_spirv`'s `Position` + `vec4`
/// `Location` outputs, emitting smooth `vec3` barycentrics at `bary_fallback_loc` when the device
/// lacks `VK_KHR_fragment_shader_barycentric`.
pub(crate) fn try_synthesize_rect_list_gs(
    vs_spirv: &[u32],
    caps: &TargetCaps,
    stage_link: Option<&StageLinkMap>,
) -> Result<ShaderStageInput, String> {
    let bary_fallback_loc = stage_link
        .and_then(|m| m.bary_fallback_loc)
        .or_else(|| (!caps.fragment_barycentric).then_some(vk_shader_compiler::F16_HALF_TOP));
    let gs_words = vk_replay::synthesize_rect_list_geometry_spirv_with_bary(
        vs_spirv,
        bary_fallback_loc,
    )
    .map_err(|e| e.to_string())?;
    let spec_digest = caps
        .default_specialization_key(IrShaderStage::Geometry, IrWaveSize::Wave32)
        .digest();
    Ok(ShaderStageInput::new(gs_words, spec_digest, false))
}

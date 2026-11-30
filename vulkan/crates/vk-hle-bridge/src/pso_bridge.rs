//! Live guest PSO / FSSM compilation bridge (`BridgePipelineHook`) connecting `DeviceX`
//! (`Create*PipelineState*`, `Deserialize*PipelineStateX`) -> `OfflineSpirvProvider` /
//! `OnlineRustSpirvProvider` -> [`vk_pipelines::PipelineLibrary`] -> [`crate::LiveVulkanSubmitter`].

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_cmd_ir::{PipelineId, RecordedCommandList, Segment};
use vk_d3d12x::{GuestComputePsoRequest, GuestGraphicsPsoRequest, PipelineCreationHook};
use vk_pipelines::{
    ColorBlendAttachment, CompilePriority, ComputePsoDesc, GraphicsPsoDesc, LookupResult,
    OfflineSpirvProvider, OnlineRustSpirvProvider, PipelineLibrary, PsoSideEffects,
    ShaderProvider, ShaderRequest, ShaderStageInput, ShaderStageKind, dxgi_format_component_type,
};
use vk_rdna_decode::{
    BlobBState, ProgramHeader, ShaderStage as DecodeStage, SignatureElement,
    WaveSize as DecodeWaveSize, decode_blob_b, inspect_native_shader, parse_fspx_compute_parts,
    strip_native_rdna2_prologue,
};

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::submitter::LiveVulkanSubmitter;

const SPIRV_MAGIC: u32 = 0x0723_0203;

fn is_recognized_container(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && matches!(&bytes[0..4], b"DXBC" | b"FSSM" | b"FSPX")
}

fn map_decode_wave(w: DecodeWaveSize) -> vk_spv_ir::WaveSize {
    match w {
        DecodeWaveSize::Wave32 => vk_spv_ir::WaveSize::Wave32,
        DecodeWaveSize::Wave64 => vk_spv_ir::WaveSize::Wave64,
    }
}

/// Synthesizes a minimal native [`ProgramHeader`] for a slot-57 Vertex Shader whose input
/// signature is carried in State Blob B (`pipeline_blob`) so `s_swappc_b64` fetches every
/// declared vertex attribute (`Location(0..N)` -> `v(4 + 4*r + c)`), or uses the inline `V#`
/// table ABI (`s[0:1]`) when no fetch shader is invoked.
fn native_vs_header_from_blob_b<'a>(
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

enum DeferredPso {
    Compute(GuestComputePsoRequest),
    Graphics(Box<GuestGraphicsPsoRequest>),
    Alias(PipelineId),
}

/// Live [`PipelineCreationHook`] implementation bridging `DeviceX` PSO creation into
/// `PipelineLibrary` + `PipelineSubmitGate` + `LiveVulkanSubmitter`.
pub struct BridgePipelineHook {
    pipeline_library: Arc<PipelineLibrary>,
    online_provider: Arc<OnlineRustSpirvProvider>,
    offline_provider: Option<Arc<OfflineSpirvProvider>>,
    submit_gate: Arc<PipelineSubmitGate>,
    submitter: Weak<LiveVulkanSubmitter>,
    default_wave_probe: vk_shader_compiler::ShaderManifest,
    native_probe_cache: RwLock<FxHashMap<[u8; 32], (DecodeWaveSize, bool)>>,
    /// Serializes deferred PSO materialization and derived-PSO aliasing so no concurrent queue
    /// can observe a TOCTOU gap between removing `id` from `deferred_psos` and registering it in
    /// `submitter` / `submit_gate`.
    materialize_lock: Mutex<()>,
    /// Deferred slot-57/67 pipeline-library PSOs. Entries stay present (with `None` payload while
    /// actively compiling under `materialize_lock`) until registration finishes so fast-path
    /// `contains_key` checks never return early while compilation is still in flight.
    deferred_psos: RwLock<FxHashMap<PipelineId, Option<DeferredPso>>>,
    compiled_psos: AtomicU64,
    enqueued_psos: AtomicU64,
}

impl BridgePipelineHook {
    pub fn new(
        pipeline_library: Arc<PipelineLibrary>,
        online_provider: Arc<OnlineRustSpirvProvider>,
        offline_provider: Option<Arc<OfflineSpirvProvider>>,
        submit_gate: Arc<PipelineSubmitGate>,
        submitter: Weak<LiveVulkanSubmitter>,
        default_wave_probe: vk_shader_compiler::ShaderManifest,
    ) -> Self {
        Self {
            pipeline_library,
            online_provider,
            offline_provider,
            submit_gate,
            submitter,
            default_wave_probe,
            native_probe_cache: RwLock::new(FxHashMap::default()),
            materialize_lock: Mutex::new(()),
            deferred_psos: RwLock::new(FxHashMap::default()),
            compiled_psos: AtomicU64::new(0),
            enqueued_psos: AtomicU64::new(0),
        }
    }

    /// Materializes any deferred Xbox pipeline-library PSOs referenced by `segment` before
    /// `PipelineSubmitGate::await_segment_pipelines` runs.
    pub(crate) fn materialize_for_segment(&self, list: &RecordedCommandList, segment: &Segment) {
        let required = PipelineSubmitGate::extract_segment_pipelines(list, segment);
        for id in required {
            if !self.deferred_psos.read().contains_key(&id) {
                continue;
            }
            let _guard = self.materialize_lock.lock();
            self.materialize_pipeline_locked(id, 0);
        }
    }

    fn materialize_pipeline_locked(&self, id: PipelineId, depth: u8) {
        if depth > 8 {
            self.deferred_psos.write().remove(&id);
            return;
        }
        // Take payload while keeping `id` in `deferred_psos` until registration completes so any
        // concurrent queue seeing `contains_key(&id) == true` serializes on `materialize_lock`.
        let entry = self
            .deferred_psos
            .write()
            .get_mut(&id)
            .and_then(Option::take);
        let Some(entry) = entry else {
            return;
        };
        match entry {
            DeferredPso::Compute(req) => self.compile_compute_pso(req),
            DeferredPso::Graphics(req) => self.compile_graphics_pso(*req),
            DeferredPso::Alias(base_id) => {
                self.materialize_pipeline_locked(base_id, depth + 1);
                if let Some(submitter) = self.submitter.upgrade() {
                    if submitter.alias_compiled_pipeline(base_id, id) {
                        self.compiled_psos.fetch_add(1, Ordering::Relaxed);
                    } else if self.submit_gate.alias_pending(base_id, id) {
                        self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
        self.deferred_psos.write().remove(&id);
    }

    fn cached_native_probe(&self, bytes: &[u8]) -> (DecodeWaveSize, bool) {
        let key = *blake3::hash(bytes).as_bytes();
        if let Some(&hit) = self.native_probe_cache.read().get(&key) {
            return hit;
        }
        let res = inspect_native_shader(bytes);
        self.native_probe_cache.write().insert(key, res);
        res
    }

    /// Returns total PSOs immediately compiled and registered through this hook.
    #[inline]
    pub fn compiled_psos(&self) -> u64 {
        self.compiled_psos.load(Ordering::Relaxed)
    }

    /// Returns total PSOs enqueued for asynchronous off-scheduler compilation.
    #[inline]
    pub fn enqueued_psos(&self) -> u64 {
        self.enqueued_psos.load(Ordering::Relaxed)
    }

    fn resolve_stage_input(
        &self,
        bytes: &[u8],
        stage: ShaderStageKind,
        header: Option<&ProgramHeader<'_>>,
        pso_id: u64,
    ) -> Option<(ShaderStageInput, bool)> {
        if bytes.is_empty() {
            return None;
        }
        let target_caps = *self.online_provider.target_caps();
        let wave = if let Some(hdr) = header {
            map_decode_wave(hdr.wave_size)
        } else if !is_recognized_container(bytes)
            && !(bytes.len() >= 20
                && bytes.len().is_multiple_of(4)
                && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) == SPIRV_MAGIC)
        {
            map_decode_wave(self.cached_native_probe(bytes).0)
        } else {
            self.default_wave_probe.program_wave
        };
        let spec_key = target_caps.default_specialization_key(stage.into(), wave);

        // Fast-path: raw little-endian SPIR-V module supplied directly by guest/harness.
        if bytes.len() >= 20 && bytes.len().is_multiple_of(4) {
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if magic == SPIRV_MAGIC {
                let mut words = Vec::with_capacity(bytes.len() / 4);
                let (chunks, _) = bytes.as_chunks::<4>();
                for c in chunks {
                    words.push(u32::from_le_bytes(*c));
                }
                let input = ShaderStageInput::new(words, spec_key.digest(), true);
                return Some((input, true));
            }
        }

        let digest_hex = blake3::hash(bytes).to_hex().to_string();
        let req = ShaderRequest {
            shader_id: digest_hex,
            raw_rdna_bytes: Some(bytes.to_vec()),
            spec_key,
        };

        // Try offline pre-translated SPIR-V cache first when configured, then fall back to
        // in-process Rust RDNA2/FSSM -> SPIR-V compiler (`OnlineRustSpirvProvider`).
        let artifact = if let Some(ref offline) = self.offline_provider
            && let Ok(art) = offline.resolve(&req)
        {
            art
        } else {
            match self.online_provider.resolve_with_header(&req, header) {
                Ok(art) => art,
                Err(err) => {
                    tracing::debug!(
                        pso_id,
                        stage = ?stage,
                        bytes_len = bytes.len(),
                        wave = ?wave,
                        error = %err,
                        "BridgePipelineHook could not resolve guest shader blob"
                    );
                    return None;
                }
            }
        };

        let writes_buffer = artifact.manifest.writes_buffer;
        let input = ShaderStageInput::new(artifact.spirv, artifact.spec_digest, writes_buffer);
        Some((input, writes_buffer))
    }

    fn compile_compute_pso(&self, req: GuestComputePsoRequest) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        // Standard D3D12 `CreateComputePipelineState` populates `req.cs`;
        // Xbox slot 67 `DeserializeComputePipelineStateX` places RDNA2 code in `req.kind6`
        // and its 28-byte dispatch state in `req.kind0` (`kind1`/`kind7` are metadata, never code!).
        let (bytes, parsed_header) = if let Some(cs) = req.cs.as_deref() {
            (cs, None)
        } else if let Some(kind6) = req.kind6.as_deref() {
            let hdr = req
                .kind0
                .as_deref()
                .and_then(|k0| parse_fspx_compute_parts(k0, kind6).ok());
            (kind6, hdr)
        } else {
            return;
        };
        let Some((shader, writes_buffer)) = self.resolve_stage_input(
            bytes,
            ShaderStageKind::Compute,
            parsed_header.as_ref(),
            req.id.0,
        ) else {
            return;
        };

        let desc = ComputePsoDesc {
            shader,
            spec_params: None,
            side_effects: PsoSideEffects {
                writes_uav_or_bda: writes_buffer,
                ..PsoSideEffects::default()
            },
        };
        match self
            .pipeline_library
            .get_or_enqueue_compute(desc.clone(), CompilePriority::Foreground)
        {
            LookupResult::Ready(pso) => {
                submitter.register_compiled_pipeline(req.id, pso, false, false, false);
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                self.submit_gate
                    .register_pending_compute(req.id, ticket, Some(desc));
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Failed(err) => {
                tracing::warn!(
                    pso_id = req.id.0,
                    error = %err,
                    "BridgePipelineHook compute PSO compilation failed"
                );
            }
        }
    }

    fn compile_graphics_pso(&self, req: GuestGraphicsPsoRequest) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        let blob_b = req
            .pipeline_blob
            .as_deref()
            .and_then(decode_blob_b);

        // Standard D3D12 populates `req.vs`/`req.ps`; Xbox slot 57 (`DeserializeGraphicsPipelineStateX`)
        // places Pixel Shader in slot 0 (`prog_a`), Vertex Shader in slot 1 (`prog_b`), and
        // Mesh Shader in slot 2 (`prog_ms`). `stage_*` blobs are kind-2 metadata records, never code.
        let vs_blob = req.vs.as_deref().or(req.prog_b.as_deref());
        let ms_blob = if vs_blob.is_none() {
            req.prog_ms.as_deref()
        } else {
            None
        };
        let ps_blob = req.ps.as_deref().or(req.prog_a.as_deref());

        let (vs_input, ms_input, pre_writes, inline_vb_table) = if let Some(vs_bytes) = vs_blob {
            let mut inline_vb = false;
            let synth_hdr = if !is_recognized_container(vs_bytes)
                && let Some(ref bb) = blob_b
                && !bb.elements.is_empty()
            {
                let (wave, uses_fetch) = self.cached_native_probe(vs_bytes);
                inline_vb = !uses_fetch;
                Some(native_vs_header_from_blob_b(vs_bytes, wave, bb, inline_vb))
            } else {
                None
            };
            let Some((inp, writes)) = self.resolve_stage_input(
                vs_bytes,
                ShaderStageKind::Vertex,
                synth_hdr.as_ref(),
                req.id.0,
            ) else {
                return;
            };
            (Some(inp), None, writes, inline_vb)
        } else if let Some(ms_bytes) = ms_blob {
            if !self.online_provider.target_caps().mesh_shader {
                return;
            }
            let Some((inp, writes)) =
                self.resolve_stage_input(ms_bytes, ShaderStageKind::Mesh, None, req.id.0)
            else {
                return;
            };
            (None, Some(inp), writes, false)
        } else {
            return;
        };

        let (ps_input, ps_writes) = match ps_blob {
            Some(bytes) => match self.resolve_stage_input(
                bytes,
                ShaderStageKind::Fragment,
                None,
                req.id.0,
            ) {
                Some((inp, w)) => (Some(inp), w),
                None => {
                    tracing::debug!(
                        pso_id = req.id.0,
                        "provided fragment shader blob failed to resolve; aborting graphics PSO registration"
                    );
                    return;
                }
            },
            None => (None, false),
        };

        let is_mesh = ms_input.is_some();
        let mut desc = GraphicsPsoDesc {
            vertex_shader: vs_input,
            mesh_shader: ms_input,
            fragment_shader: ps_input,
            side_effects: PsoSideEffects {
                writes_uav_or_bda: pre_writes || ps_writes,
                ..PsoSideEffects::default()
            },
            ..GraphicsPsoDesc::default()
        };
        if let Some(ref bb) = blob_b {
            desc.apply_blob_b(bb);
            if inline_vb_table {
                // Pipeline-library VS fetches vertices directly via BDA `V#` table (`s[0:1]`),
                // not fixed-function Vulkan `OpVariable Input` locations.
                desc.vertex_input.bindings.clear();
                desc.vertex_input.attributes.clear();
            }
        } else if desc.rendering.color_formats.is_empty() {
            desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
        }
        if let Some(ref blob_a) = req.blob_a_state {
            desc.apply_blob_a(blob_a);
        }
        if desc.blend_attachments.len() < desc.rendering.color_formats.len() {
            desc.blend_attachments
                .resize(desc.rendering.color_formats.len(), ColorBlendAttachment::default());
        }
        // Only disable depth/stencil test when no DSV format is attached (matches Xbox Blob A contract).
        if desc.rendering.depth_format == vk::Format::UNDEFINED
            && desc.rendering.stencil_format == vk::Format::UNDEFINED
        {
            desc.depth_stencil.depth_test_enable = false;
            desc.depth_stencil.depth_write_enable = false;
            desc.depth_stencil.stencil_test_enable = false;
        }
        desc.recompute_side_effects();

        let dynamic_vertex_stride = !is_mesh
            && !desc.vertex_input.bindings.is_empty()
            && submitter.device.caps().extended_dynamic_state;

        match self
            .pipeline_library
            .get_or_enqueue_graphics(desc.clone(), CompilePriority::Foreground)
        {
            LookupResult::Ready(pso) => {
                submitter.register_compiled_pipeline(
                    req.id,
                    pso,
                    is_mesh,
                    dynamic_vertex_stride,
                    inline_vb_table,
                );
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                self.submit_gate.register_pending_graphics(
                    req.id,
                    ticket,
                    is_mesh,
                    dynamic_vertex_stride,
                    inline_vb_table,
                    Some(desc),
                );
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Failed(err) => {
                tracing::warn!(
                    pso_id = req.id.0,
                    error = %err,
                    "BridgePipelineHook graphics PSO compilation failed"
                );
            }
        }
    }

}

impl PipelineCreationHook for BridgePipelineHook {
    fn on_create_compute_pso(&self, req: GuestComputePsoRequest) {
        if req.cs.is_none() && req.kind6.is_some() {
            // Defer Xbox slot-67 pipeline-library deserializations until first draw/dispatch use.
            self.deferred_psos
                .write()
                .insert(req.id, Some(DeferredPso::Compute(req)));
            return;
        }
        self.compile_compute_pso(req);
    }

    fn on_create_graphics_pso(&self, req: GuestGraphicsPsoRequest) {
        if req.vs.is_none() && (req.prog_b.is_some() || req.prog_ms.is_some()) {
            // Defer Xbox slot-57 pipeline-library deserializations until first draw use so loading
            // tens of thousands of precompiled library PSOs does not block the guest render thread.
            self.deferred_psos
                .write()
                .insert(req.id, Some(DeferredPso::Graphics(Box::new(req))));
            return;
        }
        self.compile_graphics_pso(req);
    }

    fn on_create_derived_pso(&self, base_id: PipelineId, derived_id: PipelineId) {
        if self.deferred_psos.read().contains_key(&base_id) {
            let _guard = self.materialize_lock.lock();
            if self.deferred_psos.read().contains_key(&base_id) {
                self.deferred_psos
                    .write()
                    .insert(derived_id, Some(DeferredPso::Alias(base_id)));
                return;
            }
        }
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        if submitter.alias_compiled_pipeline(base_id, derived_id) {
            self.compiled_psos.fetch_add(1, Ordering::Relaxed);
        } else if self.submit_gate.alias_pending(base_id, derived_id) {
            self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
        }
    }
}

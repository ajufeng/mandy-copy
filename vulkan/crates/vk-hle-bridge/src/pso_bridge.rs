//! Live guest PSO / FSSM compilation bridge (`BridgePipelineHook`) connecting `DeviceX`
//! (`Create*PipelineState*`, `Deserialize*PipelineStateX`) -> `OfflineSpirvProvider` /
//! `OnlineRustSpirvProvider` -> [`vk_pipelines::PipelineLibrary`] -> [`crate::LiveVulkanSubmitter`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ash::vk;
use parking_lot::{Mutex, RwLock};
use rustc_hash::FxHashMap;
use vk_cmd_ir::{PipelineId, RecordedCommandList, Segment};
use vk_d3d12x::{GuestComputePsoRequest, GuestGraphicsPsoRequest, PipelineCreationHook};
use vk_pipelines::{
    ColorBlendAttachment, CompilePriority, ComputePsoDesc, DerivedPsoOverride, GraphicsPsoDesc,
    LookupResult, OfflineSpirvProvider, OnlineRustSpirvProvider, PipelineLibrary, PsoSideEffects,
    ShaderProvider, ShaderRequest, ShaderStageInput, ShaderStageKind,
};
use vk_rdna_decode::{
    ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWaveSize, decode_blob_b,
    inspect_native_shader, parse_fspx_compute_parts,
};
use vk_textures::FormatSupport;

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::pso_helpers::{
    decode_raw_spirv_stage, detect_native_graphics_stage, effective_code_base,
    is_recognized_container, is_raw_spirv, map_decode_wave, native_vs_header_from_blob_b,
};
use crate::submitter::LiveVulkanSubmitter;

#[derive(Clone)]
struct CompiledGraphicsMeta {
    desc: GraphicsPsoDesc,
    is_mesh: bool,
    inline_vb_table: bool,
    code_base: u64,
}

enum DeferredPso {
    Compute(GuestComputePsoRequest),
    Graphics(Box<GuestGraphicsPsoRequest>),
    Derived {
        base_id: PipelineId,
        overrides: Vec<DerivedPsoOverride>,
    },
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
    /// Serializes deferred PSO materialization and derived-PSO patching so no concurrent queue
    /// can observe a TOCTOU gap between removing `id` from `deferred_psos` and registering it in
    /// `submitter` / `submit_gate`.
    materialize_lock: Mutex<()>,
    /// Deferred slot-57/67 pipeline-library PSOs. Entries stay present (with `None` payload while
    /// actively compiling under `materialize_lock`) until registration finishes so fast-path
    /// `contains_key` checks never return early while compilation is still in flight.
    deferred_psos: RwLock<FxHashMap<PipelineId, Option<DeferredPso>>>,
    /// Retained graphics PSO descriptors keyed by `PipelineId` so `CreateDerivedPipelineState`
    /// (slot 55) clones and patches base state rather than silently aliasing.
    compiled_graphics_descs: RwLock<FxHashMap<PipelineId, CompiledGraphicsMeta>>,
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
            compiled_graphics_descs: RwLock::new(FxHashMap::default()),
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
            DeferredPso::Derived { base_id, overrides } => {
                self.materialize_pipeline_locked(base_id, depth + 1);
                self.compile_derived_from_base(base_id, id, &overrides);
            }
        }
        self.deferred_psos.write().remove(&id);
    }

    fn compile_derived_from_base(
        &self,
        base_id: PipelineId,
        derived_id: PipelineId,
        overrides: &[DerivedPsoOverride],
    ) {
        let base_meta = self.compiled_graphics_descs.read().get(&base_id).cloned();
        if let Some(mut meta) = base_meta {
            for ov in overrides {
                meta.desc.apply_derived_override(ov);
            }
            if meta.desc.rendering.depth_format == vk::Format::UNDEFINED
                && meta.desc.rendering.stencil_format == vk::Format::UNDEFINED
            {
                meta.desc.depth_stencil.depth_test_enable = false;
                meta.desc.depth_stencil.depth_write_enable = false;
                meta.desc.depth_stencil.stencil_test_enable = false;
            }
            meta.desc.recompute_side_effects();
            self.compiled_graphics_descs
                .write()
                .insert(derived_id, meta.clone());
            self.submit_graphics_desc(derived_id, meta);
            return;
        }
        // Only alias when no graphics descriptor exists (e.g. non-graphics/uncompiled base) and
        // no state override records were supplied.
        if overrides.is_empty()
            && let Some(submitter) = self.submitter.upgrade()
        {
            if submitter.alias_compiled_pipeline(base_id, derived_id) {
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            } else if self.submit_gate.alias_pending(base_id, derived_id) {
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn submit_graphics_desc(&self, id: PipelineId, meta: CompiledGraphicsMeta) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        let caps = submitter.device.caps();
        let dynamic_vertex_stride = !meta.is_mesh
            && !meta.desc.vertex_input.bindings.is_empty()
            && caps.extended_dynamic_state
            && !(meta.desc.vertex_input.use_dynamic_vertex_input && caps.vertex_input_dynamic_state);
        match self
            .pipeline_library
            .get_or_enqueue_graphics(meta.desc.clone(), CompilePriority::Foreground)
        {
            LookupResult::Ready(pso) => {
                submitter.register_compiled_pipeline_with_code_base(
                    id,
                    pso,
                    meta.is_mesh,
                    dynamic_vertex_stride,
                    meta.inline_vb_table,
                    meta.code_base,
                );
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                self.submit_gate.register_pending_graphics_with_code_base(
                    id,
                    ticket,
                    meta.is_mesh,
                    dynamic_vertex_stride,
                    meta.inline_vb_table,
                    meta.code_base,
                    Some(meta.desc),
                );
                self.enqueued_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Failed(err) => {
                tracing::warn!(
                    pso_id = id.0,
                    error = %err,
                    "BridgePipelineHook graphics PSO compilation failed"
                );
            }
        }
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
        } else if !is_recognized_container(bytes) && !is_raw_spirv(bytes) {
            map_decode_wave(self.cached_native_probe(bytes).0)
        } else {
            self.default_wave_probe.program_wave
        };
        let spec_key = target_caps.default_specialization_key(stage.into(), wave);

        // Fast-path: raw little-endian SPIR-V module supplied directly by guest/harness.
        if let Some(input) = decode_raw_spirv_stage(bytes, spec_key.digest()) {
            return Some((input, true));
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

        let code_base = effective_code_base(req.code_base, bytes);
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
                submitter.register_compiled_pipeline_with_code_base(
                    req.id, pso, false, false, false, code_base,
                );
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                self.submit_gate.register_pending_compute_with_code_base(
                    req.id,
                    ticket,
                    code_base,
                    Some(desc),
                );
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

        // Standard D3D12 populates `req.vs`/`req.ps`/`req.gs`; stream PSOs may populate
        // `req.as_shader`/`req.ms_shader`; Xbox slot 57 (`DeserializeGraphicsPipelineStateX`)
        // carries up to 3 native stage blobs (`prog_a`, `prog_b`, `prog_ms`).
        let mut vs_blob: Option<(&[u8], u64)> = req.vs.as_deref().map(|b| (b, req.code_base));
        let mut ms_blob: Option<(&[u8], u64)> =
            req.ms_shader.as_deref().map(|b| (b, req.code_base));
        let mut ps_blob: Option<(&[u8], u64)> = req.ps.as_deref().map(|b| (b, req.code_base));

        if (vs_blob.is_none() && ms_blob.is_none()) || ps_blob.is_none() {
            let slot_blobs = [
                (req.prog_a.as_deref(), req.prog_vas[0], DecodeStage::Ps),
                (req.prog_b.as_deref(), req.prog_vas[1], DecodeStage::Vs),
                (req.prog_ms.as_deref(), req.prog_vas[2], DecodeStage::Ms),
            ];
            let mut deferred_positional: Vec<(&[u8], u64, DecodeStage)> = Vec::new();
            for (blob_opt, va, default_stage) in slot_blobs {
                let Some(blob) = blob_opt else { continue };
                match detect_native_graphics_stage(blob) {
                    Some(DecodeStage::Vs) if vs_blob.is_none() => vs_blob = Some((blob, va)),
                    Some(DecodeStage::Ms) if ms_blob.is_none() => ms_blob = Some((blob, va)),
                    Some(DecodeStage::Ps) if ps_blob.is_none() => ps_blob = Some((blob, va)),
                    _ => deferred_positional.push((blob, va, default_stage)),
                }
            }
            for (blob, va, default_stage) in deferred_positional {
                match default_stage {
                    DecodeStage::Vs if vs_blob.is_none() => vs_blob = Some((blob, va)),
                    DecodeStage::Ms if ms_blob.is_none() => ms_blob = Some((blob, va)),
                    DecodeStage::Ps if ps_blob.is_none() => ps_blob = Some((blob, va)),
                    _ => {}
                }
            }
        }
        if vs_blob.is_some() {
            ms_blob = None;
        }

        let (vs_input, ms_input, pre_writes, inline_vb_table, primary_code_base) =
            if let Some((vs_bytes, vs_va)) = vs_blob {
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
                (
                    Some(inp),
                    None,
                    writes,
                    inline_vb,
                    effective_code_base(vs_va, vs_bytes),
                )
            } else if let Some((ms_bytes, ms_va)) = ms_blob {
                if !self.online_provider.target_caps().mesh_shader {
                    return;
                }
                let Some((inp, writes)) =
                    self.resolve_stage_input(ms_bytes, ShaderStageKind::Mesh, None, req.id.0)
                else {
                    return;
                };
                (
                    None,
                    Some(inp),
                    writes,
                    false,
                    effective_code_base(ms_va, ms_bytes),
                )
            } else {
                return;
            };

        let (ts_input, ts_writes) = if ms_input.is_some()
            && submitter.device.caps().task_shader
            && let Some(as_bytes) = req.as_shader.as_deref()
        {
            let target_caps = *self.online_provider.target_caps();
            let spec_digest = target_caps
                .default_specialization_key(
                    ShaderStageKind::Mesh.into(),
                    self.default_wave_probe.program_wave,
                )
                .digest();
            if let Some(inp) = decode_raw_spirv_stage(as_bytes, spec_digest) {
                (Some(inp), true)
            } else {
                tracing::debug!(
                    pso_id = req.id.0,
                    "non-SPIR-V amplification shader blob cannot be lowered yet; aborting PSO"
                );
                return;
            }
        } else {
            (None, false)
        };

        let (gs_input, gs_writes) = if vs_input.is_some()
            && submitter.device.caps().geometry_shader
            && let Some(gs_bytes) = req.gs.as_deref()
        {
            match self.resolve_stage_input(gs_bytes, ShaderStageKind::Geometry, None, req.id.0) {
                Some((inp, w)) => (Some(inp), w),
                None => return,
            }
        } else {
            (None, false)
        };

        let (ps_input, ps_writes, ps_code_base) = match ps_blob {
            Some((bytes, ps_va)) => match self.resolve_stage_input(
                bytes,
                ShaderStageKind::Fragment,
                None,
                req.id.0,
            ) {
                Some((inp, w)) => (Some(inp), w, effective_code_base(ps_va, bytes)),
                None => {
                    tracing::debug!(
                        pso_id = req.id.0,
                        "provided fragment shader blob failed to resolve; aborting graphics PSO registration"
                    );
                    return;
                }
            },
            None => (None, false, 0),
        };
        let code_base = if primary_code_base != 0 {
            primary_code_base
        } else {
            ps_code_base
        };

        let is_mesh = ms_input.is_some();
        let mut desc = GraphicsPsoDesc {
            vertex_shader: vs_input,
            task_shader: ts_input,
            mesh_shader: ms_input,
            geometry_shader: gs_input,
            fragment_shader: ps_input,
            side_effects: PsoSideEffects {
                writes_uav_or_bda: pre_writes || ts_writes || gs_writes || ps_writes,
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
                desc.vertex_input.binding_divisors.clear();
            }
        } else if let Some(ref fs) = req.fixed_state {
            desc.apply_fixed_state(fs);
            if !fs.has_explicit_formats
                && desc.rendering.color_formats.is_empty()
                && desc.rendering.depth_format == vk::Format::UNDEFINED
                && desc.rendering.stencil_format == vk::Format::UNDEFINED
            {
                desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
                desc.apply_blend_spec(&fs.blend);
            }
        } else if desc.rendering.color_formats.is_empty() {
            desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
        }
        if let Some(ref blob_a) = req.blob_a_state {
            desc.apply_blob_a(blob_a);
        }
        // Normalize DSV and `A8_UNORM` attachment formats against live device format support so
        // PSOs match the fallback Vulkan format selected by `OwnedGpuImage::from_d3d12_desc`.
        // SAFETY: `physical_device` belongs to `instance`.
        let fmt_support = unsafe {
            FormatSupport::probe(
                submitter.device.instance().raw(),
                submitter.device.physical_device(),
                submitter.device.caps(),
            )
        };
        if !fmt_support.a8_unorm {
            for cf in &mut desc.rendering.color_formats {
                if *cf == vk::Format::A8_UNORM_KHR {
                    *cf = vk::Format::R8_UNORM;
                }
            }
        }
        let remap_ds = |fmt: vk::Format| -> vk::Format {
            match fmt {
                vk::Format::D16_UNORM_S8_UINT if !fmt_support.d16_unorm_s8_uint => {
                    if fmt_support.d24_unorm_s8_uint {
                        vk::Format::D24_UNORM_S8_UINT
                    } else {
                        vk::Format::D32_SFLOAT_S8_UINT
                    }
                }
                vk::Format::D24_UNORM_S8_UINT if !fmt_support.d24_unorm_s8_uint => {
                    vk::Format::D32_SFLOAT_S8_UINT
                }
                other => other,
            }
        };
        desc.rendering.depth_format = remap_ds(desc.rendering.depth_format);
        desc.rendering.stencil_format = remap_ds(desc.rendering.stencil_format);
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

        let meta = CompiledGraphicsMeta {
            desc,
            is_mesh,
            inline_vb_table,
            code_base,
        };
        self.compiled_graphics_descs
            .write()
            .insert(req.id, meta.clone());
        self.submit_graphics_desc(req.id, meta);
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
        if req.vs.is_none()
            && req.ms_shader.is_none()
            && (req.prog_a.is_some() || req.prog_b.is_some() || req.prog_ms.is_some())
        {
            // Defer Xbox slot-57 pipeline-library deserializations until first draw use so loading
            // tens of thousands of precompiled library PSOs does not block the guest render thread.
            self.deferred_psos
                .write()
                .insert(req.id, Some(DeferredPso::Graphics(Box::new(req))));
            return;
        }
        self.compile_graphics_pso(req);
    }

    fn on_create_derived_pso(
        &self,
        base_id: PipelineId,
        derived_id: PipelineId,
        overrides: &[DerivedPsoOverride],
    ) {
        if self.deferred_psos.read().contains_key(&base_id) {
            let _guard = self.materialize_lock.lock();
            if self.deferred_psos.read().contains_key(&base_id) {
                self.deferred_psos.write().insert(
                    derived_id,
                    Some(DeferredPso::Derived {
                        base_id,
                        overrides: overrides.to_vec(),
                    }),
                );
                return;
            }
        }
        self.compile_derived_from_base(base_id, derived_id, overrides);
    }
}

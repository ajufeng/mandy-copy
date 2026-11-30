//! Live guest PSO / FSSM compilation bridge (`BridgePipelineHook`) connecting `DeviceX`
//! (`Create*PipelineState*`, `Deserialize*PipelineStateX`) -> `OfflineSpirvProvider` /
//! `OnlineRustSpirvProvider` -> [`vk_pipelines::PipelineLibrary`] -> [`crate::LiveVulkanSubmitter`].

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use ash::vk;
use vk_cmd_ir::PipelineId;
use vk_d3d12x::{GuestComputePsoRequest, GuestGraphicsPsoRequest, PipelineCreationHook};
use vk_pipelines::{
    ColorBlendAttachment, CompilePriority, ComputePsoDesc, GraphicsPsoDesc, LookupResult,
    OfflineSpirvProvider, OnlineRustSpirvProvider, PipelineLibrary, PsoSideEffects,
    ShaderProvider, ShaderRequest, ShaderStageInput, ShaderStageKind,
};

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::submitter::LiveVulkanSubmitter;

const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Live [`PipelineCreationHook`] implementation bridging `DeviceX` PSO creation into
/// `PipelineLibrary` + `PipelineSubmitGate` + `LiveVulkanSubmitter`.
pub struct BridgePipelineHook {
    pipeline_library: Arc<PipelineLibrary>,
    online_provider: Arc<OnlineRustSpirvProvider>,
    offline_provider: Option<Arc<OfflineSpirvProvider>>,
    submit_gate: Arc<PipelineSubmitGate>,
    submitter: Weak<LiveVulkanSubmitter>,
    default_wave_probe: vk_shader_compiler::ShaderManifest,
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
            compiled_psos: AtomicU64::new(0),
            enqueued_psos: AtomicU64::new(0),
        }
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
    ) -> Option<(ShaderStageInput, bool)> {
        if bytes.is_empty() {
            return None;
        }
        let target_caps = *self.online_provider.target_caps();
        let spec_key = target_caps.default_specialization_key(
            stage.into(),
            self.default_wave_probe.program_wave,
        );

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
            match self.online_provider.resolve(&req) {
                Ok(art) => art,
                Err(err) => {
                    tracing::debug!(
                        stage = ?stage,
                        bytes_len = bytes.len(),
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
}

impl PipelineCreationHook for BridgePipelineHook {
    fn on_create_compute_pso(&self, req: GuestComputePsoRequest) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        let blob = req
            .cs
            .as_deref()
            .or(req.kind1.as_deref())
            .or(req.kind0.as_deref())
            .or(req.kind6.as_deref())
            .or(req.kind7.as_deref());
        let Some(bytes) = blob else {
            return;
        };
        let Some((shader, writes_buffer)) = self.resolve_stage_input(bytes, ShaderStageKind::Compute)
        else {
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
                submitter.register_compiled_pipeline(req.id, pso, false, false);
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

    fn on_create_graphics_pso(&self, req: GuestGraphicsPsoRequest) {
        let Some(submitter) = self.submitter.upgrade() else {
            return;
        };
        let vs_blob = req
            .vs
            .as_deref()
            .or(req.prog_a.as_deref())
            .or(req.stage_a.as_deref());
        let Some(vs_bytes) = vs_blob else {
            return;
        };
        let Some((vs_input, vs_writes)) =
            self.resolve_stage_input(vs_bytes, ShaderStageKind::Vertex)
        else {
            return;
        };

        let ps_blob = req
            .ps
            .as_deref()
            .or(req.prog_b.as_deref())
            .or(req.stage_b.as_deref());
        let (ps_input, ps_writes) = match ps_blob {
            Some(bytes) => match self.resolve_stage_input(bytes, ShaderStageKind::Fragment) {
                Some((inp, w)) => (Some(inp), w),
                None => {
                    tracing::warn!(
                        pso_id = req.id.0,
                        "provided fragment shader blob failed to resolve; aborting graphics PSO registration"
                    );
                    return;
                }
            },
            None => (None, false),
        };

        let mut desc = GraphicsPsoDesc {
            vertex_shader: Some(vs_input),
            fragment_shader: ps_input,
            side_effects: PsoSideEffects {
                writes_uav_or_bda: vs_writes || ps_writes,
                ..PsoSideEffects::default()
            },
            ..GraphicsPsoDesc::default()
        };
        if desc.rendering.color_formats.is_empty() {
            desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
        }
        if let Some(ref blob_a) = req.blob_a_state {
            desc.apply_blob_a(blob_a);
        }
        if desc.blend_attachments.len() < desc.rendering.color_formats.len() {
            desc.blend_attachments
                .resize(desc.rendering.color_formats.len(), ColorBlendAttachment::default());
        }

        match self
            .pipeline_library
            .get_or_enqueue_graphics(desc.clone(), CompilePriority::Foreground)
        {
            LookupResult::Ready(pso) => {
                submitter.register_compiled_pipeline(req.id, pso, false, false);
                self.compiled_psos.fetch_add(1, Ordering::Relaxed);
            }
            LookupResult::Pending(ticket) => {
                self.submit_gate
                    .register_pending_graphics(req.id, ticket, false, false, Some(desc));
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

    fn on_create_derived_pso(&self, base_id: PipelineId, derived_id: PipelineId) {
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

//! [`AotPipelineWarmer`]: Ahead-of-time parallel pipeline cache warmer loading offline
//! SPIR-V modules + `known_pipelines.journal` / synthetic `pipelines.json` manifests,
//! compiling them in parallel via [`vk_pipelines::PipelineLibrary`] / `PipelineCompilerPool`,
//! persisting `.vkcache` entries atomically, and reporting `VkPipelineCreationFeedback` hits.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ash::vk;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use vk_backend::{
    BindlessConfig, DeviceConfig, DeviceSelection, InstanceConfig, PipelineLayoutMode,
    PipelineLayoutTier, QuirkOverrides, SurfaceMode, UnifiedPipelineLayout, ValidationMode,
    VulkanDevice, VulkanInstance,
};
use vk_pipelines::{
    CURRENT_MANIFEST_VERSION, ColorBlendAttachment, CompilePriority, CompileTicket,
    CompiledPipeline, CompilerPoolConfig, ComputePsoDesc, GraphicsPsoDesc, JOURNAL_SCHEMA_VERSION,
    JournalEntry, LookupResult, ManifestCompatibility, OfflineShaderIndex, OfflineSpirvProvider,
    PipelineLibrary, PipelineLibraryConfig, PsoSideEffects, ShaderProvider, ShaderRequest,
    ShaderStageInput, ShaderStageKind, target_caps_from_device,
};

use crate::error::BridgeError;

/// Configuration for [`AotPipelineWarmer::warm`].
#[derive(Clone, Debug)]
pub struct AotWarmConfig {
    /// Directory containing offline `.spv` binaries and `index.json` (plus optional
    /// `pipelines.json` or `known_pipelines.journal`).
    pub spirv_dir: PathBuf,
    /// Root cache directory where per-device `.vkcache` files and `known_pipelines.journal` live.
    pub cache_dir: PathBuf,
    /// Enable `VK_EXT_graphics_pipeline_library` fast-linking when supported by hardware.
    pub enable_gpl_fast_link: bool,
    /// Optional worker thread count override (`None` = `default_worker_count()`).
    pub worker_count: Option<usize>,
}

/// Optional synthetic pipeline manifest entry (`pipelines.json` in `spirv_dir`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AotManifestEntry {
    /// `"compute"` or `"graphics"`.
    pub kind: String,
    /// Shader IDs present in `index.json` (1 CS for compute; VS + optional FS for graphics).
    pub shader_ids: Vec<String>,
    /// Optional color attachment format (`R8G8B8A8_UNORM` default for graphics).
    #[serde(default)]
    pub color_format_vk: Option<i32>,
}

/// Optional synthetic `pipelines.json` manifest file envelope.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct AotPipelineManifest {
    pub pipelines: Vec<AotManifestEntry>,
}

/// Structured report returned by [`AotPipelineWarmer::warm`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WarmReport {
    /// Total pipelines discovered and scheduled for warming.
    pub total: usize,
    /// Driver-reported `VkPipelineCreationFeedback` application cache hits.
    pub cache_hits: u64,
    /// Total pipelines compiled/loaded without error.
    pub compiled: usize,
    /// Total pipelines that failed to load or compile.
    pub failed: usize,
    /// Wall-clock duration in milliseconds.
    pub elapsed_ms: u64,
    /// Total bytes loaded from per-pipeline `.vkcache` files.
    pub disk_bytes_loaded: u64,
    /// Total bytes atomically persisted to per-pipeline `.vkcache` files.
    pub disk_bytes_written: u64,
    /// Whether GPL 4-part fast-linking was active during warming.
    pub gpl_fast_link_active: bool,
    /// Number of pipeline targets sourced from `known_pipelines.journal`.
    pub entries_from_journal: usize,
}

enum WarmTarget {
    Compute {
        shader_id: String,
    },
    Graphics {
        vs_id: String,
        fs_id: Option<String>,
        color_format: vk::Format,
    },
}

/// Ahead-of-time parallel pipeline warmer powered by [`PipelineLibrary`] + `PipelineCompilerPool`.
pub struct AotPipelineWarmer;

impl AotPipelineWarmer {
    /// Boots a temporary headless Vulkan instance/device, runs [`Self::warm`], tears down
    /// cleanly, and returns `(WarmReport, validation_error_count)`.
    pub fn warm_standalone(
        selection: DeviceSelection,
        validation: ValidationMode,
        config: &AotWarmConfig,
    ) -> Result<(WarmReport, u64), BridgeError> {
        let inst_cfg = InstanceConfig {
            app_name: "leonida-vk-warm".to_owned(),
            api_version: vk::make_api_version(0, 1, 4, 0),
            surface_mode: SurfaceMode::Headless,
            validation,
            synchronization_validation: false,
            request_swapchain_colorspace: false,
        };
        let instance = Arc::new(VulkanInstance::new(&inst_cfg)?);
        let dev_cfg = DeviceConfig {
            selection,
            allow_bring_up_tier: true,
            quirk_overrides: QuirkOverrides::from_env(),
            ..DeviceConfig::default()
        };
        let device = Arc::new(VulkanDevice::new(Arc::clone(&instance), &dev_cfg)?);
        let bindless = BindlessConfig::from_capabilities(device.caps());
        let layout = Arc::new(UnifiedPipelineLayout::new(
            Arc::clone(&device),
            bindless,
            PipelineLayoutMode::Auto,
        )?);
        let report = Self::warm(Arc::clone(&device), Arc::clone(&layout), config)?;
        drop(layout);
        let _ = device.wait_idle();
        drop(device);
        let vvl_errors = instance.validation_error_count();
        Ok((report, vvl_errors))
    }

    /// Warms pipelines from `config.spirv_dir` into `config.cache_dir` in parallel across
    /// `PipelineCompilerPool` workers, persisting `.vkcache` files atomically and compacting
    /// `known_pipelines.journal`.
    pub fn warm(
        device: Arc<VulkanDevice>,
        layout: Arc<UnifiedPipelineLayout>,
        config: &AotWarmConfig,
    ) -> Result<WarmReport, BridgeError> {
        let start = Instant::now();
        if !config.spirv_dir.is_dir() {
            return Err(BridgeError::InvalidArgument(format!(
                "spirv_dir `{}` does not exist or is not a directory",
                config.spirv_dir.display()
            )));
        }

        let mut pool_cfg = CompilerPoolConfig::default();
        if let Some(workers) = config.worker_count {
            pool_cfg.worker_count = workers.max(1);
        }
        let lib_cfg = PipelineLibraryConfig {
            cache_root_dir: Some(config.cache_dir.clone()),
            enable_gpl_fast_link: config.enable_gpl_fast_link,
            enable_background_lto_upgrade: false,
            pool: pool_cfg,
            ..PipelineLibraryConfig::default()
        };
        let library = PipelineLibrary::new(Arc::clone(&device), Arc::clone(&layout), lib_cfg)?;

        let pc_tail_ubo = matches!(layout.tier(), PipelineLayoutTier::TailUbo128 { .. });
        let compat = ManifestCompatibility::from_device_caps(device.caps(), pc_tail_ubo);
        // Parse `spirv_dir/index.json` exactly once and build both the in-memory provider and the
        // `(spirv_blake3_hex | src_sha256 | shader_id) -> shader_id` lookup table used by
        // `known_pipelines.journal` resolution.
        let (provider, index, sha_to_id) = load_offline_index_once(&config.spirv_dir, compat)?;

        let (targets, entries_from_journal) =
            discover_warm_targets(&config.spirv_dir, &index, &sha_to_id, &library)?;

        let target_caps = target_caps_from_device(device.caps());
        // Derive `WaveSize::Wave32` via a 4-byte `s_endpgm` probe so `vk-hle-bridge` requires
        // zero direct dependency on `vk-spv-ir`.
        let wave32_probe = vk_shader_compiler::compile_bytes(
            &0xBF81_0000u32.to_le_bytes(),
            &target_caps,
            None,
            None,
        )?;
        let default_wave = wave32_probe.manifest.program_wave;

        let mut tickets: Vec<CompileTicket<Arc<CompiledPipeline>>> = Vec::new();
        let mut ready_immediate = 0usize;
        let mut failed = 0usize;
        let total = targets.len();

        for target in targets {
            match target {
                WarmTarget::Compute { shader_id } => {
                    let spec_key = target_caps
                        .default_specialization_key(ShaderStageKind::Compute.into(), default_wave);
                    let req = ShaderRequest {
                        shader_id,
                        raw_rdna_bytes: None,
                        spec_key,
                    };
                    let artifact = match provider.resolve(&req) {
                        Ok(a) => a,
                        Err(err) => {
                            tracing::warn!(error = %err, "AOT warmer failed resolving compute shader");
                            failed += 1;
                            continue;
                        }
                    };
                    let desc = ComputePsoDesc {
                        shader: ShaderStageInput::new(
                            artifact.spirv,
                            artifact.spec_digest,
                            artifact.manifest.writes_buffer,
                        ),
                        spec_params: None,
                        side_effects: PsoSideEffects {
                            writes_uav_or_bda: artifact.manifest.writes_buffer,
                            ..PsoSideEffects::default()
                        },
                    };
                    match library.get_or_enqueue_compute(desc, CompilePriority::Prewarm) {
                        LookupResult::Ready(_) => ready_immediate += 1,
                        LookupResult::Pending(t) => tickets.push(t),
                        LookupResult::Failed(_) => failed += 1,
                    }
                }
                WarmTarget::Graphics {
                    vs_id,
                    fs_id,
                    color_format,
                } => {
                    let vs_key = target_caps
                        .default_specialization_key(ShaderStageKind::Vertex.into(), default_wave);
                    let vs_art = match provider.resolve(&ShaderRequest {
                        shader_id: vs_id,
                        raw_rdna_bytes: None,
                        spec_key: vs_key,
                    }) {
                        Ok(a) => a,
                        Err(err) => {
                            tracing::warn!(error = %err, "AOT warmer failed resolving vertex shader");
                            failed += 1;
                            continue;
                        }
                    };
                    let fs_input = if let Some(fid) = fs_id {
                        let mut fs_key = target_caps.default_specialization_key(
                            ShaderStageKind::Fragment.into(),
                            default_wave,
                        );
                        let (uint_mask, sint_mask) =
                            vk_pipelines::compute_mrt_int_masks(&[color_format]);
                        fs_key.uint_mrt_mask = uint_mask;
                        fs_key.sint_mrt_mask = sint_mask;
                        match provider.resolve(&ShaderRequest {
                            shader_id: fid,
                            raw_rdna_bytes: None,
                            spec_key: fs_key,
                        }) {
                            Ok(a) => Some(ShaderStageInput::new(
                                a.spirv,
                                a.spec_digest,
                                a.manifest.writes_buffer,
                            )),
                            Err(err) => {
                                tracing::warn!(error = %err, "AOT warmer failed resolving fragment shader");
                                failed += 1;
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    let mut desc = GraphicsPsoDesc {
                        vertex_shader: Some(ShaderStageInput::new(
                            vs_art.spirv,
                            vs_art.spec_digest,
                            vs_art.manifest.writes_buffer,
                        )),
                        fragment_shader: fs_input,
                        ..GraphicsPsoDesc::default()
                    };
                    desc.rendering.color_formats.push(color_format);
                    desc.blend_attachments.push(ColorBlendAttachment::default());
                    match library.get_or_enqueue_graphics(desc, CompilePriority::Prewarm) {
                        LookupResult::Ready(_) => ready_immediate += 1,
                        LookupResult::Pending(t) => tickets.push(t),
                        LookupResult::Failed(_) => failed += 1,
                    }
                }
            }
        }

        let mut compiled = ready_immediate;
        for ticket in tickets {
            match ticket.wait() {
                Ok(_pso) => compiled += 1,
                Err(err) => {
                    tracing::warn!(error = %err, "AOT warmer pipeline compilation failed");
                    failed += 1;
                }
            }
        }

        if let Some(store) = library.cache_store() {
            let _ = store.compact_journal();
        }

        let snap = library.telemetry().snapshot();
        let gpl_active = library.is_gpl_fast_link_active();
        library.shutdown();

        Ok(WarmReport {
            total,
            cache_hits: snap.cache_hits,
            compiled,
            failed,
            elapsed_ms: start.elapsed().as_millis() as u64,
            disk_bytes_loaded: snap.disk_bytes_loaded,
            disk_bytes_written: snap.disk_bytes_written,
            gpl_fast_link_active: gpl_active,
            entries_from_journal,
        })
    }
}

fn resolve_safe_spirv_path(base: &Path, rel: &str) -> Result<PathBuf, BridgeError> {
    if rel.is_empty() {
        return Err(BridgeError::InvalidArgument(
            "spirv_path must not be empty".into(),
        ));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(BridgeError::InvalidArgument(format!(
            "spirv_path `{rel}` must be relative"
        )));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(BridgeError::InvalidArgument(format!(
                    "spirv_path `{rel}` escapes shader index root"
                )));
            }
        }
    }
    let canon_base =
        fs::canonicalize(base).map_err(|e| BridgeError::io(base.display().to_string(), &e))?;
    let joined = base.join(rel_path);
    let canon_target =
        fs::canonicalize(&joined).map_err(|e| BridgeError::io(joined.display().to_string(), &e))?;
    if !canon_target.starts_with(&canon_base) {
        return Err(BridgeError::InvalidArgument(format!(
            "spirv_path `{rel}` resolves outside shader index root"
        )));
    }
    Ok(canon_target)
}

fn load_offline_index_once(
    spirv_dir: &Path,
    compat: ManifestCompatibility,
) -> Result<(OfflineSpirvProvider, OfflineShaderIndex, FxHashMap<String, String>), BridgeError> {
    let index_path = spirv_dir.join("index.json");
    let index_text = fs::read_to_string(&index_path)
        .map_err(|e| BridgeError::io(index_path.display().to_string(), &e))?;
    let index: OfflineShaderIndex = serde_json::from_str(&index_text)?;
    if index.manifest_version != CURRENT_MANIFEST_VERSION {
        return Err(BridgeError::InvalidArgument(format!(
            "unsupported offline index manifest_version {} (expected {CURRENT_MANIFEST_VERSION})",
            index.manifest_version
        )));
    }

    let provider = OfflineSpirvProvider::in_memory(compat);
    let mut sha_to_id: FxHashMap<String, String> = FxHashMap::default();
    for (id, meta) in &index.entries {
        sha_to_id.insert(meta.src_sha256.clone(), id.clone());
        sha_to_id.insert(id.clone(), id.clone());

        let Some(rel) = meta.spirv_path.as_deref() else {
            tracing::warn!(shader_id = %id, "index entry missing spirv_path");
            continue;
        };
        let safe_path = match resolve_safe_spirv_path(spirv_dir, rel) {
            Ok(p) => p,
            Err(err) => {
                tracing::warn!(shader_id = %id, error = %err, "rejecting unsafe spirv_path");
                continue;
            }
        };
        let bytes = match fs::read(&safe_path) {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!(shader_id = %id, error = %err, "failed reading offline SPIR-V");
                continue;
            }
        };
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            tracing::warn!(
                shader_id = %id,
                byte_len = bytes.len(),
                "invalid SPIR-V byte length"
            );
            continue;
        }
        let blake3_hex = blake3::hash(&bytes).to_hex().to_string();
        sha_to_id.insert(blake3_hex, id.clone());

        let mut words = Vec::with_capacity(bytes.len() / 4);
        let (chunks, _) = bytes.as_chunks::<4>();
        for chunk in chunks {
            words.push(u32::from_le_bytes(*chunk));
        }
        provider.register_memory(id.clone(), meta.clone(), words);
    }

    Ok((provider, index, sha_to_id))
}

fn load_journal_file(path: &Path) -> Vec<JournalEntry> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<JournalEntry>(trimmed) {
            Ok(entry) if entry.schema_version == JOURNAL_SCHEMA_VERSION => out.push(entry),
            Ok(entry) => {
                tracing::warn!(
                    schema = entry.schema_version,
                    path = %path.display(),
                    "skipping journal entry with unsupported schema version"
                );
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    path = %path.display(),
                    "skipping malformed journal line"
                );
            }
        }
    }
    out
}

fn discover_warm_targets(
    spirv_dir: &Path,
    index: &OfflineShaderIndex,
    sha_to_id: &FxHashMap<String, String>,
    library: &PipelineLibrary,
) -> Result<(Vec<WarmTarget>, usize), BridgeError> {
    let mut targets = Vec::new();
    let mut seen_keys: FxHashSet<String> = FxHashSet::default();
    let mut from_journal = 0usize;

    // 1. Load optional synthetic `pipelines.json` manifest in `spirv_dir`.
    let manifest_path = spirv_dir.join("pipelines.json");
    if manifest_path.is_file() {
        let text = fs::read_to_string(&manifest_path)
            .map_err(|e| BridgeError::io(manifest_path.display().to_string(), &e))?;
        let manifest: AotPipelineManifest = serde_json::from_str(&text)?;
        for entry in manifest.pipelines {
            push_manifest_entry(&entry, &mut seen_keys, &mut targets)?;
        }
    }

    // 2. Load `known_pipelines.journal` entries from the active cache store namespace and any
    //    optional `spirv_dir/known_pipelines.journal`.
    let mut journal_entries = Vec::new();
    if let Some(store) = library.cache_store()
        && let Ok(entries) = store.load_journal()
    {
        journal_entries.extend(entries);
    }
    let spirv_journal = spirv_dir.join("known_pipelines.journal");
    if spirv_journal.is_file() {
        journal_entries.extend(load_journal_file(&spirv_journal));
    }

    for j in journal_entries {
        let resolved_ids: Vec<String> = j
            .shader_ids
            .iter()
            .filter_map(|sid| sha_to_id.get(sid).cloned())
            .collect();
        if resolved_ids.is_empty() {
            continue;
        }
        let entry = AotManifestEntry {
            kind: j.kind,
            shader_ids: resolved_ids,
            color_format_vk: None,
        };
        let before = targets.len();
        push_manifest_entry(&entry, &mut seen_keys, &mut targets)?;
        if targets.len() > before {
            from_journal += 1;
        }
    }

    // 3. Fallback: if no explicit manifest/journal entries were found, warm all Compute shaders
    //    and any Vertex + Fragment pair discovered in `index.json`.
    if targets.is_empty() {
        let mut compute_ids: Vec<String> = Vec::new();
        let mut vertex_ids: Vec<String> = Vec::new();
        let mut fragment_ids: Vec<String> = Vec::new();
        for (id, meta) in &index.entries {
            match meta.stage {
                ShaderStageKind::Compute => compute_ids.push(id.clone()),
                ShaderStageKind::Vertex => vertex_ids.push(id.clone()),
                ShaderStageKind::Fragment => fragment_ids.push(id.clone()),
                _ => {}
            }
        }
        compute_ids.sort();
        vertex_ids.sort();
        fragment_ids.sort();

        for cid in compute_ids {
            if seen_keys.insert(format!("compute:{cid}")) {
                targets.push(WarmTarget::Compute { shader_id: cid });
            }
        }
        if let Some(vs_id) = vertex_ids.first().cloned() {
            let fs_id = fragment_ids.first().cloned();
            let dedup = format!("graphics:{vs_id}:{}", fs_id.as_deref().unwrap_or("none"));
            if seen_keys.insert(dedup) {
                targets.push(WarmTarget::Graphics {
                    vs_id,
                    fs_id,
                    color_format: vk::Format::R8G8B8A8_UNORM,
                });
            }
        }
    }

    Ok((targets, from_journal))
}

/// Validates an optional raw Vulkan format code from `pipelines.json` against safe uncompressed
/// color attachment formats, preventing `VK_FORMAT_UNDEFINED`, negative values, or depth/stencil
/// formats from being passed into `vkCreateGraphicsPipelines`.
fn validate_color_format(raw: i32) -> Result<vk::Format, BridgeError> {
    let fmt = vk::Format::from_raw(raw);
    let supported = matches!(
        fmt,
        vk::Format::R8_UNORM
            | vk::Format::R8_SNORM
            | vk::Format::R8_UINT
            | vk::Format::R8_SINT
            | vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8_UINT
            | vk::Format::R8G8_SINT
            | vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SNORM
            | vk::Format::R8G8B8A8_UINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::R16_UNORM
            | vk::Format::R16_SNORM
            | vk::Format::R16_UINT
            | vk::Format::R16_SINT
            | vk::Format::R16_SFLOAT
            | vk::Format::R16G16_UNORM
            | vk::Format::R16G16_SNORM
            | vk::Format::R16G16_UINT
            | vk::Format::R16G16_SINT
            | vk::Format::R16G16_SFLOAT
            | vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16A16_UINT
            | vk::Format::R16G16B16A16_SINT
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::R32_UINT
            | vk::Format::R32_SINT
            | vk::Format::R32_SFLOAT
            | vk::Format::R32G32_UINT
            | vk::Format::R32G32_SINT
            | vk::Format::R32G32_SFLOAT
            | vk::Format::R32G32B32A32_UINT
            | vk::Format::R32G32B32A32_SINT
            | vk::Format::R32G32B32A32_SFLOAT
    );
    if supported {
        Ok(fmt)
    } else {
        Err(BridgeError::InvalidArgument(format!(
            "unsupported or non-color color_format_vk value {raw} ({fmt:?})"
        )))
    }
}

fn push_manifest_entry(
    entry: &AotManifestEntry,
    seen_keys: &mut FxHashSet<String>,
    targets: &mut Vec<WarmTarget>,
) -> Result<(), BridgeError> {
    match entry.kind.as_str() {
        "compute" => {
            if let Some(cs_id) = entry.shader_ids.first()
                && seen_keys.insert(format!("compute:{cs_id}"))
            {
                targets.push(WarmTarget::Compute {
                    shader_id: cs_id.clone(),
                });
            }
        }
        "graphics" => {
            if let Some(vs_id) = entry.shader_ids.first() {
                let fs_id = entry.shader_ids.get(1).cloned();
                let fmt = match entry.color_format_vk {
                    Some(raw) => validate_color_format(raw)?,
                    None => vk::Format::R8G8B8A8_UNORM,
                };
                let dedup = format!(
                    "graphics:{vs_id}:{}:{}",
                    fs_id.as_deref().unwrap_or("none"),
                    fmt.as_raw()
                );
                if seen_keys.insert(dedup) {
                    targets.push(WarmTarget::Graphics {
                        vs_id: vs_id.clone(),
                        fs_id,
                        color_format: fmt,
                    });
                }
            }
        }
        _ => {}
    }
    Ok(())
}

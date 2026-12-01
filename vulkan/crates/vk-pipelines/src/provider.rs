//! Versioned [`ShaderArtifactManifest`], [`OfflineSpirvProvider`], and
//! [`OnlineRustSpirvProvider`] with [`ValidatedDigestTable`] safety gate and in-process
//! `vk-spv-emit` verification + automatic offline fallback.
//!
//! Zero vendor names or PCI IDs appear here: [`target_caps_from_device`] derives
//! `vk_spv_ir::TargetCaps` strictly from probed `vk_backend::DeviceCapabilities`.

use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use ash::vk;
use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use vk_backend::DeviceCapabilities;
use vk_rdna_decode::{
    DecodeOptions, Mcpu, ProgramHeader, ShaderStage as DecodeStage, WaveSize as DecodeWaveSize,
    decode_reachable, parse_programs, strip_native_rdna2_prologue, unpatch_int_mrt_exports,
};
use vk_shader_compiler::{
    CompiledShader, StageLinkMap, compile_bytes, compile_program_with_header_and_link_map,
    compile_program_with_link_map,
};
use vk_spv_emit::verify_spirv_words;
use vk_spv_ir::{
    PushConstantTier, ShaderStage, SpecKeyDigest, SpecializationKey, StageSubgroupGuarantee,
    TargetCaps, WaveSize,
};

use crate::cache::encode_hex;
use crate::error::PipelineError;

pub use crate::manifest::{
    CURRENT_MANIFEST_VERSION, ManifestCompatibility, ShaderArtifactManifest, ShaderStageKind,
    WaveMode,
};

/// Provenance of a resolved [`ShaderArtifact`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderOrigin {
    OfflineProvider,
    OnlineRustCompiler,
    OnlineFallbackToOffline,
}

/// Verified SPIR-V shader artifact ready for Vulkan shader module creation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShaderArtifact {
    pub spirv: Vec<u32>,
    pub spirv_blake3: [u8; 32],
    pub spec_digest: SpecKeyDigest,
    pub manifest: ShaderArtifactManifest,
    pub origin: ShaderOrigin,
}

/// Request passed to a [`ShaderProvider`].
#[derive(Clone, Debug)]
pub struct ShaderRequest {
    /// Lookup key (typically source SHA-256 or logical shader ID).
    pub shader_id: String,
    /// Optional raw RDNA2 machine code or DXBC/FSSM/FSPX container bytes for online compilation.
    pub raw_rdna_bytes: Option<Vec<u8>>,
    /// Target specialization key.
    pub spec_key: SpecializationKey,
}

/// Trait abstracting offline `.spv` + manifest loading and online Rust RDNA2 -> SPIR-V compilation.
pub trait ShaderProvider: Send + Sync {
    /// Resolves a verified SPIR-V artifact for `req`.
    fn resolve(&self, req: &ShaderRequest) -> Result<ShaderArtifact, PipelineError>;
}

/// On-disk `index.json` envelope consumed by [`OfflineSpirvProvider`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OfflineShaderIndex {
    pub manifest_version: u32,
    pub entries: FxHashMap<String, ShaderArtifactManifest>,
}

/// Loads pre-translated `.spv` binaries and versioned [`ShaderArtifactManifest`]s from disk
/// and/or in-memory registrations.
pub struct OfflineSpirvProvider {
    base_dir: Option<PathBuf>,
    compat: ManifestCompatibility,
    disk_index: RwLock<FxHashMap<String, ShaderArtifactManifest>>,
    memory_entries: RwLock<FxHashMap<String, (ShaderArtifactManifest, Vec<u32>)>>,
}

impl OfflineSpirvProvider {
    /// Creates an in-memory-only [`OfflineSpirvProvider`].
    pub fn in_memory(compat: ManifestCompatibility) -> Self {
        Self {
            base_dir: None,
            compat,
            disk_index: RwLock::new(FxHashMap::default()),
            memory_entries: RwLock::new(FxHashMap::default()),
        }
    }

    /// Loads an offline shader directory containing `index.json` and `.spv` binaries.
    pub fn from_dir(
        dir: impl AsRef<Path>,
        compat: ManifestCompatibility,
    ) -> Result<Self, PipelineError> {
        let base_dir = dir.as_ref().to_path_buf();
        let index_path = base_dir.join("index.json");
        let text = fs::read_to_string(&index_path)
            .map_err(|e| PipelineError::cache_io(index_path.display().to_string(), &e))?;
        let index: OfflineShaderIndex = serde_json::from_str(&text).map_err(|e| {
            PipelineError::ManifestInvalid(format!(
                "failed parsing {}: {e}",
                index_path.display()
            ))
        })?;
        if index.manifest_version != CURRENT_MANIFEST_VERSION {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("index manifest_version={CURRENT_MANIFEST_VERSION}"),
                actual: format!("index manifest_version={}", index.manifest_version),
            });
        }
        Ok(Self {
            base_dir: Some(base_dir),
            compat,
            disk_index: RwLock::new(index.entries),
            memory_entries: RwLock::new(FxHashMap::default()),
        })
    }

    /// Registers an in-memory shader artifact (useful for embedded shaders or unit tests).
    pub fn register_memory(
        &self,
        shader_id: impl Into<String>,
        manifest: ShaderArtifactManifest,
        spirv: Vec<u32>,
    ) {
        self.memory_entries
            .write()
            .insert(shader_id.into(), (manifest, spirv));
    }

    /// Validates `rel` is a safe relative path staying strictly inside `base` (no `..`,
    /// absolute paths, root prefixes, or symlink escapes).
    fn resolve_safe_spirv_path(base: &Path, rel: &str) -> Result<PathBuf, PipelineError> {
        if rel.is_empty() {
            return Err(PipelineError::ManifestInvalid(
                "spirv_path must not be empty".into(),
            ));
        }
        let rel_path = Path::new(rel);
        if rel_path.is_absolute() {
            return Err(PipelineError::ManifestInvalid(format!(
                "spirv_path `{rel}` must be relative"
            )));
        }
        for comp in rel_path.components() {
            match comp {
                Component::Normal(_) | Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(PipelineError::ManifestInvalid(format!(
                        "spirv_path `{rel}` escapes shader index root"
                    )));
                }
            }
        }
        let canon_base = fs::canonicalize(base)
            .map_err(|e| PipelineError::cache_io(base.display().to_string(), &e))?;
        let joined = base.join(rel_path);
        let canon_target = fs::canonicalize(&joined).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                PipelineError::cache_io(joined.display().to_string(), &e)
            } else {
                PipelineError::ManifestInvalid(format!(
                    "spirv_path `{rel}` cannot be resolved safely: {e}"
                ))
            }
        })?;
        if !canon_target.starts_with(&canon_base) {
            return Err(PipelineError::ManifestInvalid(format!(
                "spirv_path `{rel}` resolves outside shader index root"
            )));
        }
        Ok(canon_target)
    }

    /// Reads and validates a `.spv` file into aligned `Vec<u32>` words.
    fn load_spv_words(path: &Path) -> Result<Vec<u32>, PipelineError> {
        let bytes = fs::read(path)
            .map_err(|e| PipelineError::cache_io(path.display().to_string(), &e))?;
        if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
            return Err(PipelineError::ShaderVerify(format!(
                "SPIR-V file `{}` has invalid byte length {}",
                path.display(),
                bytes.len()
            )));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        let (chunks, _) = bytes.as_chunks::<4>();
        for chunk in chunks {
            words.push(u32::from_le_bytes(*chunk));
        }
        Ok(words)
    }
}

impl ShaderProvider for OfflineSpirvProvider {
    fn resolve(&self, req: &ShaderRequest) -> Result<ShaderArtifact, PipelineError> {
        let expected_stage = ShaderStageKind::from(req.spec_key.stage);

        // 1. Check in-memory registrations first.
        if let Some((manifest, spirv)) = self.memory_entries.read().get(&req.shader_id).cloned() {
            manifest.validate_compatibility(&self.compat)?;
            if manifest.stage != expected_stage {
                return Err(PipelineError::ManifestIncompatible {
                    expected: format!("stage={expected_stage:?}"),
                    actual: format!("stage={:?}", manifest.stage),
                });
            }
            if manifest.stage_link_hash != req.spec_key.stage_link_hash {
                return Err(PipelineError::ManifestIncompatible {
                    expected: format!("stage_link_hash={:#018x}", req.spec_key.stage_link_hash),
                    actual: format!("stage_link_hash={:#018x}", manifest.stage_link_hash),
                });
            }
            verify_spirv_words(&spirv)
                .map_err(|e| PipelineError::ShaderVerify(e.to_string()))?;
            let spirv_blake3 = hash_spirv_words(&spirv);
            return Ok(ShaderArtifact {
                spirv,
                spirv_blake3,
                spec_digest: req.spec_key.digest(),
                manifest,
                origin: ShaderOrigin::OfflineProvider,
            });
        }

        // 2. Look up in disk index.
        let manifest = self
            .disk_index
            .read()
            .get(&req.shader_id)
            .cloned()
            .ok_or_else(|| PipelineError::ShaderNotFound(req.shader_id.clone()))?;
        manifest.validate_compatibility(&self.compat)?;
        if manifest.stage != expected_stage {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("stage={expected_stage:?}"),
                actual: format!("stage={:?}", manifest.stage),
            });
        }
        if manifest.stage_link_hash != req.spec_key.stage_link_hash {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("stage_link_hash={:#018x}", req.spec_key.stage_link_hash),
                actual: format!("stage_link_hash={:#018x}", manifest.stage_link_hash),
            });
        }

        let rel = manifest.spirv_path.as_deref().ok_or_else(|| {
            PipelineError::ManifestInvalid(format!(
                "manifest for `{}` missing spirv_path",
                req.shader_id
            ))
        })?;
        let base = self.base_dir.as_deref().ok_or_else(|| {
            PipelineError::ShaderNotFound(format!(
                "no disk base directory configured for `{}`",
                req.shader_id
            ))
        })?;
        let safe_path = Self::resolve_safe_spirv_path(base, rel)?;
        let spirv = Self::load_spv_words(&safe_path)?;
        verify_spirv_words(&spirv).map_err(|e| PipelineError::ShaderVerify(e.to_string()))?;
        let spirv_blake3 = hash_spirv_words(&spirv);

        Ok(ShaderArtifact {
            spirv,
            spirv_blake3,
            spec_digest: req.spec_key.digest(),
            manifest,
            origin: ShaderOrigin::OfflineProvider,
        })
    }
}

/// Gate policy controlling which shaders [`OnlineRustSpirvProvider`] may compile online.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DigestGatePolicy {
    /// Allow online compilation for every shader (bring-up / full Stage D).
    #[default]
    AllowAll,
    /// Only compile shaders whose source digest is present in [`ValidatedDigestTable`];
    /// unvalidated shaders delegate cleanly to the offline fallback provider.
    RequireValidated,
}

/// Safety gate table recording source shader digests validated against semantic/oracle suites.
#[derive(Clone, Debug)]
pub struct ValidatedDigestTable {
    policy: DigestGatePolicy,
    approved: FxHashSet<[u8; 32]>,
}

impl ValidatedDigestTable {
    /// Creates a table permitting all shaders.
    pub fn allow_all() -> Self {
        Self {
            policy: DigestGatePolicy::AllowAll,
            approved: FxHashSet::default(),
        }
    }

    /// Creates a strict table permitting online compilation only for explicitly approved digests.
    pub fn require_validated(digests: impl IntoIterator<Item = [u8; 32]>) -> Self {
        Self {
            policy: DigestGatePolicy::RequireValidated,
            approved: digests.into_iter().collect(),
        }
    }

    /// Marks `digest` as validated for online Rust compilation.
    pub fn insert(&mut self, digest: [u8; 32]) {
        self.approved.insert(digest);
    }

    /// Returns `true` if `digest` is allowed to compile through `vk-shader-compiler`.
    #[inline]
    pub fn is_allowed(&self, digest: &[u8; 32]) -> bool {
        match self.policy {
            DigestGatePolicy::AllowAll => true,
            DigestGatePolicy::RequireValidated => self.approved.contains(digest),
        }
    }
}

type VerifierHook = Arc<dyn Fn(&[u32]) -> Result<(), String> + Send + Sync>;

/// Stage C/D online binary-to-binary RDNA2 -> SPIR-V 1.5 shader provider backed by
/// `vk-shader-compiler`, gated by [`ValidatedDigestTable`], verified in-process via
/// `vk_spv_emit::verify_spirv_words`, with automatic fallback to [`OfflineSpirvProvider`].
pub struct OnlineRustSpirvProvider {
    target_caps: TargetCaps,
    digest_table: RwLock<ValidatedDigestTable>,
    fallback: Option<Arc<OfflineSpirvProvider>>,
    cache: RwLock<FxHashMap<([u8; 32], SpecKeyDigest), ShaderArtifact>>,
    extra_verifier: Option<VerifierHook>,
}

impl OnlineRustSpirvProvider {
    /// Creates a new online Rust shader provider.
    pub fn new(
        target_caps: TargetCaps,
        digest_table: ValidatedDigestTable,
        fallback: Option<Arc<OfflineSpirvProvider>>,
    ) -> Result<Self, PipelineError> {
        target_caps
            .validate()
            .map_err(|e| PipelineError::UnsupportedCapability(e.to_string()))?;
        Ok(Self {
            target_caps,
            digest_table: RwLock::new(digest_table),
            fallback,
            cache: RwLock::new(FxHashMap::default()),
            extra_verifier: None,
        })
    }

    /// Attaches an optional extra verifier callback invoked after `vk_spv_emit::verify_spirv_words`
    /// (enables deterministic testing of verifier-error -> offline fallback).
    pub fn with_extra_verifier<F>(mut self, f: F) -> Self
    where
        F: Fn(&[u32]) -> Result<(), String> + Send + Sync + 'static,
    {
        self.extra_verifier = Some(Arc::new(f));
        self
    }

    /// Returns the probed [`TargetCaps`] used for online compilation.
    #[inline]
    pub const fn target_caps(&self) -> &TargetCaps {
        &self.target_caps
    }

    /// Approves an additional source digest in the [`ValidatedDigestTable`].
    pub fn approve_digest(&self, digest: [u8; 32]) {
        self.digest_table.write().insert(digest);
    }

    fn try_fallback(
        &self,
        req: &ShaderRequest,
        reason: PipelineError,
    ) -> Result<ShaderArtifact, PipelineError> {
        if let Some(offline) = &self.fallback {
            tracing::warn!(
                shader_id = %req.shader_id,
                error = %reason,
                "falling back to OfflineSpirvProvider"
            );
            let mut art = offline.resolve(req)?;
            art.origin = ShaderOrigin::OnlineFallbackToOffline;
            Ok(art)
        } else {
            Err(reason)
        }
    }
    /// Compiles and verifies `req` with an optional pre-parsed [`vk_rdna_decode::ProgramHeader`]
    /// (used for Xbox slot-67 split FSPX `(kind0, kind6)` compute shaders and slot-57 native
    /// vertex shaders whose input signature comes from State Blob B).
    pub fn resolve_with_header(
        &self,
        req: &ShaderRequest,
        header: Option<&ProgramHeader<'_>>,
    ) -> Result<ShaderArtifact, PipelineError> {
        self.resolve_with_header_and_link_map(req, header, None)
    }

    /// Compiles and verifies `req` with an optional pre-parsed [`ProgramHeader`] and an optional
    /// cross-stage [`StageLinkMap`] (used to match producer `VS`/`MS`/`GS` `EXP PARAM` locations
    /// to consumer `PS` `V_INTRP` `attr` locations).
    ///
    /// Both `header` and `link_map` are deterministically folded into the in-memory cache key so
    /// two graphics PSOs sharing identical shader bytecode with distinct stage interfaces never
    /// alias in the shader cache.
    pub fn resolve_with_header_and_link_map(
        &self,
        req: &ShaderRequest,
        header: Option<&ProgramHeader<'_>>,
        link_map: Option<&StageLinkMap>,
    ) -> Result<ShaderArtifact, PipelineError> {
        let mut effective_key = req.spec_key.clone();
        if let Some(lm) = link_map {
            effective_key.stage_link_hash = stage_link_map_hash(lm);
        }
        let fallback_req = || ShaderRequest {
            shader_id: req.shader_id.clone(),
            raw_rdna_bytes: None,
            spec_key: effective_key.clone(),
        };

        let Some(raw_bytes) = req.raw_rdna_bytes.as_deref() else {
            return self.try_fallback(
                &fallback_req(),
                PipelineError::ShaderNotFound(format!(
                    "no raw RDNA2 bytes supplied for online compilation of `{}`",
                    req.shader_id
                )),
            );
        };

        let src_digest = *blake3::hash(raw_bytes).as_bytes();
        let cache_digest = if header.is_some() || link_map.is_some() {
            let mut h = blake3::Hasher::new();
            h.update(&src_digest);
            if let Some(hdr) = header {
                h.update(&[
                    1u8,
                    hdr.stage as u8,
                    hdr.wave_size.lanes(),
                    hdr.user_sgprs,
                    u8::from(hdr.inline_vb_table_abi),
                    u8::from(hdr.spi_ps_input_addr.is_some()),
                ]);
                if let Some(spi_addr) = hdr.spi_ps_input_addr {
                    h.update(&spi_addr.to_le_bytes());
                }
                h.update(&hdr.lds_bytes.to_le_bytes());
                for t in hdr.num_threads {
                    h.update(&t.to_le_bytes());
                }
                for el in &hdr.isg1 {
                    h.update(&el.register.to_le_bytes());
                    let ct_tag: u8 = match el.component_type {
                        vk_rdna_decode::ComponentType::Uint => 1,
                        vk_rdna_decode::ComponentType::Sint => 2,
                        vk_rdna_decode::ComponentType::Float => 3,
                        vk_rdna_decode::ComponentType::Unknown(_) => 0,
                    };
                    h.update(&[ct_tag, el.mask]);
                }
            } else {
                h.update(&[0u8]);
            }
            if let Some(lm) = link_map {
                hash_stage_link_map_into(&mut h, lm);
            }
            *h.finalize().as_bytes()
        } else {
            src_digest
        };
        let spec_digest = effective_key.digest();
        if let Some(hit) = self.cache.read().get(&(cache_digest, spec_digest)).cloned() {
            return Ok(hit);
        }

        if !self.digest_table.read().is_allowed(&src_digest) {
            return self.try_fallback(
                &fallback_req(),
                PipelineError::ShaderCompile(format!(
                    "shader `{}` digest not present in ValidatedDigestTable",
                    req.shader_id
                )),
            );
        }

        let compile_res = if let Some(lm) = link_map {
            compile_bytes_with_link_map(raw_bytes, &self.target_caps, header, &effective_key, lm)
        } else {
            compile_bytes(raw_bytes, &self.target_caps, header, Some(&effective_key))
                .map_err(|e| PipelineError::ShaderCompile(e.to_string()))
        };
        let compiled = match compile_res {
            Ok(c) => c,
            Err(err) => return self.try_fallback(&fallback_req(), err),
        };

        if let Err(err) = verify_spirv_words(&compiled.spirv) {
            return self.try_fallback(&fallback_req(), PipelineError::ShaderVerify(err.to_string()));
        }
        if let Some(extra) = &self.extra_verifier
            && let Err(msg) = extra(&compiled.spirv)
        {
            return self.try_fallback(&fallback_req(), PipelineError::ShaderVerify(msg));
        }

        let (exports_depth_or_stencil, uses_post_depth_coverage, early_fragment_tests) =
            scan_fragment_exec_modes(&compiled.spirv);
        let pc_tail_ubo = effective_key.pc_tier == PushConstantTier::TailUbo128;
        let manifest = ShaderArtifactManifest {
            manifest_version: CURRENT_MANIFEST_VERSION,
            src_sha256: encode_hex(&src_digest),
            fssm_sha256: None,
            translator_rev: "vk-shader-compiler-rust".to_owned(),
            shader_abi_version: effective_key.compiler_abi_version,
            stage: ShaderStageKind::from(compiled.manifest.stage),
            root_window: None,
            push_constant_bytes: effective_key.pc_tier.push_constant_bytes(),
            pc_tail_ubo,
            mesh_compute: effective_key.mesh_compute,
            bary_fallback: effective_key.bary_fallback,
            wave_mode: WaveMode::from_spec_key(&effective_key),
            int64_addresses: !compiled.manifest.addr64_lowered,
            writes_buffer: compiled.manifest.writes_buffer,
            integer_dot_fallback: effective_key.integer_dot_fallback,
            f16_interp_fallback: effective_key.f16_interp_fallback,
            texel_offset_fallback: effective_key.texel_offset_fallback,
            address_guard: effective_key.address_guard,
            descriptor_hash: format!("{:?}", effective_key.descriptor_hash),
            descriptor_table: format!("{:?}", effective_key.descriptor_table),
            required_set0_bindings: Vec::new(),
            required_features: Vec::new(),
            stage_link_hash: effective_key.stage_link_hash,
            exports_depth_or_stencil,
            uses_post_depth_coverage,
            early_fragment_tests,
            literal_samplers: compiled.manifest.literal_samplers,
            spirv_path: None,
        };

        let artifact = ShaderArtifact {
            spirv: compiled.spirv,
            spirv_blake3: compiled.spirv_blake3,
            spec_digest: compiled.spec_digest,
            manifest,
            origin: ShaderOrigin::OnlineRustCompiler,
        };
        self.cache
            .write()
            .insert((cache_digest, spec_digest), artifact.clone());
        Ok(artifact)
    }
}

impl ShaderProvider for OnlineRustSpirvProvider {
    fn resolve(&self, req: &ShaderRequest) -> Result<ShaderArtifact, PipelineError> {
        self.resolve_with_header(req, None)
    }
}

/// Derives `vk_spv_ir::TargetCaps` strictly from probed `vk_backend::DeviceCapabilities`
/// with zero vendor checks.
pub fn target_caps_from_device(caps: &DeviceCapabilities) -> TargetCaps {
    let subgroup_for = |stage_bit: vk::ShaderStageFlags| -> StageSubgroupGuarantee {
        let base = caps.subgroup_size.max(4).next_power_of_two();
        if caps.subgroup_size_control && caps.required_subgroup_size_stages.contains(stage_bit) {
            let exact = if caps.min_subgroup_size <= 64 && caps.max_subgroup_size >= 64 {
                64
            } else if caps.min_subgroup_size <= 32 && caps.max_subgroup_size >= 32 {
                32
            } else {
                base
            };
            StageSubgroupGuarantee::Exact(exact)
        } else {
            StageSubgroupGuarantee::DefaultFixed(base)
        }
    };

    TargetCaps {
        max_push_constants_size: caps.max_push_constants_size.max(128),
        max_shared_memory_size: 32_768,
        subgroup_vertex: subgroup_for(vk::ShaderStageFlags::VERTEX),
        subgroup_fragment: subgroup_for(vk::ShaderStageFlags::FRAGMENT),
        subgroup_compute: subgroup_for(vk::ShaderStageFlags::COMPUTE),
        subgroup_geometry: subgroup_for(vk::ShaderStageFlags::GEOMETRY),
        subgroup_mesh: subgroup_for(vk::ShaderStageFlags::MESH_EXT),
        ftz32: caps.denorm_flush_to_zero_f32,
        preserve_sz_inf_nan_32: false,
        denorm_preserve_16: false,
        mesh_shader: caps.mesh_shader,
        fragment_barycentric: caps.barycentric,
        per_vertex_khr: caps.barycentric,
        integer_dot_product: caps.shader_integer_dot_product,
        maintenance8_texel_offset: false,
        shader_int64: caps.shader_int64,
        shader_image_atomic_int64: caps.shader_image_atomic_int64 && caps.shader_int64,
        shader_fma_khr: false,
        shader_clock_khr: false,
        vulkan_memory_model: caps.vulkan_memory_model,
        vulkan_memory_model_device_scope: caps.vulkan_memory_model
            && caps.vulkan_memory_model_device_scope,
        nonwritable_smem: true,
    }
}

/// Scans emitted SPIR-V execution modes for `(exports_depth_or_stencil, uses_post_depth_coverage,
/// early_fragment_tests)`.
fn scan_fragment_exec_modes(words: &[u32]) -> (bool, bool, bool) {
    use vk_spv_emit::constants::{exec_mode, op};
    const EXEC_MODE_POST_DEPTH_COVERAGE: u32 = 4446;
    const EXEC_MODE_STENCIL_REF_REPLACING: u32 = 5027;

    let (mut exports_ds, mut post_depth, mut early_depth) = (false, false, false);
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            break;
        }
        let opc = (words[pos] & 0xFFFF) as u16;
        if opc == op::EXECUTION_MODE && wc >= 3 {
            match words[pos + 2] {
                exec_mode::DEPTH_REPLACING | EXEC_MODE_STENCIL_REF_REPLACING => exports_ds = true,
                EXEC_MODE_POST_DEPTH_COVERAGE => post_depth = true,
                exec_mode::EARLY_FRAGMENT_TESTS => early_depth = true,
                _ => {}
            }
        } else if opc == op::FUNCTION {
            break;
        }
        pos += wc;
    }
    (exports_ds, post_depth, early_depth)
}

/// Computes the deterministic BLAKE3-256 hash of a SPIR-V word stream.
pub fn hash_spirv_words(words: &[u32]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for &w in words {
        h.update(&w.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// Returns `true` when `link_map` remaps any producer `param` or fragment `attr` away from
/// identity or carries non-default interpolation/packing metadata (`flat`, `per_primitive`,
/// `fp16`, `pack2`, `f16_half_locs`, or `bary_fallback_loc`).
pub fn stage_link_map_is_non_trivial(link_map: &StageLinkMap) -> bool {
    if link_map.bary_fallback_loc.is_some() || !link_map.f16_half_locs.is_empty() {
        return true;
    }
    let ps_non_trivial = link_map.ps_attr_to_loc.iter().any(|(&attr, e)| {
        e.location != u32::from(attr) || e.flat || e.per_primitive || e.fp16 || e.pack2
    });
    if ps_non_trivial {
        return true;
    }
    link_map.producer_param_to_loc.iter().any(|(&param, e)| {
        e.location != u32::from(param) || e.flat || e.per_primitive || e.fp16 || e.pack2
    })
}

/// Deterministically hashes every entry of `link_map` into `h`.
pub fn hash_stage_link_map_into(h: &mut blake3::Hasher, link_map: &StageLinkMap) {
    h.update(b"vk-pipelines::StageLinkMap::v1\0");
    match link_map.bary_fallback_loc {
        Some(loc) => {
            h.update(&[1u8]);
            h.update(&loc.to_le_bytes());
        }
        None => {
            h.update(&[0u8]);
        }
    }

    let mut ps_entries: Vec<(u8, u32, u8)> = link_map
        .ps_attr_to_loc
        .iter()
        .map(|(&attr, e)| {
            let flags = u8::from(e.flat)
                | (u8::from(e.per_primitive) << 1)
                | (u8::from(e.fp16) << 2)
                | (u8::from(e.pack2) << 3);
            (attr, e.location, flags)
        })
        .collect();
    ps_entries.sort_unstable();
    h.update(&(ps_entries.len() as u32).to_le_bytes());
    for (attr, loc, flags) in ps_entries {
        h.update(&[attr, flags]);
        h.update(&loc.to_le_bytes());
    }

    let mut prod_entries: Vec<(u8, u32, u8)> = link_map
        .producer_param_to_loc
        .iter()
        .map(|(&param, e)| {
            let flags = u8::from(e.flat)
                | (u8::from(e.per_primitive) << 1)
                | (u8::from(e.fp16) << 2)
                | (u8::from(e.pack2) << 3);
            (param, e.location, flags)
        })
        .collect();
    prod_entries.sort_unstable();
    h.update(&(prod_entries.len() as u32).to_le_bytes());
    for (param, loc, flags) in prod_entries {
        h.update(&[param, flags]);
        h.update(&loc.to_le_bytes());
    }

    let mut f16_entries: Vec<(u8, u8, u32)> = link_map
        .f16_half_locs
        .iter()
        .map(|(&(attr, half), &loc)| (attr, half, loc))
        .collect();
    f16_entries.sort_unstable();
    h.update(&(f16_entries.len() as u32).to_le_bytes());
    for (attr, half, loc) in f16_entries {
        h.update(&[attr, half]);
        h.update(&loc.to_le_bytes());
    }
}

/// Computes a deterministic non-zero 64-bit hash for a non-trivial [`StageLinkMap`] (or `0` for
/// an identity/empty map) suitable for [`SpecializationKey::stage_link_hash`].
pub fn stage_link_map_hash(link_map: &StageLinkMap) -> u64 {
    if !stage_link_map_is_non_trivial(link_map) {
        return 0;
    }
    let mut h = blake3::Hasher::new();
    hash_stage_link_map_into(&mut h, link_map);
    let bytes = h.finalize();
    let v = u64::from_le_bytes([
        bytes.as_bytes()[0],
        bytes.as_bytes()[1],
        bytes.as_bytes()[2],
        bytes.as_bytes()[3],
        bytes.as_bytes()[4],
        bytes.as_bytes()[5],
        bytes.as_bytes()[6],
        bytes.as_bytes()[7],
    ]);
    if v == 0 { 1 } else { v }
}

/// Decodes and compiles raw RDNA2 or DXBC/FSSM/FSPX container bytes with an explicit cross-stage
/// [`StageLinkMap`], mirroring `vk_shader_compiler::compile_bytes` container & raw-code paths.
fn compile_bytes_with_link_map(
    bytes: &[u8],
    caps: &TargetCaps,
    header: Option<&ProgramHeader<'_>>,
    key: &SpecializationKey,
    link_map: &StageLinkMap,
) -> Result<CompiledShader, PipelineError> {
    caps.validate()
        .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;
    key.validate(caps)
        .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;

    let is_container =
        bytes.len() >= 4 && matches!(&bytes[0..4], b"DXBC" | b"FSSM" | b"FSPX");
    if is_container && header.is_none() {
        let progs = parse_programs(bytes)
            .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;
        let target_stage = match key.stage {
            ShaderStage::Vertex => DecodeStage::Vs,
            ShaderStage::Fragment => DecodeStage::Ps,
            ShaderStage::Compute => DecodeStage::Cs,
            ShaderStage::Geometry => DecodeStage::Gs,
            ShaderStage::Mesh => DecodeStage::Ms,
        };
        let hdr = progs
            .iter()
            .find(|h| h.stage == target_stage)
            .or_else(|| progs.first())
            .ok_or_else(|| PipelineError::ShaderCompile("empty shader container".into()))?;
        if !matches!(
            hdr.stage,
            DecodeStage::Vs
                | DecodeStage::Ps
                | DecodeStage::Cs
                | DecodeStage::Gs
                | DecodeStage::Ms
        ) {
            return Err(PipelineError::ShaderCompile(format!(
                "unsupported hardware shader stage {:?}",
                hdr.stage
            )));
        }
        let code_body = strip_native_rdna2_prologue(hdr.code());
        let mut decoded = decode_reachable(
            code_body,
            DecodeOptions {
                wave_size: hdr.wave_size,
                mcpu: Mcpu::Gfx1013,
                allow_partial_vopc_dpp: false,
            },
        )
        .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;
        if hdr.stage == DecodeStage::Ps && !hdr.osg1.is_empty() {
            unpatch_int_mrt_exports(&mut decoded, &hdr.osg1)
                .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;
        }
        return compile_program_with_header_and_link_map(&decoded, hdr, key, link_map.clone())
            .map_err(|e| PipelineError::ShaderCompile(e.to_string()));
    }

    let decode_wave = if let Some(hdr) = header {
        hdr.wave_size
    } else {
        match key.program_wave {
            WaveSize::Wave32 => DecodeWaveSize::Wave32,
            WaveSize::Wave64 => DecodeWaveSize::Wave64,
        }
    };
    let code_body = strip_native_rdna2_prologue(bytes);
    let mut decoded = decode_reachable(
        code_body,
        DecodeOptions {
            wave_size: decode_wave,
            mcpu: Mcpu::Gfx1013,
            allow_partial_vopc_dpp: false,
        },
    )
    .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;
    if let Some(hdr) = header {
        if key.stage == ShaderStage::Fragment && !hdr.osg1.is_empty() {
            unpatch_int_mrt_exports(&mut decoded, &hdr.osg1)
                .map_err(|e| PipelineError::ShaderCompile(e.to_string()))?;
        }
        compile_program_with_header_and_link_map(&decoded, hdr, key, link_map.clone())
            .map_err(|e| PipelineError::ShaderCompile(e.to_string()))
    } else {
        compile_program_with_link_map(&decoded, key, link_map.clone())
            .map_err(|e| PipelineError::ShaderCompile(e.to_string()))
    }
}

//! Versioned [`ShaderArtifactManifest`], compatibility validation, and [`WaveMode`] /
//! [`ShaderStageKind`] metadata types (Plan v5 §3.7).

use ash::vk;
use serde::{Deserialize, Serialize};
use vk_backend::{DeviceCapabilities, PUSH_CONSTANT_BYTES_FULL, PUSH_CONSTANT_BYTES_TAIL_UBO};
use vk_spv_ir::{COMPILER_ABI_VERSION, ShaderStage, SpecializationKey, WaveLoweringMode, WaveSize};

use crate::error::PipelineError;

/// Current schema version for [`ShaderArtifactManifest`].
pub const CURRENT_MANIFEST_VERSION: u32 = 1;

/// Logical wave execution mode recorded in [`ShaderArtifactManifest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WaveMode {
    NativeWave32,
    NativeWave64,
    EmulatedWave64,
}

impl WaveMode {
    /// Derives [`WaveMode`] from a `vk-spv-ir` [`SpecializationKey`].
    pub const fn from_spec_key(key: &SpecializationKey) -> Self {
        match (key.program_wave, key.wave_mode) {
            (WaveSize::Wave32, _) => Self::NativeWave32,
            (WaveSize::Wave64, WaveLoweringMode::Native) => Self::NativeWave64,
            (WaveSize::Wave64, _) => Self::EmulatedWave64,
        }
    }
}

/// Serializable shader stage identifier in [`ShaderArtifactManifest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShaderStageKind {
    Vertex,
    Fragment,
    Compute,
    Geometry,
    Mesh,
}

impl From<ShaderStage> for ShaderStageKind {
    fn from(value: ShaderStage) -> Self {
        match value {
            ShaderStage::Vertex => Self::Vertex,
            ShaderStage::Fragment => Self::Fragment,
            ShaderStage::Compute => Self::Compute,
            ShaderStage::Geometry => Self::Geometry,
            ShaderStage::Mesh => Self::Mesh,
        }
    }
}

impl From<ShaderStageKind> for ShaderStage {
    fn from(value: ShaderStageKind) -> Self {
        match value {
            ShaderStageKind::Vertex => Self::Vertex,
            ShaderStageKind::Fragment => Self::Fragment,
            ShaderStageKind::Compute => Self::Compute,
            ShaderStageKind::Geometry => Self::Geometry,
            ShaderStageKind::Mesh => Self::Mesh,
        }
    }
}

impl ShaderStageKind {
    #[inline]
    pub const fn to_vk_stage(self) -> vk::ShaderStageFlags {
        match self {
            Self::Vertex => vk::ShaderStageFlags::VERTEX,
            Self::Fragment => vk::ShaderStageFlags::FRAGMENT,
            Self::Compute => vk::ShaderStageFlags::COMPUTE,
            Self::Geometry => vk::ShaderStageFlags::GEOMETRY,
            Self::Mesh => vk::ShaderStageFlags::MESH_EXT,
        }
    }
}

/// Complete versioned artifact manifest matching Plan v5 §3.7.
///
/// Stale, older, or incompatible manifests are explicitly rejected by
/// [`ShaderArtifactManifest::validate_compatibility`] rather than silently mismatched.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderArtifactManifest {
    pub manifest_version: u32,
    /// Hex-encoded SHA-256 (or BLAKE3-256) digest of the source shader container/code.
    pub src_sha256: String,
    /// Optional FSSM sidecar digest (`None` for indexes built without sidecars).
    #[serde(default)]
    pub fssm_sha256: Option<String>,
    pub translator_rev: String,
    pub shader_abi_version: u32,
    pub stage: ShaderStageKind,
    #[serde(default)]
    pub root_window: Option<u32>,
    /// Push-constant byte size (`128`, `144`, `152`, or `160`).
    pub push_constant_bytes: u32,
    pub pc_tail_ubo: bool,
    pub mesh_compute: bool,
    pub bary_fallback: bool,
    pub wave_mode: WaveMode,
    /// Default `false` (`lower_addr64` active).
    #[serde(default)]
    pub int64_addresses: bool,
    /// `true` if the shader writes to storage/BDA buffers or images.
    #[serde(default)]
    pub writes_buffer: bool,
    #[serde(default)]
    pub integer_dot_fallback: bool,
    #[serde(default)]
    pub f16_interp_fallback: bool,
    #[serde(default)]
    pub texel_offset_fallback: bool,
    #[serde(default)]
    pub address_guard: bool,
    #[serde(default)]
    pub descriptor_hash: String,
    #[serde(default)]
    pub descriptor_table: String,
    #[serde(default)]
    pub required_set0_bindings: Vec<u32>,
    #[serde(default)]
    pub required_features: Vec<String>,
    #[serde(default)]
    pub stage_link_hash: u64,
    #[serde(default)]
    pub exports_depth_or_stencil: bool,
    #[serde(default)]
    pub uses_post_depth_coverage: bool,
    #[serde(default)]
    pub early_fragment_tests: bool,
    /// Constant-propagated 4-dword GFX10 literal `S#` sampler descriptors built from immediates
    /// inside the shader, ordered to match `SPEC_ID_LITERAL_SAMPLER_BASE + slot`.
    #[serde(default)]
    pub literal_samplers: Vec<[u32; 4]>,
    /// Relative path to the `.spv` binary when stored in an on-disk offline index.
    #[serde(default)]
    pub spirv_path: Option<String>,
}

/// Compatibility expectations enforced when loading an offline [`ShaderArtifactManifest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestCompatibility {
    pub expected_abi_version: u32,
    pub expected_pc_tail_ubo: bool,
    pub max_push_constant_bytes: u32,
    pub allow_int64_addresses: bool,
    pub require_mesh_compute: bool,
    pub require_bary_fallback: bool,
    pub pinned_translator_rev: Option<String>,
}

impl ManifestCompatibility {
    /// Derives strict manifest compatibility requirements from probed [`DeviceCapabilities`]
    /// and the active push-constant layout tier (`pc_tail_ubo`).
    pub fn from_device_caps(caps: &DeviceCapabilities, pc_tail_ubo: bool) -> Self {
        Self {
            expected_abi_version: COMPILER_ABI_VERSION,
            expected_pc_tail_ubo: pc_tail_ubo,
            max_push_constant_bytes: if pc_tail_ubo {
                PUSH_CONSTANT_BYTES_TAIL_UBO
            } else {
                PUSH_CONSTANT_BYTES_FULL
            },
            allow_int64_addresses: caps.shader_int64,
            require_mesh_compute: !caps.mesh_shader,
            require_bary_fallback: !caps.barycentric,
            pinned_translator_rev: None,
        }
    }
}

impl ShaderArtifactManifest {
    /// Validates structural soundness and compatibility against `compat`, rejecting stale,
    /// malformed, or ABI-mismatched artifacts cleanly.
    pub fn validate_compatibility(&self, compat: &ManifestCompatibility) -> Result<(), PipelineError> {
        if self.manifest_version != CURRENT_MANIFEST_VERSION {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("manifest_version={CURRENT_MANIFEST_VERSION}"),
                actual: format!("manifest_version={}", self.manifest_version),
            });
        }
        if self.src_sha256.len() != 64 || !self.src_sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(PipelineError::ManifestInvalid(format!(
                "src_sha256 `{}` must be 64 hex characters",
                self.src_sha256
            )));
        }
        if let Some(fssm) = &self.fssm_sha256
            && (fssm.len() != 64 || !fssm.bytes().all(|b| b.is_ascii_hexdigit()))
        {
            return Err(PipelineError::ManifestInvalid(format!(
                "fssm_sha256 `{fssm}` must be 64 hex characters"
            )));
        }
        if self.translator_rev.trim().is_empty() {
            return Err(PipelineError::ManifestInvalid(
                "translator_rev must not be empty".into(),
            ));
        }
        if self.shader_abi_version != compat.expected_abi_version {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("shader_abi_version={}", compat.expected_abi_version),
                actual: format!("shader_abi_version={}", self.shader_abi_version),
            });
        }
        if self.pc_tail_ubo != compat.expected_pc_tail_ubo {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("pc_tail_ubo={}", compat.expected_pc_tail_ubo),
                actual: format!("pc_tail_ubo={}", self.pc_tail_ubo),
            });
        }
        if self.push_constant_bytes > compat.max_push_constant_bytes
            || !self.push_constant_bytes.is_multiple_of(4)
        {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!(
                    "push_constant_bytes <= {} (4-byte aligned)",
                    compat.max_push_constant_bytes
                ),
                actual: format!("push_constant_bytes={}", self.push_constant_bytes),
            });
        }
        if self.int64_addresses && !compat.allow_int64_addresses {
            return Err(PipelineError::ManifestIncompatible {
                expected: "int64_addresses=false (shaderInt64 unavailable)".into(),
                actual: "int64_addresses=true".into(),
            });
        }
        if self.stage == ShaderStageKind::Mesh && compat.require_mesh_compute && !self.mesh_compute
        {
            return Err(PipelineError::ManifestIncompatible {
                expected: "mesh_compute=true".into(),
                actual: "mesh_compute=false".into(),
            });
        }
        if self.stage == ShaderStageKind::Fragment
            && compat.require_bary_fallback
            && !self.bary_fallback
        {
            return Err(PipelineError::ManifestIncompatible {
                expected: "bary_fallback=true".into(),
                actual: "bary_fallback=false".into(),
            });
        }
        if let Some(pinned) = &compat.pinned_translator_rev
            && &self.translator_rev != pinned
        {
            return Err(PipelineError::ManifestIncompatible {
                expected: format!("translator_rev={pinned}"),
                actual: format!("translator_rev={}", self.translator_rev),
            });
        }
        Ok(())
    }
}

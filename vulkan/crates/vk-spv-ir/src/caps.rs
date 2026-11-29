//! Capability-driven target descriptions, specialization keys, and deterministic digests.
//!
//! Zero vendor names exist in this module: all lowering and specialization decisions are derived
//! strictly from probed Vulkan/subgroup/feature capabilities and stage requirements.
//!
//! Continuous per-PSO numeric parameters (`depth_bias`, `depth_slope`, `depth_clamp`,
//! `hdr_clamp_max`) are represented via fixed `OpSpecConstant` IDs (`SpecId` 0..=3) rather than
//! baked into [`SpecializationKey`], keeping the compiled SPIR-V digest space strictly finite.

use thiserror::Error;

pub use crate::hash::blake3_hash;

/// Error returned when [`TargetCaps`] or [`SpecializationKey`] contains an inconsistent or
/// unsupported capability combination.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum TargetCapsError {
    #[error("invalid subgroup guarantee for {stage}: {detail}")]
    InvalidSubgroupGuarantee {
        stage: &'static str,
        detail: String,
    },

    #[error("inconsistent device capability configuration: {0}")]
    InconsistentCaps(&'static str),

    #[error("specialization key incompatible with target capabilities: {0}")]
    IncompatibleSpecialization(String),
}

/// Current shader compiler ABI version folded into every [`SpecializationKey`] digest.
pub const COMPILER_ABI_VERSION: u32 = 1;

/// `OpSpecConstant` `SpecId` for continuous per-PSO `DepthBias` (`f32`).
pub const SPEC_ID_DEPTH_BIAS: u32 = 0;
/// `OpSpecConstant` `SpecId` for continuous per-PSO `SlopeScaledDepthBias` (`f32`).
pub const SPEC_ID_DEPTH_SLOPE: u32 = 1;
/// `OpSpecConstant` `SpecId` for continuous per-PSO `DepthBiasClamp` (`f32`).
pub const SPEC_ID_DEPTH_CLAMP: u32 = 2;
/// `OpSpecConstant` `SpecId` for continuous per-PSO `hdr_clamp_max` (`f32`).
pub const SPEC_ID_HDR_CLAMP_MAX: u32 = 3;

/// Continuous per-PSO parameters supplied at `vkCreateGraphicsPipelines` via `VkSpecializationInfo`.
///
/// These values are intentionally **not** part of [`SpecializationKey`] so that compiled SPIR-V
/// module digests remain finite across arbitrary draw-time bias/clamp values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PsoSpecParams {
    pub depth_bias: f32,
    pub depth_slope: f32,
    pub depth_clamp: f32,
    pub hdr_clamp_max: f32,
}

impl Default for PsoSpecParams {
    fn default() -> Self {
        Self {
            depth_bias: 0.0,
            depth_slope: 0.0,
            depth_clamp: 0.0,
            hdr_clamp_max: 65504.0,
        }
    }
}

/// Target SPIR-V binary version.
///
/// Canonical output is pinned to [`SpirvVersion::Spv1_5`] (`0x0001_0500`) so fixed device-default
/// `SubgroupSize` holds on drivers without `FRAGMENT`/`MESH` `requiredSubgroupSizeStages`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u32)]
pub enum SpirvVersion {
    #[default]
    Spv1_5 = 0x0001_0500,
    Spv1_6 = 0x0001_0600,
}

impl SpirvVersion {
    /// Returns the raw SPIR-V header version word.
    #[inline]
    pub const fn to_word(self) -> u32 {
        self as u32
    }
}

/// Shader execution stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ShaderStage {
    Vertex = 0,
    Fragment = 1,
    Compute = 2,
    Geometry = 3,
    Mesh = 4,
}

impl ShaderStage {
    /// Returns `true` for compute-like stages with workgroup shared memory (`Compute` or `Mesh`).
    #[inline]
    pub const fn has_workgroup_memory(self) -> bool {
        matches!(self, Self::Compute | Self::Mesh)
    }
}

/// Program logical wave width in lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum WaveSize {
    Wave32 = 32,
    Wave64 = 64,
}

impl WaveSize {
    #[inline]
    pub const fn lanes(self) -> u32 {
        self as u32
    }
}

/// Probed Vulkan subgroup-size guarantee for a single shader stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StageSubgroupGuarantee {
    /// Stage supports pinning `requiredSubgroupSize` to exact width `S`.
    Exact(u32),
    /// Stage cannot pin `requiredSubgroupSize`, but under SPIR-V 1.5 uses fixed device default `S`.
    DefaultFixed(u32),
    /// Stage has varying subgroup size within `[min, max]`.
    Varying { min: u32, max: u32 },
}

impl StageSubgroupGuarantee {
    /// Returns the fixed subgroup size if the stage guarantees a single width.
    #[inline]
    pub const fn fixed_size(self) -> Option<u32> {
        match self {
            Self::Exact(s) | Self::DefaultFixed(s) => Some(s),
            Self::Varying { min, max } if min == max => Some(min),
            Self::Varying { .. } => None,
        }
    }

    /// Validates that subgroup sizes are non-zero powers of two with `min <= max`.
    pub fn validate(self, stage: &'static str) -> Result<(), TargetCapsError> {
        match self {
            Self::Exact(s) | Self::DefaultFixed(s) => {
                if s == 0 || !s.is_power_of_two() {
                    return Err(TargetCapsError::InvalidSubgroupGuarantee {
                        stage,
                        detail: format!("subgroup size {s} must be a non-zero power of two"),
                    });
                }
            }
            Self::Varying { min, max } => {
                if min == 0 || max == 0 || !min.is_power_of_two() || !max.is_power_of_two() {
                    return Err(TargetCapsError::InvalidSubgroupGuarantee {
                        stage,
                        detail: format!(
                            "varying subgroup bounds ({min}, {max}) must be non-zero powers of two"
                        ),
                    });
                }
                if min > max {
                    return Err(TargetCapsError::InvalidSubgroupGuarantee {
                        stage,
                        detail: format!("varying subgroup min {min} > max {max}"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Capability-selected wave lowering strategy (isolated per strategy, zero vendor checks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum WaveLoweringMode {
    /// Physical subgroup size `S == W`: direct `OpGroupNonUniform*` ops, zero `%x_buf`.
    #[default]
    Native = 0,
    /// Physical subgroup size `S > W` (e.g. Wave32 program on 64-wide subgroup): split into halves.
    SplitHalves = 1,
    /// Physical subgroup size `S < W` on Compute/Mesh: workgroup `%x_buf` round emulation.
    EmulatedXbuf = 2,
    /// Physical subgroup size `S < W` on Vertex/Fragment/Geometry: Tier A/B/C partition lowering.
    GraphicsPartition = 3,
}

impl WaveLoweringMode {
    /// Selects the exact wave lowering mode strictly from `(program_wave, stage, guarantee)`.
    #[inline]
    pub const fn select(
        program_wave: WaveSize,
        stage: ShaderStage,
        guarantee: StageSubgroupGuarantee,
    ) -> Self {
        let w = program_wave.lanes();
        match guarantee {
            StageSubgroupGuarantee::Exact(s) | StageSubgroupGuarantee::DefaultFixed(s) => {
                if s == w {
                    Self::Native
                } else if s > w {
                    Self::SplitHalves
                } else if stage.has_workgroup_memory() {
                    Self::EmulatedXbuf
                } else {
                    Self::GraphicsPartition
                }
            }
            StageSubgroupGuarantee::Varying { min, max } => {
                if min == w && max == w {
                    Self::Native
                } else if min >= w {
                    Self::SplitHalves
                } else if stage.has_workgroup_memory() {
                    Self::EmulatedXbuf
                } else {
                    Self::GraphicsPartition
                }
            }
        }
    }
}

/// Dual-tier push-constant / tail-UBO ABI selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PushConstantTier {
    /// Standard 160-byte (40-dword) push-constant block (`maxPushConstantsSize >= 160`).
    #[default]
    Full160 = 0,
    /// 128-byte push constants (`s0..s31`) + 32-byte dynamic UBO at Set 1, Binding 0.
    TailUbo128 = 1,
}

impl PushConstantTier {
    /// Selects tier purely from probed `maxPushConstantsSize`.
    #[inline]
    pub const fn from_max_push_constants(max_push_constants_size: u32) -> Self {
        if max_push_constants_size >= 160 {
            Self::Full160
        } else {
            Self::TailUbo128
        }
    }

    /// Byte size of the push-constant block for this tier.
    #[inline]
    pub const fn push_constant_bytes(self) -> u32 {
        match self {
            Self::Full160 => 160,
            Self::TailUbo128 => 128,
        }
    }

    /// Byte offset of `user_pixel_mask` within either push constants (`Full160`) or Set 1 Binding 0 (`TailUbo128`).
    #[inline]
    pub const fn user_pixel_mask_offset(self) -> u32 {
        match self {
            Self::Full160 => 152,
            Self::TailUbo128 => 24,
        }
    }

    /// Byte offset of `mesh_compute_out_bda` within either push constants (`Full160`) or Set 1 Binding 0 (`TailUbo128`).
    #[inline]
    pub const fn mesh_compute_out_bda_offset(self) -> u32 {
        match self {
            Self::Full160 => 144,
            Self::TailUbo128 => 16,
        }
    }
}

/// Pre-lowering CFG scheduling mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ScheduleMode {
    /// Direct structured region tree (all VS/PS/GS and native CS/MS with uniform barriers).
    #[default]
    DirectStructured = 0,
    /// Workgroup `%x_buf` round scheduler for `WaveLoweringMode::EmulatedXbuf` CS/MS.
    Wave64EmulateRounds = 1,
    /// Top-level barrier round scheduler when a native CS `s_barrier` is not at region top level.
    BarrierRounds = 2,
}

/// FMA instruction lowering policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum FmaMode {
    #[default]
    Glsl = 0,
    Khr = 1,
    Exact = 2,
}

/// Floating-point control execution modes derived from `VkPhysicalDeviceFloatControlsProperties`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FloatControlsConfig {
    pub preserve_sz_inf_nan_32: bool,
    pub ftz32: bool,
    pub denorm_preserve_16: bool,
}

impl Default for FloatControlsConfig {
    fn default() -> Self {
        Self {
            preserve_sz_inf_nan_32: true,
            ftz32: true,
            denorm_preserve_16: false,
        }
    }
}

/// Bindless Set 0 Binding 2 hash function selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DescriptorHashMode {
    #[default]
    Fnv1a = 0,
    Fnv1aFmix32 = 1,
}

/// Bindless Set 0 Binding 2 descriptor table entry format.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DescriptorTableMode {
    #[default]
    Tagged = 0,
    Plain = 1,
}

/// Inline T# `dword 6` `0xA` fast-path index mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum TsharpIndexMode {
    #[default]
    Dword6Tag0xA = 0,
    HashOnly = 1,
}

/// Policy for Tier C wave64 graphics shaders when physical subgroup width `S < W`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Wave64GraphicsPolicy {
    #[default]
    Warn = 0,
    Error = 1,
    Off = 2,
}

/// `VK_KHR_shader_clock` emission policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum ShaderClockMode {
    #[default]
    Off = 0,
    Khr = 1,
}

/// Fragment depth quantization mode (continuous bias/slope/clamp values live in `OpSpecConstant`s).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum DepthQuantMode {
    #[default]
    None = 0,
    D24 = 1,
    D16 = 2,
}

/// Single producer-to-consumer interface location remap entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StageLinkEntry {
    pub ps_attr: u16,
    pub location: u16,
    pub per_primitive: bool,
    pub flat: bool,
}

/// Deterministic stage-link map (`VS`/`MS` -> `PS`) hashed into [`SpecializationKey::stage_link_hash`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StageLinkMap {
    pub entries: Vec<StageLinkEntry>,
}

impl StageLinkMap {
    /// Computes a deterministic 64-bit BLAKE3-derived digest of the canonical sorted map.
    ///
    /// Returns `0` for an empty (unlinked/identity) map.
    pub fn canonical_hash(&self) -> u64 {
        if self.entries.is_empty() {
            return 0;
        }
        let mut sorted = self.entries.clone();
        sorted.sort_unstable();
        let mut buf = Vec::with_capacity(sorted.len() * 6 + 32);
        buf.extend_from_slice(b"vk-spv-ir::StageLinkMap::v1");
        buf.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
        for entry in &sorted {
            buf.extend_from_slice(&entry.ps_attr.to_le_bytes());
            buf.extend_from_slice(&entry.location.to_le_bytes());
            buf.push(u8::from(entry.per_primitive));
            buf.push(u8::from(entry.flat));
        }
        let digest = blake3_hash(&buf);
        let h = u64::from_le_bytes([
            digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7],
        ]);
        if h == 0 { 1 } else { h }
    }
}

/// Probed Vulkan device capabilities driving shader specialization (zero vendor names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetCaps {
    pub max_push_constants_size: u32,
    pub max_shared_memory_size: u32,
    pub subgroup_vertex: StageSubgroupGuarantee,
    pub subgroup_fragment: StageSubgroupGuarantee,
    pub subgroup_compute: StageSubgroupGuarantee,
    pub subgroup_geometry: StageSubgroupGuarantee,
    pub subgroup_mesh: StageSubgroupGuarantee,
    pub ftz32: bool,
    pub preserve_sz_inf_nan_32: bool,
    pub denorm_preserve_16: bool,
    pub mesh_shader: bool,
    pub fragment_barycentric: bool,
    pub per_vertex_khr: bool,
    pub integer_dot_product: bool,
    pub maintenance8_texel_offset: bool,
    pub shader_int64: bool,
    pub shader_image_atomic_int64: bool,
    pub shader_fma_khr: bool,
    pub shader_clock_khr: bool,
    pub vulkan_memory_model: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub nonwritable_smem: bool,
}

impl Default for TargetCaps {
    fn default() -> Self {
        Self {
            max_push_constants_size: 256,
            max_shared_memory_size: 65536,
            subgroup_vertex: StageSubgroupGuarantee::DefaultFixed(64),
            subgroup_fragment: StageSubgroupGuarantee::Exact(64),
            subgroup_compute: StageSubgroupGuarantee::Exact(64),
            subgroup_geometry: StageSubgroupGuarantee::DefaultFixed(64),
            subgroup_mesh: StageSubgroupGuarantee::Exact(64),
            ftz32: true,
            preserve_sz_inf_nan_32: true,
            denorm_preserve_16: false,
            mesh_shader: true,
            fragment_barycentric: true,
            per_vertex_khr: true,
            integer_dot_product: true,
            maintenance8_texel_offset: true,
            shader_int64: true,
            shader_image_atomic_int64: true,
            shader_fma_khr: false,
            shader_clock_khr: false,
            vulkan_memory_model: true,
            vulkan_memory_model_device_scope: true,
            nonwritable_smem: true,
        }
    }
}

impl TargetCaps {
    /// Returns the probed subgroup guarantee for a given shader stage.
    #[inline]
    pub const fn subgroup_for_stage(&self, stage: ShaderStage) -> StageSubgroupGuarantee {
        match stage {
            ShaderStage::Vertex => self.subgroup_vertex,
            ShaderStage::Fragment => self.subgroup_fragment,
            ShaderStage::Compute => self.subgroup_compute,
            ShaderStage::Geometry => self.subgroup_geometry,
            ShaderStage::Mesh => self.subgroup_mesh,
        }
    }

    /// Validates internal consistency of probed device capabilities.
    pub fn validate(&self) -> Result<(), TargetCapsError> {
        self.subgroup_vertex.validate("vertex")?;
        self.subgroup_fragment.validate("fragment")?;
        self.subgroup_compute.validate("compute")?;
        self.subgroup_geometry.validate("geometry")?;
        self.subgroup_mesh.validate("mesh")?;

        if self.max_push_constants_size < 128 {
            return Err(TargetCapsError::InconsistentCaps(
                "max_push_constants_size must be at least 128 bytes (Vulkan minimum)",
            ));
        }
        if self.max_shared_memory_size < 16384 {
            return Err(TargetCapsError::InconsistentCaps(
                "max_shared_memory_size must be at least 16384 bytes (Vulkan minimum)",
            ));
        }
        if self.vulkan_memory_model_device_scope && !self.vulkan_memory_model {
            return Err(TargetCapsError::InconsistentCaps(
                "vulkan_memory_model_device_scope requires vulkan_memory_model",
            ));
        }
        if self.shader_image_atomic_int64 && !self.shader_int64 {
            return Err(TargetCapsError::InconsistentCaps(
                "shader_image_atomic_int64 requires shader_int64",
            ));
        }
        Ok(())
    }

    /// Derives the default [`SpecializationKey`] for `(stage, program_wave)` purely from capabilities.
    pub fn default_specialization_key(
        &self,
        stage: ShaderStage,
        program_wave: WaveSize,
    ) -> SpecializationKey {
        let stage_subgroup = self.subgroup_for_stage(stage);
        let wave_mode = WaveLoweringMode::select(program_wave, stage, stage_subgroup);
        let schedule_mode = match wave_mode {
            WaveLoweringMode::EmulatedXbuf => ScheduleMode::Wave64EmulateRounds,
            _ => ScheduleMode::DirectStructured,
        };
        SpecializationKey {
            compiler_abi_version: COMPILER_ABI_VERSION,
            spirv_version: SpirvVersion::Spv1_5,
            stage,
            program_wave,
            stage_subgroup,
            wave_mode,
            pc_tier: PushConstantTier::from_max_push_constants(self.max_push_constants_size),
            schedule_mode,
            fma_mode: if self.shader_fma_khr {
                FmaMode::Khr
            } else {
                FmaMode::Glsl
            },
            float_controls: FloatControlsConfig {
                preserve_sz_inf_nan_32: self.preserve_sz_inf_nan_32,
                ftz32: self.ftz32,
                denorm_preserve_16: self.denorm_preserve_16,
            },
            lds_bounds: true,
            early_depth: true,
            lower_addr64: true,
            nonwritable_smem: self.nonwritable_smem,
            descriptor_hash: DescriptorHashMode::Fnv1a,
            descriptor_table: DescriptorTableMode::Tagged,
            tsharp_index: TsharpIndexMode::Dword6Tag0xA,
            max_shared_memory: self.max_shared_memory_size,
            loop_limit: 65536,
            max_structured_depth: 64,
            force_dispatch_loop: false,
            wave64_graphics_policy: Wave64GraphicsPolicy::Warn,
            mesh_compute: !self.mesh_shader,
            mesh_serial_waves: false,
            bary_fallback: !self.fragment_barycentric,
            f16_interp_fallback: !self.per_vertex_khr,
            integer_dot_fallback: !self.integer_dot_product,
            texel_offset_fallback: !self.maintenance8_texel_offset,
            shader_clock: if self.shader_clock_khr {
                ShaderClockMode::Khr
            } else {
                ShaderClockMode::Off
            },
            address_guard: false,
            stage_link_hash: 0,
            sample_mask_demote: false,
            depth24_export: DepthQuantMode::None,
            hdr_clamp_enabled: false,
            nan_scrub: false,
        }
    }
}

/// Complete deterministic identity for a compiled SPIR-V module and PSO cache entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpecializationKey {
    pub compiler_abi_version: u32,
    pub spirv_version: SpirvVersion,
    pub stage: ShaderStage,
    pub program_wave: WaveSize,
    pub stage_subgroup: StageSubgroupGuarantee,
    pub wave_mode: WaveLoweringMode,
    pub pc_tier: PushConstantTier,
    pub schedule_mode: ScheduleMode,
    pub fma_mode: FmaMode,
    pub float_controls: FloatControlsConfig,
    pub lds_bounds: bool,
    pub early_depth: bool,
    /// When `true` (default), 64-bit PSB addresses are lowered to `uvec2` (`OpBitcast` without `Int64`).
    pub lower_addr64: bool,
    pub nonwritable_smem: bool,
    pub descriptor_hash: DescriptorHashMode,
    pub descriptor_table: DescriptorTableMode,
    pub tsharp_index: TsharpIndexMode,
    pub max_shared_memory: u32,
    pub loop_limit: u32,
    pub max_structured_depth: u16,
    pub force_dispatch_loop: bool,
    pub wave64_graphics_policy: Wave64GraphicsPolicy,
    pub mesh_compute: bool,
    pub mesh_serial_waves: bool,
    pub bary_fallback: bool,
    pub f16_interp_fallback: bool,
    pub integer_dot_fallback: bool,
    pub texel_offset_fallback: bool,
    pub shader_clock: ShaderClockMode,
    pub address_guard: bool,
    /// Canonical hash of [`StageLinkMap`] (`0` = unlinked/identity).
    pub stage_link_hash: u64,
    /// `true` for `OMSetSampleMaskX` masked twin PS using `OpDemoteToHelperInvocation`.
    pub sample_mask_demote: bool,
    /// Depth export quantization mode (continuous bias/slope/clamp live in `SpecId` 0..=2).
    pub depth24_export: DepthQuantMode,
    /// `true` for PS HDR clamp (continuous threshold lives in `SpecId` 3).
    pub hdr_clamp_enabled: bool,
    pub nan_scrub: bool,
}

impl SpecializationKey {
    /// Sets `stage_link_hash` from a [`StageLinkMap`].
    pub fn with_stage_link_map(mut self, map: &StageLinkMap) -> Self {
        self.stage_link_hash = map.canonical_hash();
        self
    }

    /// Validates that this specialization key is internally consistent and supported by `caps`.
    pub fn validate(&self, caps: &TargetCaps) -> Result<(), TargetCapsError> {
        caps.validate()?;
        self.stage_subgroup.validate("key.stage_subgroup")?;

        let expected_wave_mode =
            WaveLoweringMode::select(self.program_wave, self.stage, self.stage_subgroup);
        match self.wave_mode {
            WaveLoweringMode::Native => {
                if self.stage_subgroup.fixed_size() != Some(self.program_wave.lanes()) {
                    return Err(TargetCapsError::IncompatibleSpecialization(format!(
                        "WaveLoweringMode::Native requires fixed subgroup size == {} (got {:?})",
                        self.program_wave.lanes(),
                        self.stage_subgroup
                    )));
                }
            }
            WaveLoweringMode::SplitHalves => {
                if expected_wave_mode != WaveLoweringMode::SplitHalves {
                    return Err(TargetCapsError::IncompatibleSpecialization(format!(
                        "WaveLoweringMode::SplitHalves incompatible with wave {:?} and subgroup {:?}",
                        self.program_wave, self.stage_subgroup
                    )));
                }
            }
            WaveLoweringMode::EmulatedXbuf => {
                if !self.stage.has_workgroup_memory() {
                    return Err(TargetCapsError::IncompatibleSpecialization(
                        "WaveLoweringMode::EmulatedXbuf is only valid on Compute/Mesh stages"
                            .to_string(),
                    ));
                }
            }
            WaveLoweringMode::GraphicsPartition => {
                if self.stage.has_workgroup_memory() {
                    return Err(TargetCapsError::IncompatibleSpecialization(
                        "WaveLoweringMode::GraphicsPartition is only valid on VS/PS/GS stages"
                            .to_string(),
                    ));
                }
            }
        }

        if self.pc_tier == PushConstantTier::Full160 && caps.max_push_constants_size < 160 {
            return Err(TargetCapsError::IncompatibleSpecialization(format!(
                "PushConstantTier::Full160 requires max_push_constants_size >= 160 (got {})",
                caps.max_push_constants_size
            )));
        }
        if self.spirv_version == SpirvVersion::Spv1_6
            && !matches!(self.stage_subgroup, StageSubgroupGuarantee::Exact(_))
        {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "SpirvVersion::Spv1_6 is only permitted when stage pins StageSubgroupGuarantee::Exact"
                    .to_string(),
            ));
        }
        if self.fma_mode == FmaMode::Khr && !caps.shader_fma_khr {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "FmaMode::Khr requires caps.shader_fma_khr".to_string(),
            ));
        }
        if self.shader_clock == ShaderClockMode::Khr && !caps.shader_clock_khr {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "ShaderClockMode::Khr requires caps.shader_clock_khr".to_string(),
            ));
        }
        if self.schedule_mode == ScheduleMode::Wave64EmulateRounds
            && (!self.stage.has_workgroup_memory()
                || self.wave_mode != WaveLoweringMode::EmulatedXbuf)
        {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "ScheduleMode::Wave64EmulateRounds requires Compute/Mesh + WaveLoweringMode::EmulatedXbuf"
                    .to_string(),
            ));
        }
        if self.stage == ShaderStage::Mesh && !self.mesh_compute && !caps.mesh_shader {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "native Mesh stage without mesh_compute requires caps.mesh_shader".to_string(),
            ));
        }
        if self.max_shared_memory > caps.max_shared_memory_size {
            return Err(TargetCapsError::IncompatibleSpecialization(format!(
                "max_shared_memory {} exceeds device limit {}",
                self.max_shared_memory, caps.max_shared_memory_size
            )));
        }
        if self.float_controls.ftz32 && !caps.ftz32 {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "float_controls.ftz32 requires caps.ftz32".to_string(),
            ));
        }
        if self.float_controls.preserve_sz_inf_nan_32 && !caps.preserve_sz_inf_nan_32 {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "float_controls.preserve_sz_inf_nan_32 requires caps.preserve_sz_inf_nan_32"
                    .to_string(),
            ));
        }
        if self.float_controls.denorm_preserve_16 && !caps.denorm_preserve_16 {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "float_controls.denorm_preserve_16 requires caps.denorm_preserve_16".to_string(),
            ));
        }
        if !self.lower_addr64 && !caps.shader_int64 {
            return Err(TargetCapsError::IncompatibleSpecialization(
                "lower_addr64 == false (64-bit addresses) requires caps.shader_int64".to_string(),
            ));
        }
        Ok(())
    }

    /// Computes a deterministic 256-bit BLAKE3 digest over the canonical binary encoding of all fields.
    pub fn digest(&self) -> SpecKeyDigest {
        // Exhaustive destructuring guarantees adding any field to `SpecializationKey` cannot be
        // silently omitted from the cache key digest.
        let Self {
            compiler_abi_version,
            spirv_version,
            stage,
            program_wave,
            stage_subgroup,
            wave_mode,
            pc_tier,
            schedule_mode,
            fma_mode,
            float_controls:
                FloatControlsConfig {
                    preserve_sz_inf_nan_32,
                    ftz32,
                    denorm_preserve_16,
                },
            lds_bounds,
            early_depth,
            lower_addr64,
            nonwritable_smem,
            descriptor_hash,
            descriptor_table,
            tsharp_index,
            max_shared_memory,
            loop_limit,
            max_structured_depth,
            force_dispatch_loop,
            wave64_graphics_policy,
            mesh_compute,
            mesh_serial_waves,
            bary_fallback,
            f16_interp_fallback,
            integer_dot_fallback,
            texel_offset_fallback,
            shader_clock,
            address_guard,
            stage_link_hash,
            sample_mask_demote,
            depth24_export,
            hdr_clamp_enabled,
            nan_scrub,
        } = *self;

        let mut buf = Vec::with_capacity(96);
        buf.extend_from_slice(b"vk-spv-ir::SpecializationKey::v1");
        buf.extend_from_slice(&compiler_abi_version.to_le_bytes());
        buf.extend_from_slice(&spirv_version.to_word().to_le_bytes());
        buf.push(stage as u8);
        buf.push(program_wave as u8);
        match stage_subgroup {
            StageSubgroupGuarantee::Exact(s) => {
                buf.push(0);
                buf.extend_from_slice(&s.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            StageSubgroupGuarantee::DefaultFixed(s) => {
                buf.push(1);
                buf.extend_from_slice(&s.to_le_bytes());
                buf.extend_from_slice(&0u32.to_le_bytes());
            }
            StageSubgroupGuarantee::Varying { min, max } => {
                buf.push(2);
                buf.extend_from_slice(&min.to_le_bytes());
                buf.extend_from_slice(&max.to_le_bytes());
            }
        }
        buf.push(wave_mode as u8);
        buf.push(pc_tier as u8);
        buf.push(schedule_mode as u8);
        buf.push(fma_mode as u8);
        buf.push(u8::from(preserve_sz_inf_nan_32));
        buf.push(u8::from(ftz32));
        buf.push(u8::from(denorm_preserve_16));
        buf.push(u8::from(lds_bounds));
        buf.push(u8::from(early_depth));
        buf.push(u8::from(lower_addr64));
        buf.push(u8::from(nonwritable_smem));
        buf.push(descriptor_hash as u8);
        buf.push(descriptor_table as u8);
        buf.push(tsharp_index as u8);
        buf.extend_from_slice(&max_shared_memory.to_le_bytes());
        buf.extend_from_slice(&loop_limit.to_le_bytes());
        buf.extend_from_slice(&max_structured_depth.to_le_bytes());
        buf.push(u8::from(force_dispatch_loop));
        buf.push(wave64_graphics_policy as u8);
        buf.push(u8::from(mesh_compute));
        buf.push(u8::from(mesh_serial_waves));
        buf.push(u8::from(bary_fallback));
        buf.push(u8::from(f16_interp_fallback));
        buf.push(u8::from(integer_dot_fallback));
        buf.push(u8::from(texel_offset_fallback));
        buf.push(shader_clock as u8);
        buf.push(u8::from(address_guard));
        buf.extend_from_slice(&stage_link_hash.to_le_bytes());
        buf.push(u8::from(sample_mask_demote));
        buf.push(depth24_export as u8);
        buf.push(u8::from(hdr_clamp_enabled));
        buf.push(u8::from(nan_scrub));
        SpecKeyDigest(blake3_hash(&buf))
    }
}

/// 256-bit deterministic BLAKE3 digest of a [`SpecializationKey`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SpecKeyDigest([u8; 32]);

impl SpecKeyDigest {
    #[inline]
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    #[inline]
    pub const fn short_u64(&self) -> u64 {
        u64::from_le_bytes([
            self.0[0], self.0[1], self.0[2], self.0[3], self.0[4], self.0[5], self.0[6], self.0[7],
        ])
    }

    /// Formats the digest as a 64-character lowercase hexadecimal string.
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

impl std::fmt::Debug for SpecKeyDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SpecKeyDigest({})", self.to_hex())
    }
}

impl std::fmt::Display for SpecKeyDigest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

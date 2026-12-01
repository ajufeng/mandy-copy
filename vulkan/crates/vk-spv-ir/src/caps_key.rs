//! Deterministic SPIR-V module & PSO cache [`SpecializationKey`] and [`SpecKeyDigest`].

use crate::caps::{
    DepthQuantMode, DescriptorHashMode, DescriptorTableMode, FmaMode, FloatControlsConfig,
    PushConstantTier, ScheduleMode, ShaderClockMode, ShaderStage, SpirvVersion, StageLinkMap,
    StageSubgroupGuarantee, TargetCaps, TargetCapsError, TsharpIndexMode, Wave64GraphicsPolicy,
    WaveLoweringMode, WaveSize,
};
use crate::hash::blake3_hash;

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
    /// Bitmask of Fragment MRT slots (`0..8`) bound to unsigned-integer (`*_UINT`) attachments.
    pub uint_mrt_mask: u8,
    /// Bitmask of Fragment MRT slots (`0..8`) bound to signed-integer (`*_SINT`) attachments.
    pub sint_mrt_mask: u8,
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
        if (self.uint_mrt_mask & self.sint_mrt_mask) != 0 {
            return Err(TargetCapsError::IncompatibleSpecialization(format!(
                "uint_mrt_mask ({:#04x}) and sint_mrt_mask ({:#04x}) must be disjoint",
                self.uint_mrt_mask, self.sint_mrt_mask
            )));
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
            uint_mrt_mask,
            sint_mrt_mask,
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
        buf.push(uint_mrt_mask);
        buf.push(sint_mrt_mask);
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

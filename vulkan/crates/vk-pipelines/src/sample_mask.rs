//! `OMSetSampleMaskX` masked twin fragment SPIR-V patcher and failure cache.
//!
//! Emulates Xbox 2x2 quad pixel masking (`PA_SC_AA_MASK_X0Y0_X1Y0` / `_X0Y1_X1Y1`) on Vulkan
//! by patching a fragment shader twin to:
//! 1. Preserve SPIR-V 1.5 (`0x00010500`), inject `OpExtension "SPV_EXT_demote_to_helper_invocation"`
//!    and `OpCapability DemoteToHelperInvocationEXT`, and strip `EarlyFragmentTests`.
//! 2. Reject `PostDepthCoverage` (`4446`), `OpMemberDecorate ... BuiltIn FragCoord`, and shared or
//!    whole-loaded block structs, caching failures per `(shader_digest, SampleMaskSource)` in
//!    [`SampleMaskTwinCache`] so callers fall back safely to the base PSO.
//! 3. Read `user_pixel_mask` from either push-constant offset `152` (`Full160` tier) or
//!    `set 1, binding 0` offset `24` (`TailUbo128` tier), extending an existing block (with
//!    recursive `type_byte_size` overlap checks and forward-reference-safe scalar type hoisting)
//!    or synthesizing one and adding it to `OpEntryPoint`'s interface list (SPIR-V 1.4+/1.5).
//! 4. At fragment entry (after Function-storage `OpVariable`s and debug line ops), demote pixels
//!    where `((user_pixel_mask >> ((uint(FragCoord.x) & 1u) | ((uint(FragCoord.y) & 1u) << 1u))) & 1u) == 0u`
//!    via `OpDemoteToHelperInvocation` and continue to `%cont_lbl` (preserving 2x2 quad
//!    `dFdx`/`dFdy` and implicit-LOD helper-lane derivatives for surviving neighbors!), rewriting
//!    any `OpPhi` predecessors referencing the split entry block label.

use parking_lot::RwLock;
use rustc_hash::{FxHashMap, FxHashSet};
use vk_backend::{
    FULL_PC_USER_PIXEL_MASK_OFFSET, PipelineLayoutTier, TAIL_UBO_USER_PIXEL_MASK_OFFSET,
};
use vk_spv_emit::constants::{SPIRV_MAGIC, cap, dec, exec_mode, op};
use vk_spv_emit::verify_spirv_words;

use crate::error::PipelineError;
use crate::sample_mask_struct::{TypeInfo, extend_or_reuse_struct_u32_member, make_inst};

/// Full unmasked 2x2 quad pixel mask (`0x0F`): all 4 pixels in each quad enabled.
pub const FULL_QUAD_PIXEL_MASK: u8 = 0x0F;

const EXEC_MODEL_FRAGMENT: u32 = 4;
const EXEC_MODE_POST_DEPTH_COVERAGE: u32 = 4446;
const OP_LINE: u16 = 8;
const OP_NO_LINE: u16 = 317;
const STORAGE_INPUT: u32 = 1;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_FUNCTION: u32 = 7;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const BUILTIN_FRAG_COORD: u32 = 15;

/// Extracts the 4-bit 2x2 quad pixel mask (`X0Y0, X1Y0, X0Y1, X1Y1`) from the 64-bit console
/// `PA_SC_AA_MASK_*` register word (bits `0, 16, 32, 48`).
#[inline]
pub const fn quad_pixels(mask: u64) -> u8 {
    (((mask & 1)
        | (((mask >> 16) & 1) << 1)
        | (((mask >> 32) & 1) << 2)
        | (((mask >> 48) & 1) << 3))
        & 0x0F) as u8
}

/// Where the masked twin fragment shader reads `user_pixel_mask`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleMaskSource {
    /// Read from push-constant block at byte `offset` (`152` on `Full160`).
    PushConstantOffset(u32),
    /// Read from `Uniform` block at `(set, binding)` byte `offset` (`(1, 0, 24)` on `TailUbo128`).
    TailUboBinding { set: u32, binding: u32, offset: u32 },
}

impl SampleMaskSource {
    /// Selects the ABI-exact `user_pixel_mask` source for `tier`.
    #[inline]
    pub const fn from_layout_tier(tier: PipelineLayoutTier) -> Self {
        match tier {
            PipelineLayoutTier::Full160 => Self::PushConstantOffset(FULL_PC_USER_PIXEL_MASK_OFFSET),
            PipelineLayoutTier::TailUbo128 { .. } => Self::TailUboBinding {
                set: 1,
                binding: 0,
                offset: TAIL_UBO_USER_PIXEL_MASK_OFFSET,
            },
        }
    }
}

type PatchedTwinKey = ([u8; 32], SampleMaskSource);

/// Thread-safe cache recording `(shader_digest, SampleMaskSource)` pairs that cannot be patched
/// for `OMSetSampleMaskX` (e.g., `PostDepthCoverage` or layout conflicts), plus patched SPIR-V.
#[derive(Default)]
pub struct SampleMaskTwinCache {
    failed: RwLock<FxHashSet<PatchedTwinKey>>,
    patched: RwLock<FxHashMap<PatchedTwinKey, Vec<u32>>>,
}

impl SampleMaskTwinCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` if `(shader_digest, source)` previously failed sample-mask patching.
    pub fn is_failed_for(&self, shader_digest: &[u8; 32], source: SampleMaskSource) -> bool {
        self.failed.read().contains(&(*shader_digest, source))
    }

    /// Returns `true` if `shader_digest` previously failed patching for any `SampleMaskSource`.
    pub fn is_failed(&self, shader_digest: &[u8; 32]) -> bool {
        self.failed.read().iter().any(|(d, _)| d == shader_digest)
    }

    /// Records `(shader_digest, source)` as unsupported so subsequent draws use the base PSO.
    pub fn mark_failed(&self, shader_digest: [u8; 32], source: SampleMaskSource) {
        self.failed.write().insert((shader_digest, source));
    }

    /// Returns a cached patched SPIR-V binary or patches `base_words` and caches the result.
    ///
    /// On [`PipelineError::SampleMaskUnsupported`] or [`PipelineError::ShaderVerify`], caches
    /// the failure in `sample_mask_failed` and returns `Ok(None)` so the caller falls back safely
    /// to the base PSO.
    pub fn get_or_patch(
        &self,
        shader_digest: [u8; 32],
        base_words: &[u32],
        source: SampleMaskSource,
    ) -> Result<Option<Vec<u32>>, PipelineError> {
        let key = (shader_digest, source);
        if self.failed.read().contains(&key) {
            return Ok(None);
        }
        if let Some(hit) = self.patched.read().get(&key).cloned() {
            return Ok(Some(hit));
        }
        match patch_fragment_sample_mask(base_words, source) {
            Ok(patched) => {
                self.patched.write().insert(key, patched.clone());
                Ok(Some(patched))
            }
            Err(PipelineError::SampleMaskUnsupported(reason))
            | Err(PipelineError::ShaderVerify(reason)) => {
                tracing::debug!(reason = %reason, "caching sample_mask_failed for fragment shader");
                self.mark_failed(shader_digest, source);
                Ok(None)
            }
            Err(other) => Err(other),
        }
    }
}

fn make_extension_inst(name: &str) -> Vec<u32> {
    let mut v = Vec::new();
    vk_spv_emit::constants::emit_inst_with_string(&mut v, op::EXTENSION, &[], name);
    v
}

fn decode_extension_name(inst: &[u32]) -> String {
    let mut bytes = Vec::new();
    for &w in inst.iter().skip(1) {
        for b in w.to_le_bytes() {
            if b == 0 {
                return String::from_utf8_lossy(&bytes).into_owned();
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn is_pre_global_opcode(opc: u16) -> bool {
    matches!(
        opc,
        op::CAPABILITY
            | op::EXTENSION
            | op::EXT_INST_IMPORT
            | op::MEMORY_MODEL
            | op::ENTRY_POINT
            | op::EXECUTION_MODE
            | 331 // OpExecutionModeId
            | 2 // OpSourceContinued
            | 3 // OpSource
            | 4 // OpSourceExtension
            | op::NAME
            | op::MEMBER_NAME
            | 7 // OpString
            | 330 // OpModuleProcessed
            | op::DECORATE
            | op::MEMBER_DECORATE
            | 73 // OpDecorationGroup
            | 74 // OpGroupDecorate
            | 75 // OpGroupMemberDecorate
            | 332 // OpDecorateId
            | 5632 // OpDecorateString
            | 5633 // OpMemberDecorateString
    )
}

/// Patches a SPIR-V fragment shader module to demote pixels whose 2x2 quad bit in
/// `user_pixel_mask` is `0` while continuing helper-lane execution for 2x2 quad derivatives.
pub fn patch_fragment_sample_mask(
    words: &[u32],
    source: SampleMaskSource,
) -> Result<Vec<u32>, PipelineError> {
    let target_offset = match source {
        SampleMaskSource::PushConstantOffset(o)
        | SampleMaskSource::TailUboBinding { offset: o, .. } => o,
    };
    if !target_offset.is_multiple_of(4) {
        return Err(PipelineError::SampleMaskUnsupported(
            "user_pixel_mask offset must be 4-byte aligned".into(),
        ));
    }
    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err(PipelineError::SampleMaskUnsupported(
            "input is not a valid SPIR-V module".into(),
        ));
    }

    let mut header = [words[0], words[1], words[2], words[3], words[4]];
    let mut next_id = header[3];
    if next_id == 0 {
        return Err(PipelineError::SampleMaskUnsupported(
            "invalid SPIR-V ID bound 0".into(),
        ));
    }
    let mut fresh = || {
        let id = next_id;
        next_id += 1;
        id
    };

    let mut insts: Vec<Vec<u32>> = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let wc = (words[pos] >> 16) as usize;
        if wc == 0 || pos + wc > words.len() {
            return Err(PipelineError::SampleMaskUnsupported(
                "truncated SPIR-V instruction".into(),
            ));
        }
        insts.push(words[pos..pos + wc].to_vec());
        pos += wc;
    }

    let mut entry_func: Option<u32> = None;
    let mut has_demote_cap = false;
    let mut has_demote_ext = false;
    let mut types: FxHashMap<u32, TypeInfo> = FxHashMap::default();
    let mut const_u32: FxHashMap<u32, u32> = FxHashMap::default();
    let mut array_strides: FxHashMap<u32, u32> = FxHashMap::default();
    let mut member_offsets: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    let mut var_builtins: FxHashMap<u32, u32> = FxHashMap::default();
    let mut var_desc_set: FxHashMap<u32, u32> = FxHashMap::default();
    let mut var_binding: FxHashMap<u32, u32> = FxHashMap::default();
    let mut global_vars: Vec<(u32, u32, u32)> = Vec::new();
    let mut ty_u32: Option<u32> = None;
    let mut ty_i32: Option<u32> = None;
    let mut ty_f32: Option<u32> = None;
    let mut ty_bool: Option<u32> = None;
    let mut ty_vec4_f32: Option<u32> = None;

    for inst in &insts {
        let opc = (inst[0] & 0xFFFF) as u16;
        match opc {
            op::CAPABILITY if inst.len() >= 2 && inst[1] == cap::DEMOTE_TO_HELPER_INVOCATION_EXT => {
                has_demote_cap = true;
            }
            op::EXTENSION => {
                if decode_extension_name(inst) == "SPV_EXT_demote_to_helper_invocation" {
                    has_demote_ext = true;
                }
            }
            op::ENTRY_POINT if inst.len() >= 3 && inst[1] == EXEC_MODEL_FRAGMENT => {
                if entry_func.is_some() {
                    return Err(PipelineError::SampleMaskUnsupported(
                        "multiple fragment entry points unsupported".into(),
                    ));
                }
                entry_func = Some(inst[2]);
            }
            op::EXECUTION_MODE if inst.len() >= 3 && inst[2] == EXEC_MODE_POST_DEPTH_COVERAGE => {
                return Err(PipelineError::SampleMaskUnsupported(
                    "PostDepthCoverage fragment shaders cannot be sample-mask patched".into(),
                ));
            }
            op::MEMBER_DECORATE if inst.len() >= 5 => {
                if inst[3] == dec::BUILT_IN && inst[4] == BUILTIN_FRAG_COORD {
                    return Err(PipelineError::SampleMaskUnsupported(
                        "OpMemberDecorate BuiltIn FragCoord is unsupported".into(),
                    ));
                }
                if inst[3] == dec::OFFSET {
                    member_offsets.insert((inst[1], inst[2]), inst[4]);
                }
            }
            op::DECORATE if inst.len() >= 4 => match inst[2] {
                dec::BUILT_IN => {
                    var_builtins.insert(inst[1], inst[3]);
                }
                dec::ARRAY_STRIDE => {
                    array_strides.insert(inst[1], inst[3]);
                }
                dec::DESCRIPTOR_SET => {
                    var_desc_set.insert(inst[1], inst[3]);
                }
                dec::BINDING => {
                    var_binding.insert(inst[1], inst[3]);
                }
                _ => {}
            },
            op::TYPE_BOOL if inst.len() == 2 => {
                ty_bool.get_or_insert(inst[1]);
            }
            op::TYPE_INT if inst.len() == 4 => {
                types.insert(inst[1], TypeInfo::Int(inst[2]));
                if inst[2] == 32 && inst[3] == 0 {
                    ty_u32.get_or_insert(inst[1]);
                } else if inst[2] == 32 && inst[3] == 1 {
                    ty_i32.get_or_insert(inst[1]);
                }
            }
            op::TYPE_FLOAT if inst.len() == 3 => {
                types.insert(inst[1], TypeInfo::Float(inst[2]));
                if inst[2] == 32 {
                    ty_f32.get_or_insert(inst[1]);
                }
            }
            op::TYPE_VECTOR if inst.len() == 4 => {
                types.insert(
                    inst[1],
                    TypeInfo::Vec {
                        elem: inst[2],
                        count: inst[3],
                    },
                );
                if Some(inst[2]) == ty_f32 && inst[3] == 4 {
                    ty_vec4_f32.get_or_insert(inst[1]);
                }
            }
            op::TYPE_ARRAY if inst.len() == 4 => {
                types.insert(inst[1], TypeInfo::Array { len_const: inst[3] });
            }
            op::TYPE_STRUCT if inst.len() >= 2 => {
                types.insert(inst[1], TypeInfo::Struct(inst[2..].to_vec()));
            }
            op::TYPE_POINTER if inst.len() == 4 => {
                types.insert(inst[1], TypeInfo::Pointer { pointee: inst[3] });
            }
            op::CONSTANT if inst.len() == 4 => {
                if Some(inst[1]) == ty_u32
                    || (Some(inst[1]) == ty_i32 && (inst[3] as i32) >= 0)
                {
                    const_u32.insert(inst[2], inst[3]);
                }
            }
            op::VARIABLE if inst.len() >= 4 && inst[3] != STORAGE_FUNCTION => {
                global_vars.push((inst[2], inst[1], inst[3]));
            }
            _ => {}
        }
    }

    let entry_func = entry_func.ok_or_else(|| {
        PipelineError::SampleMaskUnsupported("module has no Fragment OpEntryPoint".into())
    })?;

    // Strip EarlyFragmentTests execution mode for the fragment entry point.
    insts.retain(|inst| {
        let opc = (inst[0] & 0xFFFF) as u16;
        !(opc == op::EXECUTION_MODE
            && inst.len() >= 3
            && inst[1] == entry_func
            && inst[2] == exec_mode::EARLY_FRAGMENT_TESTS)
    });

    let entry_inst_idx = insts
        .iter()
        .position(|inst| {
            let opc = (inst[0] & 0xFFFF) as u16;
            opc == op::ENTRY_POINT
                && inst.len() >= 3
                && inst[1] == EXEC_MODEL_FRAGMENT
                && inst[2] == entry_func
        })
        .ok_or_else(|| {
            PipelineError::SampleMaskUnsupported("fragment OpEntryPoint missing".into())
        })?;

    let mut new_decorations: Vec<Vec<u32>> = Vec::new();
    // Newly synthesized scalar types are hoisted to the start of section 9 (BEFORE existing
    // OpTypeStruct definitions) so extending an existing struct can never forward-reference u32_ty.
    let mut new_scalar_types: Vec<Vec<u32>> = Vec::new();
    let mut new_globals: Vec<Vec<u32>> = Vec::new();
    let mut new_entry_interfaces: Vec<u32> = Vec::new();

    let bool_ty = ty_bool.unwrap_or_else(|| {
        let id = fresh();
        new_scalar_types.push(make_inst(op::TYPE_BOOL, &[id]));
        id
    });
    let u32_ty = ty_u32.unwrap_or_else(|| {
        let id = fresh();
        new_scalar_types.push(make_inst(op::TYPE_INT, &[id, 32, 0]));
        id
    });
    let f32_ty = ty_f32.unwrap_or_else(|| {
        let id = fresh();
        new_scalar_types.push(make_inst(op::TYPE_FLOAT, &[id, 32]));
        id
    });
    let vec4_f32_ty = ty_vec4_f32.unwrap_or_else(|| {
        let id = fresh();
        new_globals.push(make_inst(op::TYPE_VECTOR, &[id, f32_ty, 4]));
        id
    });

    // If `u32_ty` already existed in the module, hoist it to the start of section 9 so any
    // in-place OpTypeStruct extension strictly follows `OpTypeInt 32 0` (SPIR-V §2.16.1).
    if ty_u32.is_some()
        && let Some(u32_pos) = insts
            .iter()
            .position(|inst| ((inst[0] & 0xFFFF) as u16) == op::TYPE_INT && inst.get(1) == Some(&u32_ty))
    {
        let first_global = insts
            .iter()
            .position(|inst| !is_pre_global_opcode((inst[0] & 0xFFFF) as u16))
            .unwrap_or(insts.len());
        if u32_pos > first_global {
            let u32_inst = insts.remove(u32_pos);
            insts.insert(first_global, u32_inst);
        }
    }

    let frag_coord_var = global_vars
        .iter()
        .find(|&&(vid, _, sc)| {
            sc == STORAGE_INPUT && var_builtins.get(&vid) == Some(&BUILTIN_FRAG_COORD)
        })
        .map(|&(vid, _, _)| vid)
        .unwrap_or_else(|| {
            let ptr_ty = fresh();
            let var_id = fresh();
            new_globals.push(make_inst(op::TYPE_POINTER, &[ptr_ty, STORAGE_INPUT, vec4_f32_ty]));
            new_globals.push(make_inst(op::VARIABLE, &[ptr_ty, var_id, STORAGE_INPUT]));
            new_decorations.push(make_inst(op::DECORATE, &[var_id, dec::BUILT_IN, BUILTIN_FRAG_COORD]));
            new_entry_interfaces.push(var_id);
            var_id
        });

    let (mask_storage, mask_var, mask_member_idx) = match source {
        SampleMaskSource::PushConstantOffset(off) => {
            if let Some(&(vid, ptr_ty, _)) =
                global_vars.iter().find(|&&(_, _, sc)| sc == STORAGE_PUSH_CONSTANT)
            {
                let struct_ty = match types.get(&ptr_ty) {
                    Some(TypeInfo::Pointer { pointee }) => *pointee,
                    _ => {
                        return Err(PipelineError::SampleMaskUnsupported(
                            "push-constant variable lacks pointer type".into(),
                        ));
                    }
                };
                let member_idx = extend_or_reuse_struct_u32_member(
                    &mut insts,
                    struct_ty,
                    ptr_ty,
                    u32_ty,
                    off,
                    &types,
                    &const_u32,
                    &array_strides,
                    &member_offsets,
                    &mut new_decorations,
                )?;
                (STORAGE_PUSH_CONSTANT, vid, member_idx)
            } else {
                let struct_ty = fresh();
                let ptr_ty = fresh();
                let var_id = fresh();
                new_globals.push(make_inst(op::TYPE_STRUCT, &[struct_ty, u32_ty]));
                new_globals.push(make_inst(op::TYPE_POINTER, &[ptr_ty, STORAGE_PUSH_CONSTANT, struct_ty]));
                new_globals.push(make_inst(op::VARIABLE, &[ptr_ty, var_id, STORAGE_PUSH_CONSTANT]));
                new_decorations.push(make_inst(op::DECORATE, &[struct_ty, dec::BLOCK]));
                new_decorations.push(make_inst(op::MEMBER_DECORATE, &[struct_ty, 0, dec::OFFSET, off]));
                new_entry_interfaces.push(var_id);
                (STORAGE_PUSH_CONSTANT, var_id, 0u32)
            }
        }
        SampleMaskSource::TailUboBinding {
            set,
            binding,
            offset,
        } => {
            let existing = global_vars.iter().find(|&&(vid, _, sc)| {
                sc == STORAGE_UNIFORM
                    && var_desc_set.get(&vid) == Some(&set)
                    && var_binding.get(&vid) == Some(&binding)
            });
            if let Some(&(vid, ptr_ty, _)) = existing {
                let struct_ty = match types.get(&ptr_ty) {
                    Some(TypeInfo::Pointer { pointee }) => *pointee,
                    _ => {
                        return Err(PipelineError::SampleMaskUnsupported(
                            "tail UBO variable lacks pointer type".into(),
                        ));
                    }
                };
                let member_idx = extend_or_reuse_struct_u32_member(
                    &mut insts,
                    struct_ty,
                    ptr_ty,
                    u32_ty,
                    offset,
                    &types,
                    &const_u32,
                    &array_strides,
                    &member_offsets,
                    &mut new_decorations,
                )?;
                (STORAGE_UNIFORM, vid, member_idx)
            } else {
                let struct_ty = fresh();
                let ptr_ty = fresh();
                let var_id = fresh();
                new_globals.push(make_inst(op::TYPE_STRUCT, &[struct_ty, u32_ty]));
                new_globals.push(make_inst(op::TYPE_POINTER, &[ptr_ty, STORAGE_UNIFORM, struct_ty]));
                new_globals.push(make_inst(op::VARIABLE, &[ptr_ty, var_id, STORAGE_UNIFORM]));
                new_decorations.push(make_inst(op::DECORATE, &[struct_ty, dec::BLOCK]));
                new_decorations.push(make_inst(op::MEMBER_DECORATE, &[struct_ty, 0, dec::OFFSET, offset]));
                new_decorations.push(make_inst(op::DECORATE, &[var_id, dec::DESCRIPTOR_SET, set]));
                new_decorations.push(make_inst(op::DECORATE, &[var_id, dec::BINDING, binding]));
                new_entry_interfaces.push(var_id);
                (STORAGE_UNIFORM, var_id, 0u32)
            }
        }
    };

    let ptr_mask_u32_ty = fresh();
    new_globals.push(make_inst(op::TYPE_POINTER, &[ptr_mask_u32_ty, mask_storage, u32_ty]));
    let c_member = fresh();
    new_globals.push(make_inst(op::CONSTANT, &[u32_ty, c_member, mask_member_idx]));
    let c_zero = fresh();
    new_globals.push(make_inst(op::CONSTANT, &[u32_ty, c_zero, 0]));
    let c_one = fresh();
    new_globals.push(make_inst(op::CONSTANT, &[u32_ty, c_one, 1]));

    if !new_entry_interfaces.is_empty() {
        let ep = &mut insts[entry_inst_idx];
        for id in new_entry_interfaces {
            ep.push(id);
        }
        let opc = ep[0] & 0xFFFF;
        ep[0] = ((ep.len() as u32) << 16) | opc;
    }

    let fc_val = fresh();
    let fc_x = fresh();
    let fc_y = fresh();
    let ux = fresh();
    let uy = fresh();
    let bx = fresh();
    let by = fresh();
    let by_sh = fresh();
    let bit_idx = fresh();
    let mask_ptr = fresh();
    let mask_val = fresh();
    let shifted = fresh();
    let masked = fresh();
    let is_zero = fresh();
    let demote_lbl = fresh();
    let cont_lbl = fresh();

    // Demoted pixels branch to `cont_lbl` rather than returning immediately so surviving 2x2 quad
    // neighbors preserve exact `dFdx`/`dFdy` and implicit-LOD derivatives (plan §4.1).
    let prologue_insts = vec![
        make_inst(op::LOAD, &[vec4_f32_ty, fc_val, frag_coord_var]),
        make_inst(op::COMPOSITE_EXTRACT, &[f32_ty, fc_x, fc_val, 0]),
        make_inst(op::COMPOSITE_EXTRACT, &[f32_ty, fc_y, fc_val, 1]),
        make_inst(op::CONVERT_F_TO_U, &[u32_ty, ux, fc_x]),
        make_inst(op::CONVERT_F_TO_U, &[u32_ty, uy, fc_y]),
        make_inst(op::BITWISE_AND, &[u32_ty, bx, ux, c_one]),
        make_inst(op::BITWISE_AND, &[u32_ty, by, uy, c_one]),
        make_inst(op::SHIFT_LEFT_LOGICAL, &[u32_ty, by_sh, by, c_one]),
        make_inst(op::BITWISE_OR, &[u32_ty, bit_idx, bx, by_sh]),
        make_inst(op::ACCESS_CHAIN, &[ptr_mask_u32_ty, mask_ptr, mask_var, c_member]),
        make_inst(op::LOAD, &[u32_ty, mask_val, mask_ptr]),
        make_inst(op::SHIFT_RIGHT_LOGICAL, &[u32_ty, shifted, mask_val, bit_idx]),
        make_inst(op::BITWISE_AND, &[u32_ty, masked, shifted, c_one]),
        make_inst(op::I_EQUAL, &[bool_ty, is_zero, masked, c_zero]),
        make_inst(op::SELECTION_MERGE, &[cont_lbl, 0]),
        make_inst(op::BRANCH_CONDITIONAL, &[is_zero, demote_lbl, cont_lbl]),
        make_inst(op::LABEL, &[demote_lbl]),
        make_inst(op::DEMOTE_TO_HELPER_INVOCATION, &[]),
        make_inst(op::BRANCH, &[cont_lbl]),
        make_inst(op::LABEL, &[cont_lbl]),
    ];

    // Locate entry label & insertion point after Function OpVariables (skipping interleaved OpLine/OpNoLine).
    let mut in_entry = false;
    let mut orig_entry_lbl: Option<u32> = None;
    let mut insert_prologue_at: Option<usize> = None;
    let mut i = 0usize;
    while i < insts.len() {
        let opc = (insts[i][0] & 0xFFFF) as u16;
        if opc == op::FUNCTION && insts[i].len() >= 3 && insts[i][2] == entry_func {
            in_entry = true;
            i += 1;
            continue;
        }
        if in_entry {
            if opc == op::LABEL && insts[i].len() >= 2 {
                orig_entry_lbl = Some(insts[i][1]);
                let mut j = i + 1;
                while j < insts.len() {
                    let jopc = (insts[j][0] & 0xFFFF) as u16;
                    let is_fn_var =
                        jopc == op::VARIABLE && insts[j].len() >= 4 && insts[j][3] == STORAGE_FUNCTION;
                    if is_fn_var || jopc == OP_LINE || jopc == OP_NO_LINE {
                        j += 1;
                    } else {
                        break;
                    }
                }
                insert_prologue_at = Some(j);
                break;
            }
            if opc == op::FUNCTION_END {
                break;
            }
        }
        i += 1;
    }

    let (orig_entry_lbl, insert_prologue_at) = match (orig_entry_lbl, insert_prologue_at) {
        (Some(lbl), Some(pos)) => (lbl, pos),
        _ => {
            return Err(PipelineError::SampleMaskUnsupported(
                "fragment entry function has no entry block".into(),
            ));
        }
    };

    let prologue_len = prologue_insts.len();
    insts.splice(insert_prologue_at..insert_prologue_at, prologue_insts);

    // Rewrite OpPhi incoming-block operands in the entry function from `orig_entry_lbl` to `cont_lbl`.
    for inst in insts.iter_mut().skip(insert_prologue_at + prologue_len) {
        let opc = (inst[0] & 0xFFFF) as u16;
        if opc == op::FUNCTION_END {
            break;
        }
        if opc == op::PHI {
            let mut k = 4usize;
            while k < inst.len() {
                if inst[k] == orig_entry_lbl {
                    inst[k] = cont_lbl;
                }
                k += 2;
            }
        }
    }

    // Insert sections in exact SPIR-V §2.4 order:
    // 1. `new_globals` at end of section 9 (right before first OpFunction).
    let first_func_idx = insts
        .iter()
        .position(|inst| ((inst[0] & 0xFFFF) as u16) == op::FUNCTION)
        .unwrap_or(insts.len());
    insts.splice(first_func_idx..first_func_idx, new_globals);

    // 2. `new_scalar_types` at start of section 9 (BEFORE all existing OpTypeStruct definitions!).
    let first_global_idx = insts
        .iter()
        .position(|inst| !is_pre_global_opcode((inst[0] & 0xFFFF) as u16))
        .unwrap_or(insts.len());
    insts.splice(first_global_idx..first_global_idx, new_scalar_types);

    // 3. `new_decorations` at end of section 8 (annotations, strictly before section 9).
    insts.splice(first_global_idx..first_global_idx, new_decorations);

    // 4. OpExtension & OpCapability in sections 2 and 1.
    if !has_demote_ext {
        let ext_pos = insts
            .iter()
            .position(|inst| !matches!((inst[0] & 0xFFFF) as u16, op::CAPABILITY | op::EXTENSION))
            .unwrap_or(0);
        insts.insert(ext_pos, make_extension_inst("SPV_EXT_demote_to_helper_invocation"));
    }
    if !has_demote_cap {
        insts.insert(0, make_inst(op::CAPABILITY, &[cap::DEMOTE_TO_HELPER_INVOCATION_EXT]));
    }

    header[3] = next_id;
    let mut out = Vec::with_capacity(words.len() + 128);
    out.extend_from_slice(&header);
    for inst in &insts {
        out.extend_from_slice(inst);
    }

    verify_spirv_words(&out).map_err(|e| PipelineError::ShaderVerify(e.to_string()))?;
    Ok(out)
}

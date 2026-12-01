//! Stage 2 — Resource & Stage ABI Binding Layout.
//!
//! Maps [`ProgramMeta`] + [`SpecializationKey`] onto `vk-spv-ir` module globals, push constants,
//! `TailUbo128` (`Set 1, Binding 0`), Bindless Set 0 (`0..=29` incl. `R64ui` Binding 29),
//! `Workgroup` LDS with unconditional CS & MS OOB bounds checks, float controls, and stage I/O.

use rustc_hash::FxHashMap;
use vk_rdna_decode::{
    ComponentType, DB_DEPTH_BEFORE_SHADER, DB_DEPTH_STENCIL_EXPORT_MASK, ProgramHeader,
    PsInputRecord,
};
use vk_spv_ir::{
    BuiltIn, ExecutionMode, FuncId, InstFlags, IrBuilder, MemoryAccess, PushConstantTier,
    ShaderStage, SpecializationKey, StorageClass, StructMember, TypeId, ValueId, VarDecorations,
    WaveSize,
};

use crate::abi_mesh::{MsParamSlot, PosExportLayout};
use crate::cfg::CfgAnalysis;
use crate::error::CompileError;
use crate::stage_link::StageLinkMap;

/// Hardware/container metadata extracted from [`ProgramHeader`] or synthesized from [`SpecializationKey`].
#[derive(Clone, Debug)]
pub struct ProgramMeta {
    pub stage: ShaderStage,
    pub wave_size: WaveSize,
    pub lds_bytes: u32,
    pub num_threads: [u32; 3],
    pub user_sgprs: u8,
    pub compute_rsrc2: Option<u32>,
    pub db_shader_control: Option<u32>,
    pub spi_ps_input_addr: Option<u32>,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub mesh_topology: u8,
    pub osg1_targets: Vec<(u32, ComponentType, u8)>,
    pub ps_inputs: Vec<PsInputRecord>,
    pub vs_inputs: Vec<(u32, ComponentType)>,
    pub gs_inputs: Vec<(u8, u32)>,
    pub gs_outputs: Vec<(u8, u32)>,
    pub pos_layout: PosExportLayout,
    pub ms_per_prim_params: Vec<u8>,
    pub inline_vb_table_abi: bool,
    pub stage_link: Option<StageLinkMap>,
}

impl ProgramMeta {
    /// Derives default metadata from a [`SpecializationKey`] and pre-lowering [`CfgAnalysis`].
    pub fn from_key_and_cfg(key: &SpecializationKey, cfg: &CfgAnalysis) -> Self {
        let default_x = key.program_wave.lanes();
        let lds_bytes = if cfg.uses_lds && key.stage.has_workgroup_memory() {
            // Default 16 KiB (4096 dwords) when compiling raw machine code without a container header.
            16384
        } else {
            0
        };
        let mut osg1_targets = Vec::new();
        if key.stage == ShaderStage::Fragment {
            apply_key_mrt_int_masks(&mut osg1_targets, key.uint_mrt_mask, key.sint_mrt_mask);
        }
        Self {
            stage: key.stage,
            wave_size: key.program_wave,
            lds_bytes,
            num_threads: [default_x, 1, 1],
            user_sgprs: 32,
            compute_rsrc2: None,
            db_shader_control: None,
            spi_ps_input_addr: None,
            max_vertices: 64,
            max_primitives: 64,
            mesh_topology: 2, // Triangles
            osg1_targets,
            ps_inputs: Vec::new(),
            vs_inputs: Vec::new(),
            gs_inputs: Vec::new(),
            gs_outputs: Vec::new(),
            pos_layout: PosExportLayout::default(),
            ms_per_prim_params: Vec::new(),
            inline_vb_table_abi: false,
            stage_link: None,
        }
    }

    /// Extracts metadata from a decoded [`ProgramHeader`].
    pub fn from_header(header: &ProgramHeader<'_>, key: &SpecializationKey, cfg: &CfgAnalysis) -> Self {
        let mut num_threads = header.num_threads;
        if num_threads[0] == 0 {
            num_threads = [key.program_wave.lanes(), 1, 1];
        }
        let mut lds_bytes = header.lds_bytes;
        if lds_bytes == 0 && cfg.uses_lds && key.stage.has_workgroup_memory() {
            lds_bytes = 512;
        }
        let compute_rsrc2 = header.compute_rsrc2;
        let user_sgprs = if let Some(rsrc2) = compute_rsrc2 {
            let from_rsrc2 = ((rsrc2 >> 1) & 0x1F) as u8;
            if from_rsrc2 != 0 {
                // `COMPUTE_PGM_RSRC2[5:1]` is the authoritative hardware user-SGPR count.
                from_rsrc2
            } else if header.user_sgprs > 0 && header.user_sgprs < 32 {
                header.user_sgprs
            } else if rsrc2 != 0 {
                0
            } else if header.user_sgprs > 0 {
                header.user_sgprs
            } else {
                32
            }
        } else if header.user_sgprs > 0 {
            header.user_sgprs
        } else {
            32
        };
        let mut osg1_targets = Vec::new();
        for elem in &header.osg1 {
            if elem.system_value == 64 && elem.semantic_index < 8 {
                osg1_targets.push((elem.semantic_index, elem.component_type, elem.mask & 0xF));
            }
        }
        if key.stage == ShaderStage::Fragment {
            apply_key_mrt_int_masks(&mut osg1_targets, key.uint_mrt_mask, key.sint_mrt_mask);
        }
        osg1_targets.sort_by_key(|t| t.0);
        let mut vs_inputs: Vec<(u32, ComponentType)> = header
            .isg1
            .iter()
            .filter(|e| e.system_value == 0)
            .map(|e| (e.register, e.component_type))
            .collect();
        vs_inputs.sort_by_key(|t| t.0);
        vs_inputs.dedup_by_key(|t| t.0);
        let gs_inputs: Vec<(u8, u32)> = header
            .isg1
            .iter()
            .map(|e| (e.register as u8, e.system_value))
            .collect();
        let gs_outputs: Vec<(u8, u32)> = header
            .osg1
            .iter()
            .map(|e| (e.register as u8, e.system_value))
            .collect();
        // Derive `Pos(1..=3)` misc/clip/cull slots from both `OSG1` and `PSG1` (FSSM `clip_cntl`
        // fallback when DXBC `OSG1`/`PSG1` are absent is intentionally deferred).
        let pos_layout = PosExportLayout::from_signatures(&header.osg1, &header.psg1);
        let mut ms_per_prim_params: Vec<u8> = header
            .producer_outputs
            .iter()
            .filter(|o| o.is_per_primitive())
            .map(|o| o.param_index())
            .collect();
        for el in &header.psg1 {
            if el.system_value == 0 && !el.semantic.to_ascii_uppercase().starts_with("SV_") {
                let p = (el.register as u8) & 31;
                if !ms_per_prim_params.contains(&p) {
                    ms_per_prim_params.push(p);
                }
            }
        }
        ms_per_prim_params.sort_unstable();
        ms_per_prim_params.dedup();
        Self {
            stage: key.stage,
            wave_size: key.program_wave,
            lds_bytes,
            num_threads,
            user_sgprs,
            compute_rsrc2,
            db_shader_control: header.db_shader_control,
            spi_ps_input_addr: header.spi_ps_input_addr,
            max_vertices: header.max_vertices.max(1),
            max_primitives: header.max_primitives.max(1),
            mesh_topology: header.mesh_topology,
            osg1_targets,
            ps_inputs: header.ps_inputs.clone(),
            vs_inputs,
            gs_inputs,
            gs_outputs,
            pos_layout,
            ms_per_prim_params,
            inline_vb_table_abi: header.inline_vb_table_abi,
            stage_link: None,
        }
    }

    /// Declared LDS size in 32-bit dwords.
    #[inline]
    pub const fn lds_dwords(&self) -> u32 {
        self.lds_bytes.div_ceil(4)
    }

    /// True if `DB_SHADER_CONTROL` enables `DEPTH_BEFORE_SHADER` (bit 12) without depth/stencil export.
    #[inline]
    pub const fn early_depth(&self) -> bool {
        match self.db_shader_control {
            Some(v) => (v & DB_DEPTH_BEFORE_SHADER) != 0 && (v & DB_DEPTH_STENCIL_EXPORT_MASK) == 0,
            None => false,
        }
    }
}

/// Resource, push-constant, LDS, and stage I/O ABI state for one compiled shader module.
pub struct ShaderAbi {
    pub meta: ProgramMeta,
    pub pc_tier: PushConstantTier,
    pub lds_bounds: bool,
    pub push_constants: ValueId,
    pub tail_ubo: Option<ValueId>,
    pub lds_var: Option<ValueId>,
    pub lds_bound_dwords: u32,
    pub psb_u32_struct_ty: TypeId,
    pub psb_u32_ptr_ty: TypeId,
    pub psb_u32_elem_ptr_ty: TypeId,
    // Compute / Mesh builtins
    pub workgroup_id: Option<ValueId>,
    pub num_workgroups: Option<ValueId>,
    pub local_invocation_id: Option<ValueId>,
    pub local_invocation_index: Option<ValueId>,
    // Fragment builtins & outputs
    pub frag_coord: Option<ValueId>,
    pub helper_invocation: Option<ValueId>,
    pub mrt_outputs: [Option<(ValueId, TypeId)>; 8],
    pub frag_depth_out: Option<ValueId>,
    // Vertex builtins & outputs
    pub vertex_index: Option<ValueId>,
    pub base_vertex: Option<ValueId>,
    pub instance_index: Option<ValueId>,
    pub base_instance: Option<ValueId>,
    pub pos_out: Option<ValueId>,
    pub vs_clip_out: Option<ValueId>,
    pub vs_cull_out: Option<ValueId>,
    pub vs_layer_out: Option<ValueId>,
    pub vs_viewport_out: Option<ValueId>,
    pub param_outputs: [Option<ValueId>; 32],
    pub vs_input_vars: FxHashMap<u32, (ValueId, TypeId)>,
    // MeshEXT staging (`Workgroup`) & outputs (strictly `%ms_cull` before `%ms_out_vtx`)
    pub ms_counts_wg: Option<ValueId>,
    pub ms_prim_written_wg: Option<ValueId>,
    pub ms_vtx_pos_wg: Option<ValueId>,
    pub ms_prim_packed_wg: Option<ValueId>,
    pub ms_cull_out: Option<ValueId>,
    pub ms_prim_indices_out: Option<ValueId>,
    pub ms_vtx_pos_out: Option<ValueId>,
    pub ms_clip_member: Option<u32>,
    pub ms_cull_member: Option<u32>,
    pub ms_layer_out: Option<ValueId>,
    pub ms_viewport_out: Option<ValueId>,
    pub ms_params: FxHashMap<u8, MsParamSlot>,
    pub ms_clip_locals: Vec<ValueId>,
    pub ms_cull_locals: Vec<ValueId>,
    pub ms_layer_local: Option<ValueId>,
    pub ms_viewport_local: Option<ValueId>,
    // Uniform BarrierRounds / Wave64EmulateRounds termination flag (`Workgroup u32`)
    pub wg_any_alive: Option<ValueId>,
    // Lazy Bindless Set 0 (`0..=29`) cache keyed by binding index
    pub bindless_vars: FxHashMap<u32, (ValueId, TypeId)>,
    // Typed sampled image aliases keyed by `(binding, cls)` where `cls`: 0=float, 1=uint, 2=sint.
    pub bindless_typed_sampled: FxHashMap<(u32, u8), (ValueId, TypeId)>,
    // Outlined `%desc_lookup_fn` `(func_id, ret_ty)` for Set 0 Binding 2 open-addressed hash table.
    pub desc_lookup_fn: Option<(FuncId, TypeId)>,
    // Lazy Private 512-bit format classification mask tables `(uint_mask_var, sint_mask_var)`.
    pub fmt_int_mask_vars: Option<(ValueId, ValueId)>,
    // Lazy formatted buffer decode/encode helper functions & Private tables.
    pub fmt_desc_tab_var: Option<ValueId>,
    pub fmt_enc_tab_var: Option<ValueId>,
    pub fmt_size_tab_var: Option<ValueId>,
    pub fmt_norm_rep_lo_var: Option<ValueId>,
    pub fmt_norm_rep_hi_var: Option<ValueId>,
    pub fmt_norm_fn: Option<FuncId>,
    pub fmt_dec_fn: Option<FuncId>,
    pub fmt_enc_fn: Option<FuncId>,
    // Outlined formatted buffer load/store helpers `[non_coherent, coherent]` (loads specialized by ncomp 1..=4).
    pub fmt_load_fns: [[Option<FuncId>; 4]; 2],
    pub fmt_store_fns: [Option<FuncId>; 2],
    // Outlined BVH4 ray intersection helper (`image_bvh*_intersect_ray`).
    pub bvh_intersect_fn: Option<FuncId>,
    // Cached non-Block `OpTypeStruct(u32, u32)` for `OpIAddCarry`/`OpISubBorrow`.
    pub carry_pair_ty: Option<TypeId>,
    // Cached `OpSpecConstant` values for literal S# sampler bypass slots (`slot -> ValueId`).
    pub literal_sampler_specs: FxHashMap<u32, ValueId>,
}

impl ShaderAbi {
    /// Initializes module execution modes, push constants, LDS, and required stage globals.
    pub fn init(
        b: &mut IrBuilder,
        meta: ProgramMeta,
        key: &SpecializationKey,
        cfg: &CfgAnalysis,
    ) -> Result<Self, CompileError> {
        b.set_spirv_version(key.spirv_version);
        b.set_wave_lowering_mode(key.wave_mode);

        // Float controls execution modes (never `ContractionOff`).
        if key.float_controls.preserve_sz_inf_nan_32 {
            b.add_execution_mode(ExecutionMode::SignedZeroInfNanPreserve(32));
        }
        if key.float_controls.ftz32 && !cfg.disables_ftz32 {
            b.add_execution_mode(ExecutionMode::DenormFlushToZero(32));
        }
        if key.float_controls.denorm_preserve_16 {
            b.add_execution_mode(ExecutionMode::DenormPreserve(16));
        }

        // PhysicalStorageBuffer u32 Block struct (zero Int64 types!).
        let u32_ty = b.ty_u32();
        let psb_u32_struct_ty = b.ty_struct(
            Some("PsbU32"),
            vec![StructMember::with_offset(u32_ty, 0)],
            true,
        );
        let psb_u32_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, psb_u32_struct_ty);
        let psb_u32_elem_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, u32_ty);

        // Push constants: Full160 (40 dwords = 160 B) or TailUbo128 (32 dwords = 128 B).
        let pc_dwords = match key.pc_tier {
            PushConstantTier::Full160 => 40u32,
            PushConstantTier::TailUbo128 => 32u32,
        };
        let pc_len = b.const_u32(pc_dwords);
        let pc_arr_ty = b.ty_array(u32_ty, pc_len, Some(4));
        let pc_struct_ty = b.ty_struct(
            Some("PushConstants"),
            vec![StructMember::with_offset(pc_arr_ty, 0)],
            true,
        );
        let (_, push_constants) = b.add_global(
            StorageClass::PushConstant,
            pc_struct_ty,
            VarDecorations::default(),
            Some("pc"),
        );

        // Workgroup LDS (unconditional bounds cap for CS & MS).
        let lds_dwords = meta.lds_dwords();
        if meta.lds_bytes > key.max_shared_memory {
            return Err(CompileError::SharedMemoryExceeded {
                required_bytes: meta.lds_bytes,
                limit_bytes: key.max_shared_memory,
            });
        }
        let lds_bound_dwords = lds_dwords.min(16384);
        let lds_var = if meta.stage.has_workgroup_memory() && lds_bound_dwords > 0 {
            let lds_len = b.const_u32(lds_bound_dwords);
            let lds_arr_ty = b.ty_array(u32_ty, lds_len, None);
            let (_, v) = b.add_global(
                StorageClass::Workgroup,
                lds_arr_ty,
                VarDecorations::default(),
                Some("lds"),
            );
            Some(v)
        } else {
            None
        };

        let mut abi = Self {
            meta,
            pc_tier: key.pc_tier,
            lds_bounds: key.lds_bounds,
            push_constants,
            tail_ubo: None,
            lds_var,
            lds_bound_dwords,
            psb_u32_struct_ty,
            psb_u32_ptr_ty,
            psb_u32_elem_ptr_ty,
            workgroup_id: None,
            num_workgroups: None,
            local_invocation_id: None,
            local_invocation_index: None,
            frag_coord: None,
            helper_invocation: None,
            mrt_outputs: [None; 8],
            frag_depth_out: None,
            vertex_index: None,
            base_vertex: None,
            instance_index: None,
            base_instance: None,
            pos_out: None,
            vs_clip_out: None,
            vs_cull_out: None,
            vs_layer_out: None,
            vs_viewport_out: None,
            param_outputs: [None; 32],
            vs_input_vars: FxHashMap::default(),
            ms_counts_wg: None,
            ms_prim_written_wg: None,
            ms_vtx_pos_wg: None,
            ms_prim_packed_wg: None,
            ms_cull_out: None,
            ms_prim_indices_out: None,
            ms_vtx_pos_out: None,
            ms_clip_member: None,
            ms_cull_member: None,
            ms_layer_out: None,
            ms_viewport_out: None,
            ms_params: FxHashMap::default(),
            ms_clip_locals: Vec::new(),
            ms_cull_locals: Vec::new(),
            ms_layer_local: None,
            ms_viewport_local: None,
            wg_any_alive: None,
            bindless_vars: FxHashMap::default(),
            bindless_typed_sampled: FxHashMap::default(),
            desc_lookup_fn: None,
            fmt_int_mask_vars: None,
            fmt_desc_tab_var: None,
            fmt_enc_tab_var: None,
            fmt_size_tab_var: None,
            fmt_norm_rep_lo_var: None,
            fmt_norm_rep_hi_var: None,
            fmt_norm_fn: None,
            fmt_dec_fn: None,
            fmt_enc_fn: None,
            fmt_load_fns: [[None; 4]; 2],
            fmt_store_fns: [None, None],
            bvh_intersect_fn: None,
            carry_pair_ty: None,
            literal_sampler_specs: FxHashMap::default(),
        };

        abi.init_stage_globals(b, key)?;
        Ok(abi)
    }

    fn init_stage_globals(
        &mut self,
        b: &mut IrBuilder,
        key: &SpecializationKey,
    ) -> Result<(), CompileError> {
        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let v3u32_ty = b.ty_vec(u32_ty, 3);
        let v4f32_ty = b.ty_vec(f32_ty, 4);

        match self.meta.stage {
            ShaderStage::Compute => {
                let [tx, ty, tz] = self.meta.num_threads;
                b.add_execution_mode(ExecutionMode::LocalSize(tx.max(1), ty.max(1), tz.max(1)));
                let (_, wg) = b.add_global(
                    StorageClass::Input,
                    v3u32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::WorkgroupId),
                        ..Default::default()
                    },
                    Some("gl_WorkGroupID"),
                );
                let (_, lid) = b.add_global(
                    StorageClass::Input,
                    v3u32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::LocalInvocationId),
                        ..Default::default()
                    },
                    Some("gl_LocalInvocationID"),
                );
                let (_, lidx) = b.add_global(
                    StorageClass::Input,
                    u32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::LocalInvocationIndex),
                        ..Default::default()
                    },
                    Some("gl_LocalInvocationIndex"),
                );
                self.workgroup_id = Some(wg);
                self.local_invocation_id = Some(lid);
                self.local_invocation_index = Some(lidx);
            }
            ShaderStage::Fragment => {
                b.add_execution_mode(ExecutionMode::OriginUpperLeft);
                // EarlyFragmentTests from DB_SHADER_CONTROL bit 12 — strictly stripped for
                // OMSetSampleMaskX masked twin (sample_mask_demote).
                if key.early_depth && self.meta.early_depth() && !key.sample_mask_demote {
                    b.add_execution_mode(ExecutionMode::EarlyFragmentTests);
                }
                let (_, fc) = b.add_global(
                    StorageClass::Input,
                    v4f32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::FragCoord),
                        ..Default::default()
                    },
                    Some("gl_FragCoord"),
                );
                self.frag_coord = Some(fc);
            }
            ShaderStage::Vertex => {
                let i32_ty = b.ty_i32();
                let (_, vi) = b.add_global(
                    StorageClass::Input,
                    i32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::VertexIndex),
                        ..Default::default()
                    },
                    Some("gl_VertexIndex"),
                );
                let (_, bv) = b.add_global(
                    StorageClass::Input,
                    i32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::BaseVertex),
                        ..Default::default()
                    },
                    Some("gl_BaseVertex"),
                );
                let (_, ii) = b.add_global(
                    StorageClass::Input,
                    i32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::InstanceIndex),
                        ..Default::default()
                    },
                    Some("gl_InstanceIndex"),
                );
                let (_, bi) = b.add_global(
                    StorageClass::Input,
                    i32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::BaseInstance),
                        ..Default::default()
                    },
                    Some("gl_BaseInstance"),
                );
                self.vertex_index = Some(vi);
                self.base_vertex = Some(bv);
                self.instance_index = Some(ii);
                self.base_instance = Some(bi);
            }
            ShaderStage::Geometry => {
                b.add_execution_mode(ExecutionMode::Triangles);
                b.add_execution_mode(ExecutionMode::OutputTriangleStrip);
                b.add_execution_mode(ExecutionMode::OutputVertices(self.meta.max_vertices.max(3)));
            }
            ShaderStage::Mesh => {
                let [tx, ty, tz] = self.meta.num_threads;
                let max_v = self.meta.max_vertices.max(1);
                let max_p = self.meta.max_primitives.max(1);
                b.add_execution_mode(ExecutionMode::LocalSize(tx.max(1), ty.max(1), tz.max(1)));
                b.add_execution_mode(ExecutionMode::OutputVertices(max_v));
                b.add_execution_mode(ExecutionMode::OutputPrimitivesEXT(max_p));
                if self.meta.mesh_topology == 1 {
                    b.add_execution_mode(ExecutionMode::OutputLinesEXT);
                } else {
                    b.add_execution_mode(ExecutionMode::OutputTrianglesEXT);
                }
                let (_, wg) = b.add_global(
                    StorageClass::Input,
                    v3u32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::WorkgroupId),
                        ..Default::default()
                    },
                    Some("gl_WorkGroupID"),
                );
                let (_, nwg) = b.add_global(
                    StorageClass::Input,
                    v3u32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::NumWorkgroups),
                        ..Default::default()
                    },
                    Some("gl_NumWorkGroups"),
                );
                let (_, lidx) = b.add_global(
                    StorageClass::Input,
                    u32_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::LocalInvocationIndex),
                        ..Default::default()
                    },
                    Some("gl_LocalInvocationIndex"),
                );
                self.workgroup_id = Some(wg);
                self.num_workgroups = Some(nwg);
                self.local_invocation_index = Some(lidx);

                // Workgroup mesh count, written-primitive, and staged vertex/primitive arrays
                // (all Output stores happen strictly AFTER OpSetMeshOutputsEXT in emit_mesh_epilogue!).
                let c2 = b.const_u32(2);
                let cnt_arr = b.ty_array(u32_ty, c2, None);
                let (_, ms_cnt) = b.add_global(
                    StorageClass::Workgroup,
                    cnt_arr,
                    VarDecorations::default(),
                    Some("ms_counts"),
                );
                let cp = b.const_u32(max_p);
                let cv = b.const_u32(max_v);
                let pw_arr = b.ty_array(u32_ty, cp, None);
                let (_, ms_pw) = b.add_global(
                    StorageClass::Workgroup,
                    pw_arr,
                    VarDecorations::default(),
                    Some("ms_prim_written"),
                );
                let vtx_stage_arr = b.ty_array(v4f32_ty, cv, None);
                let (_, ms_vtx_wg) = b.add_global(
                    StorageClass::Workgroup,
                    vtx_stage_arr,
                    VarDecorations::default(),
                    Some("ms_vtx_pos_wg"),
                );
                let prim_stage_arr = b.ty_array(u32_ty, cp, None);
                let (_, ms_prim_wg) = b.add_global(
                    StorageClass::Workgroup,
                    prim_stage_arr,
                    VarDecorations::default(),
                    Some("ms_prim_packed_wg"),
                );
                self.ms_counts_wg = Some(ms_cnt);
                self.ms_prim_written_wg = Some(ms_pw);
                self.ms_vtx_pos_wg = Some(ms_vtx_wg);
                self.ms_prim_packed_wg = Some(ms_prim_wg);

                // STRICT ORDERING INVARIANT: `%ms_cull` MUST be declared before `%ms_out_vtx`!
                let bool_ty = b.ty_bool();
                let cull_arr_ty = b.ty_array(bool_ty, cp, None);
                let (_, ms_cull) = b.add_global(
                    StorageClass::Output,
                    cull_arr_ty,
                    VarDecorations {
                        builtin: Some(BuiltIn::CullPrimitiveEXT),
                        per_primitive_ext: true,
                        ..Default::default()
                    },
                    Some("ms_cull"),
                );
                let (prim_arr_ty, prim_builtin) = if self.meta.mesh_topology == 1 {
                    let v2u32_ty = b.ty_vec(u32_ty, 2);
                    (
                        b.ty_array(v2u32_ty, cp, None),
                        BuiltIn::PrimitiveLineIndicesEXT,
                    )
                } else {
                    (
                        b.ty_array(v3u32_ty, cp, None),
                        BuiltIn::PrimitiveTriangleIndicesEXT,
                    )
                };
                let (_, ms_tri) = b.add_global(
                    StorageClass::Output,
                    prim_arr_ty,
                    VarDecorations {
                        builtin: Some(prim_builtin),
                        ..Default::default()
                    },
                    Some("ms_prim_indices"),
                );
                let mut vtx_members =
                    vec![StructMember::with_builtin(v4f32_ty, BuiltIn::Position)];
                if self.meta.pos_layout.clip_count > 0 {
                    self.ms_clip_member = Some(vtx_members.len() as u32);
                    let cn = b.const_u32(self.meta.pos_layout.clip_count);
                    let clip_arr = b.ty_array(f32_ty, cn, None);
                    vtx_members.push(StructMember::with_builtin(clip_arr, BuiltIn::ClipDistance));
                }
                if self.meta.pos_layout.cull_count > 0 {
                    self.ms_cull_member = Some(vtx_members.len() as u32);
                    let cn = b.const_u32(self.meta.pos_layout.cull_count);
                    let cull_arr = b.ty_array(f32_ty, cn, None);
                    vtx_members.push(StructMember::with_builtin(cull_arr, BuiltIn::CullDistance));
                }
                let vtx_struct_ty = b.ty_struct(Some("MsVertexOut"), vtx_members, true);
                let vtx_arr_ty = b.ty_array(vtx_struct_ty, cv, None);
                let (_, ms_vtx) = b.add_global(
                    StorageClass::Output,
                    vtx_arr_ty,
                    VarDecorations::default(),
                    Some("ms_out_vtx"),
                );
                self.ms_cull_out = Some(ms_cull);
                self.ms_prim_indices_out = Some(ms_tri);
                self.ms_vtx_pos_out = Some(ms_vtx);
            }
        }
        Ok(())
    }

    /// Lazily declares `TailUbo128` at `Set 1, Binding 0` (`Uniform` block, 32 B = 8 scalar u32 fields).
    ///
    /// Uses 8 explicit `Offset`-decorated scalar `u32` members (`0, 4, 8, 12, 16, 20, 24, 28`) so
    /// std140 Uniform layout passes `spirv-val` without requiring `uniformBufferStandardLayout`.
    fn ensure_tail_ubo(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.tail_ubo {
            return v;
        }
        let u32_ty = b.ty_u32();
        let members = (0..8u32)
            .map(|i| StructMember::with_offset(u32_ty, i * 4))
            .collect();
        let st_ty = b.ty_struct(Some("TailUbo128"), members, true);
        let (_, v) = b.add_global(
            StorageClass::Uniform,
            st_ty,
            VarDecorations {
                descriptor_set: Some(1),
                binding: Some(0),
                ..Default::default()
            },
            Some("tail_ubo"),
        );
        self.tail_ubo = Some(v);
        v
    }

    /// Loads one 32-bit dword from push constants (`0..32` user SGPRs).
    pub fn load_pc_dword(&self, b: &mut IrBuilder, dword_idx: u32) -> ValueId {
        let u32_ty = b.ty_u32();
        let ptr_ty = b.ty_ptr(StorageClass::PushConstant, u32_ty);
        let c0 = b.const_u32(0);
        let ci = b.const_u32(dword_idx);
        let ptr = b.access_chain(ptr_ty, self.push_constants, &[c0, ci], InstFlags::NONE);
        b.load(u32_ty, ptr, MemoryAccess::NONE, InstFlags::NONE)
    }

    /// Loads one 32-bit dword from the tail region (`tail_dword` in `0..8`, i.e., byte offset `128 + 4*tail_dword`).
    ///
    /// Automatically dispatches between `Full160` push constants (`pc[32 + tail_dword]`) and
    /// `TailUbo128` (`Set 1, Binding 0`, `tail_ubo[tail_dword]`).
    pub fn load_tail_dword(&mut self, b: &mut IrBuilder, tail_dword: u32) -> ValueId {
        match self.pc_tier {
            PushConstantTier::Full160 => self.load_pc_dword(b, 32 + tail_dword),
            PushConstantTier::TailUbo128 => {
                let ubo = self.ensure_tail_ubo(b);
                let u32_ty = b.ty_u32();
                let ptr_ty = b.ty_ptr(StorageClass::Uniform, u32_ty);
                let ci = b.const_u32(tail_dword);
                let ptr = b.access_chain(ptr_ty, ubo, &[ci], InstFlags::NONE);
                b.load(u32_ty, ptr, MemoryAccess::NONE, InstFlags::NONE)
            }
        }
    }

    /// Reads the 64-bit `heap_base` as `(lo: u32, hi: u32)` (byte offset 128 in `Full160`, 0 in `TailUbo128`).
    pub fn load_heap_base_pair(&mut self, b: &mut IrBuilder) -> (ValueId, ValueId) {
        (self.load_tail_dword(b, 0), self.load_tail_dword(b, 1))
    }

    /// Reads the 64-bit `code_base` as `(lo: u32, hi: u32)` (byte offset 136 in `Full160`, 8 in `TailUbo128`).
    pub fn load_code_base_pair(&mut self, b: &mut IrBuilder) -> (ValueId, ValueId) {
        (self.load_tail_dword(b, 2), self.load_tail_dword(b, 3))
    }

    /// Reads the 64-bit `mesh_out_va` / VS inline vertex-buffer table VA as `(lo: u32, hi: u32)`
    /// (byte offset 144 in `Full160`, 16 in `TailUbo128`).
    pub fn load_mesh_out_va_pair(&mut self, b: &mut IrBuilder) -> (ValueId, ValueId) {
        (self.load_tail_dword(b, 4), self.load_tail_dword(b, 5))
    }

    /// Reads `user_pixel_mask` (`OMSetSampleMaskX` 4-bit 2x2 quad mask: offset 152 in `Full160`, 24 in `TailUbo128`).
    pub fn load_user_pixel_mask(&mut self, b: &mut IrBuilder) -> ValueId {
        self.load_tail_dword(b, 6)
    }

    /// Returns the module-shared `(u32, u32)` struct type used by `OpIAddCarry` / `OpISubBorrow`.
    pub fn ensure_carry_pair_ty(&mut self, b: &mut IrBuilder) -> TypeId {
        if let Some(ty) = self.carry_pair_ty {
            return ty;
        }
        let u32_ty = b.ty_u32();
        let ty = b.ty_struct(
            Some("CarryPair"),
            vec![StructMember::plain(u32_ty), StructMember::plain(u32_ty)],
            false,
        );
        self.carry_pair_ty = Some(ty);
        ty
    }

    /// Emits an unconditional OOB LDS bounds predicate `dword_idx < lds_bound_dwords` for CS/MS.
    pub fn lds_in_bounds(&self, b: &mut IrBuilder, dword_idx: ValueId) -> Option<ValueId> {
        if !self.lds_bounds || self.lds_bound_dwords == 0 {
            return None;
        }
        let bound = b.const_u32(self.lds_bound_dwords);
        Some(b.uless_than(dword_idx, bound))
    }
}

/// Applies PSO-derived Fragment MRT integer masks (`uint_mrt_mask` / `sint_mrt_mask`) onto
/// `osg1_targets` so raw native PS blobs (without DXBC `OSG1`) and integer RTV bindings always
/// declare matching `OpTypeVector %u32 4` / `OpTypeVector %i32 4` fragment outputs.
fn apply_key_mrt_int_masks(
    osg1_targets: &mut Vec<(u32, ComponentType, u8)>,
    uint_mrt_mask: u8,
    sint_mrt_mask: u8,
) {
    for mrt in 0..8u32 {
        let ctype = if ((uint_mrt_mask >> mrt) & 1) != 0 {
            ComponentType::Uint
        } else if ((sint_mrt_mask >> mrt) & 1) != 0 {
            ComponentType::Sint
        } else {
            continue;
        };
        if let Some(existing) = osg1_targets.iter_mut().find(|t| t.0 == mrt) {
            existing.1 = ctype;
        } else {
            osg1_targets.push((mrt, ctype, 0xF));
        }
    }
}

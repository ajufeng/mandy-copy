//! Mesh & Vertex shader position/misc/varying export layout (`Pos(1..=3)`, `Param(p)`,
//! `PerPrimitiveEXT`) and MeshEXT prologue/epilogue emission.

use rustc_hash::FxHashMap;
use vk_rdna_decode::SignatureElement;
use vk_spv_ir::{
    BuiltIn, InstFlags, IrBuilder, MemoryAccess, MemorySemantics, Scope, SelectionControl,
    ShaderStage, StorageClass, ValueId, VarDecorations,
};

use crate::abi::ShaderAbi;

/// Target built-in slot for a `Pos(1..=3)` export component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PosSlotTarget {
    Clip(u32),
    Cull(u32),
}

/// Hardware `Pos(1..=3)` export layout derived from DXBC `OSG1` system values.
///
/// Matches RDNA2 / GFX10 `ac_nir_export_position` ABI:
/// - `pos0` = `SV_Position`
/// - If any misc output (`Layer` / `ViewportIndex` / `ShadingRate`) is active, `pos1` holds
///   the misc vector (`z[10:0] = Layer`, `z[19:16] = ViewportIndex`) and clip/cull distances
///   start at `pos2`; otherwise clip/cull distances start at `pos1`.
/// - Clip distances precede cull distances, packed contiguously across 4-component pos exports
///   (up to 8 total).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PosExportLayout {
    pub has_misc: bool,
    pub has_layer: bool,
    pub has_viewport: bool,
    pub clip_count: u32,
    pub cull_count: u32,
    pub slots: FxHashMap<(u8, u8), PosSlotTarget>,
}

impl PosExportLayout {
    /// Builds the `Pos(1..=3)` component map from DXBC `OSG1` and `PSG1` signature elements.
    ///
    /// In D3D12 SM6.5 Mesh Shaders, per-primitive system values `SV_RenderTargetArrayIndex` (4),
    /// `SV_ViewportArrayIndex` (5), and `SV_ShadingRate` (23) live in `PSG1`, whereas Vertex
    /// Shaders place them in `OSG1`. Clip/cull distances (2/3) come from `OSG1`.
    /// (Note: FSSM `clip_cntl` fallback when DXBC `OSG1`/`PSG1` are absent is deferred.)
    pub fn from_signatures(osg1: &[SignatureElement], psg1: &[SignatureElement]) -> Self {
        let mut has_layer = false;
        let mut has_viewport = false;
        let mut has_misc = false;
        let mut clip_elems: Vec<(u32, u32, u8)> = Vec::new();
        let mut cull_elems: Vec<(u32, u32, u8)> = Vec::new();

        for el in osg1 {
            match el.system_value {
                2 => clip_elems.push((el.semantic_index, el.register, el.mask & 0xF)),
                3 => cull_elems.push((el.semantic_index, el.register, el.mask & 0xF)),
                4 => {
                    has_layer = true;
                    has_misc = true;
                }
                5 => {
                    has_viewport = true;
                    has_misc = true;
                }
                23 => {
                    has_misc = true;
                }
                _ => {}
            }
        }
        for el in psg1 {
            match el.system_value {
                4 => {
                    has_layer = true;
                    has_misc = true;
                }
                5 => {
                    has_viewport = true;
                    has_misc = true;
                }
                23 => {
                    has_misc = true;
                }
                _ => {}
            }
        }
        clip_elems.sort_unstable();
        cull_elems.sort_unstable();

        let mut flat_slots: Vec<PosSlotTarget> = Vec::new();
        let mut clip_n = 0u32;
        for &(_, _, mask) in &clip_elems {
            for c in 0..4u8 {
                if ((mask >> c) & 1) != 0 && flat_slots.len() < 8 {
                    flat_slots.push(PosSlotTarget::Clip(clip_n));
                    clip_n += 1;
                }
            }
        }
        let mut cull_n = 0u32;
        for &(_, _, mask) in &cull_elems {
            for c in 0..4u8 {
                if ((mask >> c) & 1) != 0 && flat_slots.len() < 8 {
                    flat_slots.push(PosSlotTarget::Cull(cull_n));
                    cull_n += 1;
                }
            }
        }

        let base_pos: u8 = if has_misc { 2 } else { 1 };
        let mut slots = FxHashMap::default();
        for (k, &target) in flat_slots.iter().enumerate() {
            let p = base_pos + (k / 4) as u8;
            let comp = (k % 4) as u8;
            slots.insert((p, comp), target);
        }

        Self {
            has_misc,
            has_layer,
            has_viewport,
            clip_count: clip_n,
            cull_count: cull_n,
            slots,
        }
    }
}

/// Staged MeshEXT `Param(p)` output slot (per-vertex or `PerPrimitiveEXT`).
#[derive(Clone, Copy, Debug)]
pub struct MsParamSlot {
    pub local_var: ValueId,
    pub out_var: ValueId,
    pub per_primitive: bool,
    pub location: u32,
}

impl ShaderAbi {
    /// Lazily declares a MeshEXT per-vertex or `PerPrimitiveEXT` `Param(p)` output array
    /// plus its `StorageClass::Function` per-thread staging variable.
    pub fn ensure_ms_param_output(&mut self, b: &mut IrBuilder, param: u8) -> MsParamSlot {
        let p = param & 31;
        if let Some(&slot) = self.ms_params.get(&p) {
            return slot;
        }
        let link_entry = self
            .meta
            .stage_link
            .as_ref()
            .and_then(|l| l.producer_entry(p));
        let per_primitive = link_entry.map_or_else(
            || self.meta.ms_per_prim_params.contains(&p),
            |e| e.per_primitive,
        );
        let location = link_entry.map_or(u32::from(p), |e| e.location);

        let f32_ty = b.ty_f32();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let f0 = b.const_f32(0.0);
        let zero_v4 = b.const_composite(v4f32_ty, &[f0, f0, f0, f0]);
        let cur_func = b.current_func();
        let (_, local_var) = b.module_mut().add_local_var(
            cur_func,
            v4f32_ty,
            Some(format!("ms_param{p}_local")),
            Some(zero_v4),
        );

        let arr_len = if per_primitive {
            b.const_u32(self.meta.max_primitives.max(1))
        } else {
            b.const_u32(self.meta.max_vertices.max(1))
        };
        let arr_ty = b.ty_array(v4f32_ty, arr_len, None);
        let name = if per_primitive {
            format!("ms_out_prim_param{p}")
        } else {
            format!("ms_out_param{p}")
        };
        let (_, out_var) = b.add_global(
            StorageClass::Output,
            arr_ty,
            VarDecorations {
                location: Some(location),
                per_primitive_ext: per_primitive,
                ..Default::default()
            },
            Some(&name),
        );

        let slot = MsParamSlot {
            local_var,
            out_var,
            per_primitive,
            location,
        };
        self.ms_params.insert(p, slot);
        slot
    }

    /// Lazily declares `ClipDistance` array output for Vertex shaders.
    pub fn ensure_vs_clip_output(&mut self, b: &mut IrBuilder) -> Option<ValueId> {
        if self.meta.pos_layout.clip_count == 0 {
            return None;
        }
        if let Some(v) = self.vs_clip_out {
            return Some(v);
        }
        let f32_ty = b.ty_f32();
        let cn = b.const_u32(self.meta.pos_layout.clip_count);
        let arr_ty = b.ty_array(f32_ty, cn, None);
        let (_, var) = b.add_global(
            StorageClass::Output,
            arr_ty,
            VarDecorations {
                builtin: Some(BuiltIn::ClipDistance),
                ..Default::default()
            },
            Some("gl_ClipDistance"),
        );
        self.vs_clip_out = Some(var);
        Some(var)
    }

    /// Lazily declares `CullDistance` array output for Vertex shaders.
    pub fn ensure_vs_cull_output(&mut self, b: &mut IrBuilder) -> Option<ValueId> {
        if self.meta.pos_layout.cull_count == 0 {
            return None;
        }
        if let Some(v) = self.vs_cull_out {
            return Some(v);
        }
        let f32_ty = b.ty_f32();
        let cn = b.const_u32(self.meta.pos_layout.cull_count);
        let arr_ty = b.ty_array(f32_ty, cn, None);
        let (_, var) = b.add_global(
            StorageClass::Output,
            arr_ty,
            VarDecorations {
                builtin: Some(BuiltIn::CullDistance),
                ..Default::default()
            },
            Some("gl_CullDistance"),
        );
        self.vs_cull_out = Some(var);
        Some(var)
    }

    /// Lazily declares `BuiltIn::Layer` output for Vertex shaders.
    pub fn ensure_vs_layer_output(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.vs_layer_out {
            return v;
        }
        let i32_ty = b.ty_i32();
        let (_, var) = b.add_global(
            StorageClass::Output,
            i32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::Layer),
                ..Default::default()
            },
            Some("gl_Layer"),
        );
        self.vs_layer_out = Some(var);
        var
    }

    /// Lazily declares `BuiltIn::ViewportIndex` output for Vertex shaders.
    pub fn ensure_vs_viewport_output(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.vs_viewport_out {
            return v;
        }
        let i32_ty = b.ty_i32();
        let (_, var) = b.add_global(
            StorageClass::Output,
            i32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::ViewportIndex),
                ..Default::default()
            },
            Some("gl_ViewportIndex"),
        );
        self.vs_viewport_out = Some(var);
        var
    }

    /// Lazily allocates Function-local staging variables for MeshEXT `ClipDistance` / `CullDistance`.
    pub fn ensure_ms_clip_local(&mut self, b: &mut IrBuilder, idx: u32) -> ValueId {
        let f32_ty = b.ty_f32();
        let f0 = b.const_f32(0.0);
        let cur_func = b.current_func();
        while self.ms_clip_locals.len() <= idx as usize {
            let k = self.ms_clip_locals.len();
            let (_, lv) = b.module_mut().add_local_var(
                cur_func,
                f32_ty,
                Some(format!("ms_clip{k}_local")),
                Some(f0),
            );
            self.ms_clip_locals.push(lv);
        }
        self.ms_clip_locals[idx as usize]
    }

    /// Lazily allocates Function-local staging variables for MeshEXT `CullDistance`.
    pub fn ensure_ms_cull_local(&mut self, b: &mut IrBuilder, idx: u32) -> ValueId {
        let f32_ty = b.ty_f32();
        let f0 = b.const_f32(0.0);
        let cur_func = b.current_func();
        while self.ms_cull_locals.len() <= idx as usize {
            let k = self.ms_cull_locals.len();
            let (_, lv) = b.module_mut().add_local_var(
                cur_func,
                f32_ty,
                Some(format!("ms_cull{k}_local")),
                Some(f0),
            );
            self.ms_cull_locals.push(lv);
        }
        self.ms_cull_locals[idx as usize]
    }

    /// Lazily declares MeshEXT `PerPrimitiveEXT` `BuiltIn::Layer` output + Function local.
    pub fn ensure_ms_layer_local(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(lv) = self.ms_layer_local {
            return lv;
        }
        let i32_ty = b.ty_i32();
        let i0 = b.const_i32(0);
        let cur_func = b.current_func();
        let (_, lv) =
            b.module_mut()
                .add_local_var(cur_func, i32_ty, Some("ms_layer_local".into()), Some(i0));
        let cp = b.const_u32(self.meta.max_primitives.max(1));
        let arr_ty = b.ty_array(i32_ty, cp, None);
        let (_, out) = b.add_global(
            StorageClass::Output,
            arr_ty,
            VarDecorations {
                builtin: Some(BuiltIn::Layer),
                per_primitive_ext: true,
                ..Default::default()
            },
            Some("ms_out_layer"),
        );
        self.ms_layer_out = Some(out);
        self.ms_layer_local = Some(lv);
        lv
    }

    /// Lazily declares MeshEXT `PerPrimitiveEXT` `BuiltIn::ViewportIndex` output + Function local.
    pub fn ensure_ms_viewport_local(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(lv) = self.ms_viewport_local {
            return lv;
        }
        let i32_ty = b.ty_i32();
        let i0 = b.const_i32(0);
        let cur_func = b.current_func();
        let (_, lv) = b.module_mut().add_local_var(
            cur_func,
            i32_ty,
            Some("ms_viewport_local".into()),
            Some(i0),
        );
        let cp = b.const_u32(self.meta.max_primitives.max(1));
        let arr_ty = b.ty_array(i32_ty, cp, None);
        let (_, out) = b.add_global(
            StorageClass::Output,
            arr_ty,
            VarDecorations {
                builtin: Some(BuiltIn::ViewportIndex),
                per_primitive_ext: true,
                ..Default::default()
            },
            Some("ms_out_viewport"),
        );
        self.ms_viewport_out = Some(out);
        self.ms_viewport_local = Some(lv);
        lv
    }

    /// Emits the uniform MeshEXT prologue: zero-initializes `%ms_counts`, `%ms_prim_written`,
    /// `%ms_vtx_pos_wg`, and `%ms_prim_packed_wg` across all workgroup lanes using strided loops,
    /// then synchronizes with a workgroup barrier.
    pub fn emit_mesh_prologue(&self, b: &mut IrBuilder) {
        if self.meta.stage != ShaderStage::Mesh {
            return;
        }
        let (Some(ms_cnt), Some(ms_pw), Some(ms_vtx_wg), Some(ms_prim_wg), Some(lidx_var)) = (
            self.ms_counts_wg,
            self.ms_prim_written_wg,
            self.ms_vtx_pos_wg,
            self.ms_prim_packed_wg,
            self.local_invocation_index,
        ) else {
            return;
        };

        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let wg_u32_ptr = b.ty_ptr(StorageClass::Workgroup, u32_ty);
        let wg_v4_ptr = b.ty_ptr(StorageClass::Workgroup, v4f32_ty);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let [tx, ty, tz] = self.meta.num_threads;
        let wg_stride = b.const_u32(tx.max(1).saturating_mul(ty.max(1)).saturating_mul(tz.max(1)));
        let max_v = b.const_u32(self.meta.max_vertices.max(1));
        let max_p = b.const_u32(self.meta.max_primitives.max(1));
        let lidx = b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);

        // Single-lane zero-init of `ms_counts[0..2]`.
        let is_lane0 = b.iequal(lidx, c0);
        let c_blk = b.create_block(Some("ms_init_cnt"));
        let c_end = b.create_block(Some("ms_init_cnt_end"));
        b.selection_merge(c_end, SelectionControl::None);
        b.branch_cond(is_lane0, c_blk, c_end);

        b.switch_to_block(c_blk);
        let p0 = b.access_chain(wg_u32_ptr, ms_cnt, &[c0], InstFlags::NONE);
        let p1 = b.access_chain(wg_u32_ptr, ms_cnt, &[c1], InstFlags::NONE);
        b.store(p0, c0, MemoryAccess::NONE);
        b.store(p1, c0, MemoryAccess::NONE);
        b.branch(c_end);

        b.switch_to_block(c_end);
        let cur_func = b.current_func();
        let (_, i_var) =
            b.module_mut()
                .add_local_var(cur_func, u32_ty, Some("ms_init_i".to_string()), Some(c0));

        // Strided zero-init of `ms_prim_written` & `ms_prim_packed_wg`.
        b.store(i_var, lidx, MemoryAccess::NONE);
        let ph = b.create_block(Some("ms_init_ph"));
        let pb = b.create_block(Some("ms_init_pb"));
        let pc = b.create_block(Some("ms_init_pc"));
        let pm = b.create_block(Some("ms_init_pm"));
        b.branch(ph);
        b.switch_to_block(ph);
        let pi = b.load(u32_ty, i_var, MemoryAccess::NONE, InstFlags::NONE);
        let pcond = b.uless_than(pi, max_p);
        b.loop_merge(pm, pc, vk_spv_ir::LoopControl::None);
        b.branch_cond(pcond, pb, pm);
        b.switch_to_block(pb);
        let pw_p = b.access_chain(wg_u32_ptr, ms_pw, &[pi], InstFlags::NONE);
        let pp_p = b.access_chain(wg_u32_ptr, ms_prim_wg, &[pi], InstFlags::NONE);
        b.store(pw_p, c0, MemoryAccess::NONE);
        b.store(pp_p, c0, MemoryAccess::NONE);
        b.branch(pc);
        b.switch_to_block(pc);
        let pnext = b.iadd(pi, wg_stride);
        b.store(i_var, pnext, MemoryAccess::NONE);
        b.branch(ph);
        b.switch_to_block(pm);

        // Strided zero-init of `ms_vtx_pos_wg`.
        let f0 = b.const_f32(0.0);
        let zero_v4 = b.const_composite(v4f32_ty, &[f0, f0, f0, f0]);
        b.store(i_var, lidx, MemoryAccess::NONE);
        let vh = b.create_block(Some("ms_init_vh"));
        let vb = b.create_block(Some("ms_init_vb"));
        let vc = b.create_block(Some("ms_init_vc"));
        let vm = b.create_block(Some("ms_init_vm"));
        b.branch(vh);
        b.switch_to_block(vh);
        let vi = b.load(u32_ty, i_var, MemoryAccess::NONE, InstFlags::NONE);
        let vcond = b.uless_than(vi, max_v);
        b.loop_merge(vm, vc, vk_spv_ir::LoopControl::None);
        b.branch_cond(vcond, vb, vm);
        b.switch_to_block(vb);
        let vp = b.access_chain(wg_v4_ptr, ms_vtx_wg, &[vi], InstFlags::NONE);
        b.store(vp, zero_v4, MemoryAccess::NONE);
        b.branch(vc);
        b.switch_to_block(vc);
        let vnext = b.iadd(vi, wg_stride);
        b.store(i_var, vnext, MemoryAccess::NONE);
        b.branch(vh);
        b.switch_to_block(vm);

        b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );
    }

    /// Emits the uniform MeshEXT epilogue: workgroup barrier, single `OpSetMeshOutputsEXT`
    /// strictly BEFORE any `StorageClass::Output` store, strided vertex/primitive emission loops,
    /// per-vertex/per-primitive `Param(p)` and `Pos(1..=3)` flushes, and unwritten-primitive culling.
    pub fn emit_mesh_epilogue(&self, b: &mut IrBuilder) {
        if self.meta.stage != ShaderStage::Mesh {
            return;
        }
        let (
            Some(ms_cnt),
            Some(ms_pw),
            Some(ms_vtx_wg),
            Some(ms_prim_wg),
            Some(ms_cull),
            Some(ms_tri),
            Some(ms_vtx_out),
            Some(lidx_var),
        ) = (
            self.ms_counts_wg,
            self.ms_prim_written_wg,
            self.ms_vtx_pos_wg,
            self.ms_prim_packed_wg,
            self.ms_cull_out,
            self.ms_prim_indices_out,
            self.ms_vtx_pos_out,
            self.local_invocation_index,
        )
        else {
            return;
        };

        b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );

        let u32_ty = b.ty_u32();
        let i32_ty = b.ty_i32();
        let f32_ty = b.ty_f32();
        let bool_ty = b.ty_bool();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let wg_u32_ptr = b.ty_ptr(StorageClass::Workgroup, u32_ty);
        let wg_v4_ptr = b.ty_ptr(StorageClass::Workgroup, v4f32_ty);
        let out_v4_ptr = b.ty_ptr(StorageClass::Output, v4f32_ty);
        let out_f32_ptr = b.ty_ptr(StorageClass::Output, f32_ty);
        let out_i32_ptr = b.ty_ptr(StorageClass::Output, i32_ty);
        let out_bool_ptr = b.ty_ptr(StorageClass::Output, bool_ty);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c_true = b.const_bool(true);
        let c_false = b.const_bool(false);
        let [tx, ty, tz] = self.meta.num_threads;
        let wg_stride = b.const_u32(tx.max(1).saturating_mul(ty.max(1)).saturating_mul(tz.max(1)));
        let max_v = b.const_u32(self.meta.max_vertices.max(1));
        let max_p = b.const_u32(self.meta.max_primitives.max(1));

        let p_v = b.access_chain(wg_u32_ptr, ms_cnt, &[c0], InstFlags::NONE);
        let p_p = b.access_chain(wg_u32_ptr, ms_cnt, &[c1], InstFlags::NONE);
        let v_raw = b.load(u32_ty, p_v, MemoryAccess::NONE, InstFlags::NONE);
        let p_raw = b.load(u32_ty, p_p, MemoryAccess::NONE, InstFlags::NONE);
        let v_cnt = b.glsl(u32_ty, vk_spv_ir::GlslOp::UMin, &[v_raw, max_v], InstFlags::NONE);
        let p_cnt = b.glsl(u32_ty, vk_spv_ir::GlslOp::UMin, &[p_raw, max_p], InstFlags::NONE);

        // STRICT VK_EXT_mesh_shader INVARIANT: OpSetMeshOutputsEXT BEFORE any Output store!
        b.set_mesh_outputs(v_cnt, p_cnt);

        let mli = b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
        let cur_func = b.current_func();
        let (_, idx_var) =
            b.module_mut()
                .add_local_var(cur_func, u32_ty, Some("ms_ep_i".to_string()), Some(c0));

        // 1. Strided vertex copy: `ms_vtx_pos_out[v].Position = ms_vtx_pos_wg[v]`.
        b.store(idx_var, mli, MemoryAccess::NONE);
        let vh = b.create_block(Some("ms_ep_vh"));
        let vb = b.create_block(Some("ms_ep_vb"));
        let vc = b.create_block(Some("ms_ep_vc"));
        let vm = b.create_block(Some("ms_ep_vm"));
        b.branch(vh);
        b.switch_to_block(vh);
        let vi = b.load(u32_ty, idx_var, MemoryAccess::NONE, InstFlags::NONE);
        let in_v = b.uless_than(vi, v_cnt);
        b.loop_merge(vm, vc, vk_spv_ir::LoopControl::None);
        b.branch_cond(in_v, vb, vm);
        b.switch_to_block(vb);
        let vsrc = b.access_chain(wg_v4_ptr, ms_vtx_wg, &[vi], InstFlags::NONE);
        let vpos = b.load(v4f32_ty, vsrc, MemoryAccess::NONE, InstFlags::NONE);
        let vdst = b.access_chain(out_v4_ptr, ms_vtx_out, &[vi, c0], InstFlags::NONE);
        b.store(vdst, vpos, MemoryAccess::NONE);
        b.branch(vc);
        b.switch_to_block(vc);
        let vnext = b.iadd(vi, wg_stride);
        b.store(idx_var, vnext, MemoryAccess::NONE);
        b.branch(vh);
        b.switch_to_block(vm);

        // 1b. Per-vertex `Param(p)` and `ClipDistance`/`CullDistance` flush (`if mli < v_cnt`).
        let mut sorted_params: Vec<u8> = self.ms_params.keys().copied().collect();
        sorted_params.sort_unstable();
        let has_vtx_extras = sorted_params
            .iter()
            .any(|p| !self.ms_params[p].per_primitive)
            || !self.ms_clip_locals.is_empty()
            || !self.ms_cull_locals.is_empty();
        if has_vtx_extras {
            let mli_in_v = b.uless_than(mli, v_cnt);
            let vt = b.create_block(Some("ms_ep_vextra"));
            let ve = b.create_block(Some("ms_ep_vextra_end"));
            b.selection_merge(ve, SelectionControl::None);
            b.branch_cond(mli_in_v, vt, ve);
            b.switch_to_block(vt);
            for &p in &sorted_params {
                let slot = self.ms_params[&p];
                if !slot.per_primitive {
                    let val = b.load(v4f32_ty, slot.local_var, MemoryAccess::NONE, InstFlags::NONE);
                    let dst = b.access_chain(out_v4_ptr, slot.out_var, &[mli], InstFlags::NONE);
                    b.store(dst, val, MemoryAccess::NONE);
                }
            }
            if let Some(clip_m) = self.ms_clip_member {
                let cm = b.const_u32(clip_m);
                for (k, &lv) in self.ms_clip_locals.iter().enumerate() {
                    let ck = b.const_u32(k as u32);
                    let val = b.load(f32_ty, lv, MemoryAccess::NONE, InstFlags::NONE);
                    let dst =
                        b.access_chain(out_f32_ptr, ms_vtx_out, &[mli, cm, ck], InstFlags::NONE);
                    b.store(dst, val, MemoryAccess::NONE);
                }
            }
            if let Some(cull_m) = self.ms_cull_member {
                let cm = b.const_u32(cull_m);
                for (k, &lv) in self.ms_cull_locals.iter().enumerate() {
                    let ck = b.const_u32(k as u32);
                    let val = b.load(f32_ty, lv, MemoryAccess::NONE, InstFlags::NONE);
                    let dst =
                        b.access_chain(out_f32_ptr, ms_vtx_out, &[mli, cm, ck], InstFlags::NONE);
                    b.store(dst, val, MemoryAccess::NONE);
                }
            }
            b.branch(ve);
            b.switch_to_block(ve);
        }

        // 1c. Per-primitive `Param(p)` and `Layer`/`ViewportIndex` flush (`if mli < p_cnt`).
        let has_prim_extras = sorted_params
            .iter()
            .any(|p| self.ms_params[p].per_primitive)
            || self.ms_layer_local.is_some()
            || self.ms_viewport_local.is_some();
        if has_prim_extras {
            let mli_in_p = b.uless_than(mli, p_cnt);
            let pt = b.create_block(Some("ms_ep_pextra"));
            let pe = b.create_block(Some("ms_ep_pextra_end"));
            b.selection_merge(pe, SelectionControl::None);
            b.branch_cond(mli_in_p, pt, pe);
            b.switch_to_block(pt);
            for &p in &sorted_params {
                let slot = self.ms_params[&p];
                if slot.per_primitive {
                    let val = b.load(v4f32_ty, slot.local_var, MemoryAccess::NONE, InstFlags::NONE);
                    let dst = b.access_chain(out_v4_ptr, slot.out_var, &[mli], InstFlags::NONE);
                    b.store(dst, val, MemoryAccess::NONE);
                }
            }
            if let (Some(lv), Some(out)) = (self.ms_layer_local, self.ms_layer_out) {
                let val = b.load(i32_ty, lv, MemoryAccess::NONE, InstFlags::NONE);
                let dst = b.access_chain(out_i32_ptr, out, &[mli], InstFlags::NONE);
                b.store(dst, val, MemoryAccess::NONE);
            }
            if let (Some(lv), Some(out)) = (self.ms_viewport_local, self.ms_viewport_out) {
                let val = b.load(i32_ty, lv, MemoryAccess::NONE, InstFlags::NONE);
                let dst = b.access_chain(out_i32_ptr, out, &[mli], InstFlags::NONE);
                b.store(dst, val, MemoryAccess::NONE);
            }
            b.branch(pe);
            b.switch_to_block(pe);
        }

        // 2. Strided primitive copy + uninitialized-primitive culling (`ms_prim_written[p] == 0`).
        let is_lines = self.meta.mesh_topology == 1;
        let prim_vec_ty = if is_lines {
            b.ty_vec(u32_ty, 2)
        } else {
            b.ty_vec(u32_ty, 3)
        };
        let out_prim_ptr = b.ty_ptr(StorageClass::Output, prim_vec_ty);
        let zero_prim = if is_lines {
            b.const_composite(prim_vec_ty, &[c0, c0])
        } else {
            b.const_composite(prim_vec_ty, &[c0, c0, c0])
        };

        b.store(idx_var, mli, MemoryAccess::NONE);
        let ph = b.create_block(Some("ms_ep_ph"));
        let pb = b.create_block(Some("ms_ep_pb"));
        let pc = b.create_block(Some("ms_ep_pc"));
        let pm = b.create_block(Some("ms_ep_pm"));
        b.branch(ph);
        b.switch_to_block(ph);
        let pi = b.load(u32_ty, idx_var, MemoryAccess::NONE, InstFlags::NONE);
        let in_p = b.uless_than(pi, p_cnt);
        b.loop_merge(pm, pc, vk_spv_ir::LoopControl::None);
        b.branch_cond(in_p, pb, pm);

        b.switch_to_block(pb);
        let pw_ptr = b.access_chain(wg_u32_ptr, ms_pw, &[pi], InstFlags::NONE);
        let pw = b.load(u32_ty, pw_ptr, MemoryAccess::NONE, InstFlags::NONE);
        let uninit = b.iequal(pw, c0);
        let cull_blk = b.create_block(Some("ms_cull_uninit"));
        let emit_blk = b.create_block(Some("ms_emit_prim"));
        let p_done = b.create_block(Some("ms_prim_done"));
        b.selection_merge(p_done, SelectionControl::None);
        b.branch_cond(uninit, cull_blk, emit_blk);

        b.switch_to_block(cull_blk);
        let tri_ptr = b.access_chain(out_prim_ptr, ms_tri, &[pi], InstFlags::NONE);
        b.store(tri_ptr, zero_prim, MemoryAccess::NONE);
        let cull_ptr = b.access_chain(out_bool_ptr, ms_cull, &[pi], InstFlags::NONE);
        b.store(cull_ptr, c_true, MemoryAccess::NONE);
        b.branch(p_done);

        b.switch_to_block(emit_blk);
        let pk_ptr = b.access_chain(wg_u32_ptr, ms_prim_wg, &[pi], InstFlags::NONE);
        let packed = b.load(u32_ty, pk_ptr, MemoryAccess::NONE, InstFlags::NONE);
        let c10 = b.const_u32(10);
        let c19 = b.const_u32(19);
        let m9 = b.const_u32(0x1FF);
        let s0 = b.shift_right_logical(packed, c1);
        let s1 = b.shift_right_logical(packed, c10);
        let i0 = b.bitwise_and(s0, m9);
        let i1 = b.bitwise_and(s1, m9);
        let prim_val = if is_lines {
            b.composite_construct(prim_vec_ty, &[i0, i1])
        } else {
            let s2 = b.shift_right_logical(packed, c19);
            let i2 = b.bitwise_and(s2, m9);
            b.composite_construct(prim_vec_ty, &[i0, i1, i2])
        };
        let tri_ptr2 = b.access_chain(out_prim_ptr, ms_tri, &[pi], InstFlags::NONE);
        b.store(tri_ptr2, prim_val, MemoryAccess::NONE);

        let null_bit = b.bitwise_and(packed, c1);
        let is_null = b.emit_val(bool_ty, InstFlags::NONE, vk_spv_ir::Op::INotEqual(null_bit, c0));
        let cull_ptr2 = b.access_chain(out_bool_ptr, ms_cull, &[pi], InstFlags::NONE);
        let ct = b.create_block(Some("ms_cull_t"));
        let cf = b.create_block(Some("ms_cull_f"));
        let cm = b.create_block(Some("ms_cull_m"));
        b.selection_merge(cm, SelectionControl::None);
        b.branch_cond(is_null, ct, cf);
        b.switch_to_block(ct);
        b.store(cull_ptr2, c_true, MemoryAccess::NONE);
        b.branch(cm);
        b.switch_to_block(cf);
        b.store(cull_ptr2, c_false, MemoryAccess::NONE);
        b.branch(cm);
        b.switch_to_block(cm);
        b.branch(p_done);

        b.switch_to_block(p_done);
        b.branch(pc);

        b.switch_to_block(pc);
        let pnext = b.iadd(pi, wg_stride);
        b.store(idx_var, pnext, MemoryAccess::NONE);
        b.branch(ph);

        b.switch_to_block(pm);
    }
}

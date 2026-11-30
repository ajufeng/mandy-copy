//! Bindless Set 0 (`0..=29`, incl. `R64ui` Binding 29) and MeshEXT epilogue helpers for [`ShaderAbi`].

use vk_spv_ir::{
    ImageDim, ImageFormat, ImageType, InstFlags, IrBuilder, MemoryAccess, MemorySemantics,
    Scope, SelectionControl, ShaderStage, StorageClass, StructMember, TypeId, ValueId, VarDecorations,
};

use crate::abi::ShaderAbi;

impl ShaderAbi {
    /// Lazily declares a Bindless Set 0 descriptor array (`binding` in `0..=29`, incl. Binding 29 `R64ui`).
    pub fn ensure_bindless_binding(&mut self, b: &mut IrBuilder, binding: u32) -> (ValueId, TypeId) {
        if let Some(&cached) = self.bindless_vars.get(&binding) {
            return cached;
        }
        let f32_ty = b.ty_f32();
        let u32_ty = b.ty_u32();
        let u64_ty = b.ty_u64();
        let (sc, elem_ty) = match binding {
            1 => (StorageClass::UniformConstant, b.ty_sampler()),
            2 => {
                // Open-addressed descriptor hash table (`mask`, 10-dword entries).
                let rarr = b.ty_runtime_array(u32_ty, Some(4));
                let st = b.ty_struct(
                    Some("BindlessDescTable"),
                    vec![
                        StructMember::with_offset(u32_ty, 0),
                        StructMember::with_offset(rarr, 4),
                    ],
                    true,
                );
                let (_, var) = b.add_global(
                    StorageClass::StorageBuffer,
                    st,
                    VarDecorations {
                        descriptor_set: Some(0),
                        binding: Some(2),
                        non_writable: true,
                        ..Default::default()
                    },
                    Some("bindless_desc_table"),
                );
                self.bindless_vars.insert(binding, (var, st));
                return (var, st);
            }
            4 => (
                StorageClass::UniformConstant,
                b.ty_image(ImageType {
                    sampled_type: u32_ty,
                    dim: ImageDim::Dim2D,
                    depth: 0,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                    format: ImageFormat::R32ui,
                }),
            ),
            7 => (
                StorageClass::UniformConstant,
                b.ty_image(ImageType {
                    sampled_type: u32_ty,
                    dim: ImageDim::Dim3D,
                    depth: 0,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                    format: ImageFormat::R32ui,
                }),
            ),
            29 => (
                StorageClass::UniformConstant,
                b.ty_image(ImageType {
                    sampled_type: u64_ty,
                    dim: ImageDim::Dim2D,
                    depth: 0,
                    arrayed: false,
                    multisampled: false,
                    sampled: 2,
                    format: ImageFormat::R64ui,
                }),
            ),
            8..=19 | 26..=28 => {
                let (dim, arrayed) = match binding {
                    8..=10 => (ImageDim::Dim2D, false),
                    11..=13 => (ImageDim::Dim2D, true),
                    14..=16 => (ImageDim::Dim3D, false),
                    17..=19 => (ImageDim::Dim1D, false),
                    _ => (ImageDim::Dim1D, true),
                };
                let sampled_type = match (binding - 8) % 3 {
                    0 => f32_ty,
                    1 => u32_ty,
                    _ => b.ty_i32(),
                };
                (
                    StorageClass::UniformConstant,
                    b.ty_image(ImageType {
                        sampled_type,
                        dim,
                        depth: 0,
                        arrayed,
                        multisampled: false,
                        sampled: 2,
                        format: ImageFormat::Unknown,
                    }),
                )
            }
            _ => {
                let (dim, arrayed, multisampled) = match binding {
                    3 => (ImageDim::Dim2D, true, false),
                    5 => (ImageDim::Dim1D, false, false),
                    6 => (ImageDim::Dim3D, false, false),
                    20..=22 => (ImageDim::Dim2D, false, true),
                    23..=25 => (ImageDim::Dim2D, true, true),
                    _ => (ImageDim::Dim2D, false, false),
                };
                let sampled_type = if matches!(binding, 20..=25) {
                    match (binding - 20) % 3 {
                        0 => f32_ty,
                        1 => u32_ty,
                        _ => b.ty_i32(),
                    }
                } else {
                    f32_ty
                };
                (
                    StorageClass::UniformConstant,
                    b.ty_image(ImageType {
                        sampled_type,
                        dim,
                        depth: 0,
                        arrayed,
                        multisampled,
                        sampled: 1,
                        format: ImageFormat::Unknown,
                    }),
                )
            }
        };

        let rarr_ty = b.ty_runtime_array(elem_ty, None);
        let name = format!("bindless_b{binding}");
        let (_, var) = b.add_global(
            sc,
            rarr_ty,
            VarDecorations {
                descriptor_set: Some(0),
                binding: Some(binding),
                ..Default::default()
            },
            Some(&name),
        );
        self.bindless_vars.insert(binding, (var, elem_ty));
        (var, elem_ty)
    }

    /// Lazily declares a sampled image alias for `binding` (`0`, `3`, `5`, `6`) with sampled type
    /// class `cls` (`0` = `f32`, `1` = `u32`, `2` = `i32`). Float (`cls == 0`) reuses the base
    /// binding array from [`Self::ensure_bindless_binding`].
    pub fn ensure_bindless_sampled_typed(
        &mut self,
        b: &mut IrBuilder,
        binding: u32,
        cls: u8,
    ) -> (ValueId, TypeId) {
        if cls == 0 || matches!(binding, 20..=25) {
            return self.ensure_bindless_binding(b, binding);
        }
        if let Some(&cached) = self.bindless_typed_sampled.get(&(binding, cls)) {
            return cached;
        }
        let sampled_type = match cls {
            1 => b.ty_u32(),
            2 => b.ty_i32(),
            _ => b.ty_f32(),
        };
        let (dim, arrayed) = match binding {
            3 => (ImageDim::Dim2D, true),
            5 => (ImageDim::Dim1D, false),
            6 => (ImageDim::Dim3D, false),
            _ => (ImageDim::Dim2D, false),
        };
        let elem_ty = b.ty_image(ImageType {
            sampled_type,
            dim,
            depth: 0,
            arrayed,
            multisampled: false,
            sampled: 1,
            format: ImageFormat::Unknown,
        });
        let rarr_ty = b.ty_runtime_array(elem_ty, None);
        let tag = if cls == 1 { "u" } else { "i" };
        let name = format!("bindless_b{binding}_{tag}");
        let (_, var) = b.add_global(
            StorageClass::UniformConstant,
            rarr_ty,
            VarDecorations {
                descriptor_set: Some(0),
                binding: Some(binding),
                ..Default::default()
            },
            Some(&name),
        );
        self.bindless_typed_sampled.insert((binding, cls), (var, elem_ty));
        (var, elem_ty)
    }

    /// Computes a pointer into a Bindless Set 0 descriptor array at `idx`, decorating the index
    /// and `OpAccessChain` with `NonUniform` whenever `non_uniform` is set.
    pub fn access_bindless_ptr(
        &mut self,
        b: &mut IrBuilder,
        binding: u32,
        cls: u8,
        idx: ValueId,
        non_uniform: bool,
    ) -> (ValueId, TypeId) {
        let (arr_var, elem_ty) = if cls > 0 && matches!(binding, 0 | 3 | 5 | 6) {
            self.ensure_bindless_sampled_typed(b, binding, cls)
        } else {
            self.ensure_bindless_binding(b, binding)
        };
        let flags = if non_uniform {
            b.set_inst_flags(idx, InstFlags::NON_UNIFORM);
            InstFlags::NON_UNIFORM
        } else {
            InstFlags::NONE
        };
        let ptr_ty = b.ty_ptr(StorageClass::UniformConstant, elem_ty);
        let ptr = b.access_chain(ptr_ty, arr_var, &[idx], flags);
        (ptr, elem_ty)
    }

    /// Loads an image descriptor from Bindless Set 0 (`binding`, optional sampled type `cls`),
    /// propagating `NonUniform` through index, `OpAccessChain`, and `OpLoad`.
    pub fn load_bindless_image(
        &mut self,
        b: &mut IrBuilder,
        binding: u32,
        cls: u8,
        idx: ValueId,
        non_uniform: bool,
    ) -> (ValueId, TypeId) {
        let (ptr, img_ty) = self.access_bindless_ptr(b, binding, cls, idx, non_uniform);
        let flags = if non_uniform {
            InstFlags::NON_UNIFORM
        } else {
            InstFlags::NONE
        };
        let img = b.load(img_ty, ptr, MemoryAccess::NONE, flags);
        (img, img_ty)
    }

    /// Loads a sampler descriptor from Bindless Set 0 Binding 1, propagating `NonUniform`.
    pub fn load_bindless_sampler(
        &mut self,
        b: &mut IrBuilder,
        idx: ValueId,
        non_uniform: bool,
    ) -> ValueId {
        let (ptr, smp_ty) = self.access_bindless_ptr(b, 1, 0, idx, non_uniform);
        let flags = if non_uniform {
            InstFlags::NON_UNIFORM
        } else {
            InstFlags::NONE
        };
        b.load(smp_ty, ptr, MemoryAccess::NONE, flags)
    }

    /// Lazily declares the `Workgroup u32` alive flag used by `ScheduleMode::BarrierRounds` /
    /// `Wave64EmulateRounds` for uniform workgroup termination.
    pub fn ensure_wg_any_alive(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.wg_any_alive {
            return v;
        }
        let u32_ty = b.ty_u32();
        let (_, v) = b.add_global(
            StorageClass::Workgroup,
            u32_ty,
            VarDecorations::default(),
            Some("wg_any_alive"),
        );
        self.wg_any_alive = Some(v);
        v
    }

    /// Zero-initializes MeshEXT `Workgroup` staging arrays (`ms_counts`, `ms_prim_written`,
    /// `ms_prim_packed_wg`, `ms_vtx_pos_wg`) at entry followed by a uniform workgroup barrier.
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
    /// strictly BEFORE any `StorageClass::Output` store, strided vertex/primitive emission loops
    /// supporting `max_vertices/max_primitives > LocalSize`, and explicit culling of unwritten
    /// primitives (`(0,0)`/`(0,0,0)` + `CullPrimitiveEXT = true`).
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

        // Ensure all workgroup threads finished writing `%ms_counts` and staged Workgroup outputs.
        b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );

        let u32_ty = b.ty_u32();
        let f32_ty = b.ty_f32();
        let bool_ty = b.ty_bool();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let wg_u32_ptr = b.ty_ptr(StorageClass::Workgroup, u32_ty);
        let wg_v4_ptr = b.ty_ptr(StorageClass::Workgroup, v4f32_ty);
        let out_v4_ptr = b.ty_ptr(StorageClass::Output, v4f32_ty);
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

    /// Lazily declares a Vertex Shader input attribute (`Location(reg)`) for fetch-program calls
    /// (`s_swappc_b64` in VS) and returns `(var_id, vec4_ty, elem_ty)`.
    pub fn ensure_vs_input(
        &mut self,
        b: &mut IrBuilder,
        reg: u32,
        ctype: vk_rdna_decode::ComponentType,
    ) -> (ValueId, TypeId, TypeId) {
        let elem_ty = match ctype {
            vk_rdna_decode::ComponentType::Uint => b.ty_u32(),
            vk_rdna_decode::ComponentType::Sint => b.ty_i32(),
            _ => b.ty_f32(),
        };
        let vec_ty = b.ty_vec(elem_ty, 4);
        if let Some(&(var, _)) = self.vs_input_vars.get(&reg) {
            return (var, vec_ty, elem_ty);
        }
        let name = format!("vin{reg}");
        let (_, var) = b.add_global(
            StorageClass::Input,
            vec_ty,
            VarDecorations {
                location: Some(reg),
                ..Default::default()
            },
            Some(&name),
        );
        self.vs_input_vars.insert(reg, (var, vec_ty));
        (var, vec_ty, elem_ty)
    }
}

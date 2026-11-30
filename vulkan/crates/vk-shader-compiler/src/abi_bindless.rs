//! Bindless Set 0 (`0..=29`, incl. `R64ui` Binding 29) and stage helper methods for [`ShaderAbi`].

use vk_rdna_decode::ComponentType;
use vk_spv_ir::{
    BuiltIn, ExecutionMode, ImageDim, ImageFormat, ImageType, InstFlags, IrBuilder, MemoryAccess,
    SelectionControl, ShaderStage, StorageClass, StructMember, TypeId, ValueId, VarDecorations,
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

    /// Emits the `OMSetSampleMaskX` entry prologue (`OpDemoteToHelperInvocation`) for fragment shaders.
    pub fn emit_sample_mask_demote_prologue(&mut self, b: &mut IrBuilder) {
        if self.meta.stage != ShaderStage::Fragment {
            return;
        }
        let Some(fc_var) = self.frag_coord else {
            return;
        };
        let f32_ty = b.ty_f32();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let u32_ty = b.ty_u32();

        let fc = b.load(v4f32_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
        let fx = b.composite_extract(f32_ty, fc, &[0]);
        let fy = b.composite_extract(f32_ty, fc, &[1]);
        let ux = b.convert_f_to_u(u32_ty, fx);
        let uy = b.convert_f_to_u(u32_ty, fy);
        let c1 = b.const_u32(1);
        let qx = b.bitwise_and(ux, c1);
        let qy = b.bitwise_and(uy, c1);
        let qy2 = b.shift_left(qy, c1);
        let qidx = b.bitwise_or(qx, qy2);
        let qbit = b.shift_left(c1, qidx);

        let mask = self.load_user_pixel_mask(b);
        let masked = b.bitwise_and(mask, qbit);
        let c0 = b.const_u32(0);
        let should_demote = b.iequal(masked, c0);

        let demote_blk = b.create_block(Some("sample_mask_demote"));
        let cont_blk = b.create_block(Some("sample_mask_cont"));
        b.selection_merge(cont_blk, SelectionControl::None);
        b.branch_cond(should_demote, demote_blk, cont_blk);

        b.switch_to_block(demote_blk);
        b.demote_to_helper();
        b.branch(cont_blk);

        b.switch_to_block(cont_blk);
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

    /// Returns (creating lazily if needed) the fragment MRT `Output` global variable and its `vec4` type.
    pub fn ensure_mrt_output(&mut self, b: &mut IrBuilder, mrt: u8) -> (ValueId, TypeId) {
        let idx = usize::from(mrt & 7);
        if let Some(entry) = self.mrt_outputs[idx] {
            return entry;
        }
        let ctype = self
            .meta
            .osg1_targets
            .iter()
            .find(|t| t.0 == u32::from(mrt & 7))
            .map(|t| t.1)
            .unwrap_or(ComponentType::Float);
        let elem_ty = match ctype {
            ComponentType::Uint => b.ty_u32(),
            ComponentType::Sint => b.ty_i32(),
            _ => b.ty_f32(),
        };
        let vec_ty = b.ty_vec(elem_ty, 4);
        let name = format!("out_mrt{idx}");
        let (_, var) = b.add_global(
            StorageClass::Output,
            vec_ty,
            VarDecorations {
                location: Some(idx as u32),
                ..Default::default()
            },
            Some(&name),
        );
        self.mrt_outputs[idx] = Some((var, vec_ty));
        (var, vec_ty)
    }

    /// Lazily declares `FragDepth` output and adds `ExecutionMode::DepthReplacing`.
    pub fn ensure_frag_depth_output(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.frag_depth_out {
            return v;
        }
        b.add_execution_mode(ExecutionMode::DepthReplacing);
        let f32_ty = b.ty_f32();
        let (_, var) = b.add_global(
            StorageClass::Output,
            f32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::FragDepth),
                ..Default::default()
            },
            Some("gl_FragDepth"),
        );
        self.frag_depth_out = Some(var);
        var
    }

    /// Lazily declares `BuiltIn::HelperInvocation` (used when `DemoteToHelperInvocation` is inactive).
    pub fn ensure_helper_invocation(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.helper_invocation {
            return v;
        }
        let bool_ty = b.ty_bool();
        let (_, var) = b.add_global(
            StorageClass::Input,
            bool_ty,
            VarDecorations {
                builtin: Some(BuiltIn::HelperInvocation),
                ..Default::default()
            },
            Some("gl_HelperInvocation"),
        );
        self.helper_invocation = Some(var);
        var
    }

    /// Lazily declares VS `BuiltIn::Position` output.
    pub fn ensure_pos_output(&mut self, b: &mut IrBuilder) -> ValueId {
        if let Some(v) = self.pos_out {
            return v;
        }
        let f32_ty = b.ty_f32();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let (_, var) = b.add_global(
            StorageClass::Output,
            v4f32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::Position),
                ..Default::default()
            },
            Some("gl_Position"),
        );
        self.pos_out = Some(var);
        var
    }

    /// Lazily declares VS `Location param` `vec4<f32>` output (mapped via `StageLinkMap` if present).
    pub fn ensure_param_output(&mut self, b: &mut IrBuilder, param: u8) -> ValueId {
        let idx = usize::from(param & 31);
        if let Some(v) = self.param_outputs[idx] {
            return v;
        }
        let loc = self
            .meta
            .stage_link
            .as_ref()
            .map_or(idx as u32, |l| l.producer_location(param & 31));
        let f32_ty = b.ty_f32();
        let v4f32_ty = b.ty_vec(f32_ty, 4);
        let name = format!("out_param{idx}");
        let (_, var) = b.add_global(
            StorageClass::Output,
            v4f32_ty,
            VarDecorations {
                location: Some(loc),
                ..Default::default()
            },
            Some(&name),
        );
        self.param_outputs[idx] = Some(var);
        var
    }
}

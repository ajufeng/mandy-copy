//! Native IR-level specializations (`specialize.rs`) replacing post-hoc binary word patching:
//!
//! 1. **`OMSetSampleMaskX` masked twin (`key.sample_mask_demote`)**:
//!    - Rejects `ExecutionMode::PostDepthCoverage` with [`CompileError::IncompatibleSpecialization`].
//!    - Strips `ExecutionMode::EarlyFragmentTests`.
//!    - Ensures the entry-block 2×2 quad mask `OpDemoteToHelperInvocation` check is present,
//!      reading `user_pixel_mask` from either `Full160` push-constant offset `152` (dword 38)
//!      or `TailUbo128` Set 1 Binding 0 offset `24` (dword 6), extending/synthesizing `%pc_tail`
//!      or `%tail_ubo` if missing.
//! 2. **`OpSpecConstant`-parameterized `D24`/`D16` depth quantization & bias (`key.depth24_export`)**:
//!    - Delegated to [`crate::specialize_depth`].
//! 3. **`--hdr-clamp` (`SpecId 3 = 65504.0`) & `--nan-scrub`**:
//!    - Rewrites every float MRT `Output` store (`Location 0..8`) to scrub `NaN -> 0.0` and/or
//!      clamp components to `[-hdr_max, hdr_max]`.
//! 4. **Global invariant**: Strips `EarlyFragmentTests` whenever `OpDemoteToHelperInvocation`
//!    or `ExecutionMode::DepthReplacing` is present in a Fragment module.

use rustc_hash::FxHashSet;
use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, BuiltIn, ConstValue, DepthQuantMode, ExecutionMode, FuncId, GlslOp, InstFlags,
    InstId, IrInst, IrModule, IrType, MemoryAccess, MergeInfo, Op, PushConstantTier,
    SPEC_ID_HDR_CLAMP_MAX, SelectionControl, ShaderStage, SpecConstDefault, SpecializationKey,
    StorageClass, StructMember, StructType, Terminator, TypeId, ValueDef, ValueId, ValueInfo,
    VarDecorations,
};

use crate::error::CompileError;
use crate::specialize_depth::apply_depth_quantize;

/// Runs all native IR specializations configured by `key` on `module`.
pub fn run_specializations(
    module: &mut IrModule,
    key: &SpecializationKey,
) -> Result<(), CompileError> {
    if module.stage != ShaderStage::Fragment {
        return Ok(());
    }

    // 1. OMSetSampleMaskX masked twin validation & synthesis.
    if key.sample_mask_demote {
        apply_sample_mask_demote(module, key)?;
    }

    // 2. D24 / D16 OpSpecConstant depth quantize & bias.
    if key.depth24_export != DepthQuantMode::None {
        apply_depth_quantize(module, key.depth24_export);
    }

    // 3. --nan-scrub and --hdr-clamp (SpecId 3) on float MRT outputs.
    if key.nan_scrub || key.hdr_clamp_enabled {
        apply_mrt_scrub_and_clamp(module, key.nan_scrub, key.hdr_clamp_enabled);
    }

    // 4. Post-condition: never combine EarlyFragmentTests with Demote or DepthReplacing.
    let has_demote = module_has_demote(module);
    let has_depth_replacing = module
        .execution_modes
        .contains(&ExecutionMode::DepthReplacing);
    if has_demote || has_depth_replacing {
        module
            .execution_modes
            .retain(|m| *m != ExecutionMode::EarlyFragmentTests);
    }

    Ok(())
}

fn module_has_demote(module: &IrModule) -> bool {
    module.functions.iter().any(|f| {
        f.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|&id| matches!(f.inst(id).op, Op::DemoteToHelperInvocation))
        })
    })
}

pub(crate) fn emit_in_vec(
    module: &mut IrModule,
    fid: FuncId,
    bid: BlockId,
    out: &mut Vec<InstId>,
    ty: TypeId,
    flags: InstFlags,
    op: Op,
) -> ValueId {
    let iid = InstId(module.func(fid).insts.len() as u32);
    let val = ValueId(module.values.len() as u32);
    module.values.push(ValueInfo {
        ty,
        def: ValueDef::Inst {
            func: fid,
            block: bid,
            inst: iid,
        },
        name: None,
    });
    module.func_mut(fid).insts.push(IrInst {
        id: iid,
        result: Some(val),
        op,
        flags,
    });
    out.push(iid);
    val
}

pub(crate) fn emit_void_in_vec(
    module: &mut IrModule,
    fid: FuncId,
    out: &mut Vec<InstId>,
    flags: InstFlags,
    op: Op,
) {
    let iid = InstId(module.func(fid).insts.len() as u32);
    module.func_mut(fid).insts.push(IrInst {
        id: iid,
        result: None,
        op,
        flags,
    });
    out.push(iid);
}

pub(crate) fn find_builtin_global(
    module: &IrModule,
    sc: StorageClass,
    bi: BuiltIn,
) -> Option<ValueId> {
    module
        .globals
        .iter()
        .find(|g| g.storage_class == sc && g.decorations.builtin == Some(bi))
        .map(|g| g.value)
}

pub(crate) fn ensure_frag_coord(module: &mut IrModule) -> ValueId {
    if let Some(v) = find_builtin_global(module, StorageClass::Input, BuiltIn::FragCoord) {
        return v;
    }
    let f32_ty = module.intern_type(IrType::F32);
    let v4f32_ty = module.intern_type(IrType::Vec {
        elem: f32_ty,
        len: 4,
    });
    module
        .add_global(
            StorageClass::Input,
            v4f32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::FragCoord),
                ..Default::default()
            },
            Some("gl_FragCoord".to_string()),
            None,
        )
        .1
}

pub(crate) fn ensure_frag_depth(module: &mut IrModule) -> ValueId {
    if let Some(v) = find_builtin_global(module, StorageClass::Output, BuiltIn::FragDepth) {
        return v;
    }
    let f32_ty = module.intern_type(IrType::F32);
    module
        .add_global(
            StorageClass::Output,
            f32_ty,
            VarDecorations {
                builtin: Some(BuiltIn::FragDepth),
                ..Default::default()
            },
            Some("gl_FragDepth".to_string()),
            None,
        )
        .1
}

// ---------------------------------------------------------------------------
// 1. OMSetSampleMaskX masked twin
// ---------------------------------------------------------------------------

fn apply_sample_mask_demote(
    module: &mut IrModule,
    key: &SpecializationKey,
) -> Result<(), CompileError> {
    if module
        .execution_modes
        .contains(&ExecutionMode::PostDepthCoverage)
    {
        return Err(CompileError::IncompatibleSpecialization(
            "OMSetSampleMaskX masked twin is incompatible with PostDepthCoverage".to_string(),
        ));
    }

    module
        .execution_modes
        .retain(|m| *m != ExecutionMode::EarlyFragmentTests);

    // If lowering already emitted the `sample_mask_demote` prologue (via ShaderAbi), we're done.
    let entry_fn = module.entry_func;
    let already_emitted = module
        .func(entry_fn)
        .blocks
        .iter()
        .any(|b| b.name.as_deref() == Some("sample_mask_demote"));
    if already_emitted {
        return Ok(());
    }

    let u32_ty = module.intern_type(IrType::U32);
    let f32_ty = module.intern_type(IrType::F32);
    let v4f32_ty = module.intern_type(IrType::Vec {
        elem: f32_ty,
        len: 4,
    });
    let bool_ty = module.intern_type(IrType::Bool);
    let c0 = module.intern_const(u32_ty, ConstValue::Int(0));
    let c1 = module.intern_const(u32_ty, ConstValue::Int(1));

    let fc_var = ensure_frag_coord(module);
    let mask_source = ensure_sample_mask_source(module, key.pc_tier);

    let orig_entry = BlockId(0);
    let orig_insts = std::mem::take(&mut module.func_mut(entry_fn).blocks[0].insts);
    let orig_merge = module.func_mut(entry_fn).blocks[0].merge;
    let orig_term = module.func_mut(entry_fn).blocks[0].terminator.take();

    let demote_blk = module.add_block(entry_fn, Some("sample_mask_demote".to_string()));
    let cont_blk = module.add_block(entry_fn, Some("sample_mask_cont".to_string()));

    // Move original block 0 instructions & update their ValueDef::Inst block ownership to cont_blk.
    for &iid in &orig_insts {
        if let Some(res) = module.func(entry_fn).inst(iid).result {
            module.values[res.index()].def = ValueDef::Inst {
                func: entry_fn,
                block: cont_blk,
                inst: iid,
            };
        }
    }
    {
        let cb = module.func_mut(entry_fn).block_mut(cont_blk);
        cb.insts = orig_insts;
        cb.merge = orig_merge;
        cb.terminator = orig_term;
    }

    // Reparent any Phi predecessors that pointed to orig_entry -> cont_blk.
    let block_count = module.func(entry_fn).blocks.len();
    for bi in 0..block_count {
        let bid = BlockId(bi as u32);
        if bid == orig_entry || bid == demote_blk || bid == cont_blk {
            continue;
        }
        let ids = module.func(entry_fn).block(bid).insts.clone();
        for iid in ids {
            if let Op::Phi(ref mut pairs) = module.func_mut(entry_fn).inst_mut(iid).op {
                for (_, pred) in pairs.iter_mut() {
                    if *pred == orig_entry {
                        *pred = cont_blk;
                    }
                }
            }
        }
    }

    let mut prologue = Vec::new();
    let fc = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        v4f32_ty,
        InstFlags::NONE,
        Op::Load {
            ptr: fc_var,
            access: MemoryAccess::NONE,
        },
    );
    let fx = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        f32_ty,
        InstFlags::NONE,
        Op::CompositeExtract {
            composite: fc,
            indices: SmallVec::from_slice(&[0]),
        },
    );
    let fy = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        f32_ty,
        InstFlags::NONE,
        Op::CompositeExtract {
            composite: fc,
            indices: SmallVec::from_slice(&[1]),
        },
    );
    let ux = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::ConvertFToU(fx),
    );
    let uy = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::ConvertFToU(fy),
    );
    let qx = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::BitwiseAnd(ux, c1),
    );
    let qy = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::BitwiseAnd(uy, c1),
    );
    let qy2 = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::ShiftLeftLogical(qy, c1),
    );
    let qidx = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::BitwiseOr(qx, qy2),
    );
    let qbit = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::ShiftLeftLogical(c1, qidx),
    );

    let (var, sc, indices): (ValueId, StorageClass, SmallVec<[ValueId; 4]>) = match mask_source {
        MaskSource::PushConstantArray { var, dword } => {
            let cd = module.intern_const(u32_ty, ConstValue::Int(u64::from(dword)));
            (var, StorageClass::PushConstant, SmallVec::from_slice(&[c0, cd]))
        }
        MaskSource::PushConstantMember { var, member } => {
            let cm = module.intern_const(u32_ty, ConstValue::Int(u64::from(member)));
            (var, StorageClass::PushConstant, SmallVec::from_slice(&[cm]))
        }
        MaskSource::TailUbo { var, member } => {
            let cm = module.intern_const(u32_ty, ConstValue::Int(u64::from(member)));
            (var, StorageClass::Uniform, SmallVec::from_slice(&[cm]))
        }
    };
    let ptr_ty = module.intern_type(IrType::Pointer {
        storage_class: sc,
        pointee: u32_ty,
        stride: None,
    });
    let p = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        ptr_ty,
        InstFlags::NONE,
        Op::AccessChain { base: var, indices },
    );
    let mask = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::Load {
            ptr: p,
            access: MemoryAccess::NONE,
        },
    );

    let masked = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        u32_ty,
        InstFlags::NONE,
        Op::BitwiseAnd(mask, qbit),
    );
    let should_demote = emit_in_vec(
        module,
        entry_fn,
        orig_entry,
        &mut prologue,
        bool_ty,
        InstFlags::NONE,
        Op::IEqual(masked, c0),
    );

    let mut dem_insts = Vec::new();
    emit_void_in_vec(
        module,
        entry_fn,
        &mut dem_insts,
        InstFlags::NONE,
        Op::DemoteToHelperInvocation,
    );

    {
        let f = module.func_mut(entry_fn);
        f.block_mut(orig_entry).insts = prologue;
        f.block_mut(orig_entry).merge = Some(MergeInfo::Selection {
            merge: cont_blk,
            control: SelectionControl::None,
        });
        f.block_mut(orig_entry).terminator = Some(Terminator::BranchConditional {
            cond: should_demote,
            true_block: demote_blk,
            false_block: cont_blk,
        });
        f.block_mut(demote_blk).insts = dem_insts;
        f.block_mut(demote_blk).terminator = Some(Terminator::Branch(cont_blk));
    }

    Ok(())
}

enum MaskSource {
    PushConstantArray { var: ValueId, dword: u32 },
    PushConstantMember { var: ValueId, member: u32 },
    TailUbo { var: ValueId, member: u32 },
}

fn ensure_sample_mask_source(module: &mut IrModule, tier: PushConstantTier) -> MaskSource {
    let u32_ty = module.intern_type(IrType::U32);
    match tier {
        PushConstantTier::Full160 => {
            if let Some((var, pointee_ty)) = module
                .globals
                .iter()
                .find(|g| g.storage_class == StorageClass::PushConstant)
                .map(|g| (g.value, g.pointee_ty))
            {
                // Inspect the existing PushConstant struct block: extend `< 40`-dword array blocks
                // in-place to 40 dwords (160 B), or append a `u32` member at offset 152 if scalar.
                if let IrType::Struct(st) = module.types[pointee_ty.index()].clone() {
                    if let Some(m0) = st.members.first()
                        && m0.offset == Some(0)
                        && let IrType::Array { elem, len, stride } = module.ty(m0.ty).clone()
                        && elem == u32_ty
                    {
                        let cur_len = match module.value(len).def {
                            vk_spv_ir::ValueDef::Const(ConstValue::Int(n)) => n,
                            _ => 0,
                        };
                        if cur_len < 40 {
                            let len40 = module.intern_const(u32_ty, ConstValue::Int(40));
                            let arr40 = module.intern_type(IrType::Array {
                                elem: u32_ty,
                                len: len40,
                                stride: stride.or(Some(4)),
                            });
                            if let IrType::Struct(st_mut) = &mut module.types[pointee_ty.index()] {
                                st_mut.members[0].ty = arr40;
                            }
                        }
                        return MaskSource::PushConstantArray { var, dword: 38 };
                    }
                    if let Some(idx) = st.members.iter().position(|m| m.offset == Some(152)) {
                        return MaskSource::PushConstantMember {
                            var,
                            member: idx as u32,
                        };
                    }
                    let new_idx = st.members.len() as u32;
                    if let IrType::Struct(st_mut) = &mut module.types[pointee_ty.index()] {
                        st_mut.members.push(StructMember::with_offset(u32_ty, 152));
                    }
                    return MaskSource::PushConstantMember {
                        var,
                        member: new_idx,
                    };
                }
                return MaskSource::PushConstantArray { var, dword: 38 };
            }
            let len40 = module.intern_const(u32_ty, ConstValue::Int(40));
            let arr_ty = module.intern_type(IrType::Array {
                elem: u32_ty,
                len: len40,
                stride: Some(4),
            });
            let st_ty = module.add_struct_type(StructType {
                name: Some("PushConstants".to_string()),
                members: smallvec::smallvec![StructMember::with_offset(arr_ty, 0)],
                is_block: true,
            });
            let (_, var) = module.add_global(
                StorageClass::PushConstant,
                st_ty,
                VarDecorations::default(),
                Some("pc_tail".to_string()),
                None,
            );
            MaskSource::PushConstantArray { var, dword: 38 }
        }
        PushConstantTier::TailUbo128 => {
            if let Some(g) = module.globals.iter().find(|g| {
                g.storage_class == StorageClass::Uniform
                    && g.decorations.descriptor_set == Some(1)
                    && g.decorations.binding == Some(0)
            }) {
                return MaskSource::TailUbo {
                    var: g.value,
                    member: 6, // offset 24 = member 6
                };
            }
            let members: Vec<StructMember> = (0..8u32)
                .map(|i| StructMember::with_offset(u32_ty, i * 4))
                .collect();
            let st_ty = module.add_struct_type(StructType {
                name: Some("TailUbo128".to_string()),
                members: members.into(),
                is_block: true,
            });
            let (_, var) = module.add_global(
                StorageClass::Uniform,
                st_ty,
                VarDecorations {
                    descriptor_set: Some(1),
                    binding: Some(0),
                    ..Default::default()
                },
                Some("tail_ubo".to_string()),
                None,
            );
            MaskSource::TailUbo { var, member: 6 }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. --nan-scrub & --hdr-clamp (SpecId 3) on float MRT outputs
// ---------------------------------------------------------------------------

fn apply_mrt_scrub_and_clamp(module: &mut IrModule, nan_scrub: bool, hdr_clamp: bool) {
    let f32_ty = module.intern_type(IrType::F32);
    let bool_ty = module.intern_type(IrType::Bool);

    let float_mrt_vars: FxHashSet<(ValueId, u8)> = module
        .globals
        .iter()
        .filter_map(|g| {
            if g.storage_class != StorageClass::Output {
                return None;
            }
            let loc = g.decorations.location?;
            if loc >= 8 {
                return None;
            }
            match *module.ty(g.pointee_ty) {
                IrType::F32 => Some((g.value, 1)),
                IrType::Vec { elem, len } if elem == f32_ty => Some((g.value, len)),
                _ => None,
            }
        })
        .collect();

    if float_mrt_vars.is_empty() {
        return;
    }

    let hdr_max = if hdr_clamp {
        Some(module.add_spec_const(
            f32_ty,
            SPEC_ID_HDR_CLAMP_MAX,
            SpecConstDefault::Scalar32(65504.0f32.to_bits()),
            Some("hdr_clamp_max".to_string()),
        ))
    } else {
        None
    };
    let f0 = module.intern_const(f32_ty, ConstValue::Float(u64::from(0.0f32.to_bits())));

    let entry_fn = module.entry_func;
    let block_ids: Vec<BlockId> = module
        .func(entry_fn)
        .blocks
        .iter()
        .map(|b| b.id)
        .collect();

    for bid in block_ids {
        let old_insts = module.func(entry_fn).block(bid).insts.clone();
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut changed = false;

        for iid in old_insts {
            let mrt_store = match module.func(entry_fn).inst(iid).op {
                Op::Store { ptr, value, access } => float_mrt_vars
                    .iter()
                    .find(|&&(v, _)| v == ptr)
                    .map(|&(_, len)| (ptr, value, access, len)),
                _ => None,
            };

            if let Some((ptr, val, access, len)) = mrt_store {
                changed = true;
                let neg_hdr = hdr_max.map(|hm| {
                    emit_in_vec(
                        module,
                        entry_fn,
                        bid,
                        &mut new_insts,
                        f32_ty,
                        InstFlags::NONE,
                        Op::FNegate(hm),
                    )
                });
                let sanitize = |module: &mut IrModule,
                                out: &mut Vec<InstId>,
                                mut comp: ValueId|
                 -> ValueId {
                    if nan_scrub {
                        let is_nan = emit_in_vec(
                            module,
                            entry_fn,
                            bid,
                            out,
                            bool_ty,
                            InstFlags::NONE,
                            Op::IsNan(comp),
                        );
                        comp = emit_in_vec(
                            module,
                            entry_fn,
                            bid,
                            out,
                            f32_ty,
                            InstFlags::NONE,
                            Op::Select {
                                cond: is_nan,
                                true_val: f0,
                                false_val: comp,
                            },
                        );
                    }
                    if let (Some(hm), Some(nhm)) = (hdr_max, neg_hdr) {
                        comp = emit_in_vec(
                            module,
                            entry_fn,
                            bid,
                            out,
                            f32_ty,
                            InstFlags::NONE,
                            Op::GlslExt {
                                op: GlslOp::FClamp,
                                args: SmallVec::from_slice(&[comp, nhm, hm]),
                            },
                        );
                    }
                    comp
                };

                let sanitized = if len == 1 {
                    sanitize(module, &mut new_insts, val)
                } else {
                    let vec_ty = module.intern_type(IrType::Vec { elem: f32_ty, len });
                    let mut comps = SmallVec::<[ValueId; 4]>::new();
                    for c in 0..u32::from(len) {
                        let raw = emit_in_vec(
                            module,
                            entry_fn,
                            bid,
                            &mut new_insts,
                            f32_ty,
                            InstFlags::NONE,
                            Op::CompositeExtract {
                                composite: val,
                                indices: SmallVec::from_slice(&[c]),
                            },
                        );
                        comps.push(sanitize(module, &mut new_insts, raw));
                    }
                    emit_in_vec(
                        module,
                        entry_fn,
                        bid,
                        &mut new_insts,
                        vec_ty,
                        InstFlags::NONE,
                        Op::CompositeConstruct(comps),
                    )
                };

                emit_void_in_vec(
                    module,
                    entry_fn,
                    &mut new_insts,
                    InstFlags::NONE,
                    Op::Store {
                        ptr,
                        value: sanitized,
                        access,
                    },
                );
            } else {
                new_insts.push(iid);
            }
        }

        if changed {
            module.func_mut(entry_fn).block_mut(bid).insts = new_insts;
        }
    }
}

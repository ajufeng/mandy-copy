//! Structural verifier integration tests for `vk-spv-ir`.

use vk_spv_ir::{
    AddressingModel, ImageDim, ImageFormat, ImageOperands, ImageType, InstFlags, IrBuilder,
    LoopControl, MemoryAccess, MemoryModel, MemorySemantics, Op, Scope, SelectionControl,
    ShaderStage, StorageClass, StructMember, ValueDef, VarDecorations, VerifyError,
    WaveLoweringMode, verify_module,
};

#[test]
fn catches_dominance_violation_across_guard_branch() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let c1 = b.const_u32(1);
    let cond = b.const_bool(true);
    let body = b.create_block(Some("guard_body"));
    let merge = b.create_block(Some("merge"));

    b.selection_merge(merge, SelectionControl::None);
    b.branch_cond(cond, body, merge);

    b.switch_to_block(body);
    let inner = b.iadd(c1, c1);
    b.branch(merge);

    b.switch_to_block(merge);
    let _bad = b.iadd(inner, c1);
    b.ret();

    let err = verify_module(&b.finish()).unwrap_err();
    assert!(matches!(err, VerifyError::DominanceViolation { value, .. } if value == inner));
}

#[test]
fn accepts_valid_phi_across_guard_branch() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b.ty_u32();
    let entry = b.current_block();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let cond = b.const_bool(true);
    let body = b.create_block(Some("guard_body"));
    let merge = b.create_block(Some("merge"));

    b.selection_merge(merge, SelectionControl::None);
    b.branch_cond(cond, body, merge);

    b.switch_to_block(body);
    let inner = b.iadd(c1, c1);
    b.branch(merge);

    b.switch_to_block(merge);
    let merged = b.phi(u32_ty, &[(inner, body), (c0, entry)]);
    let _ok = b.iadd(merged, c1);
    b.ret();

    verify_module(&b.finish()).expect("valid SSA with OpPhi must pass");
}

#[test]
fn accepts_valid_structured_loop_with_phi_backedge() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b.ty_u32();
    let entry = b.current_block();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c8 = b.const_u32(8);

    let hdr = b.create_block(Some("loop_hdr"));
    let body = b.create_block(Some("loop_body"));
    let cont = b.create_block(Some("loop_cont"));
    let merge = b.create_block(Some("loop_merge"));

    b.branch(hdr);

    b.switch_to_block(hdr);
    let phi_val = b.phi(u32_ty, &[(c0, entry)]);
    let keep_going = b.uless_than(phi_val, c8);
    b.loop_merge(merge, cont, LoopControl::None);
    b.branch_cond(keep_going, body, merge);

    b.switch_to_block(body);
    b.branch(cont);

    b.switch_to_block(cont);
    let next = b.iadd(phi_val, c1);
    b.branch(hdr);

    b.switch_to_block(merge);
    b.ret();

    let mut module = b.finish();
    if let ValueDef::Inst { func, inst, .. } = module.value(phi_val).def
        && let Op::Phi(ref mut incoming) = module.func_mut(func).inst_mut(inst).op
    {
        incoming.push((next, cont));
    }

    verify_module(&module).expect("valid structured loop with OpPhi back-edge must pass");
}

#[test]
fn catches_broken_phi_missing_predecessor() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b.ty_u32();
    let c1 = b.const_u32(1);
    let cond = b.const_bool(true);
    let body = b.create_block(Some("body"));
    let merge = b.create_block(Some("merge"));

    b.selection_merge(merge, SelectionControl::None);
    b.branch_cond(cond, body, merge);

    b.switch_to_block(body);
    let inner = b.iadd(c1, c1);
    b.branch(merge);

    b.switch_to_block(merge);
    let _bad_phi = b.phi(u32_ty, &[(inner, body)]);
    b.ret();

    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::InvalidPhiPredecessors { .. })
    ));
}

#[test]
fn catches_phi_not_at_top_of_block() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b.ty_u32();
    let entry = b.current_block();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let cond = b.const_bool(true);
    let body = b.create_block(Some("body"));
    let merge = b.create_block(Some("merge"));

    b.selection_merge(merge, SelectionControl::None);
    b.branch_cond(cond, body, merge);

    b.switch_to_block(body);
    b.branch(merge);

    b.switch_to_block(merge);
    let _first = b.iadd(c0, c1);
    let _late_phi = b.phi(u32_ty, &[(c1, body), (c0, entry)]);
    b.ret();

    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::PhiNotAtBlockStart { .. })
    ));
}

#[test]
fn catches_bad_merge_block_not_dominated() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let cond = b.const_bool(true);
    let left = b.create_block(Some("left"));
    let right = b.create_block(Some("right"));
    let shared_end = b.create_block(Some("shared_end"));

    b.selection_merge(shared_end, SelectionControl::None);
    b.branch_cond(cond, left, right);

    b.switch_to_block(left);
    b.selection_merge(shared_end, SelectionControl::None);
    b.branch_cond(cond, shared_end, shared_end);

    b.switch_to_block(right);
    b.branch(shared_end);

    b.switch_to_block(shared_end);
    b.ret();

    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::InvalidMerge { .. })
    ));
}

#[test]
fn catches_type_mismatch_on_load_and_add() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b.ty_u32();
    let cf = b.const_f32(1.0);
    let cu = b.const_u32(1);
    let _bad = b.emit_val(u32_ty, InstFlags::NONE, Op::IAdd(cu, cf));
    b.ret();
    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::TypeMismatch { .. })
    ));

    let mut b2 = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty2 = b2.ty_u32();
    let f32_ty2 = b2.ty_f32();
    let (_, ptr) = b2.add_local_var(u32_ty2, Some("x"));
    let _bad_load = b2.load(f32_ty2, ptr, MemoryAccess::NONE, InstFlags::NONE);
    b2.ret();
    assert!(matches!(
        verify_module(&b2.finish()),
        Err(VerifyError::TypeMismatch { .. })
    ));
}

#[test]
fn catches_barrier_and_implicit_lod_in_lane_divergent_guard() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let cond = b.const_bool(true);
    let guard = b.create_block(Some("active_run"));
    let merge = b.create_block(Some("merge"));
    b.set_lane_divergent_guard(guard, true);

    b.selection_merge(merge, SelectionControl::None);
    b.branch_cond(cond, guard, merge);

    b.switch_to_block(guard);
    b.control_barrier(
        Scope::Workgroup,
        Scope::Workgroup,
        MemorySemantics::WORKGROUP_GLSL450,
    );
    b.branch(merge);

    b.switch_to_block(merge);
    b.ret();
    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::UniformCfViolation { .. })
    ));

    // Implicit-LOD image_sample inside a lane-divergent Fragment guard is forbidden!
    let mut bf = IrBuilder::new(ShaderStage::Fragment, "main");
    let f32_ty = bf.ty_f32();
    let vec2_ty = bf.ty_vec(f32_ty, 2);
    let vec4_ty = bf.ty_vec(f32_ty, 4);
    let img_ty = bf.ty_image(ImageType {
        sampled_type: f32_ty,
        dim: ImageDim::Dim2D,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled: 1,
        format: ImageFormat::Unknown,
    });
    let samp_ty = bf.ty_sampler();
    let si_ty = bf.ty_sampled_image(img_ty);
    let (_, img_var) = bf.add_global(
        StorageClass::UniformConstant,
        img_ty,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(0),
            ..Default::default()
        },
        None,
    );
    let (_, samp_var) = bf.add_global(
        StorageClass::UniformConstant,
        samp_ty,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(1),
            ..Default::default()
        },
        None,
    );
    let img = bf.load(img_ty, img_var, MemoryAccess::NONE, InstFlags::NONE);
    let samp = bf.load(samp_ty, samp_var, MemoryAccess::NONE, InstFlags::NONE);
    let si = bf.sampled_image(si_ty, img, samp, InstFlags::NONE);
    let cf0 = bf.const_f32(0.0);
    let uv = bf.const_composite(vec2_ty, &[cf0, cf0]);

    let active = bf.const_bool(true);
    let guard_f = bf.create_block(Some("active_guard"));
    let merge_f = bf.create_block(Some("merge_f"));
    bf.set_lane_divergent_guard(guard_f, true);
    bf.selection_merge(merge_f, SelectionControl::None);
    bf.branch_cond(active, guard_f, merge_f);

    bf.switch_to_block(guard_f);
    let _bad_sample = bf.image_sample_implicit_lod(vec4_ty, si, uv, ImageOperands::NONE);
    bf.branch(merge_f);

    bf.switch_to_block(merge_f);
    bf.ret();
    assert!(matches!(
        verify_module(&bf.finish()),
        Err(VerifyError::UniformCfViolation { .. })
    ));
}

#[test]
fn catches_subgroup_in_emulated_xbuf_and_vmm_contracts() {
    let mut b0 = IrBuilder::new(ShaderStage::Compute, "main");
    b0.set_wave_lowering_mode(WaveLoweringMode::EmulatedXbuf);
    let c1 = b0.const_u32(1);
    let dir = b0.const_u32(0);
    let _bad = b0.quad_swap(Scope::Subgroup, c1, dir);
    b0.ret();
    assert!(matches!(
        verify_module(&b0.finish()),
        Err(VerifyError::UniformCfViolation { .. })
    ));

    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Vulkan);
    let u32_ty = b.ty_u32();
    let st = b.ty_struct(Some("Cell"), vec![StructMember::with_offset(u32_ty, 0)], true);
    let (_, _) = b.add_global(
        StorageClass::StorageBuffer,
        st,
        VarDecorations {
            coherent: true,
            ..Default::default()
        },
        Some("bad_coherent"),
    );
    b.ret();
    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));

    let mut b2 = IrBuilder::new(ShaderStage::Compute, "main");
    b2.set_memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Vulkan);
    let u32_ty2 = b2.ty_u32();
    let uvec2_ty = b2.ty_vec(u32_ty2, 2);
    let c0 = b2.const_u32(0);
    let uv = b2.const_composite(uvec2_ty, &[c0, c0]);
    let psb_ptr_ty = b2.ty_ptr(StorageClass::PhysicalStorageBuffer, u32_ty2);
    let ptr = b2.bitcast(psb_ptr_ty, uv);
    let _unaligned = b2.load(u32_ty2, ptr, MemoryAccess::NONE, InstFlags::NONE);
    b2.ret();
    assert!(matches!(
        verify_module(&b2.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));
}

#[test]
fn rejects_irreducible_cfg_and_unmarked_backedge_and_bad_loop_cont() {
    // 1. Irreducible 2-entry loop: entry -> {a, b}, a -> {b, exit}, b -> a
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let cond = b.const_bool(true);
    let blk_a = b.create_block(Some("a"));
    let blk_b = b.create_block(Some("b"));
    let exit = b.create_block(Some("exit"));
    b.branch_cond(cond, blk_a, blk_b);
    b.switch_to_block(blk_a);
    b.branch_cond(cond, blk_b, exit);
    b.switch_to_block(blk_b);
    b.branch(blk_a);
    b.switch_to_block(exit);
    b.ret();
    assert!(matches!(
        verify_module(&b.finish()),
        Err(VerifyError::InvalidMerge { detail, .. }) if detail.contains("irreducible")
    ));

    // 2. Reducible back-edge without OpLoopMerge on header.
    let mut b2 = IrBuilder::new(ShaderStage::Compute, "main");
    let cond2 = b2.const_bool(true);
    let hdr = b2.create_block(Some("hdr"));
    let exit2 = b2.create_block(Some("exit"));
    b2.branch(hdr);
    b2.switch_to_block(hdr);
    b2.branch_cond(cond2, hdr, exit2);
    b2.switch_to_block(exit2);
    b2.ret();
    assert!(matches!(
        verify_module(&b2.finish()),
        Err(VerifyError::InvalidMerge { detail, .. }) if detail.contains("OpLoopMerge")
    ));

    // 3. LoopMerge where `cont` is placed AFTER `merge` (dominated by `merge`).
    let mut b3 = IrBuilder::new(ShaderStage::Compute, "main");
    let cond3 = b3.const_bool(true);
    let hdr3 = b3.create_block(Some("hdr"));
    let merge3 = b3.create_block(Some("merge"));
    let cont3 = b3.create_block(Some("cont_after_merge"));
    b3.branch(hdr3);
    b3.switch_to_block(hdr3);
    b3.loop_merge(merge3, cont3, LoopControl::None);
    b3.branch_cond(cond3, merge3, merge3);
    b3.switch_to_block(merge3);
    b3.branch(cont3);
    b3.switch_to_block(cont3);
    b3.ret();
    assert!(matches!(
        verify_module(&b3.finish()),
        Err(VerifyError::InvalidMerge { detail, .. }) if detail.contains("dominated by merge")
    ));
}

#[test]
fn accepts_self_loop_with_phi_and_loop_merge() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b.ty_u32();
    let entry = b.current_block();
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c4 = b.const_u32(4);

    let hdr = b.create_block(Some("self_loop"));
    let merge = b.create_block(Some("after"));
    b.branch(hdr);

    b.switch_to_block(hdr);
    let idx = b.phi(u32_ty, &[(c0, entry)]);
    let next = b.iadd(idx, c1);
    let cond = b.uless_than(next, c4);
    b.loop_merge(merge, hdr, LoopControl::None);
    b.branch_cond(cond, hdr, merge);

    b.switch_to_block(merge);
    b.ret();

    let mut module = b.finish();
    if let ValueDef::Inst { func, inst, .. } = module.value(idx).def
        && let Op::Phi(ref mut incoming) = module.func_mut(func).inst_mut(inst).op
    {
        incoming.push((next, hdr));
    }
    verify_module(&module).expect("self-loop with OpPhi and LoopMerge(cont=hdr) must pass");
}

#[test]
fn rejects_early_fragment_tests_with_demote_kill_or_depth_replacing() {
    use vk_spv_ir::ExecutionMode;

    // EarlyFragmentTests + DemoteToHelperInvocation
    let mut b1 = IrBuilder::new(ShaderStage::Fragment, "main");
    b1.add_execution_mode(ExecutionMode::OriginUpperLeft);
    b1.add_execution_mode(ExecutionMode::EarlyFragmentTests);
    b1.demote_to_helper();
    b1.ret();
    assert!(matches!(
        verify_module(&b1.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));

    // EarlyFragmentTests + OpKill
    let mut b2 = IrBuilder::new(ShaderStage::Fragment, "main");
    b2.add_execution_mode(ExecutionMode::OriginUpperLeft);
    b2.add_execution_mode(ExecutionMode::EarlyFragmentTests);
    b2.kill();
    assert!(matches!(
        verify_module(&b2.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));

    // EarlyFragmentTests + DepthReplacing
    let mut b3 = IrBuilder::new(ShaderStage::Fragment, "main");
    b3.add_execution_mode(ExecutionMode::OriginUpperLeft);
    b3.add_execution_mode(ExecutionMode::EarlyFragmentTests);
    b3.add_execution_mode(ExecutionMode::DepthReplacing);
    b3.ret();
    assert!(matches!(
        verify_module(&b3.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));
}

#[test]
fn rejects_oob_ids_and_cyclic_types_without_panicking() {
    use vk_spv_ir::{FuncId, InstId, IrType, TypeId, ValueId};

    // OOB TypeId on function return type
    let mut b1 = IrBuilder::new(ShaderStage::Compute, "main");
    b1.ret();
    let mut m1 = b1.finish();
    m1.func_mut(FuncId(0)).ret_ty = TypeId(9999);
    assert!(matches!(
        verify_module(&m1),
        Err(VerifyError::InvalidTypeId { .. })
    ));

    // OOB InstId inside block.insts
    let mut b2 = IrBuilder::new(ShaderStage::Compute, "main");
    b2.ret();
    let mut m2 = b2.finish();
    m2.func_mut(FuncId(0)).blocks[0].insts.push(InstId(9999));
    assert!(matches!(
        verify_module(&m2),
        Err(VerifyError::InvalidInstId { .. })
    ));

    // OOB FuncId in FunctionCall
    let mut b3 = IrBuilder::new(ShaderStage::Compute, "main");
    let void_ty = b3.ty_void();
    b3.emit_val(
        void_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: FuncId(99),
            args: Default::default(),
        },
    );
    b3.ret();
    assert!(matches!(
        verify_module(&b3.finish()),
        Err(VerifyError::InvalidFuncId { .. })
    ));

    // OOB ValueId operand
    let mut b4 = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b4.ty_u32();
    let c0 = b4.const_u32(0);
    b4.emit_val(u32_ty, InstFlags::NONE, Op::IAdd(c0, ValueId(9999)));
    b4.ret();
    assert!(matches!(
        verify_module(&b4.finish()),
        Err(VerifyError::InvalidValueId { .. })
    ));

    // Cyclic IrType (Pointer -> itself)
    let mut b5 = IrBuilder::new(ShaderStage::Compute, "main");
    b5.ret();
    let mut m5 = b5.finish();
    let cyc_id = TypeId(m5.types.len() as u32);
    m5.types.push(IrType::Pointer {
        storage_class: StorageClass::Private,
        pointee: cyc_id,
        stride: None,
    });
    assert!(matches!(
        verify_module(&m5),
        Err(VerifyError::ContractViolation { detail, .. }) if detail.contains("cyclic")
    ));
}

#[test]
fn rejects_mixed_width_iadd_64bit_switch_vmm_direction_and_dup_spec_id() {
    // IAdd(u32, u64) rejected
    let mut b1 = IrBuilder::new(ShaderStage::Compute, "main");
    let u32_ty = b1.ty_u32();
    let c32 = b1.const_u32(1);
    let c64 = b1.const_u64(1);
    b1.emit_val(u32_ty, InstFlags::NONE, Op::IAdd(c32, c64));
    b1.ret();
    assert!(matches!(
        verify_module(&b1.finish()),
        Err(VerifyError::TypeMismatch { .. })
    ));

    // 64-bit Switch selector rejected
    let mut b2 = IrBuilder::new(ShaderStage::Compute, "main");
    let s64 = b2.const_u64(0);
    let def = b2.create_block(Some("def"));
    b2.switch(s64, def, &[]);
    b2.switch_to_block(def);
    b2.ret();
    assert!(matches!(
        verify_module(&b2.finish()),
        Err(VerifyError::TypeMismatch { .. })
    ));

    // MakeAvailable under Glsl450 rejected
    let mut b3 = IrBuilder::new(ShaderStage::Compute, "main");
    b3.control_barrier(
        Scope::Workgroup,
        Scope::Workgroup,
        MemorySemantics::WORKGROUP_VMM_COHERENT,
    );
    b3.ret();
    assert!(matches!(
        verify_module(&b3.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));

    // MakePointerAvailable on Load (wrong direction) rejected
    let mut b4 = IrBuilder::new(ShaderStage::Compute, "main");
    b4.set_memory_model(AddressingModel::Logical, MemoryModel::Vulkan);
    let u32_ty4 = b4.ty_u32();
    let (_, ptr) = b4.add_local_var(u32_ty4, None);
    b4.load(
        u32_ty4,
        ptr,
        MemoryAccess::NONE.with_make_available(Scope::Device),
        InstFlags::NONE,
    );
    b4.ret();
    assert!(matches!(
        verify_module(&b4.finish()),
        Err(VerifyError::ContractViolation { .. })
    ));

    // Duplicate SpecId rejected
    let mut b5 = IrBuilder::new(ShaderStage::Compute, "main");
    let _s1 = b5.spec_const_f32(0, 1.0, None);
    let _s2 = b5.spec_const_f32(0, 2.0, None);
    b5.ret();
    assert!(matches!(
        verify_module(&b5.finish()),
        Err(VerifyError::ContractViolation { detail, .. }) if detail.contains("duplicate SpecId")
    ));
}

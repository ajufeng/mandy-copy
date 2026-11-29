//! End-to-end integration tests building real SPIR-V 1.5 binaries with `vk-spv-ir` + `vk-spv-emit`,
//! validating them against `/usr/bin/spirv-val`, and executing them on `vk-spv-interp`.

use std::io::Write;
use std::process::{Command, Stdio};

use vk_spv_emit::emit_module;
use vk_spv_interp::{
    DispatchEnv, HelperBallotPolicy, ImageData, InterpConfig, InterpError, Value, run_compute,
    run_fragment_quad, run_mesh,
};
use vk_spv_ir::{
    AddressingModel, BuiltIn, ExecutionMode, GroupOperation, ImageDim, ImageFormat, ImageType,
    InstFlags, IrBuilder, LoopControl, MemoryAccess, MemoryModel, MemorySemantics, Op, Scope,
    SelectionControl, ShaderStage, StorageClass, StructMember, ValueDef, VarDecorations,
};

fn validate_spirv(words: &[u32]) {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    for env in ["vulkan1.2", "vulkan1.3"] {
        let mut child = Command::new("/usr/bin/spirv-val")
            .args(["--target-env", env])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("failed to spawn /usr/bin/spirv-val");
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&bytes)
            .expect("write spv bytes");
        let out = child.wait_with_output().expect("wait spirv-val");
        assert!(
            out.status.success(),
            "spirv-val --target-env {env} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

fn push_u32(buf: &mut [u8], byte_offset: usize, val: u32) {
    buf[byte_offset..byte_offset + 4].copy_from_slice(&val.to_le_bytes());
}

fn push_u64(buf: &mut [u8], byte_offset: usize, val: u64) {
    buf[byte_offset..byte_offset + 8].copy_from_slice(&val.to_le_bytes());
}

/// 1. Compute shader with `PhysicalStorageBuffer` (`uvec2` bitcast, zero Int64), `PushConstant`,
///    `Workgroup` LDS + `OpControlBarrier`, and `OpPhi` loop — plus Workgroup race detection!
#[test]
fn compute_psb_uvec2_push_const_lds_barrier_and_phi_loop() {
    fn build_shader(emit_barrier: bool) -> Vec<u32> {
        let mut b = IrBuilder::new(ShaderStage::Compute, "main");
        b.set_memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Vulkan);
        b.add_execution_mode(ExecutionMode::LocalSize(8, 1, 1));

        let u32_ty = b.ty_u32();
        let uvec2_ty = b.ty_vec(u32_ty, 2);
        let uvec3_ty = b.ty_vec(u32_ty, 3);

        // Push constants: offset 0 = uvec2 out_bda, offset 8 = u32 bias
        let pc_struct = b.ty_struct(
            Some("PushConsts"),
            vec![
                StructMember::with_offset(uvec2_ty, 0),
                StructMember::with_offset(u32_ty, 8),
            ],
            true,
        );
        let (_, pc_var) = b.add_global(
            StorageClass::PushConstant,
            pc_struct,
            VarDecorations::default(),
            Some("pc"),
        );

        let (_, lid_var) = b.add_global(
            StorageClass::Input,
            uvec3_ty,
            VarDecorations { builtin: Some(BuiltIn::LocalInvocationId), ..Default::default() },
            Some("lid"),
        );

        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c8 = b.const_u32(8);

        let lds_arr_ty = b.ty_array(u32_ty, c8, None);
        let (_, lds_var) = b.add_global(StorageClass::Workgroup, lds_arr_ty, VarDecorations::default(), Some("lds"));

        let out_arr_ty = b.ty_array(u32_ty, c8, Some(4));
        let psb_struct = b.ty_struct(Some("PsbOut"), vec![StructMember::with_offset(out_arr_ty, 0)], true);
        let psb_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, psb_struct);
        let psb_u32_ptr_ty = b.ty_ptr(StorageClass::PhysicalStorageBuffer, u32_ty);
        let pc_uvec2_ptr = b.ty_ptr(StorageClass::PushConstant, uvec2_ty);
        let pc_u32_ptr = b.ty_ptr(StorageClass::PushConstant, u32_ty);
        let lds_elem_ptr = b.ty_ptr(StorageClass::Workgroup, u32_ty);

        let lid = b.load(uvec3_ty, lid_var, MemoryAccess::NONE, InstFlags::NONE);
        let tid = b.composite_extract(u32_ty, lid, &[0]);

        let bias_ptr = b.access_chain(pc_u32_ptr, pc_var, &[c1], InstFlags::NONE);
        let bias = b.load(u32_ty, bias_ptr, MemoryAccess::NONE, InstFlags::NONE);

        // Each lane writes `lds[tid] = tid + bias`
        let my_val = b.iadd(tid, bias);
        let lds_wr = b.access_chain(lds_elem_ptr, lds_var, &[tid], InstFlags::NONE);
        b.store(lds_wr, my_val, MemoryAccess::NONE);

        if emit_barrier {
            b.control_barrier(
                Scope::Workgroup,
                Scope::Workgroup,
                MemorySemantics::WORKGROUP_VMM_COHERENT,
            );
        }

        // OpPhi loop summing all 8 LDS elements: sum = sum_{k=0..8} lds[k]
        let entry_blk = b.current_block();
        let hdr = b.create_block(Some("hdr"));
        let body = b.create_block(Some("body"));
        let cont = b.create_block(Some("cont"));
        let merge = b.create_block(Some("merge"));
        b.branch(hdr);

        b.switch_to_block(hdr);
        let k_phi = b.phi(u32_ty, &[(c0, entry_blk)]);
        let sum_phi = b.phi(u32_ty, &[(c0, entry_blk)]);
        let cond = b.uless_than(k_phi, c8);
        b.loop_merge(merge, cont, LoopControl::None);
        b.branch_cond(cond, body, merge);

        b.switch_to_block(body);
        let lp = b.access_chain(lds_elem_ptr, lds_var, &[k_phi], InstFlags::NONE);
        let lv = b.load(u32_ty, lp, MemoryAccess::NONE, InstFlags::NONE);
        let next_sum = b.iadd(sum_phi, lv);
        b.branch(cont);

        b.switch_to_block(cont);
        let next_k = b.iadd(k_phi, c1);
        b.branch(hdr);

        b.switch_to_block(merge);
        // Write `sum + tid` to PSB[tid] via uvec2 bitcast!
        let bda_ptr = b.access_chain(pc_uvec2_ptr, pc_var, &[c0], InstFlags::NONE);
        let bda_uvec2 = b.load(uvec2_ty, bda_ptr, MemoryAccess::NONE, InstFlags::NONE);
        let psb_base = b.bitcast(psb_ptr_ty, bda_uvec2);
        let out_ptr = b.access_chain(psb_u32_ptr_ty, psb_base, &[c0, tid], InstFlags::NONE);
        let final_v = b.iadd(sum_phi, tid);
        b.store(
            out_ptr,
            final_v,
            MemoryAccess::aligned(4)
                .with_non_private()
                .with_make_available(Scope::Device),
        );
        b.ret();

        let mut module = b.finish();
        for (phi_v, back_v) in [(k_phi, next_k), (sum_phi, next_sum)] {
            if let ValueDef::Inst { func, inst, .. } = module.value(phi_v).def
                && let Op::Phi(ref mut inc) = module.func_mut(func).inst_mut(inst).op
            {
                inc.push((back_v, cont));
            }
        }
        emit_module(&module).expect("emit compute PSB+LDS+Phi module")
    }

    let words = build_shader(true);
    validate_spirv(&words);

    let bda_addr: u64 = 0x1_0000_2000;
    let mut pc = vec![0u8; 160];
    push_u64(&mut pc, 0, bda_addr);
    push_u32(&mut pc, 8, 10); // bias = 10 -> lds[k] = 10 + k -> sum = 8*10 + 28 = 108

    let env = DispatchEnv::new()
        .with_push_constants(pc.clone())
        .with_psb(bda_addr, vec![0u8; 32]);
    let cfg = InterpConfig {
        subgroup_size: 32,
        check_workgroup_races: true,
        ..Default::default()
    };

    let res = run_compute(&words, &cfg, &env).expect("run compute shader");
    let psb = &res.memory.psb_buffers[0];
    for tid in 0..8u32 {
        assert_eq!(psb.read_u32((tid * 4) as usize), Some(108 + tid));
    }

    // Without barrier, race detector catches cross-lane LDS read-after-write!
    let racy_words = build_shader(false);
    validate_spirv(&racy_words);
    let race_err = run_compute(&racy_words, &cfg, &env).unwrap_err();
    assert!(
        matches!(race_err, InterpError::WorkgroupRace { .. }),
        "expected WorkgroupRace without barrier, got {race_err:?}"
    );
}

/// 2. Partial-wave compute (`5` active lanes in wave32 & wave64) verifying `BroadcastFirst`,
///    `Ballot`, active `Shuffle`, AND absent-lane `Shuffle` producing `Poison`!
#[test]
fn partial_wave_compute_wave32_and_wave64_and_absent_lane_poison() {
    let build = |local_x: u32| -> Vec<u32> {
        let mut b = IrBuilder::new(ShaderStage::Compute, "main");
        b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        b.add_execution_mode(ExecutionMode::LocalSize(local_x, 1, 1));

        let u32_ty = b.ty_u32();
        let uvec4_ty = b.ty_vec(u32_ty, 4);
        let c0 = b.const_u32(0);
        let c1 = b.const_u32(1);
        let c2 = b.const_u32(2);
        let c3 = b.const_u32(3);
        let c4 = b.const_u32(4);
        let c5 = b.const_u32(5);
        let c7 = b.const_u32(7); // absent lane in a 5-lane partial wave!
        let c100 = b.const_u32(100);
        let c_true = b.const_bool(true);

        let (_, sgl_var) = b.add_global(
            StorageClass::Input,
            u32_ty,
            VarDecorations { builtin: Some(BuiltIn::SubgroupLocalInvocationId), ..Default::default() },
            Some("sgl"),
        );

        let c25 = b.const_u32(25);
        let arr_ty = b.ty_array(u32_ty, c25, Some(4));
        let ssbo_struct = b.ty_struct(Some("OutBuf"), vec![StructMember::with_offset(arr_ty, 0)], true);
        let (_, ssbo_var) = b.add_global(
            StorageClass::StorageBuffer,
            ssbo_struct,
            VarDecorations { descriptor_set: Some(0), binding: Some(0), ..Default::default() },
            Some("out_buf"),
        );
        let ssbo_u32_ptr = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);

        let sgl = b.load(u32_ty, sgl_var, MemoryAccess::NONE, InstFlags::NONE);
        let my_val = b.iadd(sgl, c100); // lanes 0..4 hold [100, 101, 102, 103, 104]

        let bcast = b.emit_val(u32_ty, InstFlags::NONE, Op::GroupNonUniformBroadcastFirst { scope: Scope::Subgroup, value: my_val });
        let ballot = b.emit_val(uvec4_ty, InstFlags::NONE, Op::GroupNonUniformBallot { scope: Scope::Subgroup, pred: c_true });
        let ballot_lo = b.composite_extract(u32_ty, ballot, &[0]);
        let ballot_cnt = b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::GroupNonUniformBallotBitCount { scope: Scope::Subgroup, op: GroupOperation::Reduce, value: ballot },
        );

        let next_sgl = b.iadd(sgl, c1);
        let next_mod = b.emit_val(u32_ty, InstFlags::NONE, Op::UMod(next_sgl, c5));
        let active_shuf = b.emit_val(u32_ty, InstFlags::NONE, Op::GroupNonUniformShuffle { scope: Scope::Subgroup, value: my_val, id: next_mod });
        let absent_shuf = b.emit_val(u32_ty, InstFlags::NONE, Op::GroupNonUniformShuffle { scope: Scope::Subgroup, value: my_val, id: c7 });

        let base = b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(sgl, c5));
        for (slot, val) in [
            (c0, bcast),
            (c1, ballot_lo),
            (c2, ballot_cnt),
            (c3, active_shuf),
            (c4, absent_shuf),
        ] {
            let idx = b.iadd(base, slot);
            let ptr = b.access_chain(ssbo_u32_ptr, ssbo_var, &[c0, idx], InstFlags::NONE);
            b.store(ptr, val, MemoryAccess::NONE);
        }
        b.ret();
        emit_module(&b.finish()).expect("emit partial-wave compute module")
    };

    for wave_size in [32u32, 64u32] {
        let words = build(wave_size);
        validate_spirv(&words);

        let env = DispatchEnv::new().with_storage_buffer(0, 0, vec![0u8; 25 * 4]);
        let cfg = InterpConfig {
            subgroup_size: wave_size,
            active_lanes: Some(5),
            ..Default::default()
        };
        let res = run_compute(&words, &cfg, &env).expect("run partial-wave shader");
        let ssbo = res.memory.storage_buffers.get(&(0, 0)).unwrap();

        for lane in 0..5u32 {
            let base = (lane * 5 * 4) as usize;
            assert_eq!(ssbo.read_u32(base), Some(100), "wave{wave_size} BroadcastFirst");
            assert_eq!(ssbo.read_u32(base + 4), Some(0x1F), "wave{wave_size} Ballot");
            assert_eq!(ssbo.read_u32(base + 8), Some(5), "wave{wave_size} BallotBitCount");
            assert_eq!(
                ssbo.read_u32(base + 12),
                Some(100 + ((lane + 1) % 5)),
                "wave{wave_size} active Shuffle"
            );
            assert!(
                ssbo.is_range_poisoned((base + 16) as u64, 4),
                "wave{wave_size} lane {lane} absent-lane shuffle must poison output!"
            );
        }

        // With trap_on_poison_store = true, absent-lane shuffle store traps cleanly!
        let trap_cfg = InterpConfig {
            trap_on_poison_store: true,
            ..cfg
        };
        let err = run_compute(&words, &trap_cfg, &env).unwrap_err();
        assert!(
            matches!(err, InterpError::PoisonTrap { .. }),
            "expected PoisonTrap on absent-lane shuffle store, got {err:?}"
        );
    }
}

/// 3. Fragment 2x2 quad shader with `OpDemoteToHelperInvocation` + `OpIsHelperInvocationEXT` +
///    `OpGroupNonUniformQuadSwap` + `OpGroupNonUniformBallot`, tested under BOTH
///    `HelperBallotPolicy::StrictNonHelperZero` AND `HelperBallotPolicy::RadvHelperOne`!
#[test]
fn fragment_quad_demote_is_helper_quad_swap_both_ballot_policies() {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let uvec4_ty = b.ty_vec(u32_ty, 4);
    let vec4_ty = b.ty_vec(f32_ty, 4);

    // Push constant 160B tier holding user_pixel_mask at offset 152 (0b0101 -> demote lane 1!)
    let pc_struct = b.ty_struct(
        Some("PushConsts160"),
        vec![StructMember::with_offset(u32_ty, 152)],
        true,
    );
    let (_, pc_var) = b.add_global(
        StorageClass::PushConstant,
        pc_struct,
        VarDecorations::default(),
        Some("pc"),
    );

    let (_, fc_var) = b.add_global(
        StorageClass::Input,
        vec4_ty,
        VarDecorations {
            builtin: Some(BuiltIn::FragCoord),
            ..Default::default()
        },
        Some("frag_coord"),
    );

    let (_, out_var) = b.add_global(
        StorageClass::Output,
        vec4_ty,
        VarDecorations {
            location: Some(0),
            ..Default::default()
        },
        Some("out_color"),
    );

    let pc_u32_ptr = b.ty_ptr(StorageClass::PushConstant, u32_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c_true = b.const_bool(true);
    let cf0 = b.const_f32(0.0);
    let cf1 = b.const_f32(1.0);
    let cf10 = b.const_f32(10.0);

    // Compute pixel quad bit index = (u32(FragCoord.x) & 1) | ((u32(FragCoord.y) & 1) << 1)
    let fc = b.load(vec4_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
    let fx = b.composite_extract(f32_ty, fc, &[0]);
    let fy = b.composite_extract(f32_ty, fc, &[1]);
    let ux = b.convert_f_to_u(u32_ty, fx);
    let uy = b.convert_f_to_u(u32_ty, fy);
    let bx = b.bitwise_and(ux, c1);
    let by_low = b.bitwise_and(uy, c1);
    let by = b.shift_left(by_low, c1);
    let qid = b.bitwise_or(bx, by); // 0, 1, 2, 3

    // Per-lane unique float tag = 10.0 + float(qid) -> [10.0, 11.0, 12.0, 13.0]
    let qid_f = b.convert_u_to_f(f32_ty, qid);
    let my_tag = b.fadd_no_contraction(cf10, qid_f);

    let mask_ptr = b.access_chain(pc_u32_ptr, pc_var, &[c0], InstFlags::NONE);
    let user_mask = b.load(u32_ty, mask_ptr, MemoryAccess::NONE, InstFlags::NONE);
    let shifted_mask = b.shift_right_logical(user_mask, qid);
    let bit = b.bitwise_and(shifted_mask, c1);
    let should_demote = b.iequal(bit, c0);

    let demote_blk = b.create_block(Some("demote"));
    let cont_blk = b.create_block(Some("after_demote"));
    b.selection_merge(cont_blk, SelectionControl::None);
    b.branch_cond(should_demote, demote_blk, cont_blk);

    b.switch_to_block(demote_blk);
    b.demote_to_helper();
    b.branch(cont_blk);

    b.switch_to_block(cont_blk);
    let is_h = b.is_helper_invocation();
    let swap_h = b.quad_swap(Scope::Subgroup, my_tag, c0); // Horizontal: 0<->1, 2<->3
    let swap_v = b.quad_swap(Scope::Subgroup, my_tag, c1); // Vertical:   0<->2, 1<->3
    let swap_d = b.quad_swap(Scope::Subgroup, my_tag, c2); // Diagonal:   0<->3, 1<->2
    let _ = swap_d;

    let ballot = b.emit_val(
        uvec4_ty,
        InstFlags::NONE,
        Op::GroupNonUniformBallot {
            scope: Scope::Subgroup,
            pred: c_true,
        },
    );
    let ballot_lo = b.composite_extract(u32_ty, ballot, &[0]);
    let ballot_f = b.convert_u_to_f(f32_ty, ballot_lo);
    let helper_f = b.select(is_h, cf1, cf0);

    let color = b.composite_construct(vec4_ty, &[swap_h, swap_v, ballot_f, helper_f]);
    b.store(out_var, color, MemoryAccess::NONE);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit fragment quad shader");
    validate_spirv(&words);

    // Mask 0b1101 keeps lanes 0, 2, 3 and demotes lane 1; lane 3 starts as initial helper!
    // Result: lanes 0 & 2 are non-helpers, lanes 1 & 3 are helpers!
    let mut pc = vec![0u8; 160];
    push_u32(&mut pc, 152, 0b1101);
    let env = DispatchEnv::new().with_push_constants(pc);
    let helper_mask = [false, false, false, true];

    // Policy A: StrictNonHelperZero (NVIDIA / Vulkan spec default -> ballot == 0b0101 == 5.0)
    let strict_cfg = InterpConfig {
        subgroup_size: 32,
        helper_ballot_policy: HelperBallotPolicy::StrictNonHelperZero,
        ..Default::default()
    };
    let strict_res =
        run_fragment_quad(&words, &strict_cfg, &env, helper_mask).expect("run strict quad");
    assert_eq!(
        [
            strict_res.invocations[0].is_helper,
            strict_res.invocations[1].is_helper,
            strict_res.invocations[2].is_helper,
            strict_res.invocations[3].is_helper,
        ],
        [false, true, false, true]
    );
    // Lane 0: swap_h=11.0 (from demoted lane 1!), swap_v=12.0, ballot=5.0, is_helper=0.0
    assert_eq!(
        strict_res.invocations[0].location_outputs.get(&0),
        Some(&Value::vec4([11.0, 12.0, 5.0, 0.0]))
    );
    // Lane 2: swap_h=13.0 (from initial helper lane 3!), swap_v=10.0, ballot=5.0, is_helper=0.0
    assert_eq!(
        strict_res.invocations[2].location_outputs.get(&0),
        Some(&Value::vec4([13.0, 10.0, 5.0, 0.0]))
    );
    // Helper lanes 1 & 3 suppress Location 0 output writes!
    assert!(strict_res.invocations[1].location_outputs.is_empty());
    assert!(strict_res.invocations[3].location_outputs.is_empty());

    // Policy B: RadvHelperOne (RADV-style -> helper lanes report 1 -> ballot == 0b1111 == 15.0)
    let radv_cfg = InterpConfig {
        subgroup_size: 32,
        helper_ballot_policy: HelperBallotPolicy::RadvHelperOne,
        ..Default::default()
    };
    let radv_res = run_fragment_quad(&words, &radv_cfg, &env, helper_mask).expect("run radv quad");
    assert_eq!(
        radv_res.invocations[0].location_outputs.get(&0),
        Some(&Value::vec4([11.0, 12.0, 15.0, 0.0]))
    );
    assert_eq!(
        radv_res.invocations[2].location_outputs.get(&0),
        Some(&Value::vec4([13.0, 10.0, 15.0, 0.0]))
    );
    assert!(radv_res.invocations[1].location_outputs.is_empty());
    assert!(radv_res.invocations[3].location_outputs.is_empty());
}

/// 4. `R64ui` Set 0 Binding 29 `OpImageTexelPointer` + `OpAtomicIAdd` 64-bit atomic test!
#[test]
fn compute_r64ui_binding29_image_texel_pointer_atomic_iadd() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Vulkan);
    b.add_execution_mode(ExecutionMode::LocalSize(4, 2, 1));

    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let u64_ty = b.ty_u64();
    let uvec3_ty = b.ty_vec(u32_ty, 3);
    let ivec2_ty = b.ty_vec(i32_ty, 2);

    let img_ty = b.ty_image(ImageType {
        sampled_type: u64_ty,
        dim: ImageDim::Dim2D,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled: 2,
        format: ImageFormat::R64ui,
    });
    let (_, img_var) = b.add_global(
        StorageClass::UniformConstant,
        img_ty,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(29),
            ..Default::default()
        },
        Some("img_r64ui_b29"),
    );

    let (_, gid_var) = b.add_global(
        StorageClass::Input,
        uvec3_ty,
        VarDecorations {
            builtin: Some(BuiltIn::GlobalInvocationId),
            ..Default::default()
        },
        Some("gid"),
    );

    let img_texel_ptr_ty = b.ty_ptr(StorageClass::Image, u64_ty);
    let c0_u32 = b.const_u32(0);
    let c0_i32 = b.const_i32(0);
    let c_inc = b.const_u64(0x0000_0001_0000_0005);

    let gid = b.load(uvec3_ty, gid_var, MemoryAccess::NONE, InstFlags::NONE);
    let gx_u = b.composite_extract(u32_ty, gid, &[0]);
    let gy_u = b.composite_extract(u32_ty, gid, &[1]);
    let gx = b.bitcast(i32_ty, gx_u);
    let gy = b.bitcast(i32_ty, gy_u);

    // Every invocation atomically adds c_inc to texel (gx, gy) AND to shared accumulator (0, 0).
    let coord_xy = b.composite_construct(ivec2_ty, &[gx, gy]);
    let ptr_xy = b.image_texel_pointer(img_texel_ptr_ty, img_var, coord_xy, c0_u32);
    let _ = b.atomic_iadd(u64_ty, ptr_xy, Scope::Device, MemorySemantics::NONE, c_inc);

    let coord_00 = b.const_composite(ivec2_ty, &[c0_i32, c0_i32]);
    let ptr_00 = b.image_texel_pointer(img_texel_ptr_ty, img_var, coord_00, c0_u32);
    let _ = b.atomic_iadd(u64_ty, ptr_00, Scope::Device, MemorySemantics::NONE, c_inc);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit R64ui atomic compute module");
    validate_spirv(&words);

    let mut img = ImageData::new_2d_r64ui(4, 2);
    img.set_r64ui(0, 0, 100);
    let env = DispatchEnv::new().with_image(0, 29, 0, img);
    let res = run_compute(&words, &InterpConfig::default(), &env).expect("run R64ui atomic shader");
    let out_img = res.memory.images.get(&(0, 29, 0)).unwrap();

    // (0,0) gets initial 100 + own write + 8 shared writes = 100 + 9 * 0x1_0000_0005
    assert_eq!(out_img.get_r64ui(0, 0), Some(100 + 9 * 0x0000_0001_0000_0005));
    for y in 0..2u32 {
        for x in 0..4u32 {
            if (x, y) != (0, 0) {
                assert_eq!(out_img.get_r64ui(x, y), Some(0x0000_0001_0000_0005));
            }
        }
    }
}

/// 5. `OpSDot` / `OpUDot` packed 4x8-bit dot product test!
#[test]
fn compute_sdot_and_udot_packed_4x8_bit() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));

    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let ssbo_struct = b.ty_struct(
        Some("DotOut"),
        vec![
            StructMember::with_offset(i32_ty, 0),
            StructMember::with_offset(u32_ty, 4),
        ],
        true,
    );
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_struct,
        VarDecorations {
            descriptor_set: Some(0),
            binding: Some(0),
            ..Default::default()
        },
        Some("dot_out"),
    );

    let ptr_i32 = b.ty_ptr(StorageClass::StorageBuffer, i32_ty);
    let ptr_u32 = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);

    // Bytes of A (LE): [0x02, 0xFF, 0x03, 0xFE] -> signed [2, -1, 3, -2], unsigned [2, 255, 3, 254]
    // Bytes of B (LE): [0x07, 0x06, 0x05, 0x04] -> [7, 6, 5, 4]
    let a_pack = b.const_u32(0xFE03_FF02);
    let b_pack = b.const_u32(0x0405_0607);

    let sdot = b.emit_val(
        i32_ty,
        InstFlags::NONE,
        Op::SDot {
            a: a_pack,
            b: b_pack,
            packed_format: Some(0),
        },
    );
    let udot = b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::UDot {
            a: a_pack,
            b: b_pack,
            packed_format: Some(0),
        },
    );

    let p0 = b.access_chain(ptr_i32, ssbo_var, &[c0], InstFlags::NONE);
    let p1 = b.access_chain(ptr_u32, ssbo_var, &[c1], InstFlags::NONE);
    b.store(p0, sdot, MemoryAccess::NONE);
    b.store(p1, udot, MemoryAccess::NONE);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit SDot/UDot compute module");
    validate_spirv(&words);

    let env = DispatchEnv::new().with_storage_buffer(0, 0, vec![0u8; 8]);
    let res = run_compute(&words, &InterpConfig::default(), &env).expect("run SDot/UDot shader");
    let ssbo = res.memory.storage_buffers.get(&(0, 0)).unwrap();

    // Signed:   2*7 + (-1)*6 + 3*5 + (-2)*4 = 14 - 6 + 15 - 8 = 15
    // Unsigned: 2*7 + 255*6 + 3*5 + 254*4 = 14 + 1530 + 15 + 1016 = 2575
    assert_eq!(ssbo.read_u32(0).map(|v| v as i32), Some(15));
    assert_eq!(ssbo.read_u32(4), Some(2575));
}

/// 6. Mesh shader `OpSetMeshOutputsEXT` + `CullPrimitiveEXT` test!
#[test]
fn mesh_ext_set_mesh_outputs_and_cull_primitive() {
    let mut b = IrBuilder::new(ShaderStage::Mesh, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(32, 1, 1));
    b.add_execution_mode(ExecutionMode::OutputVertices(3));
    b.add_execution_mode(ExecutionMode::OutputPrimitivesEXT(2));
    b.add_execution_mode(ExecutionMode::OutputTrianglesEXT);

    let bool_ty = b.ty_bool();
    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let uvec3_ty = b.ty_vec(u32_ty, 3);
    let vec4_ty = b.ty_vec(f32_ty, 4);

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c3 = b.const_u32(3);
    let c_false = b.const_bool(false);
    let c_true = b.const_bool(true);

    let vtx_struct = b.ty_struct(
        Some("PerVertexOut"),
        vec![StructMember::with_builtin(vec4_ty, BuiltIn::Position)],
        true,
    );
    let vtx_arr_ty = b.ty_array(vtx_struct, c3, None);
    let (_, ms_out_vtx) = b.add_global(
        StorageClass::Output,
        vtx_arr_ty,
        VarDecorations::default(),
        Some("ms_out_vtx"),
    );

    let tri_arr_ty = b.ty_array(uvec3_ty, c2, None);
    let (_, ms_tri_idx) = b.add_global(
        StorageClass::Output,
        tri_arr_ty,
        VarDecorations {
            builtin: Some(BuiltIn::PrimitiveTriangleIndicesEXT),
            ..Default::default()
        },
        Some("ms_tri_idx"),
    );

    let mut cull_member = StructMember::with_builtin(bool_ty, BuiltIn::CullPrimitiveEXT);
    cull_member.per_primitive = true;
    let cull_struct = b.ty_struct(Some("PerPrimCull"), vec![cull_member], true);
    let cull_arr_ty = b.ty_array(cull_struct, c2, None);
    let (_, ms_cull) = b.add_global(
        StorageClass::Output,
        cull_arr_ty,
        VarDecorations {
            per_primitive_ext: true,
            ..Default::default()
        },
        Some("ms_cull"),
    );

    let (_, lidx_var) = b.add_global(
        StorageClass::Input,
        u32_ty,
        VarDecorations {
            builtin: Some(BuiltIn::LocalInvocationIndex),
            ..Default::default()
        },
        Some("lidx"),
    );

    b.set_mesh_outputs(c3, c2);

    let lidx = b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
    let is_lane0 = b.iequal(lidx, c0);
    let emit_blk = b.create_block(Some("emit"));
    let done_blk = b.create_block(Some("done"));
    b.selection_merge(done_blk, SelectionControl::None);
    b.branch_cond(is_lane0, emit_blk, done_blk);

    b.switch_to_block(emit_blk);
    let pos_ptr_ty = b.ty_ptr(StorageClass::Output, vec4_ty);
    let tri_ptr_ty = b.ty_ptr(StorageClass::Output, uvec3_ty);
    let cull_ptr_ty = b.ty_ptr(StorageClass::Output, bool_ty);

    let cf0 = b.const_f32(0.0);
    let cf1 = b.const_f32(1.0);
    let p0 = b.const_composite(vec4_ty, &[cf0, cf0, cf0, cf1]);
    let p1 = b.const_composite(vec4_ty, &[cf1, cf0, cf0, cf1]);
    let p2 = b.const_composite(vec4_ty, &[cf0, cf1, cf0, cf1]);
    for (idx, pos) in [(c0, p0), (c1, p1), (c2, p2)] {
        let ptr = b.access_chain(pos_ptr_ty, ms_out_vtx, &[idx, c0], InstFlags::NONE);
        b.store(ptr, pos, MemoryAccess::NONE);
    }

    let tri0 = b.const_composite(uvec3_ty, &[c0, c1, c2]);
    let tri1 = b.const_composite(uvec3_ty, &[c0, c0, c0]);
    let tp0 = b.access_chain(tri_ptr_ty, ms_tri_idx, &[c0], InstFlags::NONE);
    let tp1 = b.access_chain(tri_ptr_ty, ms_tri_idx, &[c1], InstFlags::NONE);
    b.store(tp0, tri0, MemoryAccess::NONE);
    b.store(tp1, tri1, MemoryAccess::NONE);

    // Prim 0 kept (false), Prim 1 culled (true)
    let cp0 = b.access_chain(cull_ptr_ty, ms_cull, &[c0, c0], InstFlags::NONE);
    let cp1 = b.access_chain(cull_ptr_ty, ms_cull, &[c1, c0], InstFlags::NONE);
    b.store(cp0, c_false, MemoryAccess::NONE);
    b.store(cp1, c_true, MemoryAccess::NONE);
    b.branch(done_blk);

    b.switch_to_block(done_blk);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit MeshEXT module");
    validate_spirv(&words);

    let res = run_mesh(&words, &InterpConfig::default(), &DispatchEnv::new())
        .expect("run MeshEXT shader");
    let mo = &res.memory.mesh_output;
    assert!(mo.set_mesh_outputs_called);
    assert_eq!(mo.vertex_count, Some(3));
    assert_eq!(mo.primitive_count, Some(2));
    assert_eq!(mo.vertex_positions.get(&0), Some(&[0.0, 0.0, 0.0, 1.0]));
    assert_eq!(mo.vertex_positions.get(&1), Some(&[1.0, 0.0, 0.0, 1.0]));
    assert_eq!(mo.vertex_positions.get(&2), Some(&[0.0, 1.0, 0.0, 1.0]));
    assert_eq!(mo.primitive_indices.get(&0), Some(&vec![0, 1, 2]));
    assert_eq!(mo.primitive_indices.get(&1), Some(&vec![0, 0, 0]));
    assert_eq!(mo.cull_primitive.get(&0), Some(&false));
    assert_eq!(mo.cull_primitive.get(&1), Some(&true));
}

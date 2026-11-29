//! Regression & edge-case tests covering divergent CFG/loop reconvergence, parallel `OpPhi` swap,
//! barrier divergence, demoted-lane side-effect suppression, multi-subgroup & WAR LDS races,
//! `OpSDotAccSat` on `u32`, `Function` pointer call params, 1DArray images, and malformed binaries.

use std::io::Write;
use std::process::{Command, Stdio};

use smallvec::smallvec;
use vk_spv_emit::emit_module;
use vk_spv_interp::alu::eval_pure_op;
use vk_spv_interp::decode::{ParsedModule, SpvType, spv};
use vk_spv_interp::subgroup::{HelperBallotPolicy, LaneView, eval_subgroup_op};
use vk_spv_interp::{
    DispatchEnv, ImageData, InterpConfig, InterpError, Scalar, Value, run_compute,
    run_fragment_quad,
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
            .expect("spawn spirv-val");
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val {env} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// (a)+(b)+(c): Divergent `if/else` + `OpPhi` at merge, divergent loop trip counts reconverging
/// before a post-loop `OpGroupNonUniformBallot` + `IAdd`, AND parallel `OpPhi` swap (`a'=b, b'=a`).
#[test]
fn divergent_if_phi_divergent_loop_reconvergence_and_parallel_phi_swap() {
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(8, 1, 1));

    let u32_ty = b.ty_u32();
    let uvec4_ty = b.ty_vec(u32_ty, 4);
    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c3 = b.const_u32(3);
    let c10 = b.const_u32(10);
    let c100 = b.const_u32(100);
    let c200 = b.const_u32(200);
    let c_true = b.const_bool(true);

    let (_, sgl_var) = b.add_global(
        StorageClass::Input,
        u32_ty,
        VarDecorations { builtin: Some(BuiltIn::SubgroupLocalInvocationId), ..Default::default() },
        Some("sgl"),
    );
    let c24 = b.const_u32(24);
    let arr_ty = b.ty_array(u32_ty, c24, Some(4));
    let ssbo_struct = b.ty_struct(Some("Out"), vec![StructMember::with_offset(arr_ty, 0)], true);
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_struct,
        VarDecorations { descriptor_set: Some(0), binding: Some(0), ..Default::default() },
        Some("out"),
    );
    let ptr_u32 = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);

    let sgl = b.load(u32_ty, sgl_var, MemoryAccess::NONE, InstFlags::NONE);

    // (a) Divergent if/else + OpPhi at merge: even lanes -> 100 + sgl, odd lanes -> 200 + sgl.
    let parity = b.bitwise_and(sgl, c1);
    let is_even = b.iequal(parity, c0);
    let then_blk = b.create_block(Some("then"));
    let else_blk = b.create_block(Some("else"));
    let if_merge = b.create_block(Some("if_merge"));
    b.selection_merge(if_merge, SelectionControl::None);
    b.branch_cond(is_even, then_blk, else_blk);

    b.switch_to_block(then_blk);
    let v_then = b.iadd(c100, sgl);
    b.branch(if_merge);

    b.switch_to_block(else_blk);
    let v_else = b.iadd(c200, sgl);
    b.branch(if_merge);

    b.switch_to_block(if_merge);
    let if_val = b.phi(u32_ty, &[(v_then, then_blk), (v_else, else_blk)]);

    // (b)+(c) Divergent loop: lane `sgl` runs `sgl + 1` iterations while parallel-swapping `(a, b)`.
    let trips = b.iadd(sgl, c1);
    let a_init = b.iadd(sgl, c10);
    let b_init = b.iadd(sgl, c100);
    let loop_hdr = b.create_block(Some("loop_hdr"));
    let loop_body = b.create_block(Some("loop_body"));
    let loop_cont = b.create_block(Some("loop_cont"));
    let loop_merge = b.create_block(Some("loop_merge"));
    b.branch(loop_hdr);

    b.switch_to_block(loop_hdr);
    let i_phi = b.phi(u32_ty, &[(c0, if_merge)]);
    let a_phi = b.phi(u32_ty, &[(a_init, if_merge)]);
    let b_phi = b.phi(u32_ty, &[(b_init, if_merge)]);
    let cond = b.uless_than(i_phi, trips);
    b.loop_merge(loop_merge, loop_cont, LoopControl::None);
    b.branch_cond(cond, loop_body, loop_merge);

    b.switch_to_block(loop_body);
    b.branch(loop_cont);

    b.switch_to_block(loop_cont);
    let next_i = b.iadd(i_phi, c1);
    b.branch(loop_hdr);

    // Post-loop reconvergence: ALL 8 lanes must reconverge here before Ballot & IAdd!
    b.switch_to_block(loop_merge);
    let bal = b.emit_val(
        uvec4_ty,
        InstFlags::NONE,
        Op::GroupNonUniformBallot { scope: Scope::Subgroup, pred: c_true },
    );
    let bal_lo = b.composite_extract(u32_ty, bal, &[0]);
    let sum_if = b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformIAdd { scope: Scope::Subgroup, op: GroupOperation::Reduce, value: if_val },
    );

    let base = b.emit_val(u32_ty, InstFlags::NONE, Op::IMul(sgl, c3));
    let c2 = b.const_u32(2);
    let base_1 = b.iadd(base, c1);
    let base_2 = b.iadd(base, c2);
    let p0 = b.access_chain(ptr_u32, ssbo_var, &[c0, base], InstFlags::NONE);
    let p1 = b.access_chain(ptr_u32, ssbo_var, &[c0, base_1], InstFlags::NONE);
    let p2 = b.access_chain(ptr_u32, ssbo_var, &[c0, base_2], InstFlags::NONE);
    b.store(p0, bal_lo, MemoryAccess::NONE);
    b.store(p1, sum_if, MemoryAccess::NONE);
    b.store(p2, a_phi, MemoryAccess::NONE);
    b.ret();

    // Wire parallel-swap back-edges: a_phi <- b_phi, b_phi <- a_phi, i_phi <- next_i!
    let mut module = b.finish();
    for (phi_v, back_v) in [(i_phi, next_i), (a_phi, b_phi), (b_phi, a_phi)] {
        if let ValueDef::Inst { func, inst, .. } = module.value(phi_v).def
            && let Op::Phi(ref mut inc) = module.func_mut(func).inst_mut(inst).op
        {
            inc.push((back_v, loop_cont));
        }
    }

    let words = emit_module(&module).expect("emit divergent CFG+loop+swap module");
    validate_spirv(&words);

    let env = DispatchEnv::new().with_storage_buffer(0, 0, vec![0u8; 24 * 4]);
    let res = run_compute(&words, &InterpConfig::default(), &env).expect("run divergent shader");
    let ssbo = res.memory.storage_buffers.get(&(0, 0)).unwrap();

    // sum_if = (100+0 + 100+2 + 100+4 + 100+6) + (200+1 + 200+3 + 200+5 + 200+7) = 1228
    for lane in 0..8u32 {
        let off = (lane * 3 * 4) as usize;
        assert_eq!(ssbo.read_u32(off), Some(0xFF), "lane {lane} post-loop ballot must see all 8 lanes");
        assert_eq!(ssbo.read_u32(off + 4), Some(1228), "lane {lane} post-loop IAdd");
        // Lane `lane` runs `lane + 1` swaps: odd trips -> b_init (100+lane), even trips -> a_init (10+lane)
        let expected_a = if (lane + 1) % 2 == 1 { 100 + lane } else { 10 + lane };
        assert_eq!(ssbo.read_u32(off + 8), Some(expected_a), "lane {lane} parallel OpPhi swap");
    }
}

/// (d): Divergent `OpControlBarrier` returns `BarrierDivergence` for BOTH `Workgroup` and `Subgroup`.
#[test]
fn divergent_control_barrier_detected_for_workgroup_and_subgroup() {
    for scope in [Scope::Workgroup, Scope::Subgroup] {
        let mut b = IrBuilder::new(ShaderStage::Compute, "main");
        b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
        b.add_execution_mode(ExecutionMode::LocalSize(4, 1, 1));
        let u32_ty = b.ty_u32();
        let c0 = b.const_u32(0);
        let c2 = b.const_u32(2);
        let (_, lidx_var) = b.add_global(
            StorageClass::Input,
            u32_ty,
            VarDecorations { builtin: Some(BuiltIn::LocalInvocationIndex), ..Default::default() },
            Some("lidx"),
        );
        let lidx = b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
        let take_bar = b.uless_than(lidx, c2);
        let bar_blk = b.create_block(Some("bar"));
        let exit_blk = b.create_block(Some("exit"));
        b.selection_merge(exit_blk, SelectionControl::None);
        b.branch_cond(take_bar, bar_blk, exit_blk);

        b.switch_to_block(bar_blk);
        b.control_barrier(scope, scope, MemorySemantics::WORKGROUP_GLSL450);
        b.branch(exit_blk);

        b.switch_to_block(exit_blk);
        let _ = c0;
        b.ret();

        // Note: intentionally divergent barrier (testing VM detection; skip spirv-val VUID check on it).
        let words = emit_module(&b.finish()).expect("emit divergent barrier module");
        let err = run_compute(&words, &InterpConfig::default(), &DispatchEnv::new()).unwrap_err();
        assert!(
            matches!(err, InterpError::BarrierDivergence { arrived: 2, expected: 4 }),
            "scope {scope:?}: expected BarrierDivergence(2, 4), got {err:?}"
        );
    }
}

/// (e): Demoted helper lane suppresses `StorageBuffer`, `PSB`, `OpImageWrite`, and `OpAtomicIAdd`!
#[test]
fn demoted_helper_suppresses_ssbo_psb_image_write_and_atomics() {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::PhysicalStorageBuffer64, MemoryModel::Vulkan);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);

    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let f32_ty = b.ty_f32();
    let uvec2_ty = b.ty_vec(u32_ty, 2);
    let ivec2_ty = b.ty_vec(i32_ty, 2);
    let vec4_ty = b.ty_vec(f32_ty, 4);

    let pc_s = b.ty_struct(Some("Pc"), vec![StructMember::with_offset(uvec2_ty, 0)], true);
    let (_, pc_var) = b.add_global(StorageClass::PushConstant, pc_s, VarDecorations::default(), Some("pc"));
    let (_, fc_var) = b.add_global(
        StorageClass::Input,
        vec4_ty,
        VarDecorations { builtin: Some(BuiltIn::FragCoord), ..Default::default() },
        Some("fc"),
    );
    let c4 = b.const_u32(4);
    let arr4 = b.ty_array(u32_ty, c4, Some(4));
    let buf_s = b.ty_struct(Some("Buf"), vec![StructMember::with_offset(arr4, 0)], true);
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        buf_s,
        VarDecorations { descriptor_set: Some(0), binding: Some(0), ..Default::default() },
        Some("ssbo"),
    );
    let img_ty = b.ty_image(ImageType {
        sampled_type: u32_ty,
        dim: ImageDim::Dim2D,
        depth: 0,
        arrayed: false,
        multisampled: false,
        sampled: 2,
        format: ImageFormat::R32ui,
    });
    let (_, img_var) = b.add_global(
        StorageClass::UniformConstant,
        img_ty,
        VarDecorations { descriptor_set: Some(0), binding: Some(4), ..Default::default() },
        Some("img"),
    );

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c99 = b.const_u32(99);
    let c0_i = b.const_i32(0);

    let fc = b.load(vec4_ty, fc_var, MemoryAccess::NONE, InstFlags::NONE);
    let fx = b.composite_extract(f32_ty, fc, &[0]);
    let fy = b.composite_extract(f32_ty, fc, &[1]);
    let ux = b.convert_f_to_u(u32_ty, fx);
    let uy = b.convert_f_to_u(u32_ty, fy);
    let uy_sh = b.shift_left(uy, c1);
    let qid = b.bitwise_or(ux, uy_sh);

    // Demote lane 1! (Lane 3 starts as initial helper; lanes 0 and 2 remain covered.)
    let is_lane1 = b.iequal(qid, c1);
    let dem_blk = b.create_block(Some("dem"));
    let post_blk = b.create_block(Some("post"));
    b.selection_merge(post_blk, SelectionControl::None);
    b.branch_cond(is_lane1, dem_blk, post_blk);
    b.switch_to_block(dem_blk);
    b.demote_to_helper();
    b.branch(post_blk);

    b.switch_to_block(post_blk);
    // 1. StorageBuffer store[qid] = 99
    let ssbo_u32_ptr = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);
    let sp = b.access_chain(ssbo_u32_ptr, ssbo_var, &[c0, qid], InstFlags::NONE);
    b.store(sp, c99, MemoryAccess::NONE);

    // 2. PSB store[qid] = 99
    let pc_u2_ptr = b.ty_ptr(StorageClass::PushConstant, uvec2_ty);
    let psb_s_ptr = b.ty_ptr(StorageClass::PhysicalStorageBuffer, buf_s);
    let psb_u32_ptr = b.ty_ptr(StorageClass::PhysicalStorageBuffer, u32_ty);
    let bda_ptr = b.access_chain(pc_u2_ptr, pc_var, &[c0], InstFlags::NONE);
    let bda = b.load(uvec2_ty, bda_ptr, MemoryAccess::NONE, InstFlags::NONE);
    let psb_base = b.bitcast(psb_s_ptr, bda);
    let pp = b.access_chain(psb_u32_ptr, psb_base, &[c0, qid], InstFlags::NONE);
    b.store(pp, c99, MemoryAccess::aligned(4));

    // 3. OpImageWrite at (qid, 0) = uvec4(99)
    let img_v = b.load(img_ty, img_var, MemoryAccess::NONE, InstFlags::NONE);
    let qi = b.bitcast(i32_ty, qid);
    let coord = b.composite_construct(ivec2_ty, &[qi, c0_i]);
    let uvec4_ty = b.ty_vec(u32_ty, 4);
    let texel = b.const_composite(uvec4_ty, &[c99, c0, c0, c0]);
    b.emit_void(InstFlags::NONE, Op::ImageWrite { image: img_v, coord, texel, operands: vk_spv_ir::ImageOperands::NONE });

    // 4. OpAtomicIAdd on image texel (0, 1) += 1 (only covered lanes 0 & 2 -> sum == 2!)
    let c1_i = b.const_i32(1);
    let acoord = b.const_composite(ivec2_ty, &[c0_i, c1_i]);
    let tptr_ty = b.ty_ptr(StorageClass::Image, u32_ty);
    let tptr = b.image_texel_pointer(tptr_ty, img_var, acoord, c0);
    let _old = b.atomic_iadd(u32_ty, tptr, Scope::Device, MemorySemantics::NONE, c1);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit demote side-effects module");
    validate_spirv(&words);

    let bda_addr = 0x2000_0000u64;
    let mut pc = vec![0u8; 16];
    pc[0..8].copy_from_slice(&bda_addr.to_le_bytes());
    let env = DispatchEnv::new()
        .with_push_constants(pc)
        .with_storage_buffer(0, 0, vec![0u8; 16])
        .with_psb(bda_addr, vec![0u8; 16])
        .with_image(0, 4, 0, ImageData::new_2d_r32ui(4, 2));

    let res = run_fragment_quad(&words, &InterpConfig::default(), &env, [false, false, false, true])
        .expect("run demote side-effect test");

    let ssbo = res.memory.storage_buffers.get(&(0, 0)).unwrap();
    let psb = &res.memory.psb_buffers[0];
    let img = res.memory.images.get(&(0, 4, 0)).unwrap();

    // Covered lanes 0 & 2 wrote 99; demoted lane 1 and initial helper lane 3 wrote NOTHING (0)!
    assert_eq!([0, 4, 8, 12].map(|o| ssbo.read_u32(o).unwrap()), [99, 0, 99, 0]);
    assert_eq!([0, 4, 8, 12].map(|o| psb.read_u32(o).unwrap()), [99, 0, 99, 0]);
    assert_eq!([0, 1, 2, 3].map(|x| img.get_r32ui(x, 0).unwrap()), [99, 0, 99, 0]);
    assert_eq!(img.get_r32ui(0, 1), Some(2), "only 2 covered lanes must execute OpAtomicIAdd");
}

/// (f): Multi-subgroup (`64` threads on `subgroup_size = 32`) LDS RAW race AND multi-reader WAR race.
#[test]
fn multi_subgroup_lds_raw_and_war_race_detection() {
    // Subgroup 0 lane 0 writes lds[0], subgroup 1 lane 0 (same lane_id == 0, local_index == 32!)
    // reads lds[0] without a barrier -> MUST detect WorkgroupRace!
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(64, 1, 1));
    let u32_ty = b.ty_u32();
    let c0 = b.const_u32(0);
    let c32 = b.const_u32(32);
    let c42 = b.const_u32(42);
    let (_, lidx_var) = b.add_global(
        StorageClass::Input,
        u32_ty,
        VarDecorations { builtin: Some(BuiltIn::LocalInvocationIndex), ..Default::default() },
        Some("lidx"),
    );
    let c4 = b.const_u32(4);
    let lds_arr = b.ty_array(u32_ty, c4, None);
    let (_, lds_var) = b.add_global(StorageClass::Workgroup, lds_arr, VarDecorations::default(), Some("lds"));
    let wg_ptr = b.ty_ptr(StorageClass::Workgroup, u32_ty);

    let lidx = b.load(u32_ty, lidx_var, MemoryAccess::NONE, InstFlags::NONE);
    let p0 = b.access_chain(wg_ptr, lds_var, &[c0], InstFlags::NONE);

    let is_0 = b.iequal(lidx, c0);
    let w_blk = b.create_block(Some("w"));
    let after_w = b.create_block(Some("after_w"));
    b.selection_merge(after_w, SelectionControl::None);
    b.branch_cond(is_0, w_blk, after_w);
    b.switch_to_block(w_blk);
    b.store(p0, c42, MemoryAccess::NONE);
    b.branch(after_w);

    b.switch_to_block(after_w);
    let is_32 = b.iequal(lidx, c32);
    let r_blk = b.create_block(Some("r"));
    let done = b.create_block(Some("done"));
    b.selection_merge(done, SelectionControl::None);
    b.branch_cond(is_32, r_blk, done);
    b.switch_to_block(r_blk);
    let _ = b.load(u32_ty, p0, MemoryAccess::NONE, InstFlags::NONE);
    b.branch(done);

    b.switch_to_block(done);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit multi-subgroup LDS race module");
    validate_spirv(&words);
    let cfg = InterpConfig {
        subgroup_size: 32,
        check_workgroup_races: true,
        ..Default::default()
    };
    let err = run_compute(&words, &cfg, &DispatchEnv::new()).unwrap_err();
    assert!(
        matches!(err, InterpError::WorkgroupRace { writer_lane: 0, reader_lane: 32, .. }),
        "expected cross-subgroup WorkgroupRace(0, 32), got {err:?}"
    );

    // WAR test: lane 0 reads lds[0], lane 1 reads lds[0], then lane 1 writes lds[0] without barrier!
    let mut wg = vk_spv_interp::workgroup::WorkgroupVarMem::new(16);
    wg.record_read(0, 4, 0, true).unwrap();
    wg.record_read(0, 4, 1, true).unwrap();
    let war = wg.record_write(0, 4, 1, true).unwrap_err();
    assert!(matches!(war, InterpError::WorkgroupRace { .. }), "expected WAR race, got {war:?}");
}

/// (g): `OpSDotAccSat` on `u32`, `OpAtomicCompareExchange`/`SMin`/`SMax`, `Function` pointer call
/// param, nested composite->vector `extract_path`, `OpVectorShuffle` poison, `AllEqual` float NaN/±0,
/// and 1DArray image read/write!
#[test]
fn sdot_acc_sat_atomics_fn_ptr_param_nested_extract_poison_and_1d_array() {
    // 1. OpSDotAccSat on %u32 must saturate SIGNED (negative sum -> i32::MIN == 0x8000_0000, NOT 0!)
    let mut m = ParsedModule::parse(&[spv::MAGIC, 0x0001_0500, 0, 32, 0]).unwrap();
    m.types.insert(1, SpvType::Int { width: 32, signed: false });
    m.types.insert(2, SpvType::Float { width: 32 });
    m.types.insert(3, SpvType::Vector { elem: 1, count: 4 });
    m.types.insert(4, SpvType::Bool);

    // a = [-128, -128, -128, -128] (0x80808080), b = [127, 127, 127, 127] (0x7F7F7F7F)
    // dot = -65024, acc = i32::MIN (0x8000_0000 as u32) -> saturates to i32::MIN (0x8000_0000)!
    let sdot_sat = eval_pure_op(
        spv::op::S_DOT_ACC_SAT,
        1,
        &[1, 10, 100, 101, 102, 0],
        &m,
        |id| {
            Ok(match id {
                100 => Value::U32(0x8080_8080),
                101 => Value::U32(0x7F7F_7F7F),
                102 => Value::U32(0x8000_0000),
                _ => Value::U32(0),
            })
        },
    )
    .unwrap();
    assert_eq!(sdot_sat, Some(Value::U32(0x8000_0000)));

    // 2. OpVectorShuffle with bare Poison v1 must NOT mis-index v2!
    let shuf_poison = eval_pure_op(
        spv::op::VECTOR_SHUFFLE,
        3,
        &[3, 10, 200, 201, 2, 3, 4, 5],
        &m,
        |id| {
            Ok(match id {
                200 => Value::Poison,
                201 => Value::uvec4([10, 20, 30, 40]),
                _ => Value::Poison,
            })
        },
    )
    .unwrap()
    .unwrap();
    assert!(shuf_poison.is_poison());

    // 3. Nested composite -> vector extract_path([1, 0, 2])
    let nested = Value::Composite(vec![
        Value::U32(0),
        Value::Composite(vec![Value::uvec4([11, 22, 33, 44])]),
    ]);
    assert_eq!(nested.extract_path(&[1, 0, 2]), Some(Value::U32(33)));

    // 4. OpGroupNonUniformAllEqual: -0.0 == +0.0 is true, NaN == NaN is false!
    let lanes2 = vec![
        LaneView { lane_id: 0, active: true, is_helper: false },
        LaneView { lane_id: 1, active: true, is_helper: false },
    ];
    let eq_zero = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_ALL_EQUAL,
        4,
        &[4, 10, 3, 300],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes2,
        |i, _| Ok(Value::F32(if i == 0 { -0.0 } else { 0.0 })),
    )
    .unwrap();
    assert_eq!(eq_zero[0], Value::Bool(true));
    let eq_nan = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_ALL_EQUAL,
        4,
        &[4, 10, 3, 300],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes2,
        |_, _| Ok(Value::F32(f32::NAN)),
    )
    .unwrap();
    assert_eq!(eq_nan[0], Value::Bool(false));

    // 5. End-to-end shader: Function-ptr parameter call + AtomicCompareExchange/SMin/SMax + 1DArray image!
    let mut b = IrBuilder::new(ShaderStage::Compute, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));
    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);
    let ivec2_ty = b.ty_vec(i32_ty, 2);
    let fn_u32_ptr = b.ty_ptr(StorageClass::Function, u32_ty);

    let ssbo_s = b.ty_struct(
        Some("S"),
        vec![
            StructMember::with_offset(u32_ty, 0),
            StructMember::with_offset(i32_ty, 4),
            StructMember::with_offset(i32_ty, 8),
        ],
        true,
    );
    let (_, ssbo_var) = b.add_global(
        StorageClass::StorageBuffer,
        ssbo_s,
        VarDecorations { descriptor_set: Some(0), binding: Some(0), ..Default::default() },
        Some("s"),
    );
    let img1da_ty = b.ty_image(ImageType {
        sampled_type: f32_ty,
        dim: ImageDim::Dim1D,
        depth: 0,
        arrayed: true,
        multisampled: false,
        sampled: 2,
        format: ImageFormat::Rgba32f,
    });
    let (_, img1da_var) = b.add_global(
        StorageClass::UniformConstant,
        img1da_ty,
        VarDecorations { descriptor_set: Some(0), binding: Some(26), ..Default::default() },
        Some("img1da"),
    );

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let c2 = b.const_u32(2);
    let c5 = b.const_u32(5);
    let c7 = b.const_u32(7);
    let c_neg10 = b.const_i32(-10);
    let c_pos25 = b.const_i32(25);

    // Helper taking `Function` pointer to u32 and adding 5 in-place!
    let entry_fn = b.current_func();
    let add_in_place = b.add_function("add5", u32_ty, &[fn_u32_ptr]);
    let ptr_param = b.module().func(add_in_place).params[0];
    b.switch_to_func(add_in_place);
    let cur = b.load(u32_ty, ptr_param, MemoryAccess::NONE, InstFlags::NONE);
    let upd = b.iadd(cur, c5);
    b.store(ptr_param, upd, MemoryAccess::NONE);
    b.ret_val(upd);

    b.switch_to_func(entry_fn);
    let (_, local_var) = b.add_local_var(u32_ty, Some("x"));
    b.store(local_var, c7, MemoryAccess::NONE);
    let res_v = b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::FunctionCall { func: add_in_place, args: [local_var].into_iter().collect() },
    );

    let sp_u32 = b.ty_ptr(StorageClass::StorageBuffer, u32_ty);
    let sp_i32 = b.ty_ptr(StorageClass::StorageBuffer, i32_ty);
    let p0 = b.access_chain(sp_u32, ssbo_var, &[c0], InstFlags::NONE);
    let p1 = b.access_chain(sp_i32, ssbo_var, &[c1], InstFlags::NONE);
    let p2 = b.access_chain(sp_i32, ssbo_var, &[c2], InstFlags::NONE);
    // CAS: initial 0 == 0 -> swap to res_v (12)
    let _ = b.emit_val(
        u32_ty,
        InstFlags::NONE,
        Op::AtomicCompareExchange {
            ptr: p0,
            scope: Scope::Device,
            equal_sem: MemorySemantics::NONE,
            unequal_sem: MemorySemantics::NONE,
            value: res_v,
            comparator: c0,
        },
    );
    let _ = b.emit_val(i32_ty, InstFlags::NONE, Op::AtomicSMin { ptr: p1, scope: Scope::Device, semantics: MemorySemantics::NONE, value: c_neg10 });
    let _ = b.emit_val(i32_ty, InstFlags::NONE, Op::AtomicSMax { ptr: p2, scope: Scope::Device, semantics: MemorySemantics::NONE, value: c_pos25 });

    // 1DArray write at (x=1, layer=2)
    let img_val = b.load(img1da_ty, img1da_var, MemoryAccess::NONE, InstFlags::NONE);
    let c1_i = b.const_i32(1);
    let c2_i = b.const_i32(2);
    let coord = b.const_composite(ivec2_ty, &[c1_i, c2_i]);
    let cf3 = b.const_f32(3.5);
    let texel = b.const_composite(vec4_ty, &[cf3, cf3, cf3, cf3]);
    b.emit_void(InstFlags::NONE, Op::ImageWrite { image: img_val, coord, texel, operands: vk_spv_ir::ImageOperands::NONE });
    b.ret();

    let words = emit_module(&b.finish()).expect("emit fn-ptr + atomics + 1DArray module");
    validate_spirv(&words);
    let env = DispatchEnv::new()
        .with_storage_buffer(0, 0, vec![0u8; 12])
        .with_image(0, 26, 0, ImageData::new_1d_array_rgba32f(4, 3));
    let res = run_compute(&words, &InterpConfig::default(), &env).expect("run shader");
    let ssbo = res.memory.storage_buffers.get(&(0, 0)).unwrap();
    assert_eq!(ssbo.read_u32(0), Some(12));
    assert_eq!(ssbo.read_u32(4).map(|v| v as i32), Some(-10));
    assert_eq!(ssbo.read_u32(8).map(|v| v as i32), Some(25));
    let out_img = res.memory.images.get(&(0, 26, 0)).unwrap();
    assert_eq!(out_img.get_rgba32f(1, 0, 2), Some([3.5, 3.5, 3.5, 3.5]));
}

/// (h): Zero-panic malformed/truncated function-body binaries, invalid widths, bitfield overflow.
#[test]
fn malformed_function_body_and_overflow_never_panic() {
    let hdr = [spv::MAGIC, 0x0001_0500, 0, 32, 0];
    // 1. Truncated OpIAdd inside function body (only 2 operands instead of 4)
    let mut bad_body = hdr.to_vec();
    bad_body.extend_from_slice(&[
        (2 << 16) | spv::op::TYPE_VOID as u32, 1,
        (3 << 16) | spv::op::TYPE_FUNCTION as u32, 2, 1,
        (5 << 16) | spv::op::FUNCTION as u32, 1, 3, 0, 2,
        (2 << 16) | spv::op::LABEL as u32, 4,
        (3 << 16) | spv::op::I_ADD as u32, 1, 5, // truncated!
        (1 << 16) | spv::op::RETURN as u32,
        (1 << 16) | spv::op::FUNCTION_END as u32,
    ]);
    assert!(matches!(ParsedModule::parse(&bad_body), Err(InterpError::Decode(_))));

    // 2. Invalid OpTypeInt width (128) and OpTypeVector count (99)
    let mut bad_int = hdr.to_vec();
    bad_int.extend_from_slice(&[(4 << 16) | spv::op::TYPE_INT as u32, 1, 128, 0]);
    assert!(matches!(ParsedModule::parse(&bad_int), Err(InterpError::Decode(_))));

    let mut bad_vec = hdr.to_vec();
    bad_vec.extend_from_slice(&[
        (4 << 16) | spv::op::TYPE_INT as u32, 1, 32, 0,
        (4 << 16) | spv::op::TYPE_VECTOR as u32, 2, 1, 99,
    ]);
    assert!(matches!(ParsedModule::parse(&bad_vec), Err(InterpError::Decode(_))));

    // 3. BitFieldUExtract with offset = u32::MAX, count = 1 must return Poison, NOT panic!
    let mut m = ParsedModule::parse(&hdr).unwrap();
    m.types.insert(1, SpvType::Int { width: 32, signed: false });
    let bf = eval_pure_op(
        spv::op::BIT_FIELD_U_EXTRACT,
        1,
        &[1, 10, 100, 101, 102],
        &m,
        |id| {
            Ok(match id {
                100 => Value::U32(0x1234_5678),
                101 => Value::I32(-1),
                102 => Value::U32(1),
                _ => Value::U32(0),
            })
        },
    )
    .unwrap();
    assert_eq!(bf, Some(Value::Poison));

    // 4. Mismatched vector lengths in binary ALU returns TypeMismatch instead of panicking!
    m.types.insert(2, SpvType::Vector { elem: 1, count: 4 });
    let mm = eval_pure_op(
        spv::op::I_ADD,
        2,
        &[2, 10, 100, 101],
        &m,
        |id| {
            Ok(if id == 100 {
                Value::Vec(smallvec![Scalar::U32(1), Scalar::U32(2)])
            } else {
                Value::uvec4([1, 2, 3, 4])
            })
        },
    );
    assert!(matches!(mm, Err(InterpError::TypeMismatch { .. })));
}

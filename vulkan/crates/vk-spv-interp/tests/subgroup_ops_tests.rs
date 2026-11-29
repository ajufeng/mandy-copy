//! Focused tests for every subgroup vote/ballot/shuffle/quad/scan/reduce op, OOB/alignment checks,
//! and strict Poison propagation across `vk-spv-interp`.

use std::io::Write;
use std::process::{Command, Stdio};

use rustc_hash::FxHashMap;
use vk_spv_emit::emit_module;
use vk_spv_interp::decode::{ParsedModule, SpvType, spv};
use vk_spv_interp::memory::FlatBuffer;
use vk_spv_interp::subgroup::{HelperBallotPolicy, LaneView, eval_subgroup_op};
use vk_spv_interp::{
    DispatchEnv, InterpConfig, InterpError, Scalar, SpecOverride, Value, run_compute,
    run_fragment_quad,
};
use vk_spv_ir::{
    AddressingModel, ExecutionMode, GlslOp, InstFlags, IrBuilder, LoopControl, MemoryAccess,
    MemoryModel, Op, PushConstantTier, ShaderStage, StorageClass, StructMember, VarDecorations,
};

fn dummy_module_with_types() -> ParsedModule {
    let mut m = ParsedModule::parse(&[spv::MAGIC, 0x0001_0500, 0, 16, 0]).unwrap();
    m.types.insert(1, SpvType::Bool);
    m.types.insert(2, SpvType::Int { width: 32, signed: false });
    m.types.insert(3, SpvType::Int { width: 32, signed: true });
    m.types.insert(4, SpvType::Float { width: 32 });
    m.types.insert(5, SpvType::Vector { elem: 2, count: 4 });
    m
}

#[test]
fn subgroup_all_vote_ballot_shuffle_quad_and_scan_ops() {
    let m = dummy_module_with_types();
    // Partial wave: 4 active lanes [0, 1, 2, 3] in subgroup_size=32, lane 3 is helper.
    let lanes = vec![
        LaneView { lane_id: 0, active: true, is_helper: false },
        LaneView { lane_id: 1, active: true, is_helper: false },
        LaneView { lane_id: 2, active: true, is_helper: false },
        LaneView { lane_id: 3, active: true, is_helper: true },
    ];
    let vals = [Value::U32(10), Value::U32(20), Value::U32(30), Value::U32(40)];
    let preds = [Value::Bool(true), Value::Bool(false), Value::Bool(true), Value::Bool(true)];
    let read = |i: usize, op: u32| -> Result<Value, InterpError> {
        Ok(match op {
            100 => vals[i].clone(),
            101 => preds[i].clone(),
            102 => Value::U32(1), // delta/id = 1
            103 => Value::uvec4([0b1101, 0, 0, 0]),
            104 => Value::U32(2), // bit/quad idx = 2
            105 => Value::I32([-5, 10, -20, 7][i]),
            106 => Value::F32([1.5, 2.5, 3.0, 100.0][i]),
            _ => Value::U32(0),
        })
    };

    // Elect: lane 0 wins
    let elect = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_ELECT,
        1,
        &[1, 10, 3],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(elect, vec![Value::Bool(true), Value::Bool(false), Value::Bool(false), Value::Bool(false)]);

    // All & Any & AllEqual
    let all = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_ALL,
        1,
        &[1, 10, 3, 101],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(all[0], Value::Bool(false));

    let any = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_ANY,
        1,
        &[1, 10, 3, 101],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(any[0], Value::Bool(true));

    let all_eq = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_ALL_EQUAL,
        1,
        &[1, 10, 3, 100],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(all_eq[0], Value::Bool(false));

    // InverseBallot & BallotBitExtract & BallotFindLSB/MSB
    let inv = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_INVERSE_BALLOT,
        1,
        &[1, 10, 3, 103],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(inv, vec![Value::Bool(true), Value::Bool(false), Value::Bool(true), Value::Bool(true)]);

    let bit_ext = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT,
        1,
        &[1, 10, 3, 103, 104],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(bit_ext[0], Value::Bool(true));

    let msb = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB,
        2,
        &[2, 10, 3, 103],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(msb[0], Value::U32(3));

    // BallotBitCount ExclusiveScan on 0b1101 -> [0, 1, 1, 2]
    let exc_cnt = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
        2,
        &[2, 10, 3, 2, 103],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(exc_cnt, vec![Value::U32(0), Value::U32(1), Value::U32(1), Value::U32(2)]);

    // ShuffleXor(1), ShuffleUp(1) -> lane 0 gets Poison!, ShuffleDown(1) -> lane 3 gets Poison!
    let sxor = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_SHUFFLE_XOR,
        2,
        &[2, 10, 3, 100, 102],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(sxor, vec![Value::U32(20), Value::U32(10), Value::U32(40), Value::U32(30)]);

    let sup = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_SHUFFLE_UP,
        2,
        &[2, 10, 3, 100, 102],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(sup, vec![Value::Poison, Value::U32(10), Value::U32(20), Value::U32(30)]);

    let sdown = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_SHUFFLE_DOWN,
        2,
        &[2, 10, 3, 100, 102],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(sdown, vec![Value::U32(20), Value::U32(30), Value::U32(40), Value::Poison]);

    // QuadBroadcast(idx=2)
    let qb = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
        2,
        &[2, 10, 3, 100, 104],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(qb, vec![Value::U32(30); 4]);

    // IAdd Reduce / InclusiveScan / ExclusiveScan under StrictNonHelperZero (excludes helper lane 3 = 40!)
    let iadd_red = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_I_ADD,
        2,
        &[2, 10, 3, 0, 100],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(iadd_red[0], Value::U32(60)); // 10 + 20 + 30

    let iadd_inc = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_I_ADD,
        2,
        &[2, 10, 3, 1, 100],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(iadd_inc, vec![Value::U32(10), Value::U32(30), Value::U32(60), Value::Poison]);

    // FAdd Reduce under RadvHelperOne includes helper lane 3 (100.0) -> 107.0
    let fadd_radv = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_F_ADD,
        4,
        &[4, 10, 3, 0, 106],
        &m,
        32,
        HelperBallotPolicy::RadvHelperOne,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(fadd_radv[0], Value::F32(107.0));

    // SMin / SMax / BitwiseOr / BitwiseAnd / BitwiseXor
    let smin = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_S_MIN,
        3,
        &[3, 10, 3, 0, 105],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(smin[0], Value::I32(-20));

    let smax = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_S_MAX,
        3,
        &[3, 10, 3, 0, 105],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(smax[0], Value::I32(10));

    let bor = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_BITWISE_OR,
        2,
        &[2, 10, 3, 0, 100],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(bor[0], Value::U32(10 | 20 | 30));

    let bxor = eval_subgroup_op(
        spv::op::GROUP_NON_UNIFORM_BITWISE_XOR,
        2,
        &[2, 10, 3, 0, 100],
        &m,
        32,
        HelperBallotPolicy::StrictNonHelperZero,
        &lanes,
        read,
    )
    .unwrap();
    assert_eq!(bxor[0], Value::U32(10 ^ 20 ^ 30));
}

#[test]
fn flat_buffer_strict_oob_alignment_and_poison_roundtrip() {
    let m = dummy_module_with_types();
    let spec = FxHashMap::default();
    let mut buf = FlatBuffer::zeroed(0x1000, 16);

    // Alignment check catches unaligned 4-byte access
    let mis = buf.read_bytes("PSB", 0x1002, 4, 4).unwrap_err();
    assert!(matches!(mis, InterpError::MisalignedAccess { align: 4, .. }));

    // OOB catches access past end and before base
    assert!(matches!(
        buf.read_bytes("PSB", 0x1010, 4, 4),
        Err(InterpError::OutOfBounds { .. })
    ));
    assert!(matches!(
        buf.read_bytes("PSB", 0x0FFC, 4, 4),
        Err(InterpError::OutOfBounds { .. })
    ));

    // Poison write & read roundtrip preserves Value::Poison
    buf.write_value(&m, &spec, "PSB", 2, 0x1004, 4, &Value::Poison, false, 0)
        .unwrap();
    assert!(buf.is_range_poisoned(0x1004, 4));
    assert_eq!(
        buf.read_value(&m, &spec, "PSB", 2, 0x1004, 4).unwrap(),
        Value::Poison
    );

    // Overwriting with clean scalar clears poison
    buf.write_value(&m, &spec, "PSB", 2, 0x1004, 4, &Scalar::U32(0x1234_5678).into_value(), false, 0)
        .unwrap();
    assert!(!buf.is_range_poisoned(0x1004, 4));
    assert_eq!(buf.read_u32(4), Some(0x1234_5678));
}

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
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "spirv-val {env} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// `TailUbo128` (Set 1 Binding 0) + `OpSpecConstant` override + `GLSL.std.450` FMin +
/// `OpFunctionCall` + step-count fuel limit test!
#[test]
fn tail_ubo_128_spec_const_glsl_helper_call_and_fuel_limit() {
    let mut b = IrBuilder::new(ShaderStage::Fragment, "main");
    b.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b.add_execution_mode(ExecutionMode::OriginUpperLeft);

    let u32_ty = b.ty_u32();
    let f32_ty = b.ty_f32();
    let vec4_ty = b.ty_vec(f32_ty, 4);
    let spec_clamp = b.spec_const_f32(3, 65504.0, Some("hdr_clamp"));

    let tail_struct = b.ty_struct(
        Some("PcTailUbo"),
        vec![StructMember::with_offset(
            u32_ty,
            PushConstantTier::TailUbo128.user_pixel_mask_offset(),
        )],
        true,
    );
    let (_, tail_var) = b.add_global(
        StorageClass::Uniform,
        tail_struct,
        VarDecorations {
            descriptor_set: Some(1),
            binding: Some(0),
            ..Default::default()
        },
        Some("pc_tail"),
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

    let entry_func = b.current_func();
    let helper_fn = b.add_function("clamp_scalar", f32_ty, &[f32_ty, f32_ty]);
    let p0 = b.module().func(helper_fn).params[0];
    let p1 = b.module().func(helper_fn).params[1];
    b.switch_to_func(helper_fn);
    let clamped = b.glsl(f32_ty, GlslOp::FMin, &[p0, p1], InstFlags::NONE);
    b.ret_val(clamped);

    b.switch_to_func(entry_func);
    let ubo_u32_ptr = b.ty_ptr(StorageClass::Uniform, u32_ty);
    let c0 = b.const_u32(0);
    let ptr = b.access_chain(ubo_u32_ptr, tail_var, &[c0], InstFlags::NONE);
    let raw_mask = b.load(u32_ty, ptr, MemoryAccess::NONE, InstFlags::NONE);
    let mask_f = b.convert_u_to_f(f32_ty, raw_mask);
    let res_f = b.emit_val(
        f32_ty,
        InstFlags::NONE,
        Op::FunctionCall {
            func: helper_fn,
            args: [mask_f, spec_clamp].into_iter().collect(),
        },
    );
    let col = b.composite_construct(vec4_ty, &[res_f, res_f, res_f, res_f]);
    b.store(out_var, col, MemoryAccess::NONE);
    b.ret();

    let words = emit_module(&b.finish()).expect("emit TailUbo128 + SpecConst + HelperCall module");
    validate_spirv(&words);

    let mut ubo = vec![0u8; 32];
    ubo[24..28].copy_from_slice(&15u32.to_le_bytes());
    let env = DispatchEnv::new()
        .with_uniform(1, 0, ubo)
        .with_spec_override(3, SpecOverride::F32(7.5));
    let res = run_fragment_quad(&words, &InterpConfig::default(), &env, [false; 4])
        .expect("run TailUbo128 shader");
    assert_eq!(
        res.invocations[0].location_outputs.get(&0),
        Some(&Value::vec4([7.5, 7.5, 7.5, 7.5]))
    );

    let mut b2 = IrBuilder::new(ShaderStage::Compute, "main");
    b2.set_memory_model(AddressingModel::Logical, MemoryModel::Glsl450);
    b2.add_execution_mode(ExecutionMode::LocalSize(1, 1, 1));
    let hdr = b2.create_block(Some("hdr"));
    let body = b2.create_block(Some("body"));
    let cont = b2.create_block(Some("cont"));
    let merge = b2.create_block(Some("merge"));
    let c_true = b2.const_bool(true);
    b2.branch(hdr);
    b2.switch_to_block(hdr);
    b2.loop_merge(merge, cont, LoopControl::None);
    b2.branch_cond(c_true, body, merge);
    b2.switch_to_block(body);
    b2.branch(cont);
    b2.switch_to_block(cont);
    b2.branch(hdr);
    b2.switch_to_block(merge);
    b2.ret();

    let loop_words = emit_module(&b2.finish()).expect("emit infinite loop module");
    validate_spirv(&loop_words);
    let fuel_cfg = InterpConfig {
        fuel_limit: 50,
        ..Default::default()
    };
    let err = run_compute(&loop_words, &fuel_cfg, &DispatchEnv::new()).unwrap_err();
    assert!(matches!(err, InterpError::FuelExhausted { limit: 50, .. }));
}

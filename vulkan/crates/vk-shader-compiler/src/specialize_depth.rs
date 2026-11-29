//! `OpSpecConstant`-parameterized `D24` / `D16` depth quantization & D3D rasterizer depth-bias
//! specialization (`SpecId 0 = depth_bias`, `SpecId 1 = depth_slope`, `SpecId 2 = depth_clamp`).
//!
//! Matches `runtime/src/depth24_fragment.h` bit-for-bit (branch-free, zero `OpFDiv`), computing
//! `max(|dz/dx|, |dz/dy|)` in uniform entry CF via `OpGroupNonUniformQuadSwap`.

use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, BuiltIn, ConstValue, DepthQuantMode, ExecutionMode, FuncId, GlslOp, InstFlags,
    InstId, IrModule, IrType, MemoryAccess, Op, SPEC_ID_DEPTH_BIAS, SPEC_ID_DEPTH_CLAMP,
    SPEC_ID_DEPTH_SLOPE, Scope, SpecConstDefault, StorageClass, Terminator, ValueId,
};

use crate::specialize::{
    emit_in_vec, emit_void_in_vec, ensure_frag_coord, ensure_frag_depth, find_builtin_global,
};

/// Applies `D24` or `D16` depth quantization and `OpSpecConstant` bias to a Fragment `IrModule`.
pub(crate) fn apply_depth_quantize(module: &mut IrModule, mode: DepthQuantMode) {
    let is_d16 = mode == DepthQuantMode::D16;
    module.execution_modes.retain(|m| {
        !matches!(
            m,
            ExecutionMode::EarlyFragmentTests | ExecutionMode::DepthReplacing
        )
    });
    module.execution_modes.push(ExecutionMode::DepthReplacing);

    let f32_ty = module.intern_type(IrType::F32);
    let spec_bias = module.add_spec_const(
        f32_ty,
        SPEC_ID_DEPTH_BIAS,
        SpecConstDefault::Scalar32(0.0f32.to_bits()),
        Some("depth_bias".to_string()),
    );
    let spec_slope = module.add_spec_const(
        f32_ty,
        SPEC_ID_DEPTH_SLOPE,
        SpecConstDefault::Scalar32(0.0f32.to_bits()),
        Some("depth_slope".to_string()),
    );
    let spec_clamp = module.add_spec_const(
        f32_ty,
        SPEC_ID_DEPTH_CLAMP,
        SpecConstDefault::Scalar32(0.0f32.to_bits()),
        Some("depth_clamp".to_string()),
    );

    let entry_fn = module.entry_func;
    if let Some(depth_var) = find_builtin_global(module, StorageClass::Output, BuiltIn::FragDepth) {
        // Case A: Shader already writes FragDepth — quantize every stored value (no rasterizer bias).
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
                let is_depth_store = match module.func(entry_fn).inst(iid).op {
                    Op::Store { ptr, value, access } if ptr == depth_var => Some((value, access)),
                    _ => None,
                };
                if let Some((val, access)) = is_depth_store {
                    changed = true;
                    let q =
                        emit_quantize_depth(module, entry_fn, bid, &mut new_insts, val, is_d16);
                    emit_void_in_vec(
                        module,
                        entry_fn,
                        &mut new_insts,
                        InstFlags::NONE,
                        Op::Store {
                            ptr: depth_var,
                            value: q,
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
        let _ = (spec_bias, spec_slope, spec_clamp);
        return;
    }

    // Case B: Shader does NOT write FragDepth — compute biased + quantized FragCoord.z in entry
    // block (uniform CF for quad derivatives) into a Function local, storing before every Return.
    let fc_var = ensure_frag_coord(module);
    let depth_var = ensure_frag_depth(module);
    let v4f32_ty = module.intern_type(IrType::Vec {
        elem: f32_ty,
        len: 4,
    });
    let u32_ty = module.intern_type(IrType::U32);
    let bool_ty = module.intern_type(IrType::Bool);
    let f0 = module.intern_const(f32_ty, ConstValue::Float(u64::from(0.0f32.to_bits())));
    let c0 = module.intern_const(u32_ty, ConstValue::Int(0));
    let c1 = module.intern_const(u32_ty, ConstValue::Int(1));

    let (_, z_local) =
        module.add_local_var(entry_fn, f32_ty, Some("d24_biased_z".to_string()), None);

    let entry_blk = BlockId(0);
    let mut pre = Vec::new();
    let fc = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        v4f32_ty,
        InstFlags::NONE,
        Op::Load {
            ptr: fc_var,
            access: MemoryAccess::NONE,
        },
    );
    let z = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::CompositeExtract {
            composite: fc,
            indices: SmallVec::from_slice(&[2]),
        },
    );
    let zh = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformQuadSwap {
            scope: Scope::Subgroup,
            value: z,
            direction: c0,
        },
    );
    let zv = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GroupNonUniformQuadSwap {
            scope: Scope::Subgroup,
            value: z,
            direction: c1,
        },
    );
    let dzx_raw = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FSub(zh, z),
    );
    let dzy_raw = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FSub(zv, z),
    );
    let dzx = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::FAbs,
            args: SmallVec::from_slice(&[dzx_raw]),
        },
    );
    let dzy = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::FAbs,
            args: SmallVec::from_slice(&[dzy_raw]),
        },
    );
    let slope_max = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::FMax,
            args: SmallVec::from_slice(&[dzx, dzy]),
        },
    );
    let slope_term = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FMul(spec_slope, slope_max),
    );
    let raw_bias = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FAdd(spec_bias, slope_term),
    );

    let clamp_pos = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        bool_ty,
        InstFlags::NONE,
        Op::FOrdGreaterThan(spec_clamp, f0),
    );
    let clamp_neg = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        bool_ty,
        InstFlags::NONE,
        Op::FOrdLessThan(spec_clamp, f0),
    );
    let b_cap = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::FMin,
            args: SmallVec::from_slice(&[raw_bias, spec_clamp]),
        },
    );
    let b_flr = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::FMax,
            args: SmallVec::from_slice(&[raw_bias, spec_clamp]),
        },
    );
    let b1 = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::Select {
            cond: clamp_pos,
            true_val: b_cap,
            false_val: raw_bias,
        },
    );
    let bias = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NONE,
        Op::Select {
            cond: clamp_neg,
            true_val: b_flr,
            false_val: b1,
        },
    );
    let biased_z = emit_in_vec(
        module,
        entry_fn,
        entry_blk,
        &mut pre,
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FAdd(z, bias),
    );
    let q_z = emit_quantize_depth(module, entry_fn, entry_blk, &mut pre, biased_z, is_d16);
    emit_void_in_vec(
        module,
        entry_fn,
        &mut pre,
        InstFlags::NONE,
        Op::Store {
            ptr: z_local,
            value: q_z,
            access: MemoryAccess::NONE,
        },
    );

    {
        let blk0 = module.func_mut(entry_fn).block_mut(entry_blk);
        pre.append(&mut blk0.insts);
        blk0.insts = pre;
    }

    let ret_blks: Vec<BlockId> = module
        .func(entry_fn)
        .blocks
        .iter()
        .filter(|b| matches!(b.terminator, Some(Terminator::Return)))
        .map(|b| b.id)
        .collect();
    for bid in ret_blks {
        let mut tail = Vec::new();
        let zv_ld = emit_in_vec(
            module,
            entry_fn,
            bid,
            &mut tail,
            f32_ty,
            InstFlags::NONE,
            Op::Load {
                ptr: z_local,
                access: MemoryAccess::NONE,
            },
        );
        emit_void_in_vec(
            module,
            entry_fn,
            &mut tail,
            InstFlags::NONE,
            Op::Store {
                ptr: depth_var,
                value: zv_ld,
                access: MemoryAccess::NONE,
            },
        );
        module.func_mut(entry_fn).block_mut(bid).insts.extend(tail);
    }
}

/// Exact branch-free D24 (`16777215.0`) / D16 (`65535.0`) quantization (zero `OpFDiv`),
/// bit-identical to `depth24_fragment.h::quantise`.
fn emit_quantize_depth(
    module: &mut IrModule,
    fid: FuncId,
    bid: BlockId,
    out: &mut Vec<InstId>,
    z: ValueId,
    is_d16: bool,
) -> ValueId {
    let f32_ty = module.intern_type(IrType::F32);
    let u32_ty = module.intern_type(IrType::U32);
    let bool_ty = module.intern_type(IrType::Bool);

    let levels_f = if is_d16 { 65535.0f32 } else { 16_777_215.0f32 };
    let max_code_u = if is_d16 { 0xFFFFu64 } else { 0x00FF_FFFFu64 };

    let c_levels = module.intern_const(f32_ty, ConstValue::Float(u64::from(levels_f.to_bits())));
    let c_f0 = module.intern_const(f32_ty, ConstValue::Float(u64::from(0.0f32.to_bits())));
    let c_max = module.intern_const(u32_ty, ConstValue::Int(max_code_u));
    let c_0 = module.intern_const(u32_ty, ConstValue::Int(0));
    let c_one_f = module.intern_const(u32_ty, ConstValue::Int(0x3F80_0000));
    let c_inf_f = module.intern_const(u32_ty, ConstValue::Int(0x7F80_0000));
    let c_23 = module.intern_const(u32_ty, ConstValue::Int(23));

    let b = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::Bitcast(z));
    let prod = emit_in_vec(
        module,
        fid,
        bid,
        out,
        f32_ty,
        InstFlags::NO_CONTRACTION,
        Op::FMul(z, c_levels),
    );
    let rounded = emit_in_vec(
        module,
        fid,
        bid,
        out,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::RoundEven,
            args: SmallVec::from_slice(&[prod]),
        },
    );
    let lo_clamped = emit_in_vec(
        module,
        fid,
        bid,
        out,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::NMax,
            args: SmallVec::from_slice(&[rounded, c_f0]),
        },
    );
    let safe = emit_in_vec(
        module,
        fid,
        bid,
        out,
        f32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::NMin,
            args: SmallVec::from_slice(&[lo_clamped, c_levels]),
        },
    );
    let code_mid = emit_in_vec(
        module,
        fid,
        bid,
        out,
        u32_ty,
        InstFlags::NONE,
        Op::ConvertFToU(safe),
    );
    let ge_one = emit_in_vec(
        module,
        fid,
        bid,
        out,
        bool_ty,
        InstFlags::NONE,
        Op::UGreaterThanEqual(b, c_one_f),
    );
    let code_hi = emit_in_vec(
        module,
        fid,
        bid,
        out,
        u32_ty,
        InstFlags::NONE,
        Op::Select {
            cond: ge_one,
            true_val: c_max,
            false_val: code_mid,
        },
    );
    let neg_or_nan = emit_in_vec(
        module,
        fid,
        bid,
        out,
        bool_ty,
        InstFlags::NONE,
        Op::UGreaterThan(b, c_inf_f),
    );
    let d = emit_in_vec(
        module,
        fid,
        bid,
        out,
        u32_ty,
        InstFlags::NONE,
        Op::Select {
            cond: neg_or_nan,
            true_val: c_0,
            false_val: code_hi,
        },
    );
    let e = emit_in_vec(
        module,
        fid,
        bid,
        out,
        u32_ty,
        InstFlags::NONE,
        Op::GlslExt {
            op: GlslOp::FindUMsb,
            args: SmallVec::from_slice(&[d]),
        },
    );

    let value = if is_d16 {
        let c15 = module.intern_const(u32_ty, ConstValue::Int(15));
        let c8 = module.intern_const(u32_ty, ConstValue::Int(8));
        let c128 = module.intern_const(u32_ty, ConstValue::Int(128));
        let c88 = module.intern_const(u32_ty, ConstValue::Int(88));
        let sh = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::ISub(c15, e));
        let n = emit_in_vec(
            module,
            fid,
            bid,
            out,
            u32_ty,
            InstFlags::NONE,
            Op::ShiftLeftLogical(d, sh),
        );
        let n_hi = emit_in_vec(
            module,
            fid,
            bid,
            out,
            u32_ty,
            InstFlags::NONE,
            Op::ShiftLeftLogical(n, c8),
        );
        let n_add = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::IAdd(n, c128));
        let n_lo = emit_in_vec(
            module,
            fid,
            bid,
            out,
            u32_ty,
            InstFlags::NONE,
            Op::ShiftRightLogical(n_add, c8),
        );
        let m = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::IAdd(n_hi, n_lo));
        let mf = emit_in_vec(module, fid, bid, out, f32_ty, InstFlags::NONE, Op::ConvertUToF(m));
        let e88 = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::IAdd(e, c88));
        let exp_b = emit_in_vec(
            module,
            fid,
            bid,
            out,
            u32_ty,
            InstFlags::NONE,
            Op::ShiftLeftLogical(e88, c_23),
        );
        let scale = emit_in_vec(module, fid, bid, out, f32_ty, InstFlags::NONE, Op::Bitcast(exp_b));
        emit_in_vec(
            module,
            fid,
            bid,
            out,
            f32_ty,
            InstFlags::NO_CONTRACTION,
            Op::FMul(mf, scale),
        )
    } else {
        let c1 = module.intern_const(u32_ty, ConstValue::Int(1));
        let c80 = module.intern_const(u32_ty, ConstValue::Int(80));
        let sh = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::ISub(c_23, e));
        let m = emit_in_vec(
            module,
            fid,
            bid,
            out,
            u32_ty,
            InstFlags::NONE,
            Op::ShiftLeftLogical(d, sh),
        );
        let m1 = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::IAdd(m, c1));
        let mf = emit_in_vec(module, fid, bid, out, f32_ty, InstFlags::NONE, Op::ConvertUToF(m1));
        let e80 = emit_in_vec(module, fid, bid, out, u32_ty, InstFlags::NONE, Op::IAdd(e, c80));
        let exp_b = emit_in_vec(
            module,
            fid,
            bid,
            out,
            u32_ty,
            InstFlags::NONE,
            Op::ShiftLeftLogical(e80, c_23),
        );
        let scale = emit_in_vec(module, fid, bid, out, f32_ty, InstFlags::NONE, Op::Bitcast(exp_b));
        emit_in_vec(
            module,
            fid,
            bid,
            out,
            f32_ty,
            InstFlags::NO_CONTRACTION,
            Op::FMul(mf, scale),
        )
    };

    let is_zero = emit_in_vec(module, fid, bid, out, bool_ty, InstFlags::NONE, Op::IEqual(d, c_0));
    emit_in_vec(
        module,
        fid,
        bid,
        out,
        f32_ty,
        InstFlags::NONE,
        Op::Select {
            cond: is_zero,
            true_val: c_f0,
            false_val: value,
        },
    )
}

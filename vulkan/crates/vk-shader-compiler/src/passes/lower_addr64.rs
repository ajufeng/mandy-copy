//! Pass 2 — 64-Bit Address Lowering (`lower_addr64`).
//!
//! Runs strictly AFTER Pass 1 (`vmm_coherency`), preserving all `MemoryAccess` flags verbatim.
//! Eliminates `U64`/`I64` address arithmetic and `OpConvertUToPtr`/`OpConvertPtrToU` into
//! `(lo: u32, hi: u32)` using `OpIAddCarry` / `OpISubBorrow` + `OpCompositeConstruct %v2uint`
//! + `OpBitcast %_ptr_PSB_*`, so ordinary shaders emit **0 `OpCapability Int64`**!

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use super::remap::{remap_op_operands, remap_terminator_operands};
use vk_spv_ir::{
    BlockId, ConstValue, FuncId, InstFlags, InstId, IrModule, IrType, Op, StructMember,
    TypeId, ValueDef, ValueId,
};

/// Lowers all eligible 64-bit integer address DAGs in `module` into `(u32, u32)` pairs.
///
/// Returns `true` if `U64` address ops were lowered, or `false` if no `U64` address ops existed
/// or non-lowerable 64-bit ops (`R64ui`, 64-bit atomics, 64-bit `Phi`/vars) prevented full elimination.
pub fn run_lower_addr64(module: &mut IrModule) -> bool {
    // 1. Check whether any reachable 64-bit op exists AND whether all of them are lowerable.
    let mut found_any_64 = false;
    for func in &module.functions {
        for lv in &func.local_vars {
            if is_int64_ty(module, lv.pointee_ty) {
                return false;
            }
        }
        for &p in &func.params {
            if is_int64_ty(module, module.value_ty(p)) {
                return false;
            }
        }
        for blk in &func.blocks {
            for &inst_id in &blk.insts {
                let inst = func.inst(inst_id);
                let res_is_64 = inst
                    .result
                    .is_some_and(|v| is_int64_ty(module, module.value_ty(v)));
                let mut op_is_64 = false;
                inst.op.for_each_non_phi_operand(|v| {
                    if is_int64_ty(module, module.value_ty(v)) {
                        op_is_64 = true;
                    }
                });
                if let Op::Phi(inc) = &inst.op
                    && (res_is_64
                        || inc
                            .iter()
                            .any(|&(v, _)| is_int64_ty(module, module.value_ty(v))))
                {
                    return false;
                }
                if res_is_64 || op_is_64 || matches!(inst.op, Op::ConvertUToPtr(_) | Op::ConvertPtrToU(_)) {
                    found_any_64 = true;
                    if !is_lowerable_64_op(module, &inst.op, inst.result) {
                        return false;
                    }
                }
            }
        }
    }

    if !found_any_64 {
        return false;
    }

    // 2. Intern helper 32-bit types once.
    let u32_ty = module.intern_type(IrType::U32);
    let i32_ty = module.intern_type(IrType::I32);
    let bool_ty = module.intern_type(IrType::Bool);
    let v2u32_ty = module.intern_type(IrType::Vec {
        elem: u32_ty,
        len: 2,
    });
    let carry_struct_ty = module.add_struct_type(vk_spv_ir::StructType {
        name: None,
        members: SmallVec::from_vec(vec![
            StructMember::plain(u32_ty),
            StructMember::plain(u32_ty),
        ]),
        is_block: false,
    });

    let ctx_types = Lower64Types {
        u32_ty,
        i32_ty,
        bool_ty,
        v2u32_ty,
        carry_struct_ty,
    };

    // 3. Rewrite each function in RPO order so every 64-bit operand is lowered before its uses.
    let num_funcs = module.functions.len();
    for fi in 0..num_funcs {
        let fid = FuncId(fi as u32);
        lower_func_addr64(module, fid, ctx_types);
    }

    true
}

#[derive(Clone, Copy)]
struct Lower64Types {
    u32_ty: TypeId,
    i32_ty: TypeId,
    bool_ty: TypeId,
    v2u32_ty: TypeId,
    carry_struct_ty: TypeId,
}

fn is_int64_ty(module: &IrModule, ty: TypeId) -> bool {
    matches!(module.ty(ty), IrType::Int { width: 64, .. })
}

fn is_lowerable_64_op(module: &IrModule, op: &Op, res: Option<ValueId>) -> bool {
    match op {
        Op::ConvertUToPtr(v) => is_int64_ty(module, module.value_ty(*v)),
        Op::ConvertPtrToU(_) => res.is_some_and(|v| is_int64_ty(module, module.value_ty(v))),
        Op::UConvert(src) => {
            let src_ty = module.value_ty(*src);
            let res_ty = res.map(|v| module.value_ty(v));
            (matches!(module.ty(src_ty), IrType::Int { width: 32, .. })
                && res_ty.is_some_and(|t| is_int64_ty(module, t)))
                || (is_int64_ty(module, src_ty)
                    && res_ty.is_some_and(|t| matches!(module.ty(t), IrType::Int { width: 32, .. })))
        }
        Op::SConvert(src) => {
            let src_ty = module.value_ty(*src);
            let res_ty = res.map(|v| module.value_ty(v));
            matches!(module.ty(src_ty), IrType::Int { width: 32, .. })
                && res_ty.is_some_and(|t| is_int64_ty(module, t))
        }
        Op::Bitcast(src) => {
            is_int64_ty(module, module.value_ty(*src))
                && res.is_some_and(|v| is_int64_ty(module, module.value_ty(v)))
        }
        Op::ShiftLeftLogical(_, sh) | Op::ShiftRightLogical(_, sh) => {
            matches!(module.value(*sh).def, ValueDef::Const(ConstValue::Int(_)))
        }
        Op::IAdd(_, _)
        | Op::ISub(_, _)
        | Op::BitwiseAnd(_, _)
        | Op::BitwiseOr(_, _)
        | Op::BitwiseXor(_, _)
        | Op::IEqual(_, _)
        | Op::INotEqual(_, _)
        | Op::ULessThan(_, _)
        | Op::ULessThanEqual(_, _)
        | Op::UGreaterThan(_, _)
        | Op::UGreaterThanEqual(_, _)
        | Op::Select { .. } => true,
        _ => false,
    }
}

fn lower_func_addr64(module: &mut IrModule, fid: FuncId, t: Lower64Types) {
    let rpo = compute_func_rpo(module, fid);
    let mut pairs: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();

    for bid in rpo {
        let old_insts = module.func(fid).block(bid).insts.clone();
        let mut new_insts: Vec<InstId> = Vec::with_capacity(old_insts.len());

        for inst_id in old_insts {
            let inst = module.func(fid).inst(inst_id).clone();
            let res_is_64 = inst
                .result
                .is_some_and(|v| is_int64_ty(module, module.value_ty(v)));
            let mut op_is_64 = false;
            inst.op.for_each_non_phi_operand(|v| {
                if is_int64_ty(module, module.value_ty(v)) {
                    op_is_64 = true;
                }
            });

            if !res_is_64
                && !op_is_64
                && !matches!(inst.op, Op::ConvertUToPtr(_) | Op::ConvertPtrToU(_))
            {
                let mut patched = inst.op;
                remap_op_operands(&mut patched, &subst);
                module.func_mut(fid).inst_mut(inst_id).op = patched;
                new_insts.push(inst_id);
                continue;
            }

            let mut emit = |m: &mut IrModule, ty: TypeId, op: Op| -> ValueId {
                let (id, val) = emit_detached_val(m, fid, bid, ty, InstFlags::NONE, op);
                new_insts.push(id);
                val
            };

            let resolve_pair = |m: &mut IrModule,
                                pairs: &FxHashMap<ValueId, (ValueId, ValueId)>,
                                v: ValueId|
             -> (ValueId, ValueId) {
                if let Some(&p) = pairs.get(&v) {
                    return p;
                }
                match m.value(v).def.clone() {
                    ValueDef::Const(ConstValue::Int(bits)) => {
                        let lo = m.intern_const(t.u32_ty, ConstValue::Int(bits & 0xFFFF_FFFF));
                        let hi = m.intern_const(t.u32_ty, ConstValue::Int(bits >> 32));
                        (lo, hi)
                    }
                    ValueDef::Const(ConstValue::Null) => {
                        let z = m.intern_const(t.u32_ty, ConstValue::Int(0));
                        (z, z)
                    }
                    other => {
                        debug_assert!(
                            false,
                            "lower_addr64::resolve_pair encountered unexpected unlowered U64 value {v:?} ({other:?})"
                        );
                        let z = m.intern_const(t.u32_ty, ConstValue::Int(0));
                        (z, z)
                    }
                }
            };

            let remap = |subst: &FxHashMap<ValueId, ValueId>, v: ValueId| -> ValueId {
                subst.get(&v).copied().unwrap_or(v)
            };

            let Some(res_val) = inst.result else {
                new_insts.push(inst_id);
                continue;
            };

            match inst.op {
                Op::UConvert(src) => {
                    let src = remap(&subst, src);
                    if res_is_64 {
                        let lo = if module.value_ty(src) == t.u32_ty {
                            src
                        } else {
                            emit(module, t.u32_ty, Op::Bitcast(src))
                        };
                        let hi = module.intern_const(t.u32_ty, ConstValue::Int(0));
                        pairs.insert(res_val, (lo, hi));
                    } else {
                        let (lo, _) = resolve_pair(module, &pairs, src);
                        let res_ty = module.value_ty(res_val);
                        let out = if res_ty == t.u32_ty {
                            lo
                        } else {
                            emit(module, res_ty, Op::Bitcast(lo))
                        };
                        subst.insert(res_val, out);
                    }
                }
                Op::SConvert(src) => {
                    let src = remap(&subst, src);
                    if let Some(c) = const_u32_any_int(module, src) {
                        let lo = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(c)));
                        let hi_bits = if (c as i32) < 0 { u32::MAX } else { 0 };
                        let hi = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(hi_bits)));
                        pairs.insert(res_val, (lo, hi));
                    } else {
                        let src_i32 = if module.value_ty(src) == t.i32_ty {
                            src
                        } else {
                            emit(module, t.i32_ty, Op::Bitcast(src))
                        };
                        let c31 = module.intern_const(t.u32_ty, ConstValue::Int(31));
                        let sign_i32 = emit(module, t.i32_ty, Op::ShiftRightArithmetic(src_i32, c31));
                        let lo = if module.value_ty(src) == t.u32_ty {
                            src
                        } else {
                            emit(module, t.u32_ty, Op::Bitcast(src_i32))
                        };
                        let hi = emit(module, t.u32_ty, Op::Bitcast(sign_i32));
                        pairs.insert(res_val, (lo, hi));
                    }
                }
                Op::Bitcast(src) => {
                    let p = resolve_pair(module, &pairs, src);
                    pairs.insert(res_val, p);
                }
                Op::ShiftLeftLogical(a, sh_val) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let sh = match module.value(sh_val).def {
                        ValueDef::Const(ConstValue::Int(k)) => (k & 63) as u32,
                        _ => 0,
                    };
                    let z = module.intern_const(t.u32_ty, ConstValue::Int(0));
                    let pair = if sh == 0 {
                        (alo, ahi)
                    } else if sh == 32 {
                        (z, alo)
                    } else if sh < 32 {
                        let cs = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(sh)));
                        let ci = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(32 - sh)));
                        let nlo = emit(module, t.u32_ty, Op::ShiftLeftLogical(alo, cs));
                        let h1 = emit(module, t.u32_ty, Op::ShiftLeftLogical(ahi, cs));
                        let h2 = emit(module, t.u32_ty, Op::ShiftRightLogical(alo, ci));
                        let nhi = emit(module, t.u32_ty, Op::BitwiseOr(h1, h2));
                        (nlo, nhi)
                    } else {
                        let cs = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(sh - 32)));
                        let nhi = emit(module, t.u32_ty, Op::ShiftLeftLogical(alo, cs));
                        (z, nhi)
                    };
                    pairs.insert(res_val, pair);
                }
                Op::ShiftRightLogical(a, sh_val) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let sh = match module.value(sh_val).def {
                        ValueDef::Const(ConstValue::Int(k)) => (k & 63) as u32,
                        _ => 0,
                    };
                    let z = module.intern_const(t.u32_ty, ConstValue::Int(0));
                    let pair = if sh == 0 {
                        (alo, ahi)
                    } else if sh == 32 {
                        (ahi, z)
                    } else if sh < 32 {
                        let cs = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(sh)));
                        let ci = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(32 - sh)));
                        let l1 = emit(module, t.u32_ty, Op::ShiftRightLogical(alo, cs));
                        let l2 = emit(module, t.u32_ty, Op::ShiftLeftLogical(ahi, ci));
                        let nlo = emit(module, t.u32_ty, Op::BitwiseOr(l1, l2));
                        let nhi = emit(module, t.u32_ty, Op::ShiftRightLogical(ahi, cs));
                        (nlo, nhi)
                    } else {
                        let cs = module.intern_const(t.u32_ty, ConstValue::Int(u64::from(sh - 32)));
                        let nlo = emit(module, t.u32_ty, Op::ShiftRightLogical(ahi, cs));
                        (nlo, z)
                    };
                    pairs.insert(res_val, pair);
                }
                Op::BitwiseAnd(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let lo = emit_and32(module, t.u32_ty, alo, blo, &mut emit);
                    let hi = emit_and32(module, t.u32_ty, ahi, bhi, &mut emit);
                    pairs.insert(res_val, (lo, hi));
                }
                Op::BitwiseOr(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let lo = emit_or32(module, t.u32_ty, alo, blo, &mut emit);
                    let hi = emit_or32(module, t.u32_ty, ahi, bhi, &mut emit);
                    pairs.insert(res_val, (lo, hi));
                }
                Op::BitwiseXor(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let lo = emit_xor32(module, t.u32_ty, alo, blo, &mut emit);
                    let hi = emit_xor32(module, t.u32_ty, ahi, bhi, &mut emit);
                    pairs.insert(res_val, (lo, hi));
                }
                Op::IAdd(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let (lo, carry) = match (const_u32(module, alo), const_u32(module, blo)) {
                        (Some(0), _) => (blo, module.intern_const(t.u32_ty, ConstValue::Int(0))),
                        (_, Some(0)) => (alo, module.intern_const(t.u32_ty, ConstValue::Int(0))),
                        (Some(ca), Some(cb)) => {
                            let (sum, ov) = ca.overflowing_add(cb);
                            (
                                module.intern_const(t.u32_ty, ConstValue::Int(u64::from(sum))),
                                module.intern_const(t.u32_ty, ConstValue::Int(u64::from(ov))),
                            )
                        }
                        _ => {
                            let st = emit(module, t.carry_struct_ty, Op::IAddCarry(alo, blo));
                            let l = emit(
                                module,
                                t.u32_ty,
                                Op::CompositeExtract {
                                    composite: st,
                                    indices: SmallVec::from_slice(&[0]),
                                },
                            );
                            let c = emit(
                                module,
                                t.u32_ty,
                                Op::CompositeExtract {
                                    composite: st,
                                    indices: SmallVec::from_slice(&[1]),
                                },
                            );
                            (l, c)
                        }
                    };
                    let h1 = emit_add32(module, t.u32_ty, ahi, bhi, &mut emit);
                    let hi = emit_add32(module, t.u32_ty, h1, carry, &mut emit);
                    pairs.insert(res_val, (lo, hi));
                }
                Op::ISub(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let (lo, borrow) = if alo == blo {
                        let z = module.intern_const(t.u32_ty, ConstValue::Int(0));
                        (z, z)
                    } else if const_u32(module, blo) == Some(0) {
                        (alo, module.intern_const(t.u32_ty, ConstValue::Int(0)))
                    } else if let (Some(ca), Some(cb)) = (const_u32(module, alo), const_u32(module, blo)) {
                        let (diff, ov) = ca.overflowing_sub(cb);
                        (
                            module.intern_const(t.u32_ty, ConstValue::Int(u64::from(diff))),
                            module.intern_const(t.u32_ty, ConstValue::Int(u64::from(ov))),
                        )
                    } else {
                        let st = emit(module, t.carry_struct_ty, Op::ISubBorrow(alo, blo));
                        let l = emit(
                            module,
                            t.u32_ty,
                            Op::CompositeExtract {
                                composite: st,
                                indices: SmallVec::from_slice(&[0]),
                            },
                        );
                        let br = emit(
                            module,
                            t.u32_ty,
                            Op::CompositeExtract {
                                composite: st,
                                indices: SmallVec::from_slice(&[1]),
                            },
                        );
                        (l, br)
                    };
                    let h1 = emit_sub32(module, t.u32_ty, ahi, bhi, &mut emit);
                    let hi = emit_sub32(module, t.u32_ty, h1, borrow, &mut emit);
                    pairs.insert(res_val, (lo, hi));
                }
                Op::IEqual(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let elo = emit(module, t.bool_ty, Op::IEqual(alo, blo));
                    let ehi = emit(module, t.bool_ty, Op::IEqual(ahi, bhi));
                    let res = emit(module, t.bool_ty, Op::LogicalAnd(elo, ehi));
                    subst.insert(res_val, res);
                }
                Op::INotEqual(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let nlo = emit(module, t.bool_ty, Op::INotEqual(alo, blo));
                    let nhi = emit(module, t.bool_ty, Op::INotEqual(ahi, bhi));
                    let res = emit(module, t.bool_ty, Op::LogicalOr(nlo, nhi));
                    subst.insert(res_val, res);
                }
                Op::ULessThan(a, b)
                | Op::ULessThanEqual(a, b)
                | Op::UGreaterThan(a, b)
                | Op::UGreaterThanEqual(a, b) => {
                    let (alo, ahi) = resolve_pair(module, &pairs, a);
                    let (blo, bhi) = resolve_pair(module, &pairs, b);
                    let (hi_strict, lo_cmp) = match inst.op {
                        Op::ULessThan(_, _) => (Op::ULessThan(ahi, bhi), Op::ULessThan(alo, blo)),
                        Op::ULessThanEqual(_, _) => {
                            (Op::ULessThan(ahi, bhi), Op::ULessThanEqual(alo, blo))
                        }
                        Op::UGreaterThan(_, _) => {
                            (Op::UGreaterThan(ahi, bhi), Op::UGreaterThan(alo, blo))
                        }
                        _ => (Op::UGreaterThan(ahi, bhi), Op::UGreaterThanEqual(alo, blo)),
                    };
                    let h_s = emit(module, t.bool_ty, hi_strict);
                    let h_e = emit(module, t.bool_ty, Op::IEqual(ahi, bhi));
                    let l_c = emit(module, t.bool_ty, lo_cmp);
                    let eq_and_lo = emit(module, t.bool_ty, Op::LogicalAnd(h_e, l_c));
                    let res = emit(module, t.bool_ty, Op::LogicalOr(h_s, eq_and_lo));
                    subst.insert(res_val, res);
                }
                Op::Select {
                    cond,
                    true_val,
                    false_val,
                } => {
                    let cond = remap(&subst, cond);
                    let (tlo, thi) = resolve_pair(module, &pairs, true_val);
                    let (flo, fhi) = resolve_pair(module, &pairs, false_val);
                    let lo = emit(
                        module,
                        t.u32_ty,
                        Op::Select {
                            cond,
                            true_val: tlo,
                            false_val: flo,
                        },
                    );
                    let hi = emit(
                        module,
                        t.u32_ty,
                        Op::Select {
                            cond,
                            true_val: thi,
                            false_val: fhi,
                        },
                    );
                    pairs.insert(res_val, (lo, hi));
                }
                Op::ConvertUToPtr(a) => {
                    let (lo, hi) = resolve_pair(module, &pairs, a);
                    let v2 = emit(
                        module,
                        t.v2u32_ty,
                        Op::CompositeConstruct(SmallVec::from_slice(&[lo, hi])),
                    );
                    let ptr_ty = module.value_ty(res_val);
                    let ptr = emit(module, ptr_ty, Op::Bitcast(v2));
                    subst.insert(res_val, ptr);
                }
                Op::ConvertPtrToU(ptr) => {
                    let ptr = remap(&subst, ptr);
                    let v2 = emit(module, t.v2u32_ty, Op::Bitcast(ptr));
                    let lo = emit(
                        module,
                        t.u32_ty,
                        Op::CompositeExtract {
                            composite: v2,
                            indices: SmallVec::from_slice(&[0]),
                        },
                    );
                    let hi = emit(
                        module,
                        t.u32_ty,
                        Op::CompositeExtract {
                            composite: v2,
                            indices: SmallVec::from_slice(&[1]),
                        },
                    );
                    pairs.insert(res_val, (lo, hi));
                }
                _ => {
                    new_insts.push(inst_id);
                }
            }
        }

        module.func_mut(fid).block_mut(bid).insts = new_insts;
        if let Some(term) = &mut module.func_mut(fid).block_mut(bid).terminator {
            remap_terminator_operands(term, &subst);
        }
    }

    // Second sweep for any OpPhi referencing remapped values from back-edges.
    let block_count = module.func(fid).blocks.len();
    for bi in 0..block_count {
        let bid = BlockId(bi as u32);
        let insts = module.func(fid).block(bid).insts.clone();
        for inst_id in insts {
            if let Op::Phi(inc) = &mut module.func_mut(fid).inst_mut(inst_id).op {
                for (val, _) in inc.iter_mut() {
                    if let Some(&new_v) = subst.get(val) {
                        *val = new_v;
                    }
                }
            }
        }
    }
}

fn const_u32(module: &IrModule, v: ValueId) -> Option<u32> {
    if *module.ty(module.value_ty(v)) != IrType::U32 {
        return None;
    }
    match module.value(v).def {
        ValueDef::Const(ConstValue::Int(k)) => Some(k as u32),
        ValueDef::Const(ConstValue::Null) => Some(0),
        _ => None,
    }
}

fn const_u32_any_int(module: &IrModule, v: ValueId) -> Option<u32> {
    if !matches!(module.ty(module.value_ty(v)), IrType::Int { width: 32, .. }) {
        return None;
    }
    match module.value(v).def {
        ValueDef::Const(ConstValue::Int(k)) => Some(k as u32),
        ValueDef::Const(ConstValue::Null) => Some(0),
        _ => None,
    }
}

fn emit_add32(
    module: &mut IrModule,
    u32_ty: TypeId,
    a: ValueId,
    b: ValueId,
    emit: &mut impl FnMut(&mut IrModule, TypeId, Op) -> ValueId,
) -> ValueId {
    match (const_u32(module, a), const_u32(module, b)) {
        (Some(0), _) => b,
        (_, Some(0)) => a,
        (Some(ca), Some(cb)) => {
            module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_add(cb))))
        }
        _ => emit(module, u32_ty, Op::IAdd(a, b)),
    }
}

fn emit_sub32(
    module: &mut IrModule,
    u32_ty: TypeId,
    a: ValueId,
    b: ValueId,
    emit: &mut impl FnMut(&mut IrModule, TypeId, Op) -> ValueId,
) -> ValueId {
    if a == b {
        return module.intern_const(u32_ty, ConstValue::Int(0));
    }
    match (const_u32(module, a), const_u32(module, b)) {
        (_, Some(0)) => a,
        (Some(ca), Some(cb)) => {
            module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_sub(cb))))
        }
        _ => emit(module, u32_ty, Op::ISub(a, b)),
    }
}

fn emit_and32(
    module: &mut IrModule,
    u32_ty: TypeId,
    a: ValueId,
    b: ValueId,
    emit: &mut impl FnMut(&mut IrModule, TypeId, Op) -> ValueId,
) -> ValueId {
    if a == b {
        return a;
    }
    match (const_u32(module, a), const_u32(module, b)) {
        (Some(0), _) | (_, Some(0)) => module.intern_const(u32_ty, ConstValue::Int(0)),
        (Some(u32::MAX), _) => b,
        (_, Some(u32::MAX)) => a,
        (Some(ca), Some(cb)) => module.intern_const(u32_ty, ConstValue::Int(u64::from(ca & cb))),
        _ => emit(module, u32_ty, Op::BitwiseAnd(a, b)),
    }
}

fn emit_or32(
    module: &mut IrModule,
    u32_ty: TypeId,
    a: ValueId,
    b: ValueId,
    emit: &mut impl FnMut(&mut IrModule, TypeId, Op) -> ValueId,
) -> ValueId {
    if a == b {
        return a;
    }
    match (const_u32(module, a), const_u32(module, b)) {
        (Some(0), _) => b,
        (_, Some(0)) => a,
        (Some(u32::MAX), _) | (_, Some(u32::MAX)) => {
            module.intern_const(u32_ty, ConstValue::Int(u64::from(u32::MAX)))
        }
        (Some(ca), Some(cb)) => module.intern_const(u32_ty, ConstValue::Int(u64::from(ca | cb))),
        _ => emit(module, u32_ty, Op::BitwiseOr(a, b)),
    }
}

fn emit_xor32(
    module: &mut IrModule,
    u32_ty: TypeId,
    a: ValueId,
    b: ValueId,
    emit: &mut impl FnMut(&mut IrModule, TypeId, Op) -> ValueId,
) -> ValueId {
    if a == b {
        return module.intern_const(u32_ty, ConstValue::Int(0));
    }
    match (const_u32(module, a), const_u32(module, b)) {
        (Some(0), _) => b,
        (_, Some(0)) => a,
        (Some(ca), Some(cb)) => module.intern_const(u32_ty, ConstValue::Int(u64::from(ca ^ cb))),
        _ => emit(module, u32_ty, Op::BitwiseXor(a, b)),
    }
}

fn emit_detached_val(
    module: &mut IrModule,
    func: FuncId,
    block: BlockId,
    result_ty: TypeId,
    flags: InstFlags,
    op: Op,
) -> (InstId, ValueId) {
    let inst_id = InstId(module.functions[func.index()].insts.len() as u32);
    let val_id = ValueId(module.values.len() as u32);
    module.values.push(vk_spv_ir::ValueInfo {
        ty: result_ty,
        def: ValueDef::Inst {
            func,
            block,
            inst: inst_id,
        },
        name: None,
    });
    module.functions[func.index()].insts.push(vk_spv_ir::IrInst {
        id: inst_id,
        result: Some(val_id),
        flags,
        op,
    });
    (inst_id, val_id)
}

fn compute_func_rpo(module: &IrModule, fid: FuncId) -> Vec<BlockId> {
    let func = module.func(fid);
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack = vec![(BlockId(0), 0usize, block_succs(func, BlockId(0)))];
    visited[0] = true;

    while let Some((b, idx, succs)) = stack.last_mut() {
        if *idx < succs.len() {
            let next = succs[*idx];
            *idx += 1;
            if next.index() < n && !visited[next.index()] {
                visited[next.index()] = true;
                stack.push((next, 0, block_succs(func, next)));
            }
        } else {
            let done = *b;
            stack.pop();
            postorder.push(done);
        }
    }
    postorder.reverse();
    postorder
}

fn block_succs(func: &vk_spv_ir::IrFunction, b: BlockId) -> Vec<BlockId> {
    let mut out = Vec::new();
    if let Some(term) = &func.block(b).terminator {
        term.for_each_successor(|s| out.push(s));
    }
    out
}


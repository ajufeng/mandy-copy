//! Pass 3 — Safe SSA Peephole Folding & Dead Code Elimination (`peephole_dce`).
//!
//! **HARD FLOATING-POINT RULE:** NEVER folds floating-point arithmetic (`FAdd`, `FSub`, `FMul`,
//! `FDiv`, `FRem`, `FmaKHR`, `GlslExt` float ops) on the host CPU! Only folds pure integer,
//! boolean, `OpSelect`, and redundant `OpBitcast` identities, followed by fixed-point reverse DCE.

use rustc_hash::{FxHashMap, FxHashSet};
use vk_spv_ir::{
    BlockId, ConstValue, FuncId, InstFlags, InstId, IrModule, IrType, Op, ValueDef, ValueId,
};

use super::remap::{remap_op_operands, remap_terminator_operands};

/// Runs safe integer/boolean/bitcast peephole folding and fixed-point DCE across all functions.
///
/// Returns the total number of dead instructions eliminated.
pub fn run_peephole_dce(module: &mut IrModule) -> usize {
    let mut total_removed = 0usize;
    let num_funcs = module.functions.len();
    for fi in 0..num_funcs {
        let fid = FuncId(fi as u32);
        peephole_func(module, fid);
        total_removed += dce_func(module, fid);
    }
    total_removed
}

fn peephole_func(module: &mut IrModule, fid: FuncId) {
    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut bitcast_origin: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let u32_ty = module.intern_type(IrType::U32);
    let bool_ty = module.intern_type(IrType::Bool);

    let rpo = compute_func_rpo(module, fid);
    for bid in &rpo {
        let bi = bid.index();
        let inst_ids = module.func(fid).blocks[bi].insts.clone();
        for inst_id in inst_ids {
            let inst_flags = module.func(fid).inst(inst_id).flags;
            let mut op = module.func(fid).inst(inst_id).op.clone();
            remap_op_operands(&mut op, &subst);
            let result = module.func(fid).inst(inst_id).result;
            module.func_mut(fid).inst_mut(inst_id).op = op.clone();

            let Some(res_val) = result else {
                continue;
            };
            // NEVER strip `InstFlags::NON_UNIFORM` by forwarding/folding through any op!
            if inst_flags.contains(InstFlags::NON_UNIFORM) {
                continue;
            }
            let res_ty = module.value_ty(res_val);

            // 1. Redundant bitcast & bitcast(bitcast(x)) elimination.
            if let Op::Bitcast(src) = op {
                if module.value_ty(src) == res_ty {
                    subst.insert(res_val, src);
                    continue;
                }
                if let Some(&orig) = bitcast_origin.get(&src)
                    && module.value_ty(orig) == res_ty
                {
                    subst.insert(res_val, orig);
                    continue;
                }
                bitcast_origin.insert(res_val, src);
                continue;
            }

            // 2. Identity Select folding.
            if let Op::Select {
                cond,
                true_val,
                false_val,
            } = op
            {
                if true_val == false_val {
                    subst.insert(res_val, true_val);
                    continue;
                }
                if let ValueDef::Const(ConstValue::Bool(b)) = module.value(cond).def {
                    subst.insert(res_val, if b { true_val } else { false_val });
                    continue;
                }
            }

            // 3. Pure boolean constant & identity folding.
            if res_ty == bool_ty
                && let Some(folded) = try_fold_bool(module, &op, bool_ty)
            {
                subst.insert(res_val, folded);
                continue;
            }

            // 4. Pure U32 integer constant & algebraic identity folding (NEVER float!).
            if res_ty == u32_ty
                && let Some(folded) = try_fold_u32(module, &op, u32_ty)
            {
                subst.insert(res_val, folded);
            }
        }

        if let Some(term) = &mut module.func_mut(fid).blocks[bi].terminator {
            remap_terminator_operands(term, &subst);
        }
    }

    // Second pass to update OpPhi operands from back-edges.
    for bid in &rpo {
        let bi = bid.index();
        let inst_ids = module.func(fid).blocks[bi].insts.clone();
        for inst_id in inst_ids {
            if let Op::Phi(inc) = &mut module.func_mut(fid).inst_mut(inst_id).op {
                for (v, _) in inc.iter_mut() {
                    if let Some(&new_v) = subst.get(v) {
                        *v = new_v;
                    }
                }
            }
        }
    }
}

fn compute_func_rpo(module: &IrModule, fid: FuncId) -> Vec<BlockId> {
    let f = module.func(fid);
    if f.blocks.is_empty() {
        return Vec::new();
    }
    let mut visited = vec![false; f.blocks.len()];
    let mut postorder = Vec::with_capacity(f.blocks.len());
    let mut stack: Vec<(BlockId, bool)> = Vec::with_capacity(f.blocks.len());
    stack.push((BlockId(0), false));
    while let Some((bid, expanded)) = stack.pop() {
        if expanded {
            postorder.push(bid);
            continue;
        }
        if visited[bid.index()] {
            continue;
        }
        visited[bid.index()] = true;
        stack.push((bid, true));
        if let Some(term) = &f.block(bid).terminator {
            let mut succs = smallvec::SmallVec::<[BlockId; 4]>::new();
            term.for_each_successor(|s| succs.push(s));
            for s in succs {
                if !visited[s.index()] {
                    stack.push((s, false));
                }
            }
        }
    }
    postorder.reverse();
    postorder
}

fn const_bool(module: &IrModule, v: ValueId) -> Option<bool> {
    match module.value(v).def {
        ValueDef::Const(ConstValue::Bool(b)) => Some(b),
        _ => None,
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

fn try_fold_bool(module: &mut IrModule, op: &Op, bool_ty: vk_spv_ir::TypeId) -> Option<ValueId> {
    match *op {
        Op::LogicalNot(a) => {
            let b = const_bool(module, a)?;
            Some(module.intern_const(bool_ty, ConstValue::Bool(!b)))
        }
        Op::LogicalAnd(a, b) => match (const_bool(module, a), const_bool(module, b)) {
            (Some(false), _) | (_, Some(false)) => {
                Some(module.intern_const(bool_ty, ConstValue::Bool(false)))
            }
            (Some(true), _) => Some(b),
            (_, Some(true)) => Some(a),
            _ => None,
        },
        Op::LogicalOr(a, b) => match (const_bool(module, a), const_bool(module, b)) {
            (Some(true), _) | (_, Some(true)) => {
                Some(module.intern_const(bool_ty, ConstValue::Bool(true)))
            }
            (Some(false), _) => Some(b),
            (_, Some(false)) => Some(a),
            _ => None,
        },
        Op::IEqual(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(true)));
            }
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca == cb)))
        }
        Op::INotEqual(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(false)));
            }
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca != cb)))
        }
        Op::ULessThan(a, b) => {
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca < cb)))
        }
        Op::ULessThanEqual(a, b) => {
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca <= cb)))
        }
        Op::UGreaterThan(a, b) => {
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca > cb)))
        }
        Op::UGreaterThanEqual(a, b) => {
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca >= cb)))
        }
        _ => None,
    }
}

fn try_fold_u32(module: &mut IrModule, op: &Op, u32_ty: vk_spv_ir::TypeId) -> Option<ValueId> {
    match *op {
        Op::IAdd(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_add(cb)))))
            }
            (Some(0), _) => Some(b),
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::ISub(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_sub(cb)))))
            }
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::IMul(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_mul(cb)))))
            }
            (Some(0), _) | (_, Some(0)) => Some(module.intern_const(u32_ty, ConstValue::Int(0))),
            (Some(1), _) => Some(b),
            (_, Some(1)) => Some(a),
            _ => None,
        },
        Op::BitwiseAnd(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca & cb))))
            }
            (Some(0), _) | (_, Some(0)) => Some(module.intern_const(u32_ty, ConstValue::Int(0))),
            (Some(u32::MAX), _) => Some(b),
            (_, Some(u32::MAX)) => Some(a),
            _ => None,
        },
        Op::BitwiseOr(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca | cb))))
            }
            (Some(0), _) => Some(b),
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::BitwiseXor(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca ^ cb))))
            }
            (Some(0), _) => Some(b),
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::Not(a) => {
            let ca = const_u32(module, a)?;
            Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(!ca))))
        }
        Op::ShiftLeftLogical(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) if cb < 32 => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_shl(cb)))))
            }
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::ShiftRightLogical(a, b) => match (const_u32(module, a), const_u32(module, b)) {
            (Some(ca), Some(cb)) if cb < 32 => {
                Some(module.intern_const(u32_ty, ConstValue::Int(u64::from(ca.wrapping_shr(cb)))))
            }
            (_, Some(0)) => Some(a),
            _ => None,
        },
        _ => None,
    }
}

fn has_side_effects(op: &Op) -> bool {
    op.is_subgroup_op()
        || op.is_control_barrier()
        || op.is_implicit_lod_op()
        || matches!(
            op,
            Op::Load { access, .. } if access.volatile
        )
        || matches!(
            op,
            Op::Store { .. }
                | Op::MemoryBarrier { .. }
                | Op::AtomicLoad { .. }
                | Op::AtomicStore { .. }
                | Op::AtomicExchange { .. }
                | Op::AtomicCompareExchange { .. }
                | Op::AtomicIAdd { .. }
                | Op::AtomicISub { .. }
                | Op::AtomicSMin { .. }
                | Op::AtomicUMin { .. }
                | Op::AtomicSMax { .. }
                | Op::AtomicUMax { .. }
                | Op::AtomicAnd { .. }
                | Op::AtomicOr { .. }
                | Op::AtomicXor { .. }
                | Op::ImageWrite { .. }
                | Op::DemoteToHelperInvocation
                | Op::IsHelperInvocationEXT
                | Op::SetMeshOutputsEXT { .. }
                | Op::EmitVertex
                | Op::EndPrimitive
                | Op::FunctionCall { .. }
                | Op::ReadClockKHR { .. }
        )
}

fn dce_func(module: &mut IrModule, fid: FuncId) -> usize {
    let mut removed = 0usize;
    loop {
        let mut live_vals: FxHashSet<ValueId> = FxHashSet::default();
        let mut live_insts: FxHashSet<InstId> = FxHashSet::default();

        // Seed roots: terminators and side-effecting instructions.
        let func = module.func(fid);
        let mut worklist: Vec<ValueId> = Vec::new();
        for blk in &func.blocks {
            if let Some(term) = &blk.terminator {
                term.for_each_operand(|v| {
                    if live_vals.insert(v) {
                        worklist.push(v);
                    }
                });
            }
            for &inst_id in &blk.insts {
                let inst = func.inst(inst_id);
                if inst.result.is_none() || has_side_effects(&inst.op) {
                    live_insts.insert(inst_id);
                    if let Some(r) = inst.result {
                        live_vals.insert(r);
                    }
                    visit_all_inst_operands(&inst.op, |v| {
                        if live_vals.insert(v) {
                            worklist.push(v);
                        }
                    });
                }
            }
        }

        // Backward liveness propagation.
        while let Some(v) = worklist.pop() {
            if let ValueDef::Inst {
                func: def_f,
                inst: def_i,
                ..
            } = module.value(v).def
                && def_f == fid
                && live_insts.insert(def_i)
            {
                let op = &module.func(fid).inst(def_i).op;
                visit_all_inst_operands(op, |operand| {
                    if live_vals.insert(operand) {
                        worklist.push(operand);
                    }
                });
            }
        }

        let mut iter_removed = 0usize;
        for blk in &mut module.func_mut(fid).blocks {
            let before = blk.insts.len();
            blk.insts.retain(|id| live_insts.contains(id));
            iter_removed += before - blk.insts.len();
        }
        removed += iter_removed;
        if iter_removed == 0 {
            break;
        }
    }
    removed
}

fn visit_all_inst_operands(op: &Op, mut f: impl FnMut(ValueId)) {
    if let Op::Phi(inc) = op {
        for &(v, _) in inc {
            f(v);
        }
    } else {
        op.for_each_non_phi_operand(f);
    }
}

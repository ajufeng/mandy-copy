//! Pass 3 — Safe SSA Peephole Folding, Dominator-Scoped Pure CSE, Trivial-Phi Elimination,
//! and Fixed-Point Dead Code Elimination (`peephole_dce`).
//!
//! **HARD FLOATING-POINT RULE:** NEVER folds floating-point arithmetic (`FAdd`, `FSub`, `FMul`,
//! `FDiv`, `FRem`, `FmaKHR`, `GlslExt` float ops) on the host CPU! Only folds pure integer,
//! boolean, `OpSelect`, `OpBitField*`, `OpIAddCarry`/`OpISubBorrow`, `OpCompositeExtract`,
//! trivial `OpPhi`, and bit-preserving `OpBitcast` identities, plus dominator-scoped CSE of
//! identical pure instructions (preserving `InstFlags::NON_UNIFORM` and `NO_CONTRACTION`),
//! followed by fixed-point reverse DCE.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, ConstValue, FuncId, InstFlags, InstId, IrModule, IrType, Op, TypeId, ValueDef,
    ValueId,
};

use super::remap::{remap_op_operands, remap_terminator_operands};

/// Runs safe integer/boolean/bitcast peephole folding, dominator-scoped CSE, trivial-Phi
/// elimination, and fixed-point DCE across all functions.
///
/// Returns the total number of dead instructions eliminated.
pub fn run_peephole_dce(module: &mut IrModule) -> usize {
    let mut total_removed = 0usize;
    let num_funcs = module.functions.len();
    for fi in 0..num_funcs {
        let fid = FuncId(fi as u32);
        // Up to 2 passes so trivial-Phi & Select-chain folding cascade through loops/merges.
        for _ in 0..2 {
            let changed = peephole_cse_func(module, fid);
            total_removed += dce_func(module, fid);
            if !changed {
                break;
            }
        }
    }
    total_removed
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CseOp {
    Bitcast(ValueId),
    IAdd(ValueId, ValueId),
    ISub(ValueId, ValueId),
    IMul(ValueId, ValueId),
    BitwiseAnd(ValueId, ValueId),
    BitwiseOr(ValueId, ValueId),
    BitwiseXor(ValueId, ValueId),
    ShiftLeftLogical(ValueId, ValueId),
    ShiftRightLogical(ValueId, ValueId),
    ShiftRightArithmetic(ValueId, ValueId),
    IAddCarry(ValueId, ValueId),
    ISubBorrow(ValueId, ValueId),
    Not(ValueId),
    SNegate(ValueId),
    BitCount(ValueId),
    BitReverse(ValueId),
    LogicalNot(ValueId),
    LogicalAnd(ValueId, ValueId),
    LogicalOr(ValueId, ValueId),
    LogicalEqual(ValueId, ValueId),
    LogicalNotEqual(ValueId, ValueId),
    IEqual(ValueId, ValueId),
    INotEqual(ValueId, ValueId),
    ULessThan(ValueId, ValueId),
    ULessThanEqual(ValueId, ValueId),
    UGreaterThan(ValueId, ValueId),
    UGreaterThanEqual(ValueId, ValueId),
    SLessThan(ValueId, ValueId),
    SLessThanEqual(ValueId, ValueId),
    SGreaterThan(ValueId, ValueId),
    SGreaterThanEqual(ValueId, ValueId),
    BitFieldUExtract(ValueId, ValueId, ValueId),
    BitFieldSExtract(ValueId, ValueId, ValueId),
    BitFieldInsert(ValueId, ValueId, ValueId, ValueId),
    Select(ValueId, ValueId, ValueId),
    CompositeExtract(ValueId, SmallVec<[u32; 2]>),
    CompositeConstruct(SmallVec<[ValueId; 4]>),
    UConvert(ValueId),
    SConvert(ValueId),
    PureCall(FuncId, SmallVec<[ValueId; 4]>),
}

/// Returns `true` for compiler-emitted helper functions that are strictly pure (no writes,
/// barriers, or side effects, and only read host-immutable constant/descriptor tables).
fn is_pure_readonly_helper(module: &IrModule, fid: FuncId) -> bool {
    matches!(
        module.func(fid).name.as_str(),
        "desc_lookup_fn" | "fmt_norm_bits" | "fmt_dec" | "fmt_enc_chan"
    )
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CseKey {
    ty: TypeId,
    flags: InstFlags,
    op: CseOp,
}

#[inline]
fn comm(a: ValueId, b: ValueId) -> (ValueId, ValueId) {
    if a.0 <= b.0 { (a, b) } else { (b, a) }
}

fn make_cse_key(module: &IrModule, ty: TypeId, flags: InstFlags, op: &Op) -> Option<CseKey> {
    if flags.contains(InstFlags::NON_UNIFORM) {
        return None;
    }
    let cse_op = match op {
        Op::Bitcast(a) => CseOp::Bitcast(*a),
        Op::IAdd(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::IAdd(x, y)
        }
        Op::ISub(a, b) => CseOp::ISub(*a, *b),
        Op::IMul(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::IMul(x, y)
        }
        Op::BitwiseAnd(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::BitwiseAnd(x, y)
        }
        Op::BitwiseOr(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::BitwiseOr(x, y)
        }
        Op::BitwiseXor(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::BitwiseXor(x, y)
        }
        Op::ShiftLeftLogical(a, b) => CseOp::ShiftLeftLogical(*a, *b),
        Op::ShiftRightLogical(a, b) => CseOp::ShiftRightLogical(*a, *b),
        Op::ShiftRightArithmetic(a, b) => CseOp::ShiftRightArithmetic(*a, *b),
        Op::IAddCarry(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::IAddCarry(x, y)
        }
        Op::ISubBorrow(a, b) => CseOp::ISubBorrow(*a, *b),
        Op::Not(a) => CseOp::Not(*a),
        Op::SNegate(a) => CseOp::SNegate(*a),
        Op::BitCount(a) => CseOp::BitCount(*a),
        Op::BitReverse(a) => CseOp::BitReverse(*a),
        Op::LogicalNot(a) => CseOp::LogicalNot(*a),
        Op::LogicalAnd(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::LogicalAnd(x, y)
        }
        Op::LogicalOr(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::LogicalOr(x, y)
        }
        Op::LogicalEqual(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::LogicalEqual(x, y)
        }
        Op::LogicalNotEqual(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::LogicalNotEqual(x, y)
        }
        Op::IEqual(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::IEqual(x, y)
        }
        Op::INotEqual(a, b) => {
            let (x, y) = comm(*a, *b);
            CseOp::INotEqual(x, y)
        }
        Op::ULessThan(a, b) => CseOp::ULessThan(*a, *b),
        Op::ULessThanEqual(a, b) => CseOp::ULessThanEqual(*a, *b),
        Op::UGreaterThan(a, b) => CseOp::UGreaterThan(*a, *b),
        Op::UGreaterThanEqual(a, b) => CseOp::UGreaterThanEqual(*a, *b),
        Op::SLessThan(a, b) => CseOp::SLessThan(*a, *b),
        Op::SLessThanEqual(a, b) => CseOp::SLessThanEqual(*a, *b),
        Op::SGreaterThan(a, b) => CseOp::SGreaterThan(*a, *b),
        Op::SGreaterThanEqual(a, b) => CseOp::SGreaterThanEqual(*a, *b),
        Op::BitFieldUExtract {
            base,
            offset,
            count,
        } => CseOp::BitFieldUExtract(*base, *offset, *count),
        Op::BitFieldSExtract {
            base,
            offset,
            count,
        } => CseOp::BitFieldSExtract(*base, *offset, *count),
        Op::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => CseOp::BitFieldInsert(*base, *insert, *offset, *count),
        Op::Select {
            cond,
            true_val,
            false_val,
        } => CseOp::Select(*cond, *true_val, *false_val),
        Op::CompositeExtract { composite, indices } => {
            CseOp::CompositeExtract(*composite, indices.clone())
        }
        Op::CompositeConstruct(vals) if vals.len() <= 4 => CseOp::CompositeConstruct(vals.clone()),
        Op::UConvert(a) => CseOp::UConvert(*a),
        Op::SConvert(a) => CseOp::SConvert(*a),
        Op::FunctionCall { func, args } if is_pure_readonly_helper(module, *func) => {
            CseOp::PureCall(*func, args.clone())
        }
        _ => return None,
    };
    Some(CseKey {
        ty,
        flags,
        op: cse_op,
    })
}

/// Returns `true` iff `OpCompositeConstruct` has strictly 1-to-1 constituents matching the
/// result composite's top-level elements (rejecting vector-flattening constructs such as
/// `OpCompositeConstruct %v4u32 [%v2u32, %u32, %u32]` where index `k` does not map to `vals[k]`).
fn is_one_to_one_composite_construct(module: &IrModule, res_ty: TypeId, vals: &[ValueId]) -> bool {
    match module.ty(res_ty) {
        IrType::Vec { elem, len } => {
            vals.len() == usize::from(*len) && vals.iter().all(|&v| module.value_ty(v) == *elem)
        }
        IrType::Array { elem, len, .. } => {
            const_int32_bits(module, *len) == Some(vals.len() as u32)
                && vals.iter().all(|&v| module.value_ty(v) == *elem)
        }
        IrType::Struct(st) => {
            vals.len() == st.members.len()
                && vals
                    .iter()
                    .zip(st.members.iter())
                    .all(|(&v, m)| module.value_ty(v) == m.ty)
        }
        _ => false,
    }
}

fn peephole_cse_func(module: &mut IrModule, fid: FuncId) -> bool {
    let (rpo, dom_children) = compute_rpo_and_dom_tree(module, fid);
    if rpo.is_empty() {
        return false;
    }

    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut bitcast_origin: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut not_origin: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut bitnot_origin: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut select_origin: FxHashMap<ValueId, (ValueId, ValueId, ValueId)> = FxHashMap::default();
    let mut construct_origin: FxHashMap<ValueId, SmallVec<[ValueId; 4]>> = FxHashMap::default();
    let mut carry_origin: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut cse_table: FxHashMap<CseKey, ValueId> = FxHashMap::default();

    let u32_ty = module.intern_type(IrType::U32);
    let i32_ty = module.intern_type(IrType::I32);
    let bool_ty = module.intern_type(IrType::Bool);

    let resolve = |v: ValueId, subst: &FxHashMap<ValueId, ValueId>| -> ValueId {
        let mut cur = v;
        while let Some(&next) = subst.get(&cur) {
            if next == cur {
                break;
            }
            cur = next;
        }
        cur
    };

    // Iterative dominator-tree DFS so scoped CSE entries strictly dominate every use.
    let mut dfs: Vec<(usize /*ri*/, bool /*exiting*/, Vec<CseKey>)> = Vec::with_capacity(rpo.len());
    dfs.push((0, false, Vec::new()));

    while let Some((ri, exiting, undo_keys)) = dfs.pop() {
        if exiting {
            for k in undo_keys {
                cse_table.remove(&k);
            }
            continue;
        }

        let bid = rpo[ri];
        let bi = bid.index();
        let inst_ids = module.func(fid).blocks[bi].insts.clone();
        let mut added_cse: Vec<CseKey> = Vec::new();

        for inst_id in inst_ids {
            let inst_flags = module.func(fid).inst(inst_id).flags;
            let mut op = module.func(fid).inst(inst_id).op.clone();
            remap_op_operands(&mut op, &subst);
            let result = module.func(fid).inst(inst_id).result;
            module.func_mut(fid).inst_mut(inst_id).op = op.clone();

            let Some(res_val) = result else {
                continue;
            };
            // NEVER strip `InstFlags::NON_UNIFORM` by forwarding/folding/CSE through any op!
            if inst_flags.contains(InstFlags::NON_UNIFORM) {
                continue;
            }
            let res_ty = module.value_ty(res_val);

            // 0. Trivial OpPhi elimination: all non-self incoming values identical -> that value.
            if let Op::Phi(ref inc) = op {
                if let Some(unique) = try_fold_trivial_phi(res_val, inc) {
                    let resolved = resolve(unique, &subst);
                    if resolved != res_val {
                        subst.insert(res_val, resolved);
                    }
                }
                continue;
            }

            // 1. Redundant bitcast, bitcast(bitcast(x)), and constant 32-bit bitcast folding.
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
                if let Some(folded_c) = try_fold_const_bitcast(module, src, res_ty) {
                    subst.insert(res_val, folded_c);
                    continue;
                }
                if let Some(key) = make_cse_key(module, res_ty, inst_flags, &op) {
                    if let Some(&existing) = cse_table.get(&key) {
                        subst.insert(res_val, existing);
                        continue;
                    }
                    cse_table.insert(key.clone(), res_val);
                    added_cse.push(key);
                }
                bitcast_origin.insert(res_val, src);
                continue;
            }

            // 2. Select algebraic & EXEC-mask chain folding:
            //    `select(c, x, select(c, y, z)) -> select(c, x, z)`
            //    `select(c, select(c, x, y), z) -> select(c, x, z)`
            if let Op::Select {
                cond,
                mut true_val,
                mut false_val,
            } = op
            {
                let mut rewrote = false;
                if let Some(&(fc, _, fz)) = select_origin.get(&false_val)
                    && fc == cond
                {
                    false_val = fz;
                    rewrote = true;
                }
                if let Some(&(tc, tx, _)) = select_origin.get(&true_val)
                    && tc == cond
                {
                    true_val = tx;
                    rewrote = true;
                }
                if rewrote {
                    op = Op::Select {
                        cond,
                        true_val,
                        false_val,
                    };
                    module.func_mut(fid).inst_mut(inst_id).op = op.clone();
                }

                if true_val == false_val {
                    subst.insert(res_val, true_val);
                    continue;
                }
                if let ValueDef::Const(ConstValue::Bool(b)) = module.value(cond).def {
                    subst.insert(res_val, if b { true_val } else { false_val });
                    continue;
                }
                if res_ty == bool_ty {
                    if const_bool(module, true_val) == Some(true)
                        && const_bool(module, false_val) == Some(false)
                    {
                        subst.insert(res_val, cond);
                        continue;
                    }
                    if const_bool(module, true_val) == Some(false)
                        && const_bool(module, false_val) == Some(true)
                        && let Some(&orig) = not_origin.get(&cond)
                    {
                        subst.insert(res_val, orig);
                        continue;
                    }
                }
                if let Some(key) = make_cse_key(module, res_ty, inst_flags, &op) {
                    if let Some(&existing) = cse_table.get(&key) {
                        subst.insert(res_val, existing);
                        continue;
                    }
                    cse_table.insert(key.clone(), res_val);
                    added_cse.push(key);
                }
                select_origin.insert(res_val, (cond, true_val, false_val));
                continue;
            }

            // 3. CompositeExtract from CompositeConstruct or simplified IAddCarry/ISubBorrow.
            if let Op::CompositeExtract {
                composite,
                ref indices,
            } = op
                && indices.len() == 1
            {
                let idx = indices[0] as usize;
                if let Some(&(lo, cy)) = carry_origin.get(&composite) {
                    if idx == 0 {
                        subst.insert(res_val, lo);
                        continue;
                    } else if idx == 1 {
                        subst.insert(res_val, cy);
                        continue;
                    }
                }
                if let Some(elems) = construct_origin.get(&composite)
                    && let Some(&el) = elems.get(idx)
                    && module.value_ty(el) == res_ty
                {
                    subst.insert(res_val, el);
                    continue;
                }
            }

            // 4. IAddCarry / ISubBorrow constant & zero-operand folding (U32 scalar only).
            if let Op::IAddCarry(a, b) = op
                && *module.ty(module.value_ty(a)) == IrType::U32
                && *module.ty(module.value_ty(b)) == IrType::U32
            {
                match (const_u32(module, a), const_u32(module, b)) {
                    (Some(0), _) => {
                        let z = module.intern_const(u32_ty, ConstValue::Int(0));
                        carry_origin.insert(res_val, (b, z));
                        continue;
                    }
                    (_, Some(0)) => {
                        let z = module.intern_const(u32_ty, ConstValue::Int(0));
                        carry_origin.insert(res_val, (a, z));
                        continue;
                    }
                    (Some(ca), Some(cb)) => {
                        let (sum, ov) = ca.overflowing_add(cb);
                        let vlo = module.intern_const(u32_ty, ConstValue::Int(u64::from(sum)));
                        let vcy = module.intern_const(u32_ty, ConstValue::Int(u64::from(ov)));
                        carry_origin.insert(res_val, (vlo, vcy));
                        continue;
                    }
                    _ => {}
                }
            } else if let Op::ISubBorrow(a, b) = op
                && *module.ty(module.value_ty(a)) == IrType::U32
                && *module.ty(module.value_ty(b)) == IrType::U32
            {
                if a == b {
                    let z = module.intern_const(u32_ty, ConstValue::Int(0));
                    carry_origin.insert(res_val, (z, z));
                    continue;
                }
                match (const_u32(module, a), const_u32(module, b)) {
                    (_, Some(0)) => {
                        let z = module.intern_const(u32_ty, ConstValue::Int(0));
                        carry_origin.insert(res_val, (a, z));
                        continue;
                    }
                    (Some(ca), Some(cb)) => {
                        let (diff, ov) = ca.overflowing_sub(cb);
                        let vlo = module.intern_const(u32_ty, ConstValue::Int(u64::from(diff)));
                        let vbr = module.intern_const(u32_ty, ConstValue::Int(u64::from(ov)));
                        carry_origin.insert(res_val, (vlo, vbr));
                        continue;
                    }
                    _ => {}
                }
            }

            // 5. Pure boolean constant & identity folding.
            if res_ty == bool_ty
                && let Some(folded) =
                    try_fold_bool(module, &op, bool_ty, &not_origin, &select_origin)
            {
                subst.insert(res_val, folded);
                continue;
            }

            // 6. Pure U32 / I32 integer constant, bitfield & algebraic identity folding (NEVER float!).
            if (res_ty == u32_ty || res_ty == i32_ty)
                && let Some(folded) = try_fold_int32(module, &op, res_ty, &bitnot_origin)
            {
                subst.insert(res_val, folded);
                continue;
            }

            // 7. Dominator-scoped pure CSE.
            if let Some(key) = make_cse_key(module, res_ty, inst_flags, &op) {
                if let Some(&existing) = cse_table.get(&key) {
                    subst.insert(res_val, existing);
                    continue;
                }
                cse_table.insert(key.clone(), res_val);
                added_cse.push(key);
            }

            // Record provenance for downstream algebraic rules.
            match &op {
                Op::LogicalNot(a) => {
                    not_origin.insert(res_val, *a);
                }
                Op::Not(a) => {
                    bitnot_origin.insert(res_val, *a);
                }
                Op::CompositeConstruct(vals)
                    if vals.len() <= 4 && is_one_to_one_composite_construct(module, res_ty, vals) =>
                {
                    construct_origin.insert(res_val, vals.clone());
                }
                _ => {}
            }
        }

        if let Some(term) = &mut module.func_mut(fid).blocks[bi].terminator {
            remap_terminator_operands(term, &subst);
        }

        dfs.push((ri, true, added_cse));
        for &child in dom_children[ri].iter().rev() {
            dfs.push((child, false, Vec::new()));
        }
    }

    if subst.is_empty() {
        return false;
    }

    // Second pass to update OpPhi operands from back-edges (transitively resolved).
    for &bid in &rpo {
        let bi = bid.index();
        let inst_ids = module.func(fid).blocks[bi].insts.clone();
        for inst_id in inst_ids {
            if let Op::Phi(inc) = &mut module.func_mut(fid).inst_mut(inst_id).op {
                for (v, _) in inc.iter_mut() {
                    *v = resolve(*v, &subst);
                }
            }
        }
    }

    true
}

fn try_fold_trivial_phi(res_val: ValueId, inc: &[(ValueId, BlockId)]) -> Option<ValueId> {
    let mut unique: Option<ValueId> = None;
    for &(v, _) in inc {
        if v == res_val {
            continue;
        }
        match unique {
            None => unique = Some(v),
            Some(prev) if prev == v => {}
            Some(_) => return None,
        }
    }
    unique
}

fn try_fold_const_bitcast(module: &mut IrModule, src: ValueId, res_ty: TypeId) -> Option<ValueId> {
    let src_ty = module.value_ty(src);
    let src_bits: u32 = match (module.ty(src_ty), &module.value(src).def) {
        (IrType::Int { width: 32, .. }, ValueDef::Const(ConstValue::Int(k))) => *k as u32,
        (IrType::Int { width: 32, .. }, ValueDef::Const(ConstValue::Null)) => 0,
        (IrType::Float { width: 32 }, ValueDef::Const(ConstValue::Float(k))) => *k as u32,
        (IrType::Float { width: 32 }, ValueDef::Const(ConstValue::Null)) => 0,
        _ => return None,
    };
    match module.ty(res_ty) {
        IrType::Int { width: 32, .. } => {
            Some(module.intern_const(res_ty, ConstValue::Int(u64::from(src_bits))))
        }
        IrType::Float { width: 32 } => {
            Some(module.intern_const(res_ty, ConstValue::Float(u64::from(src_bits))))
        }
        _ => None,
    }
}

fn compute_rpo_and_dom_tree(module: &IrModule, fid: FuncId) -> (Vec<BlockId>, Vec<Vec<usize>>) {
    let f = module.func(fid);
    let n_all = f.blocks.len();
    if n_all == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut visited = vec![false; n_all];
    let mut postorder = Vec::with_capacity(n_all);
    let mut stack: Vec<(BlockId, bool)> = Vec::with_capacity(n_all);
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
            let mut succs = SmallVec::<[BlockId; 4]>::new();
            term.for_each_successor(|s| succs.push(s));
            for s in succs {
                if s.index() < n_all && !visited[s.index()] {
                    stack.push((s, false));
                }
            }
        }
    }
    postorder.reverse();
    let rpo = postorder;
    let n = rpo.len();
    let mut rpo_idx = vec![None; n_all];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_idx[b.index()] = Some(i);
    }

    let mut preds: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    for (ri, &b) in rpo.iter().enumerate() {
        if let Some(term) = &f.block(b).terminator {
            term.for_each_successor(|s| {
                if let Some(si) = rpo_idx.get(s.index()).copied().flatten()
                    && !preds[si].contains(&ri)
                {
                    preds[si].push(ri);
                }
            });
        }
    }

    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let intersect = |mut b1: usize, mut b2: usize, idom: &[usize]| -> usize {
        while b1 != b2 {
            while b1 > b2 {
                b1 = idom[b1];
            }
            while b2 > b1 {
                b2 = idom[b2];
            }
        }
        b1
    };
    let mut changed = true;
    while changed {
        changed = false;
        for i in 1..n {
            let mut new_idom = usize::MAX;
            for &p in &preds[i] {
                if idom[p] == usize::MAX {
                    continue;
                }
                new_idom = if new_idom == usize::MAX {
                    p
                } else {
                    intersect(p, new_idom, &idom)
                };
            }
            if new_idom != usize::MAX && idom[i] != new_idom {
                idom[i] = new_idom;
                changed = true;
            }
        }
    }

    let mut children = vec![Vec::new(); n];
    for (i, &p) in idom.iter().enumerate().skip(1) {
        if p < n && p != i {
            children[p].push(i);
        }
    }
    (rpo, children)
}

fn const_bool(module: &IrModule, v: ValueId) -> Option<bool> {
    match module.value(v).def {
        ValueDef::Const(ConstValue::Bool(b)) => Some(b),
        ValueDef::Const(ConstValue::Null) if *module.ty(module.value_ty(v)) == IrType::Bool => {
            Some(false)
        }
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

fn const_int32_bits(module: &IrModule, v: ValueId) -> Option<u32> {
    if !matches!(module.ty(module.value_ty(v)), IrType::Int { width: 32, .. }) {
        return None;
    }
    match module.value(v).def {
        ValueDef::Const(ConstValue::Int(k)) => Some(k as u32),
        ValueDef::Const(ConstValue::Null) => Some(0),
        _ => None,
    }
}

fn try_fold_bool(
    module: &mut IrModule,
    op: &Op,
    bool_ty: TypeId,
    not_origin: &FxHashMap<ValueId, ValueId>,
    select_origin: &FxHashMap<ValueId, (ValueId, ValueId, ValueId)>,
) -> Option<ValueId> {
    match *op {
        Op::LogicalNot(a) => {
            if let Some(b) = const_bool(module, a) {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(!b)));
            }
            if let Some(&orig) = not_origin.get(&a) {
                return Some(orig);
            }
            None
        }
        Op::LogicalAnd(a, b) => {
            if a == b {
                return Some(a);
            }
            match (const_bool(module, a), const_bool(module, b)) {
                (Some(false), _) | (_, Some(false)) => {
                    Some(module.intern_const(bool_ty, ConstValue::Bool(false)))
                }
                (Some(true), _) => Some(b),
                (_, Some(true)) => Some(a),
                _ => None,
            }
        }
        Op::LogicalOr(a, b) => {
            if a == b {
                return Some(a);
            }
            match (const_bool(module, a), const_bool(module, b)) {
                (Some(true), _) | (_, Some(true)) => {
                    Some(module.intern_const(bool_ty, ConstValue::Bool(true)))
                }
                (Some(false), _) => Some(b),
                (_, Some(false)) => Some(a),
                _ => None,
            }
        }
        Op::IEqual(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(true)));
            }
            if let (Some(ca), Some(cb)) = (const_int32_bits(module, a), const_int32_bits(module, b))
            {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(ca == cb)));
            }
            // `select(c, 1, 0) == 1` -> `c`, `select(c, 0, 1) == 0` -> `c`
            let check_sel_eq = |sel_v: ValueId, c_v: ValueId| -> Option<ValueId> {
                let k = const_int32_bits(module, c_v)?;
                let &(cond, tv, fv) = select_origin.get(&sel_v)?;
                let (ct, cf) = (const_int32_bits(module, tv)?, const_int32_bits(module, fv)?);
                if ct == k && cf != k {
                    Some(cond)
                } else if cf == k && ct != k {
                    not_origin.get(&cond).copied()
                } else {
                    None
                }
            };
            check_sel_eq(a, b).or_else(|| check_sel_eq(b, a))
        }
        Op::INotEqual(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(false)));
            }
            if let (Some(ca), Some(cb)) = (const_int32_bits(module, a), const_int32_bits(module, b))
            {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(ca != cb)));
            }
            // `select(c, 1, 0) != 0` -> `c`
            let check_sel_ne = |sel_v: ValueId, c_v: ValueId| -> Option<ValueId> {
                let k = const_int32_bits(module, c_v)?;
                let &(cond, tv, fv) = select_origin.get(&sel_v)?;
                let (ct, cf) = (const_int32_bits(module, tv)?, const_int32_bits(module, fv)?);
                if ct != k && cf == k {
                    Some(cond)
                } else if cf != k && ct == k {
                    not_origin.get(&cond).copied()
                } else {
                    None
                }
            };
            check_sel_ne(a, b).or_else(|| check_sel_ne(b, a))
        }
        Op::ULessThan(a, b) => {
            if a == b || const_u32(module, b) == Some(0) {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(false)));
            }
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca < cb)))
        }
        Op::ULessThanEqual(a, b) => {
            if a == b || const_u32(module, a) == Some(0) {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(true)));
            }
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca <= cb)))
        }
        Op::UGreaterThan(a, b) => {
            if a == b || const_u32(module, a) == Some(0) {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(false)));
            }
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca > cb)))
        }
        Op::UGreaterThanEqual(a, b) => {
            if a == b || const_u32(module, b) == Some(0) {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(true)));
            }
            let (ca, cb) = (const_u32(module, a)?, const_u32(module, b)?);
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca >= cb)))
        }
        Op::SLessThan(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(false)));
            }
            let (ca, cb) = (
                const_int32_bits(module, a)? as i32,
                const_int32_bits(module, b)? as i32,
            );
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca < cb)))
        }
        Op::SLessThanEqual(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(true)));
            }
            let (ca, cb) = (
                const_int32_bits(module, a)? as i32,
                const_int32_bits(module, b)? as i32,
            );
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca <= cb)))
        }
        Op::SGreaterThan(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(false)));
            }
            let (ca, cb) = (
                const_int32_bits(module, a)? as i32,
                const_int32_bits(module, b)? as i32,
            );
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca > cb)))
        }
        Op::SGreaterThanEqual(a, b) => {
            if a == b {
                return Some(module.intern_const(bool_ty, ConstValue::Bool(true)));
            }
            let (ca, cb) = (
                const_int32_bits(module, a)? as i32,
                const_int32_bits(module, b)? as i32,
            );
            Some(module.intern_const(bool_ty, ConstValue::Bool(ca >= cb)))
        }
        _ => None,
    }
}

fn try_fold_int32(
    module: &mut IrModule,
    op: &Op,
    int_ty: TypeId,
    bitnot_origin: &FxHashMap<ValueId, ValueId>,
) -> Option<ValueId> {
    match *op {
        Op::IAdd(a, b) => match (const_int32_bits(module, a), const_int32_bits(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca.wrapping_add(cb)))))
            }
            (Some(0), _) => Some(b),
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::ISub(a, b) => {
            if a == b {
                return Some(module.intern_const(int_ty, ConstValue::Int(0)));
            }
            match (const_int32_bits(module, a), const_int32_bits(module, b)) {
                (Some(ca), Some(cb)) => Some(
                    module.intern_const(int_ty, ConstValue::Int(u64::from(ca.wrapping_sub(cb)))),
                ),
                (_, Some(0)) => Some(a),
                _ => None,
            }
        }
        Op::IMul(a, b) => match (const_int32_bits(module, a), const_int32_bits(module, b)) {
            (Some(ca), Some(cb)) => {
                Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca.wrapping_mul(cb)))))
            }
            (Some(0), _) | (_, Some(0)) => Some(module.intern_const(int_ty, ConstValue::Int(0))),
            (Some(1), _) => Some(b),
            (_, Some(1)) => Some(a),
            _ => None,
        },
        Op::BitwiseAnd(a, b) => {
            if a == b {
                return Some(a);
            }
            match (const_int32_bits(module, a), const_int32_bits(module, b)) {
                (Some(ca), Some(cb)) => {
                    Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca & cb))))
                }
                (Some(0), _) | (_, Some(0)) => {
                    Some(module.intern_const(int_ty, ConstValue::Int(0)))
                }
                (Some(u32::MAX), _) => Some(b),
                (_, Some(u32::MAX)) => Some(a),
                _ => None,
            }
        }
        Op::BitwiseOr(a, b) => {
            if a == b {
                return Some(a);
            }
            match (const_int32_bits(module, a), const_int32_bits(module, b)) {
                (Some(ca), Some(cb)) => {
                    Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca | cb))))
                }
                (Some(0), _) => Some(b),
                (_, Some(0)) => Some(a),
                (Some(u32::MAX), _) | (_, Some(u32::MAX)) => {
                    Some(module.intern_const(int_ty, ConstValue::Int(u64::from(u32::MAX))))
                }
                _ => None,
            }
        }
        Op::BitwiseXor(a, b) => {
            if a == b {
                return Some(module.intern_const(int_ty, ConstValue::Int(0)));
            }
            match (const_int32_bits(module, a), const_int32_bits(module, b)) {
                (Some(ca), Some(cb)) => {
                    Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca ^ cb))))
                }
                (Some(0), _) => Some(b),
                (_, Some(0)) => Some(a),
                _ => None,
            }
        }
        Op::Not(a) => {
            if let Some(&orig) = bitnot_origin.get(&a)
                && module.value_ty(orig) == int_ty
            {
                return Some(orig);
            }
            let ca = const_int32_bits(module, a)?;
            Some(module.intern_const(int_ty, ConstValue::Int(u64::from(!ca))))
        }
        Op::SNegate(a) => {
            let ca = const_int32_bits(module, a)?;
            Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca.wrapping_neg()))))
        }
        Op::ShiftLeftLogical(a, b) => match (const_int32_bits(module, a), const_int32_bits(module, b))
        {
            (Some(ca), Some(cb)) if cb < 32 => {
                Some(module.intern_const(int_ty, ConstValue::Int(u64::from(ca.wrapping_shl(cb)))))
            }
            (Some(0), _) => Some(module.intern_const(int_ty, ConstValue::Int(0))),
            (_, Some(0)) => Some(a),
            _ => None,
        },
        Op::ShiftRightLogical(a, b) => {
            match (const_int32_bits(module, a), const_int32_bits(module, b)) {
                (Some(ca), Some(cb)) if cb < 32 => Some(
                    module.intern_const(int_ty, ConstValue::Int(u64::from(ca.wrapping_shr(cb)))),
                ),
                (Some(0), _) => Some(module.intern_const(int_ty, ConstValue::Int(0))),
                (_, Some(0)) => Some(a),
                _ => None,
            }
        }
        Op::ShiftRightArithmetic(a, b) => {
            match (const_int32_bits(module, a), const_int32_bits(module, b)) {
                (Some(ca), Some(cb)) if cb < 32 => {
                    let res = ((ca as i32).wrapping_shr(cb)) as u32;
                    Some(module.intern_const(int_ty, ConstValue::Int(u64::from(res))))
                }
                (Some(0), _) => Some(module.intern_const(int_ty, ConstValue::Int(0))),
                (_, Some(0)) => Some(a),
                _ => None,
            }
        }
        Op::BitFieldUExtract {
            base,
            offset,
            count,
        } => {
            let (co, cc) = (
                const_int32_bits(module, offset),
                const_int32_bits(module, count),
            );
            if cc == Some(0) {
                return Some(module.intern_const(int_ty, ConstValue::Int(0)));
            }
            if co == Some(0) && cc == Some(32) && module.value_ty(base) == int_ty {
                return Some(base);
            }
            let (cb, off, cnt) = (const_int32_bits(module, base)?, co?, cc?);
            if off.saturating_add(cnt) <= 32 {
                let mask = if cnt == 32 { u32::MAX } else { (1u32 << cnt) - 1 };
                let res = (cb >> off) & mask;
                return Some(module.intern_const(int_ty, ConstValue::Int(u64::from(res))));
            }
            None
        }
        Op::BitFieldSExtract {
            base,
            offset,
            count,
        } => {
            let (co, cc) = (
                const_int32_bits(module, offset),
                const_int32_bits(module, count),
            );
            if cc == Some(0) {
                return Some(module.intern_const(int_ty, ConstValue::Int(0)));
            }
            if co == Some(0) && cc == Some(32) && module.value_ty(base) == int_ty {
                return Some(base);
            }
            let (cb, off, cnt) = (const_int32_bits(module, base)?, co?, cc?);
            if off.saturating_add(cnt) <= 32 {
                let shl = 32 - (off + cnt);
                let res = (((cb << shl) as i32) >> (32 - cnt)) as u32;
                return Some(module.intern_const(int_ty, ConstValue::Int(u64::from(res))));
            }
            None
        }
        Op::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            let (co, cc) = (
                const_int32_bits(module, offset),
                const_int32_bits(module, count),
            );
            if cc == Some(0) && module.value_ty(base) == int_ty {
                return Some(base);
            }
            if co == Some(0) && cc == Some(32) && module.value_ty(insert) == int_ty {
                return Some(insert);
            }
            let (cb, ci, off, cnt) = (
                const_int32_bits(module, base)?,
                const_int32_bits(module, insert)?,
                co?,
                cc?,
            );
            if off.saturating_add(cnt) <= 32 {
                let mask = if cnt == 32 { u32::MAX } else { (1u32 << cnt) - 1 };
                let res = (cb & !(mask << off)) | ((ci & mask) << off);
                return Some(module.intern_const(int_ty, ConstValue::Int(u64::from(res))));
            }
            None
        }
        _ => None,
    }
}

fn has_side_effects(module: &IrModule, op: &Op) -> bool {
    if let Op::FunctionCall { func, .. } = op
        && is_pure_readonly_helper(module, *func)
    {
        return false;
    }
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
                if inst.result.is_none() || has_side_effects(module, &inst.op) {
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

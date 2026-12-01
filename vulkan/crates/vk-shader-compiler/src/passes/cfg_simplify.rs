//! Pass 4 — Structured CFG Simplification (`cfg_simplify`).
//!
//! Runs after [`super::peephole_dce`] to clean up control-flow artifacts left behind by
//! constant folding, dead-code elimination, and single-arm lowering:
//!
//! 1. **Constant / identical `BranchConditional` folding:** folds non-loop branches with a
//!    constant boolean condition or identical targets (`true_block == false_block`) into an
//!    unconditional `Branch`.
//! 2. **Empty `Selection` collapse:** collapses `OpSelectionMerge` diamonds whose arm(s) contain
//!    zero instructions and branch straight to the merge block, converting any differing merge
//!    `OpPhi`s into `OpSelect` when type-eligible.
//! 3. **Straight-line block fusion (`A -> B`):** merges single-predecessor, non-merge/non-continue
//!    blocks into their unique predecessor when both blocks share the same `is_lane_divergent_guard`
//!    classification.
//! 4. **Unreachable block compaction & trivial `OpPhi` cleanup:** removes dead blocks, compacts
//!    `BlockId`s, prunes unreachable `OpPhi` edges, eliminates single-incoming `OpPhi`s, and keeps
//!    all `ValueDef::Inst` block pointers consistent with the IR verifier.

use std::collections::VecDeque;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, ConstValue, FuncId, InstFlags, InstId, IrInst, IrModule, IrType, MergeInfo, Op,
    Terminator, ValueDef, ValueId, ValueInfo,
};

use super::remap::{remap_op_operands, remap_terminator_operands};

/// Summary statistics from [`run_cfg_simplify`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CfgSimplifyStats {
    pub collapsed_selections: usize,
    pub fused_blocks: usize,
    pub removed_blocks: usize,
}

/// Runs structured CFG simplification on every function in `module`.
pub fn run_cfg_simplify(module: &mut IrModule) -> CfgSimplifyStats {
    let mut stats = CfgSimplifyStats::default();
    let num_funcs = module.functions.len();
    for fi in 0..num_funcs {
        let fid = FuncId(fi as u32);
        let s = simplify_func(module, fid);
        stats.collapsed_selections += s.collapsed_selections;
        stats.fused_blocks += s.fused_blocks;
        stats.removed_blocks += s.removed_blocks;
    }
    stats
}

fn is_select_eligible_ty(module: &IrModule, ty: vk_spv_ir::TypeId) -> bool {
    matches!(
        module.ty(ty),
        IrType::Bool | IrType::Int { .. } | IrType::Float { .. } | IrType::Vec { .. }
    )
}

fn resolve_subst(subst: &FxHashMap<ValueId, ValueId>, mut v: ValueId) -> ValueId {
    let mut hops = 0u32;
    while let Some(&next) = subst.get(&v) {
        if next == v || hops > 64 {
            break;
        }
        v = next;
        hops += 1;
    }
    v
}

fn compute_reachable(module: &IrModule, fid: FuncId) -> Vec<bool> {
    let func = module.func(fid);
    let n = func.blocks.len();
    let mut vis = vec![false; n];
    if n == 0 {
        return vis;
    }
    let mut q = VecDeque::new();
    vis[0] = true;
    q.push_back(BlockId(0));
    while let Some(b) = q.pop_front() {
        if let Some(term) = &func.blocks[b.0 as usize].terminator {
            term.for_each_successor(|succ| {
                let si = succ.0 as usize;
                if si < n && !vis[si] {
                    vis[si] = true;
                    q.push_back(succ);
                }
            });
        }
    }
    vis
}

fn compute_preds(module: &IrModule, fid: FuncId, reachable: &[bool]) -> Vec<SmallVec<[BlockId; 4]>> {
    let func = module.func(fid);
    let n = func.blocks.len();
    let mut preds: Vec<SmallVec<[BlockId; 4]>> = vec![SmallVec::new(); n];
    for (bi, blk) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        let bid = BlockId(bi as u32);
        if let Some(term) = &blk.terminator {
            term.for_each_successor(|succ| {
                let si = succ.0 as usize;
                if si < n && !preds[si].contains(&bid) {
                    preds[si].push(bid);
                }
            });
        }
    }
    preds
}

fn compute_protected(
    module: &IrModule,
    fid: FuncId,
    reachable: &[bool],
) -> (Vec<bool>, Vec<bool>) {
    let func = module.func(fid);
    let n = func.blocks.len();
    let mut protected = vec![false; n];
    let mut is_loop_cont = vec![false; n];
    if n > 0 {
        protected[0] = true;
    }
    for (bi, blk) in func.blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        if let Some(m) = &blk.merge {
            match *m {
                MergeInfo::Selection { merge, .. } => {
                    if (merge.0 as usize) < n {
                        protected[merge.0 as usize] = true;
                    }
                }
                MergeInfo::Loop { merge, cont, .. } => {
                    if (merge.0 as usize) < n {
                        protected[merge.0 as usize] = true;
                    }
                    if (cont.0 as usize) < n {
                        protected[cont.0 as usize] = true;
                        is_loop_cont[cont.0 as usize] = true;
                    }
                }
            }
        }
    }
    (protected, is_loop_cont)
}

fn apply_subst(module: &mut IrModule, fid: FuncId, subst: &FxHashMap<ValueId, ValueId>) {
    if subst.is_empty() {
        return;
    }
    let mut flat: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &k in subst.keys() {
        let r = resolve_subst(subst, k);
        if r != k {
            flat.insert(k, r);
        }
    }
    if flat.is_empty() {
        return;
    }
    let func = module.func_mut(fid);
    for blk in &mut func.blocks {
        for &iid in &blk.insts {
            remap_op_operands(&mut func.insts[iid.0 as usize].op, &flat);
        }
        if let Some(term) = &mut blk.terminator {
            remap_terminator_operands(term, &flat);
        }
    }
}

/// Returns `true` iff every reachable block carrying `MergeInfo::Loop { cont, .. }` has a
/// reachable continue block `cont` from which the loop header `hdr` is still reachable (so the
/// structured loop retains a valid back-edge for SPIR-V validation).
fn all_reachable_loops_have_valid_backedge(module: &IrModule, fid: FuncId) -> bool {
    let reachable = compute_reachable(module, fid);
    let func = module.func(fid);
    let n = func.blocks.len();
    for (hi, blk) in func.blocks.iter().enumerate() {
        if !reachable[hi] {
            continue;
        }
        let Some(MergeInfo::Loop { cont, .. }) = blk.merge else {
            continue;
        };
        let ci = cont.0 as usize;
        if ci >= n || !reachable[ci] {
            return false;
        }
        // Verify `hdr` is reachable from `cont` along CFG edges.
        let hdr = BlockId(hi as u32);
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        vis[ci] = true;
        q.push_back(cont);
        let mut reaches_hdr = false;
        while let Some(b) = q.pop_front() {
            if let Some(term) = &func.blocks[b.0 as usize].terminator {
                let mut hit = false;
                term.for_each_successor(|succ| {
                    if succ == hdr {
                        hit = true;
                    } else {
                        let si = succ.0 as usize;
                        if si < n && !vis[si] {
                            vis[si] = true;
                            q.push_back(succ);
                        }
                    }
                });
                if hit {
                    reaches_hdr = true;
                    break;
                }
            }
        }
        if !reaches_hdr {
            return false;
        }
    }
    true
}

fn simplify_func(module: &mut IrModule, fid: FuncId) -> CfgSimplifyStats {
    let mut stats = CfgSimplifyStats::default();
    let initial_blocks = module.func(fid).blocks.len();
    if initial_blocks <= 1 {
        return stats;
    }

    let mut total_changed = false;

    for _iter in 0..6 {
        let mut iter_changed = false;

        // ------------------------------------------------------------------
        // Step 1: Constant / identical BranchConditional folding
        // ------------------------------------------------------------------
        {
            let reachable = compute_reachable(module, fid);
            let mut fold_actions: Vec<(usize, BlockId)> = Vec::new();
            for (bi, &is_r) in reachable.iter().enumerate() {
                if !is_r {
                    continue;
                }
                let blk = &module.func(fid).blocks[bi];
                if matches!(blk.merge, Some(MergeInfo::Loop { .. })) {
                    continue;
                }
                if let Some(Terminator::BranchConditional {
                    cond,
                    true_block,
                    false_block,
                }) = blk.terminator
                {
                    if true_block == false_block {
                        fold_actions.push((bi, true_block));
                    } else if let ValueDef::Const(ConstValue::Bool(b)) = module.value(cond).def {
                        fold_actions.push((bi, if b { true_block } else { false_block }));
                    }
                }
            }
            if !fold_actions.is_empty() {
                let has_any_loop = module
                    .func(fid)
                    .blocks
                    .iter()
                    .any(|b| matches!(b.merge, Some(MergeInfo::Loop { .. })));
                if !has_any_loop {
                    let func = module.func_mut(fid);
                    for (bi, target) in fold_actions {
                        func.blocks[bi].merge = None;
                        func.blocks[bi].terminator = Some(Terminator::Branch(target));
                    }
                    iter_changed = true;
                } else {
                    // Snapshot originals before applying batch fold; verify no reachable loop loses
                    // its continue block or back-edge. If batch breaks a loop, fall back to
                    // testing each candidate individually.
                    let saved: Vec<(usize, Option<MergeInfo>, Option<Terminator>, BlockId)> = {
                        let func = module.func(fid);
                        fold_actions
                            .into_iter()
                            .map(|(bi, target)| {
                                (
                                    bi,
                                    func.blocks[bi].merge,
                                    func.blocks[bi].terminator.clone(),
                                    target,
                                )
                            })
                            .collect()
                    };
                    {
                        let func = module.func_mut(fid);
                        for &(bi, _, _, target) in &saved {
                            func.blocks[bi].merge = None;
                            func.blocks[bi].terminator = Some(Terminator::Branch(target));
                        }
                    }
                    if all_reachable_loops_have_valid_backedge(module, fid) {
                        iter_changed = true;
                    } else {
                        // Revert batch and commit only individual folds that keep all loops valid.
                        {
                            let func = module.func_mut(fid);
                            for (bi, old_m, old_t, _) in &saved {
                                func.blocks[*bi].merge = *old_m;
                                func.blocks[*bi].terminator = old_t.clone();
                            }
                        }
                        for (bi, old_m, old_t, target) in saved {
                            {
                                let func = module.func_mut(fid);
                                func.blocks[bi].merge = None;
                                func.blocks[bi].terminator = Some(Terminator::Branch(target));
                            }
                            if all_reachable_loops_have_valid_backedge(module, fid) {
                                iter_changed = true;
                            } else {
                                let func = module.func_mut(fid);
                                func.blocks[bi].merge = old_m;
                                func.blocks[bi].terminator = old_t;
                            }
                        }
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Step 1b: Prune stale/unreachable OpPhi edges & trivial OpPhis
        // BEFORE block fusion so redirected predecessors never collide with
        // dead edges left behind by Step 1.
        // ------------------------------------------------------------------
        if prune_stale_and_trivial_phis(module, fid) {
            iter_changed = true;
        }

        // ------------------------------------------------------------------
        // Step 2: Collapse empty Selection diamonds
        // ------------------------------------------------------------------
        {
            let reachable = compute_reachable(module, fid);
            let preds = compute_preds(module, fid, &reachable);
            let (protected, _) = compute_protected(module, fid, &reachable);
            let n = reachable.len();

            enum EmptySelKind {
                OneArm {
                    arm: BlockId,
                    arm_is_true: bool,
                },
                TwoArm {
                    t_arm: BlockId,
                    f_arm: BlockId,
                },
            }

            let is_empty_fwd = |module: &IrModule, x: BlockId, h: BlockId, m: BlockId| -> bool {
                let xi = x.0 as usize;
                if x == h || x == m || xi >= n || !reachable[xi] || protected[xi] {
                    return false;
                }
                if preds[xi].len() != 1 || preds[xi][0] != h {
                    return false;
                }
                let xb = &module.func(fid).blocks[xi];
                xb.insts.is_empty()
                    && xb.merge.is_none()
                    && xb.terminator == Some(Terminator::Branch(m))
            };

            // Avoid mutating the same merge block twice in a single sweep.
            let mut touched_merge = vec![false; n];
            let mut candidates: Vec<(BlockId, BlockId, ValueId, EmptySelKind)> = Vec::new();

            for (bi, &is_r) in reachable.iter().enumerate() {
                if !is_r {
                    continue;
                }
                let h = BlockId(bi as u32);
                let blk = &module.func(fid).blocks[bi];
                let Some(MergeInfo::Selection { merge: m, .. }) = blk.merge else {
                    continue;
                };
                let mi = m.0 as usize;
                if mi >= n || touched_merge[mi] {
                    continue;
                }
                let Some(Terminator::BranchConditional {
                    cond,
                    true_block: t,
                    false_block: f,
                }) = blk.terminator
                else {
                    continue;
                };

                let kind = if f == m && is_empty_fwd(module, t, h, m) {
                    EmptySelKind::OneArm {
                        arm: t,
                        arm_is_true: true,
                    }
                } else if t == m && is_empty_fwd(module, f, h, m) {
                    EmptySelKind::OneArm {
                        arm: f,
                        arm_is_true: false,
                    }
                } else if t != f
                    && is_empty_fwd(module, t, h, m)
                    && is_empty_fwd(module, f, h, m)
                {
                    EmptySelKind::TwoArm { t_arm: t, f_arm: f }
                } else {
                    continue;
                };

                // Verify every OpPhi in `m` can be cleanly rewritten.
                let mut phis_ok = true;
                for &iid in &module.func(fid).blocks[mi].insts {
                    let inst = module.func(fid).inst(iid);
                    if let Op::Phi(inc) = &inst.op {
                        if inst.flags.contains(InstFlags::NON_UNIFORM) {
                            phis_ok = false;
                            break;
                        }
                        let Some(res) = inst.result else {
                            phis_ok = false;
                            break;
                        };
                        let pair = match &kind {
                            EmptySelKind::OneArm { arm, .. } => {
                                let va = inc.iter().find(|&&(_, p)| p == *arm).map(|&(v, _)| v);
                                let vh = inc.iter().find(|&&(_, p)| p == h).map(|&(v, _)| v);
                                match (va, vh) {
                                    (Some(a), Some(b)) => Some((a, b)),
                                    _ => None,
                                }
                            }
                            EmptySelKind::TwoArm { t_arm, f_arm } => {
                                let vt = inc.iter().find(|&&(_, p)| p == *t_arm).map(|&(v, _)| v);
                                let vf = inc.iter().find(|&&(_, p)| p == *f_arm).map(|&(v, _)| v);
                                match (vt, vf) {
                                    (Some(a), Some(b)) => Some((a, b)),
                                    _ => None,
                                }
                            }
                        };
                        if let Some((a, b)) = pair {
                            if a != b && !is_select_eligible_ty(module, module.value_ty(res)) {
                                phis_ok = false;
                                break;
                            }
                        } else {
                            // Unexpected phi incoming structure; leave untouched.
                            phis_ok = false;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if !phis_ok {
                    continue;
                }

                touched_merge[mi] = true;
                candidates.push((h, m, cond, kind));
            }

            if !candidates.is_empty() {
                for (h, m, cond, kind) in candidates {
                    let hi = h.0 as usize;
                    let mi = m.0 as usize;

                    // Collect phi rewrites needed in `m`.
                    let phi_iids: Vec<InstId> = module.func(fid).blocks[mi]
                        .insts
                        .iter()
                        .copied()
                        .take_while(|&iid| matches!(module.func(fid).inst(iid).op, Op::Phi(_)))
                        .collect();

                    for iid in phi_iids {
                        let phi_inst = module.func(fid).inst(iid);
                        let res = phi_inst.result.unwrap();
                        let phi_flags = phi_inst.flags;
                        let res_ty = module.value_ty(res);
                        let (true_val, false_val, drop_a, drop_b) = {
                            let Op::Phi(inc) = &module.func(fid).inst(iid).op else {
                                unreachable!()
                            };
                            match &kind {
                                EmptySelKind::OneArm { arm, arm_is_true } => {
                                    let va = inc.iter().find(|&&(_, p)| p == *arm).unwrap().0;
                                    let vh = inc.iter().find(|&&(_, p)| p == h).unwrap().0;
                                    if *arm_is_true {
                                        (va, vh, *arm, h)
                                    } else {
                                        (vh, va, *arm, h)
                                    }
                                }
                                EmptySelKind::TwoArm { t_arm, f_arm } => {
                                    let vt = inc.iter().find(|&&(_, p)| p == *t_arm).unwrap().0;
                                    let vf = inc.iter().find(|&&(_, p)| p == *f_arm).unwrap().0;
                                    (vt, vf, *t_arm, *f_arm)
                                }
                            }
                        };

                        let merged_val = if true_val == false_val {
                            true_val
                        } else {
                            // Emit OpSelect at end of `h`, preserving the replaced OpPhi's flags.
                            let sel_iid = InstId(module.func(fid).insts.len() as u32);
                            let sel_val = ValueId(module.values.len() as u32);
                            module.values.push(ValueInfo {
                                ty: res_ty,
                                def: ValueDef::Inst {
                                    func: fid,
                                    block: h,
                                    inst: sel_iid,
                                },
                                name: None,
                            });
                            let func = module.func_mut(fid);
                            func.insts.push(IrInst {
                                id: sel_iid,
                                result: Some(sel_val),
                                flags: phi_flags,
                                op: Op::Select {
                                    cond,
                                    true_val,
                                    false_val,
                                },
                            });
                            func.blocks[hi].insts.push(sel_iid);
                            sel_val
                        };

                        let Op::Phi(inc) = &mut module.func_mut(fid).insts[iid.0 as usize].op else {
                            unreachable!()
                        };
                        inc.retain(|(_, p)| *p != drop_a && *p != drop_b);
                        inc.push((merged_val, h));
                    }

                    let func = module.func_mut(fid);
                    func.blocks[hi].merge = None;
                    func.blocks[hi].terminator = Some(Terminator::Branch(m));
                    stats.collapsed_selections += 1;
                    iter_changed = true;
                }
            }
        }

        // ------------------------------------------------------------------
        // Step 3: Straight-line block fusion (A -> B)
        // ------------------------------------------------------------------
        {
            let reachable = compute_reachable(module, fid);
            let preds = compute_preds(module, fid, &reachable);
            let (protected, is_loop_cont) = compute_protected(module, fid, &reachable);
            let n = reachable.len();

            let mut consumed = vec![false; n];
            let mut fused_owner = vec![false; n];
            let mut redirect: Vec<Option<BlockId>> = vec![None; n];
            let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
            let mut any_fused = false;

            for ai in 0..n {
                if !reachable[ai] || consumed[ai] {
                    continue;
                }
                let a = BlockId(ai as u32);
                let (b, a_guard) = {
                    let ab = &module.func(fid).blocks[ai];
                    if ab.merge.is_some() {
                        continue;
                    }
                    let Some(Terminator::Branch(b)) = ab.terminator else {
                        continue;
                    };
                    (b, ab.is_lane_divergent_guard)
                };
                let bi = b.0 as usize;
                if b == a || bi >= n || !reachable[bi] || protected[bi] || consumed[bi] || fused_owner[bi] {
                    continue;
                }
                if preds[bi].len() != 1 || preds[bi][0] != a {
                    continue;
                }
                let bb_ok = {
                    let bb = &module.func(fid).blocks[bi];
                    bb.is_lane_divergent_guard == a_guard
                        && !matches!(bb.merge, Some(MergeInfo::Loop { .. }))
                        && !(is_loop_cont[ai] && bb.merge.is_some())
                };
                if !bb_ok {
                    continue;
                }

                // Move B's non-phi instructions into A; single-pred OpPhis in B collapse to their value.
                let b_insts = std::mem::take(&mut module.func_mut(fid).blocks[bi].insts);
                let b_merge = module.func_mut(fid).blocks[bi].merge.take();
                let b_term = module.func_mut(fid).blocks[bi].terminator.take();

                let mut moved: Vec<InstId> = Vec::with_capacity(b_insts.len());
                let mut dead_vals: Vec<ValueId> = Vec::new();
                for iid in b_insts {
                    let inst = module.func(fid).inst(iid);
                    if let Op::Phi(inc) = &inst.op {
                        if let Some(res) = inst.result {
                            if let Some(&(val, _)) = inc.iter().find(|&&(_, p)| p == a).or_else(|| inc.first()) {
                                subst.insert(res, val);
                            }
                            dead_vals.push(res);
                        }
                    } else {
                        moved.push(iid);
                    }
                }
                for dv in dead_vals {
                    module.values[dv.0 as usize].def = ValueDef::Undef;
                }

                {
                    let func = module.func_mut(fid);
                    func.blocks[ai].insts.extend(moved);
                    func.blocks[ai].merge = b_merge;
                    func.blocks[ai].terminator = b_term;
                }

                consumed[bi] = true;
                fused_owner[ai] = true;
                redirect[bi] = Some(a);
                stats.fused_blocks += 1;
                any_fused = true;
                iter_changed = true;
            }

            if any_fused {
                // Rewrite OpPhi incoming block references for any consumed block B -> A.
                let func = module.func_mut(fid);
                for blk in &func.blocks {
                    for &iid in &blk.insts {
                        if let Op::Phi(inc) = &mut func.insts[iid.0 as usize].op {
                            for (_, pred) in inc.iter_mut() {
                                if let Some(new_pred) = redirect.get(pred.0 as usize).copied().flatten() {
                                    *pred = new_pred;
                                }
                            }
                        } else {
                            break;
                        }
                    }
                }
                apply_subst(module, fid, &subst);
            }
        }

        // ------------------------------------------------------------------
        // Step 4: Prune unreachable/stale OpPhi edges & eliminate trivial OpPhis
        // ------------------------------------------------------------------
        if prune_stale_and_trivial_phis(module, fid) {
            iter_changed = true;
        }

        if iter_changed {
            total_changed = true;
        } else {
            break;
        }
    }

    if !total_changed {
        return stats;
    }

    // ----------------------------------------------------------------------
    // Final compaction: drop unreachable blocks, renumber BlockIds, and fix
    // all Terminator / MergeInfo / OpPhi / ValueDef::Inst block references.
    // ----------------------------------------------------------------------
    let reachable = compute_reachable(module, fid);
    let old_n = reachable.len();
    // Any block referenced by a reachable block's MergeInfo (e.g. an OpUnreachable merge block
    // when both arms returned) MUST stay alive as a valid SPIR-V merge target.
    let mut keep = reachable.clone();
    for (bi, blk) in module.func(fid).blocks.iter().enumerate() {
        if !reachable[bi] {
            continue;
        }
        if let Some(m) = &blk.merge {
            match *m {
                MergeInfo::Selection { merge, .. } => {
                    if (merge.0 as usize) < old_n {
                        keep[merge.0 as usize] = true;
                    }
                }
                MergeInfo::Loop { merge, cont, .. } => {
                    if (merge.0 as usize) < old_n {
                        keep[merge.0 as usize] = true;
                    }
                    if (cont.0 as usize) < old_n {
                        keep[cont.0 as usize] = true;
                    }
                }
            }
        }
    }

    let mut old_to_new: Vec<Option<BlockId>> = vec![None; old_n];
    let mut next_id = 0u32;
    for (bi, &is_k) in keep.iter().enumerate() {
        if is_k {
            old_to_new[bi] = Some(BlockId(next_id));
            next_id += 1;
        }
    }
    stats.removed_blocks = old_n - next_id as usize;

    let remap_blk = |b: BlockId| -> BlockId {
        old_to_new[b.0 as usize].expect("kept CFG edge cannot target dropped block")
    };

    let mut new_blocks = Vec::with_capacity(next_id as usize);
    let old_blocks = std::mem::take(&mut module.func_mut(fid).blocks);
    for (bi, mut blk) in old_blocks.into_iter().enumerate() {
        let Some(new_bid) = old_to_new[bi] else {
            continue;
        };
        blk.id = new_bid;
        if !reachable[bi] {
            // Kept solely as an unreachable MergeInfo target: normalize to empty OpUnreachable.
            blk.insts.clear();
            blk.merge = None;
            blk.terminator = Some(Terminator::Unreachable);
            new_blocks.push(blk);
            continue;
        }
        if let Some(m) = &mut blk.merge {
            match m {
                MergeInfo::Selection { merge, .. } => {
                    *merge = remap_blk(*merge);
                }
                MergeInfo::Loop { merge, cont, .. } => {
                    *merge = remap_blk(*merge);
                    *cont = remap_blk(*cont);
                }
            }
        }
        if let Some(term) = &mut blk.terminator {
            match term {
                Terminator::Branch(t) => *t = remap_blk(*t),
                Terminator::BranchConditional {
                    true_block,
                    false_block,
                    ..
                } => {
                    *true_block = remap_blk(*true_block);
                    *false_block = remap_blk(*false_block);
                }
                Terminator::Switch {
                    default, targets, ..
                } => {
                    *default = remap_blk(*default);
                    for (_, t) in targets.iter_mut() {
                        *t = remap_blk(*t);
                    }
                }
                Terminator::Return
                | Terminator::ReturnValue(_)
                | Terminator::Kill
                | Terminator::Unreachable => {}
            }
        }
        new_blocks.push(blk);
    }

    // Remap OpPhi incoming BlockIds and refresh ValueDef::Inst for all values in `fid`.
    // Clear every ValueDef::Inst belonging to `fid` first so even previously DCE'd instructions
    // cannot retain stale out-of-range BlockIds.
    for vinfo in &mut module.values {
        if matches!(vinfo.def, ValueDef::Inst { func, .. } if func == fid) {
            vinfo.def = ValueDef::Undef;
        }
    }
    let mut live_defs: Vec<(ValueId, BlockId, InstId)> = Vec::new();
    {
        let func = module.func_mut(fid);
        func.blocks = new_blocks;
        for blk in &func.blocks {
            let bid = blk.id;
            for &iid in &blk.insts {
                let inst = &mut func.insts[iid.0 as usize];
                if let Op::Phi(inc) = &mut inst.op {
                    for (_, p) in inc.iter_mut() {
                        *p = remap_blk(*p);
                    }
                }
                if let Some(res) = inst.result {
                    live_defs.push((res, bid, iid));
                }
            }
        }
    }
    for (res, bid, iid) in live_defs {
        module.values[res.0 as usize].def = ValueDef::Inst {
            func: fid,
            block: bid,
            inst: iid,
        };
    }

    stats
}

fn prune_stale_and_trivial_phis(module: &mut IrModule, fid: FuncId) -> bool {
    let reachable = compute_reachable(module, fid);
    let preds = compute_preds(module, fid, &reachable);
    let n = reachable.len();
    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_vals: Vec<ValueId> = Vec::new();
    let mut changed = false;

    let func = module.func_mut(fid);
    for bi in 0..n {
        if !reachable[bi] {
            continue;
        }
        let valid_preds = &preds[bi];
        let mut write = 0usize;
        for read in 0..func.blocks[bi].insts.len() {
            let iid = func.blocks[bi].insts[read];
            let mut remove_phi = false;
            let inst_mut = &mut func.insts[iid.0 as usize];
            let inst_res = inst_mut.result;
            if let Op::Phi(inc) = &mut inst_mut.op {
                let mut kept: SmallVec<[(ValueId, BlockId); 4]> = SmallVec::new();
                for &(v, p) in inc.iter() {
                    if valid_preds.contains(&p) && !kept.iter().any(|&(_, kp)| kp == p) {
                        kept.push((v, p));
                    }
                }
                if kept.len() != inc.len() {
                    changed = true;
                }
                *inc = kept;

                if let Some(res) = inst_res {
                    if inc.len() == 1 {
                        subst.insert(res, inc[0].0);
                        dead_vals.push(res);
                        remove_phi = true;
                        changed = true;
                    } else if !inc.is_empty() {
                        let mut unique: Option<ValueId> = None;
                        let mut all_same = true;
                        for &(v, _) in inc.iter() {
                            if v == res {
                                continue;
                            }
                            match unique {
                                None => unique = Some(v),
                                Some(u) if u == v => {}
                                Some(_) => {
                                    all_same = false;
                                    break;
                                }
                            }
                        }
                        if all_same
                            && let Some(u) = unique
                        {
                            subst.insert(res, u);
                            dead_vals.push(res);
                            remove_phi = true;
                            changed = true;
                        }
                    }
                }
            }
            if !remove_phi {
                func.blocks[bi].insts[write] = iid;
                write += 1;
            }
        }
        func.blocks[bi].insts.truncate(write);
    }
    for dv in dead_vals {
        module.values[dv.0 as usize].def = ValueDef::Undef;
    }
    apply_subst(module, fid, &subst);
    changed
}

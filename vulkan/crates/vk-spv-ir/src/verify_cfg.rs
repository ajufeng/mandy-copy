//! Dominator tree (Cooper-Harvey-Kennedy + O(1) Euler-tour `tin`/`tout` intervals),
//! Tarjan CFG reducibility & structured merge verification, SSA dominance, Phi incoming checks,
//! and uniform control-flow contract verification for `vk-spv-ir`.

use rustc_hash::{FxHashMap, FxHashSet};

use crate::caps::WaveLoweringMode;
use crate::ir::{IrFunction, IrModule, MergeInfo, Op, Terminator, ValueDef};
use crate::types::{BlockId, FuncId, InstId, TypeId, ValueId};
use crate::verify::VerifyError;

/// Dominator tree over reachable basic blocks (Cooper-Harvey-Kennedy) with O(1) Euler-tour
/// `tin`/`tout` dominance intervals.
pub(crate) struct DomInfo {
    rpo_index: Vec<Option<usize>>,
    pub(crate) rpo: Vec<BlockId>,
    pub(crate) preds: Vec<Vec<BlockId>>,
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomInfo {
    pub(crate) fn compute(func: &IrFunction) -> Self {
        let n = func.blocks.len();
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);

        let mut stack: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();
        visited[0] = true;
        let mut succs0 = Vec::new();
        if let Some(term) = &func.blocks[0].terminator {
            term.for_each_successor(|s| {
                if s.index() < n {
                    succs0.push(s);
                }
            });
        }
        stack.push((BlockId(0), 0, succs0));

        while let Some((b, idx, succs)) = stack.last_mut() {
            if *idx < succs.len() {
                let next = succs[*idx];
                *idx += 1;
                if !visited[next.index()] {
                    visited[next.index()] = true;
                    let mut next_succs = Vec::new();
                    if let Some(term) = &func.blocks[next.index()].terminator {
                        term.for_each_successor(|s| {
                            if s.index() < n {
                                next_succs.push(s);
                            }
                        });
                    }
                    stack.push((next, 0, next_succs));
                }
            } else {
                let finished = *b;
                stack.pop();
                postorder.push(finished);
            }
        }

        postorder.reverse();
        let rpo = postorder;
        let mut rpo_index = vec![None; n];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b.index()] = Some(i);
        }

        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            if let Some(term) = &func.blocks[b.index()].terminator {
                term.for_each_successor(|s| {
                    if s.index() < n && rpo_index[s.index()].is_some() {
                        let list = &mut preds[s.index()];
                        if !list.contains(&b) {
                            list.push(b);
                        }
                    }
                });
            }
        }

        let rpo_len = rpo.len();
        let mut idom = vec![usize::MAX; rpo_len];
        if rpo_len > 0 {
            idom[0] = 0;
        }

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
            for i in 1..rpo_len {
                let b = rpo[i];
                let mut new_idom = usize::MAX;
                for &p in &preds[b.index()] {
                    let Some(p_rpo) = rpo_index[p.index()] else {
                        continue;
                    };
                    if idom[p_rpo] == usize::MAX {
                        continue;
                    }
                    new_idom = if new_idom == usize::MAX {
                        p_rpo
                    } else {
                        intersect(p_rpo, new_idom, &idom)
                    };
                }
                if new_idom != usize::MAX && idom[i] != new_idom {
                    idom[i] = new_idom;
                    changed = true;
                }
            }
        }

        // Build O(1) Euler-tour `tin`/`tout` intervals over the dominator tree (iterative DFS).
        let mut children = vec![Vec::<usize>::new(); rpo_len];
        for (i, &p) in idom.iter().enumerate().skip(1) {
            if p < rpo_len && p != i {
                children[p].push(i);
            }
        }
        let mut tin = vec![0u32; rpo_len];
        let mut tout = vec![0u32; rpo_len];
        if rpo_len > 0 {
            let mut timer = 0u32;
            let mut euler_stack: Vec<(usize, bool)> = Vec::with_capacity(rpo_len * 2);
            euler_stack.push((0, false));
            while let Some((u, exiting)) = euler_stack.pop() {
                if exiting {
                    tout[u] = timer;
                } else {
                    timer += 1;
                    tin[u] = timer;
                    euler_stack.push((u, true));
                    for &c in children[u].iter().rev() {
                        euler_stack.push((c, false));
                    }
                }
            }
        }

        Self {
            rpo_index,
            rpo,
            preds,
            tin,
            tout,
        }
    }

    #[inline]
    pub(crate) fn is_reachable(&self, b: BlockId) -> bool {
        self.rpo_index.get(b.index()).copied().flatten().is_some()
    }

    #[inline]
    pub(crate) fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (Some(a_rpo), Some(b_rpo)) = (
            self.rpo_index.get(a.index()).copied().flatten(),
            self.rpo_index.get(b.index()).copied().flatten(),
        ) else {
            return false;
        };
        self.tin[a_rpo] <= self.tin[b_rpo] && self.tout[b_rpo] <= self.tout[a_rpo]
    }
}

/// Computes Tarjan SCCs over reachable blocks and rejects irreducible CFGs, unmarked back-edges,
/// and invalid `SelectionMerge` / `LoopMerge` targets.
pub(crate) fn verify_reducibility_and_merges(
    func: &IrFunction,
    dom: &DomInfo,
) -> Result<(), VerifyError> {
    let block_count = func.blocks.len();

    // 1. Iterative Tarjan SCC over reachable blocks to detect irreducible multi-entry loops.
    let mut index_counter = 0u32;
    let mut disc = vec![u32::MAX; block_count];
    let mut low = vec![u32::MAX; block_count];
    let mut on_stack = vec![false; block_count];
    let mut tarjan_stack: Vec<BlockId> = Vec::new();
    let mut sccs: Vec<Vec<BlockId>> = Vec::new();

    for &start in &dom.rpo {
        if disc[start.index()] != u32::MAX {
            continue;
        }
        let mut dfs: Vec<(BlockId, usize, Vec<BlockId>)> = Vec::new();
        let push_node = |b: BlockId,
                         disc: &mut [u32],
                         low: &mut [u32],
                         on_stack: &mut [bool],
                         tarjan_stack: &mut Vec<BlockId>,
                         index_counter: &mut u32,
                         dfs: &mut Vec<(BlockId, usize, Vec<BlockId>)>| {
            disc[b.index()] = *index_counter;
            low[b.index()] = *index_counter;
            *index_counter += 1;
            on_stack[b.index()] = true;
            tarjan_stack.push(b);
            let mut succs = Vec::new();
            if let Some(term) = &func.blocks[b.index()].terminator {
                term.for_each_successor(|s| {
                    if dom.is_reachable(s) {
                        succs.push(s);
                    }
                });
            }
            dfs.push((b, 0, succs));
        };

        push_node(
            start,
            &mut disc,
            &mut low,
            &mut on_stack,
            &mut tarjan_stack,
            &mut index_counter,
            &mut dfs,
        );

        while let Some((u, idx, succs)) = dfs.last_mut() {
            let u_val = *u;
            if *idx < succs.len() {
                let v = succs[*idx];
                *idx += 1;
                if disc[v.index()] == u32::MAX {
                    push_node(
                        v,
                        &mut disc,
                        &mut low,
                        &mut on_stack,
                        &mut tarjan_stack,
                        &mut index_counter,
                        &mut dfs,
                    );
                } else if on_stack[v.index()] {
                    low[u_val.index()] = low[u_val.index()].min(disc[v.index()]);
                }
            } else {
                dfs.pop();
                if let Some((parent, _, _)) = dfs.last() {
                    low[parent.index()] = low[parent.index()].min(low[u_val.index()]);
                }
                if low[u_val.index()] == disc[u_val.index()] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w.index()] = false;
                        comp.push(w);
                        if w == u_val {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    // Every non-trivial SCC must have a unique entry header that dominates all nodes in the SCC.
    for comp in &sccs {
        if comp.len() <= 1 {
            continue;
        }
        let in_comp: FxHashSet<BlockId> = comp.iter().copied().collect();
        let mut entries = Vec::new();
        for &b in comp {
            if dom.preds[b.index()].iter().any(|p| !in_comp.contains(p)) {
                entries.push(b);
            }
        }
        if entries.len() != 1 || !comp.iter().all(|&b| dom.dominates(entries[0], b)) {
            return Err(VerifyError::InvalidMerge {
                func: func.id,
                block: entries.first().copied().unwrap_or(comp[0]),
                detail: format!(
                    "irreducible CFG detected: SCC has {} external entries",
                    entries.len()
                ),
            });
        }
    }

    // 2. Validate SelectionMerge / LoopMerge structure, uniqueness, and continue-construct ordering.
    let mut claimed_merges: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    let mut claimed_conts: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &b_id in &dom.rpo {
        let block = func.block(b_id);
        let Some(merge) = block.merge else {
            continue;
        };
        match merge {
            MergeInfo::Selection {
                merge: merge_blk, ..
            } => {
                if merge_blk.index() >= block_count || merge_blk == b_id || merge_blk == BlockId(0)
                {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!("invalid selection merge block {:?}", merge_blk),
                    });
                }
                if !matches!(
                    block.terminator,
                    Some(Terminator::BranchConditional { .. } | Terminator::Switch { .. })
                ) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: "SelectionMerge requires BranchConditional or Switch terminator"
                            .to_string(),
                    });
                }
                if dom.is_reachable(merge_blk) && !dom.dominates(b_id, merge_blk) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "selection header {:?} does not dominate merge block {:?}",
                            b_id, merge_blk
                        ),
                    });
                }
                if let Some(prev_hdr) = claimed_merges.insert(merge_blk, b_id) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "merge block {:?} is already claimed by header {:?}",
                            merge_blk, prev_hdr
                        ),
                    });
                }
            }
            MergeInfo::Loop {
                merge: merge_blk,
                cont,
                ..
            } => {
                if merge_blk.index() >= block_count
                    || cont.index() >= block_count
                    || merge_blk == b_id
                    || merge_blk == BlockId(0)
                    || merge_blk == cont
                {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "invalid loop merge {:?} / continue {:?} for header {:?}",
                            merge_blk, cont, b_id
                        ),
                    });
                }
                if !matches!(
                    block.terminator,
                    Some(Terminator::Branch(_) | Terminator::BranchConditional { .. })
                ) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: "LoopMerge requires Branch or BranchConditional terminator"
                            .to_string(),
                    });
                }
                if dom.is_reachable(merge_blk) && !dom.dominates(b_id, merge_blk) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "loop header {:?} does not dominate merge block {:?}",
                            b_id, merge_blk
                        ),
                    });
                }
                if dom.is_reachable(cont) && !dom.dominates(b_id, cont) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "loop header {:?} does not dominate continue block {:?}",
                            b_id, cont
                        ),
                    });
                }
                if dom.is_reachable(merge_blk)
                    && dom.is_reachable(cont)
                    && dom.dominates(merge_blk, cont)
                {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "loop continue block {:?} cannot be dominated by merge block {:?}",
                            cont, merge_blk
                        ),
                    });
                }
                if let Some(prev_hdr) = claimed_merges.insert(merge_blk, b_id) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "merge block {:?} is already claimed by header {:?}",
                            merge_blk, prev_hdr
                        ),
                    });
                }
                if let Some(prev_hdr) = claimed_conts.insert(cont, b_id) {
                    return Err(VerifyError::InvalidMerge {
                        func: func.id,
                        block: b_id,
                        detail: format!(
                            "continue block {:?} is already claimed by loop header {:?}",
                            cont, prev_hdr
                        ),
                    });
                }
            }
        }
    }

    // No block may serve as both a merge block and a continue block.
    for (&cont, &loop_hdr) in &claimed_conts {
        if let Some(&merge_hdr) = claimed_merges.get(&cont) {
            return Err(VerifyError::InvalidMerge {
                func: func.id,
                block: loop_hdr,
                detail: format!(
                    "loop continue block {:?} cannot also be the merge block of {:?}",
                    cont, merge_hdr
                ),
            });
        }
    }

    // 3. Every back-edge `u -> h` (where `h` dominates `u`) MUST target a `LoopMerge` header and
    //    originate inside its continue construct (`dom.dominates(cont, u)`).
    for &u in &dom.rpo {
        if let Some(term) = &func.block(u).terminator {
            let mut err = None;
            term.for_each_successor(|v| {
                if err.is_none() && dom.dominates(v, u) {
                    match func.block(v).merge {
                        Some(MergeInfo::Loop { cont, .. }) => {
                            if !dom.dominates(cont, u) {
                                err = Some(VerifyError::InvalidMerge {
                                    func: func.id,
                                    block: u,
                                    detail: format!(
                                        "back-edge {:?} -> {:?} does not originate from continue construct {:?}",
                                        u, v, cont
                                    ),
                                });
                            }
                        }
                        _ => {
                            err = Some(VerifyError::InvalidMerge {
                                func: func.id,
                                block: u,
                                detail: format!(
                                    "back-edge {:?} -> {:?} targets block without OpLoopMerge",
                                    u, v
                                ),
                            });
                        }
                    }
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_phi_incoming(
    module: &IrModule,
    func: &IrFunction,
    dom: &DomInfo,
    inst_pos: &[(BlockId, usize)],
    block_id: BlockId,
    inst_id: InstId,
    res_ty: TypeId,
    incoming: &[(ValueId, BlockId)],
) -> Result<(), VerifyError> {
    let preds = &dom.preds[block_id.index()];
    let mut seen_preds = FxHashSet::default();
    for &(val, pred_blk) in incoming {
        if pred_blk.index() >= func.blocks.len() {
            return Err(VerifyError::InvalidPhiPredecessors {
                func: func.id,
                block: block_id,
                inst: inst_id,
                detail: format!("incoming block {:?} out of range", pred_blk),
            });
        }
        if !seen_preds.insert(pred_blk) {
            return Err(VerifyError::InvalidPhiPredecessors {
                func: func.id,
                block: block_id,
                inst: inst_id,
                detail: format!("duplicate incoming block {:?}", pred_blk),
            });
        }
        if !preds.contains(&pred_blk) {
            return Err(VerifyError::InvalidPhiPredecessors {
                func: func.id,
                block: block_id,
                inst: inst_id,
                detail: format!(
                    "incoming block {:?} is not a reachable predecessor of {:?}",
                    pred_blk, block_id
                ),
            });
        }
        check_value_dominates(module, func.id, dom, inst_pos, pred_blk, None, val)?;
        let val_ty = module.value_ty(val);
        if val_ty != res_ty {
            return Err(VerifyError::TypeMismatch {
                func: func.id,
                block: block_id,
                inst: Some(inst_id),
                detail: format!(
                    "OpPhi incoming value {:?} from {:?} has type {:?}, expected {:?}",
                    val, pred_blk, val_ty, res_ty
                ),
            });
        }
    }
    if seen_preds.len() != preds.len() {
        return Err(VerifyError::InvalidPhiPredecessors {
            func: func.id,
            block: block_id,
            inst: inst_id,
            detail: format!(
                "expected {} reachable predecessors, got {} incoming entries",
                preds.len(),
                seen_preds.len()
            ),
        });
    }
    Ok(())
}

pub(crate) fn check_value_dominates(
    module: &IrModule,
    func_id: FuncId,
    dom: &DomInfo,
    inst_pos: &[(BlockId, usize)],
    use_block: BlockId,
    use_inst: Option<(InstId, usize)>,
    val: ValueId,
) -> Result<(), VerifyError> {
    if val.index() >= module.values.len() {
        return Err(VerifyError::InvalidValueId {
            func: func_id,
            block: use_block,
            value: val,
        });
    }
    let use_inst_id = use_inst.map(|(id, _)| id);
    match module.values[val.index()].def {
        ValueDef::Const(_) | ValueDef::SpecConst { .. } | ValueDef::GlobalVar(_) | ValueDef::Undef => {
            Ok(())
        }
        ValueDef::FuncParam { func, .. } | ValueDef::LocalVar { func, .. } => {
            if func == func_id {
                Ok(())
            } else {
                Err(VerifyError::DominanceViolation {
                    func: func_id,
                    block: use_block,
                    inst: use_inst_id,
                    value: val,
                })
            }
        }
        ValueDef::Inst {
            func,
            block: def_block,
            inst: def_inst,
        } => {
            if func != func_id {
                return Err(VerifyError::DominanceViolation {
                    func: func_id,
                    block: use_block,
                    inst: use_inst_id,
                    value: val,
                });
            }
            if def_block == use_block {
                let (recorded_blk, def_pos) = inst_pos[def_inst.index()];
                if recorded_blk != def_block
                    || matches!(use_inst, Some((_, use_pos)) if def_pos >= use_pos)
                {
                    return Err(VerifyError::DominanceViolation {
                        func: func_id,
                        block: use_block,
                        inst: use_inst_id,
                        value: val,
                    });
                }
                Ok(())
            } else if dom.dominates(def_block, use_block) {
                Ok(())
            } else {
                Err(VerifyError::DominanceViolation {
                    func: func_id,
                    block: use_block,
                    inst: use_inst_id,
                    value: val,
                })
            }
        }
    }
}

pub(crate) fn verify_uniform_cf(
    module: &IrModule,
    func: FuncId,
    block: BlockId,
    is_lane_divergent_guard: bool,
    inst: InstId,
    op: &Op,
) -> Result<(), VerifyError> {
    if module.wave_lowering_mode == WaveLoweringMode::EmulatedXbuf && op.is_subgroup_op() {
        return Err(VerifyError::UniformCfViolation {
            func,
            block,
            inst,
            detail: "OpGroupNonUniform* is forbidden under WaveLoweringMode::EmulatedXbuf",
        });
    }
    if is_lane_divergent_guard {
        if op.is_control_barrier() {
            return Err(VerifyError::UniformCfViolation {
                func,
                block,
                inst,
                detail: "ControlBarrier is forbidden inside a lane-divergent guard block",
            });
        }
        if op.is_subgroup_op() {
            return Err(VerifyError::UniformCfViolation {
                func,
                block,
                inst,
                detail: "OpGroupNonUniform* is forbidden inside a lane-divergent guard block",
            });
        }
        if op.is_implicit_lod_op() {
            return Err(VerifyError::UniformCfViolation {
                func,
                block,
                inst,
                detail: "implicit-LOD image op is forbidden inside a lane-divergent guard block",
            });
        }
    }
    Ok(())
}

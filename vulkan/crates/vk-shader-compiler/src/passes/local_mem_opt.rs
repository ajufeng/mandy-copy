//! Stage 4 — `Function` LocalVar Load Forwarding, Global Liveness DSE, Pruned `mem2reg` SSA
//! Promotion, and Unused LocalVar Pruning (`local_mem_opt`).
//!
//! Operates strictly on non-escaping `StorageClass::Function` scalar/composite locals whose
//! `ValueId`s appear ONLY as direct `ptr` operands of non-volatile `Op::Load` and `Op::Store`
//! (never via `Op::AccessChain`, atomics, or `Op::FunctionCall`).
//!
//! 1. **Intra-block load forwarding & redundant/dead store elimination** (all trackable locals).
//! 2. **Global bitset backward liveness DSE** (eliminates cross-block dead stores such as unused
//!    `scc`, `vcc`, and temporary VGPR/SGPR writes).
//! 3. **Pruned dominator-tree SSA promotion (`mem2reg`)** with an explicit `OpPhi` word-count
//!    budget guard so structured CFGs promote ~100% of register locals to SSA while giant
//!    `OpSwitch` dispatch loops never suffer `OpPhi` explosion.
//! 4. **Unused `LocalVar` compaction** updating `VarId` indices and `ValueDef::LocalVar` entries.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, ConstValue, FuncId, InstFlags, InstId, IrFunction, IrInst, IrModule, IrType,
    MemoryAccess, Op, TypeId, ValueDef, ValueId, VarId,
};

use super::remap::{remap_op_operands, remap_terminator_operands};

/// Summary of work performed by `local_mem_opt`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LocalMemOptStats {
    pub removed_loads: usize,
    pub removed_stores: usize,
    pub promoted_vars: usize,
    pub pruned_local_vars: usize,
}

/// Runs load forwarding, liveness DSE, pruned `mem2reg`, and unused local-var pruning on every
/// function in `module`.
pub fn run_local_mem_opt(module: &mut IrModule) -> LocalMemOptStats {
    let mut stats = LocalMemOptStats::default();
    let num_funcs = module.functions.len();
    for fi in 0..num_funcs {
        let s = optimize_func_locals(module, FuncId(fi as u32));
        stats.removed_loads += s.removed_loads;
        stats.removed_stores += s.removed_stores;
        stats.promoted_vars += s.promoted_vars;
        stats.pruned_local_vars += s.pruned_local_vars;
    }
    stats
}

struct TrackedVar {
    pointee_ty: TypeId,
    initializer: Option<ValueId>,
}

struct FuncCfg {
    rpo: Vec<BlockId>,
    succs: Vec<SmallVec<[usize; 4]>>,
    preds: Vec<SmallVec<[usize; 4]>>,
}

impl FuncCfg {
    fn build(func: &IrFunction) -> Self {
        let n_all = func.blocks.len();
        if n_all == 0 {
            return Self {
                rpo: Vec::new(),
                succs: Vec::new(),
                preds: Vec::new(),
            };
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
            if let Some(term) = &func.block(bid).terminator {
                let mut s_list = SmallVec::<[BlockId; 4]>::new();
                term.for_each_successor(|s| s_list.push(s));
                for s in s_list {
                    if s.index() < n_all && !visited[s.index()] {
                        stack.push((s, false));
                    }
                }
            }
        }
        postorder.reverse();
        let rpo = postorder;
        let mut rpo_idx = vec![None; n_all];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_idx[b.index()] = Some(i);
        }
        let n = rpo.len();
        let mut succs = vec![SmallVec::<[usize; 4]>::new(); n];
        let mut preds = vec![SmallVec::<[usize; 4]>::new(); n];
        for (ri, &bid) in rpo.iter().enumerate() {
            if let Some(term) = &func.block(bid).terminator {
                term.for_each_successor(|s| {
                    if let Some(si) = rpo_idx.get(s.index()).copied().flatten() {
                        if !succs[ri].contains(&si) {
                            succs[ri].push(si);
                        }
                        if !preds[si].contains(&ri) {
                            preds[si].push(ri);
                        }
                    }
                });
            }
        }
        Self { rpo, succs, preds }
    }
}

fn find_trackable_locals(module: &IrModule, fid: FuncId) -> (Vec<TrackedVar>, FxHashMap<ValueId, usize>) {
    let func = module.func(fid);
    let n_locals = func.local_vars.len();
    if n_locals == 0 {
        return (Vec::new(), FxHashMap::default());
    }

    let mut eligible = vec![true; n_locals];
    let mut val_to_local: FxHashMap<ValueId, usize> = FxHashMap::default();
    for (i, lv) in func.local_vars.iter().enumerate() {
        val_to_local.insert(lv.value, i);
        // Strictly allowlist nullable scalar/vector value types (so `mem2reg` never emits
        // illegal `OpConstantNull` on `Pointer`, `Image`, `Sampler`, `SampledImage`, or
        // aggregate/array locals such as `vgpr_rel_arr` or pointer `bar_spill` locals).
        if !matches!(
            module.ty(lv.pointee_ty),
            IrType::Bool | IrType::Int { .. } | IrType::Float { .. } | IrType::Vec { .. }
        ) {
            eligible[i] = false;
        }
    }

    // Verify across ALL blocks that eligible locals are ONLY ever used as direct non-volatile
    // Load/Store ptrs (and never carry NON_UNIFORM).
    for blk in &func.blocks {
        for &iid in &blk.insts {
            let inst = func.inst(iid);
            match &inst.op {
                Op::Load { ptr, access } => {
                    if let Some(&li) = val_to_local.get(ptr)
                        && (*access != MemoryAccess::NONE
                            || inst.flags.contains(InstFlags::NON_UNIFORM))
                    {
                        eligible[li] = false;
                    }
                }
                Op::Store { ptr, value, access } => {
                    if let Some(&li) = val_to_local.get(value) {
                        eligible[li] = false;
                    }
                    if let Some(&li) = val_to_local.get(ptr)
                        && *access != MemoryAccess::NONE
                    {
                        eligible[li] = false;
                    }
                }
                Op::Phi(inc) => {
                    for &(v, _) in inc {
                        if let Some(&li) = val_to_local.get(&v) {
                            eligible[li] = false;
                        }
                    }
                }
                other => {
                    other.for_each_non_phi_operand(|v| {
                        if let Some(&li) = val_to_local.get(&v) {
                            eligible[li] = false;
                        }
                    });
                }
            }
        }
        if let Some(term) = &blk.terminator {
            term.for_each_operand(|v| {
                if let Some(&li) = val_to_local.get(&v) {
                    eligible[li] = false;
                }
            });
        }
    }

    let mut tracked = Vec::new();
    let mut val_to_slot: FxHashMap<ValueId, usize> = FxHashMap::default();
    for (i, lv) in func.local_vars.iter().enumerate() {
        if eligible[i] {
            let slot = tracked.len();
            val_to_slot.insert(lv.value, slot);
            tracked.push(TrackedVar {
                pointee_ty: lv.pointee_ty,
                initializer: lv.initializer,
            });
        }
    }
    (tracked, val_to_slot)
}

fn optimize_func_locals(module: &mut IrModule, fid: FuncId) -> LocalMemOptStats {
    let mut stats = LocalMemOptStats::default();
    if module.func(fid).blocks.is_empty() || module.func(fid).local_vars.is_empty() {
        return stats;
    }

    let (tracked, val_to_slot) = find_trackable_locals(module, fid);
    if tracked.is_empty() {
        stats.pruned_local_vars = prune_unused_local_vars(module, fid);
        return stats;
    }

    let cfg = FuncCfg::build(module.func(fid));
    let n_blks = cfg.rpo.len();
    let n_vars = tracked.len();

    // -----------------------------------------------------------------------
    // Phase A: Intra-block load forwarding + redundant & overwritten store DSE
    // -----------------------------------------------------------------------
    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut known: Vec<Option<ValueId>> = vec![None; n_vars];
    let mut overwritten: Vec<bool> = vec![false; n_vars];

    for &bid in &cfg.rpo {
        known.fill(None);
        let bi = bid.index();
        let old_insts = std::mem::take(&mut module.func_mut(fid).blocks[bi].insts);
        let mut fwd_kept: Vec<InstId> = Vec::with_capacity(old_insts.len());

        for iid in old_insts {
            remap_op_operands(&mut module.func_mut(fid).inst_mut(iid).op, &subst);
            let (op_kind, result) = {
                let inst = module.func(fid).inst(iid);
                let kind = match inst.op {
                    Op::Load { ptr, .. } => val_to_slot.get(&ptr).copied().map(|s| (true, s, ptr)),
                    Op::Store { ptr, value, .. } => {
                        val_to_slot.get(&ptr).copied().map(|s| (false, s, value))
                    }
                    _ => None,
                };
                (kind, inst.result)
            };

            match op_kind {
                Some((true, slot, _)) => {
                    let res = result.expect("OpLoad has result");
                    if let Some(cur) = known[slot] {
                        subst.insert(res, cur);
                        stats.removed_loads += 1;
                        continue;
                    }
                    known[slot] = Some(res);
                    fwd_kept.push(iid);
                }
                Some((false, slot, val)) => {
                    if known[slot] == Some(val) {
                        stats.removed_stores += 1;
                        continue;
                    }
                    known[slot] = Some(val);
                    fwd_kept.push(iid);
                }
                None => fwd_kept.push(iid),
            }
        }

        // Backward intra-block DSE: eliminate stores overwritten later in the same block.
        overwritten.fill(false);
        let mut bwd_kept = Vec::with_capacity(fwd_kept.len());
        for &iid in fwd_kept.iter().rev() {
            let inst = module.func(fid).inst(iid);
            match inst.op {
                Op::Store { ptr, .. } => {
                    if let Some(&slot) = val_to_slot.get(&ptr) {
                        if overwritten[slot] {
                            stats.removed_stores += 1;
                            continue;
                        }
                        overwritten[slot] = true;
                    }
                    bwd_kept.push(iid);
                }
                Op::Load { ptr, .. } => {
                    if let Some(&slot) = val_to_slot.get(&ptr) {
                        overwritten[slot] = false;
                    }
                    bwd_kept.push(iid);
                }
                _ => bwd_kept.push(iid),
            }
        }
        bwd_kept.reverse();

        let blk = &mut module.func_mut(fid).blocks[bi];
        blk.insts = bwd_kept;
        if let Some(term) = &mut blk.terminator {
            remap_terminator_operands(term, &subst);
        }
    }

    if !subst.is_empty() {
        remap_all_phis(module, fid, &cfg.rpo, &subst);
        subst.clear();
    }

    // -----------------------------------------------------------------------
    // Phase B: Global bitset backward liveness analysis & cross-block DSE
    // -----------------------------------------------------------------------
    let words = n_vars.div_ceil(64);
    let mut use_before_def = vec![0u64; n_blks * words];
    let mut def_in_blk = vec![0u64; n_blks * words];

    {
        let func = module.func(fid);
        for (ri, &bid) in cfg.rpo.iter().enumerate() {
            let base = ri * words;
            for &iid in &func.block(bid).insts {
                match func.inst(iid).op {
                    Op::Load { ptr, .. } => {
                        if let Some(&slot) = val_to_slot.get(&ptr) {
                            let w = slot >> 6;
                            let bit = 1u64 << (slot & 63);
                            if (def_in_blk[base + w] & bit) == 0 {
                                use_before_def[base + w] |= bit;
                            }
                        }
                    }
                    Op::Store { ptr, .. } => {
                        if let Some(&slot) = val_to_slot.get(&ptr) {
                            let w = slot >> 6;
                            let bit = 1u64 << (slot & 63);
                            def_in_blk[base + w] |= bit;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut live_in = use_before_def.clone();
    let mut live_out = vec![0u64; n_blks * words];
    let mut changed = true;
    while changed {
        changed = false;
        for ri in (0..n_blks).rev() {
            let base = ri * words;
            for w in 0..words {
                let mut out_w = 0u64;
                for &si in &cfg.succs[ri] {
                    out_w |= live_in[si * words + w];
                }
                live_out[base + w] = out_w;
                let new_in = use_before_def[base + w] | (out_w & !def_in_blk[base + w]);
                if new_in != live_in[base + w] {
                    live_in[base + w] = new_in;
                    changed = true;
                }
            }
        }
    }

    // Delete any store whose var is dead immediately after the store.
    let mut cur_live = vec![0u64; words];
    for (ri, &bid) in cfg.rpo.iter().enumerate() {
        let base = ri * words;
        cur_live.copy_from_slice(&live_out[base..base + words]);
        let bi = bid.index();
        let old_insts = std::mem::take(&mut module.func_mut(fid).blocks[bi].insts);
        let mut kept = Vec::with_capacity(old_insts.len());
        for &iid in old_insts.iter().rev() {
            let op_slot = match module.func(fid).inst(iid).op {
                Op::Store { ptr, .. } => val_to_slot.get(&ptr).copied().map(|s| (false, s)),
                Op::Load { ptr, .. } => val_to_slot.get(&ptr).copied().map(|s| (true, s)),
                _ => None,
            };
            match op_slot {
                Some((false, slot)) => {
                    let w = slot >> 6;
                    let bit = 1u64 << (slot & 63);
                    if (cur_live[w] & bit) == 0 {
                        stats.removed_stores += 1;
                        continue;
                    }
                    cur_live[w] &= !bit;
                    kept.push(iid);
                }
                Some((true, slot)) => {
                    let w = slot >> 6;
                    let bit = 1u64 << (slot & 63);
                    cur_live[w] |= bit;
                    kept.push(iid);
                }
                None => kept.push(iid),
            }
        }
        kept.reverse();
        module.func_mut(fid).blocks[bi].insts = kept;
    }

    // -----------------------------------------------------------------------
    // Phase C: Pruned dominator-tree SSA promotion (`mem2reg`) with Phi budget
    // -----------------------------------------------------------------------
    let mut load_counts = vec![0usize; n_vars];
    let mut store_counts = vec![0usize; n_vars];
    let mut def_blocks: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    {
        let func = module.func(fid);
        for (ri, &bid) in cfg.rpo.iter().enumerate() {
            let mut blk_has_store = false;
            for &iid in &func.block(bid).insts {
                match func.inst(iid).op {
                    Op::Load { ptr, .. } => {
                        if let Some(&slot) = val_to_slot.get(&ptr) {
                            load_counts[slot] += 1;
                        }
                    }
                    Op::Store { ptr, .. } => {
                        if let Some(&slot) = val_to_slot.get(&ptr) {
                            store_counts[slot] += 1;
                            if def_blocks[slot].last().copied() != Some(ri) {
                                def_blocks[slot].push(ri);
                            }
                            blk_has_store = true;
                        }
                    }
                    _ => {}
                }
            }
            let _ = blk_has_store;
        }
    }

    // Recompute live_in accurately for vars that still have loads (note: removing dead stores
    // only clears def_in_blk bits for dead stores, which never adds new uses; live_in is an
    // exact or slightly conservative superset — totally sound for pruned Phi placement!).
    let idom = compute_idom(&cfg);
    let dom_children = build_dom_children(&idom);
    let df = compute_dominance_frontiers(&cfg, &idom);

    // Choose which vars to promote based on pruned IDF Phi word budget.
    let mut promoted = vec![false; n_vars];
    let mut phi_blocks_per_var: Vec<Vec<usize>> = vec![Vec::new(); n_vars];
    let mut has_phi_mark = vec![u32::MAX; n_blks];
    let mut worklist_mark = vec![u32::MAX; n_blks];
    let mut wl: Vec<usize> = Vec::new();

    for slot in 0..n_vars {
        if load_counts[slot] == 0 && store_counts[slot] == 0 {
            continue;
        }
        let stamp = slot as u32;
        wl.clear();
        for &db in &def_blocks[slot] {
            worklist_mark[db] = stamp;
            wl.push(db);
        }
        let w = slot >> 6;
        let bit = 1u64 << (slot & 63);
        let mut phi_blks: Vec<usize> = Vec::new();
        let mut max_phi_preds = 0usize;
        let mut phi_words = 0usize;

        while let Some(b) = wl.pop() {
            for &y in &df[b] {
                if has_phi_mark[y] != stamp && (live_in[y * words + w] & bit) != 0 {
                    has_phi_mark[y] = stamp;
                    phi_blks.push(y);
                    let np = cfg.preds[y].len();
                    max_phi_preds = max_phi_preds.max(np);
                    phi_words += 3 + 2 * np;
                    if worklist_mark[y] != stamp {
                        worklist_mark[y] = stamp;
                        wl.push(y);
                    }
                }
            }
        }

        let ls_words = load_counts[slot] * 4 + store_counts[slot] * 3 + 4;
        // Promote unconditionally when 0 Phis are needed, or when Phis stay compact (small
        // local switches up to 16 preds promote cleanly without blowing up backend Phi lowering,
        // while larger dispatch switches stay as compact Function vars).
        let should_promote = phi_blks.is_empty()
            || (max_phi_preds <= 16 && phi_words <= ls_words.saturating_mul(2).saturating_add(32));
        if should_promote {
            promoted[slot] = true;
            phi_blocks_per_var[slot] = phi_blks;
            stats.promoted_vars += 1;
        }
    }

    if stats.promoted_vars > 0 {
        // Allocate OpPhi instructions (empty incoming lists, filled during dominator rename).
        let mut block_phis: Vec<Vec<(usize /*slot*/, InstId, ValueId)>> = vec![Vec::new(); n_blks];
        for (slot, phi_blks) in phi_blocks_per_var.iter().enumerate() {
            if !promoted[slot] {
                continue;
            }
            let ty = tracked[slot].pointee_ty;
            for &ri in phi_blks {
                let bid = cfg.rpo[ri];
                let (iid, vid) = append_detached_val(
                    module,
                    fid,
                    bid,
                    ty,
                    InstFlags::NONE,
                    Op::Phi(SmallVec::new()),
                );
                block_phis[ri].push((slot, iid, vid));
            }
        }

        // Initialize per-var SSA definition stacks with initializer or safe zero constant.
        let mut stacks: Vec<Vec<ValueId>> = Vec::with_capacity(n_vars);
        for (slot, tv) in tracked.iter().enumerate() {
            if promoted[slot] {
                let init_v = tv
                    .initializer
                    .unwrap_or_else(|| zero_const_for_type(module, tv.pointee_ty));
                stacks.push(vec![init_v]);
            } else {
                stacks.push(Vec::new());
            }
        }

        // Iterative dominator-tree rename (zero recursion, handles arbitrarily deep CFGs!).
        type RenameFrame = (usize, bool, Vec<(usize, usize)>);
        let mut rename_subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dfs_stack: Vec<RenameFrame> = Vec::with_capacity(n_blks);
        dfs_stack.push((0, false, Vec::new()));

        while let Some((ri, exiting, saved)) = dfs_stack.pop() {
            if exiting {
                for (slot, prev_len) in saved {
                    stacks[slot].truncate(prev_len);
                }
                continue;
            }

            let mut touched: Vec<(usize, usize)> = Vec::new();
            let mut push_def = |slot: usize, val: ValueId, stacks: &mut [Vec<ValueId>]| {
                let prev = stacks[slot].len();
                touched.push((slot, prev));
                stacks[slot].push(val);
            };

            // 1. Push Phi results defined at entry of block `ri`.
            for &(slot, _, phi_val) in &block_phis[ri] {
                push_def(slot, phi_val, &mut stacks);
            }

            // 2. Rewrite instructions in block `ri`, dropping promoted Loads/Stores.
            let bid = cfg.rpo[ri];
            let bi = bid.index();
            let old_insts = std::mem::take(&mut module.func_mut(fid).blocks[bi].insts);
            let mut kept = Vec::with_capacity(old_insts.len() + block_phis[ri].len());

            // Keep pre-existing OpPhis at the top of the block, then insert our new OpPhis.
            let existing_phi_count = old_insts
                .iter()
                .take_while(|&&id| matches!(module.func(fid).inst(id).op, Op::Phi(_)))
                .count();
            for &iid in &old_insts[..existing_phi_count] {
                kept.push(iid);
            }
            for &(_, phi_iid, _) in &block_phis[ri] {
                kept.push(phi_iid);
            }

            for &iid in &old_insts[existing_phi_count..] {
                remap_op_operands(&mut module.func_mut(fid).inst_mut(iid).op, &rename_subst);
                let (op_kind, result) = {
                    let inst = module.func(fid).inst(iid);
                    let kind = match inst.op {
                        Op::Load { ptr, .. } => val_to_slot
                            .get(&ptr)
                            .copied()
                            .filter(|&s| promoted[s])
                            .map(|s| (true, s, ptr)),
                        Op::Store { ptr, value, .. } => val_to_slot
                            .get(&ptr)
                            .copied()
                            .filter(|&s| promoted[s])
                            .map(|s| (false, s, value)),
                        _ => None,
                    };
                    (kind, inst.result)
                };

                match op_kind {
                    Some((true, slot, _)) => {
                        let res = result.expect("OpLoad has result");
                        let cur = *stacks[slot].last().expect("SSA stack non-empty");
                        rename_subst.insert(res, cur);
                        stats.removed_loads += 1;
                    }
                    Some((false, slot, val)) => {
                        push_def(slot, val, &mut stacks);
                        stats.removed_stores += 1;
                    }
                    None => kept.push(iid),
                }
            }

            let blk = &mut module.func_mut(fid).blocks[bi];
            blk.insts = kept;
            if let Some(term) = &mut blk.terminator {
                remap_terminator_operands(term, &rename_subst);
            }

            // 3. Populate placed OpPhis in every unique CFG successor of `ri`.
            for &si in &cfg.succs[ri] {
                for &(slot, phi_iid, _) in &block_phis[si] {
                    let cur = *stacks[slot].last().expect("SSA stack non-empty");
                    if let Op::Phi(ref mut inc) = module.func_mut(fid).inst_mut(phi_iid).op {
                        inc.push((cur, bid));
                    }
                }
            }

            // 4. Schedule exit restore and push dominator children in reverse order.
            dfs_stack.push((ri, true, touched));
            for &child in dom_children[ri].iter().rev() {
                dfs_stack.push((child, false, Vec::new()));
            }
        }

        // Sweep all OpPhis (including pre-existing ones from lowered selections) to apply
        // any transitive remappings from back-edges.
        if !rename_subst.is_empty() {
            remap_all_phis(module, fid, &cfg.rpo, &rename_subst);
        }
    }

    // -----------------------------------------------------------------------
    // Phase D: Prune unused LocalVars (updating VarId + ValueDef::LocalVar)
    // -----------------------------------------------------------------------
    stats.pruned_local_vars = prune_unused_local_vars(module, fid);
    stats
}

fn remap_all_phis(
    module: &mut IrModule,
    fid: FuncId,
    rpo: &[BlockId],
    subst: &FxHashMap<ValueId, ValueId>,
) {
    for &bid in rpo {
        let bi = bid.index();
        let insts = module.func(fid).blocks[bi].insts.clone();
        for iid in insts {
            if let Op::Phi(ref mut inc) = module.func_mut(fid).inst_mut(iid).op {
                for (v, _) in inc.iter_mut() {
                    let mut cur = *v;
                    while let Some(&next) = subst.get(&cur) {
                        if next == cur {
                            break;
                        }
                        cur = next;
                    }
                    *v = cur;
                }
            }
        }
    }
}

fn prune_unused_local_vars(module: &mut IrModule, fid: FuncId) -> usize {
    let n_locals = module.func(fid).local_vars.len();
    if n_locals == 0 {
        return 0;
    }

    let mut used_vals: FxHashSet<ValueId> = FxHashSet::default();
    {
        let func = module.func(fid);
        for blk in &func.blocks {
            for &iid in &blk.insts {
                match &func.inst(iid).op {
                    Op::Phi(inc) => {
                        for &(v, _) in inc {
                            used_vals.insert(v);
                        }
                    }
                    other => other.for_each_non_phi_operand(|v| {
                        used_vals.insert(v);
                    }),
                }
            }
            if let Some(term) = &blk.terminator {
                term.for_each_operand(|v| {
                    used_vals.insert(v);
                });
            }
        }
    }

    let old_vars = std::mem::take(&mut module.func_mut(fid).local_vars);
    let mut kept = Vec::with_capacity(old_vars.len());
    let mut removed = 0usize;
    for mut lv in old_vars {
        if used_vals.contains(&lv.value) {
            let new_id = VarId(kept.len() as u32);
            lv.id = new_id;
            module.values[lv.value.index()].def = ValueDef::LocalVar {
                func: fid,
                var: new_id,
            };
            kept.push(lv);
        } else {
            module.values[lv.value.index()].def = ValueDef::Undef;
            removed += 1;
        }
    }
    module.func_mut(fid).local_vars = kept;
    removed
}

fn zero_const_for_type(module: &mut IrModule, ty: TypeId) -> ValueId {
    match module.ty(ty).clone() {
        IrType::Bool => module.intern_const(ty, ConstValue::Bool(false)),
        IrType::Int { .. } => module.intern_const(ty, ConstValue::Int(0)),
        IrType::Float { .. } => module.intern_const(ty, ConstValue::Float(0)),
        _ => module.intern_const(ty, ConstValue::Null),
    }
}

fn append_detached_val(
    module: &mut IrModule,
    func: FuncId,
    block: BlockId,
    result_ty: TypeId,
    flags: InstFlags,
    op: Op,
) -> (InstId, ValueId) {
    let iid = InstId(module.functions[func.index()].insts.len() as u32);
    let vid = ValueId(module.values.len() as u32);
    module.values.push(vk_spv_ir::ValueInfo {
        ty: result_ty,
        def: ValueDef::Inst {
            func,
            block,
            inst: iid,
        },
        name: None,
    });
    module.functions[func.index()].insts.push(IrInst {
        id: iid,
        result: Some(vid),
        flags,
        op,
    });
    (iid, vid)
}

fn compute_idom(cfg: &FuncCfg) -> Vec<usize> {
    let n = cfg.rpo.len();
    let mut idom = vec![usize::MAX; n];
    if n == 0 {
        return idom;
    }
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
            for &p in &cfg.preds[i] {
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
    idom
}

fn build_dom_children(idom: &[usize]) -> Vec<Vec<usize>> {
    let n = idom.len();
    let mut children = vec![Vec::new(); n];
    for (i, &p) in idom.iter().enumerate().skip(1) {
        if p < n && p != i {
            children[p].push(i);
        }
    }
    children
}

fn compute_dominance_frontiers(cfg: &FuncCfg, idom: &[usize]) -> Vec<SmallVec<[usize; 4]>> {
    let n = cfg.rpo.len();
    let mut df = vec![SmallVec::<[usize; 4]>::new(); n];
    for b in 0..n {
        if cfg.preds[b].len() < 2 {
            continue;
        }
        let idom_b = idom[b];
        for &p in &cfg.preds[b] {
            let mut runner = p;
            while runner != idom_b && runner != usize::MAX {
                if !df[runner].contains(&b) {
                    df[runner].push(b);
                }
                let next = idom[runner];
                if next == runner {
                    break;
                }
                runner = next;
            }
        }
    }
    df
}

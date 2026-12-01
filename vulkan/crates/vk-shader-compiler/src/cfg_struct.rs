//! Dominator tree, Tarjan SCC reducibility, post-dominator, and SESE region structurizer.

use rustc_hash::{FxHashMap, FxHashSet};
use crate::cfg::{CfgBlock, CfgTerm, RegionNode};

pub(crate) fn compute_rpo(blocks: &[CfgBlock]) -> Vec<usize> {
    let n = blocks.len();
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;

    while let Some((b, idx)) = stack.last_mut() {
        let cur = *b;
        if *idx < blocks[cur].succs.len() {
            let next = blocks[cur].succs[*idx];
            *idx += 1;
            if !visited[next] {
                visited[next] = true;
                stack.push((next, 0));
            }
        } else {
            stack.pop();
            postorder.push(cur);
        }
    }
    postorder.reverse();
    postorder
}

pub(crate) fn compute_idom(blocks: &[CfgBlock], rpo: &[usize], rpo_pos: &[usize]) -> Vec<usize> {
    let n = blocks.len();
    let rpo_len = rpo.len();
    let mut idom_rpo = vec![usize::MAX; rpo_len];
    if rpo_len > 0 {
        idom_rpo[0] = 0;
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
            for &p in &blocks[b].preds {
                let p_rpo = rpo_pos[p];
                if p_rpo == usize::MAX || idom_rpo[p_rpo] == usize::MAX {
                    continue;
                }
                new_idom = if new_idom == usize::MAX {
                    p_rpo
                } else {
                    intersect(p_rpo, new_idom, &idom_rpo)
                };
            }
            if new_idom != usize::MAX && idom_rpo[i] != new_idom {
                idom_rpo[i] = new_idom;
                changed = true;
            }
        }
    }

    let mut idom = vec![usize::MAX; n];
    for (i, &b) in rpo.iter().enumerate() {
        if idom_rpo[i] != usize::MAX {
            idom[b] = rpo[idom_rpo[i]];
        }
    }
    idom
}

/// O(1) Euler-tour `tin`/`tout` intervals over the CFG dominator tree.
#[derive(Clone, Debug)]
pub(crate) struct DomEuler {
    tin: Vec<u32>,
    tout: Vec<u32>,
}

impl DomEuler {
    pub(crate) fn build(idom: &[usize]) -> Self {
        let n = idom.len();
        let mut children = vec![Vec::<usize>::new(); n];
        for (b, &p) in idom.iter().enumerate() {
            if b != 0 && p < n && p != b {
                children[p].push(b);
            }
        }
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        if n > 0 && idom[0] != usize::MAX {
            let mut timer = 0u32;
            let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n * 2);
            stack.push((0, false));
            while let Some((u, exiting)) = stack.pop() {
                if exiting {
                    tout[u] = timer;
                } else {
                    timer += 1;
                    tin[u] = timer;
                    stack.push((u, true));
                    for &c in children[u].iter().rev() {
                        stack.push((c, false));
                    }
                }
            }
        }
        Self { tin, tout }
    }

    #[inline]
    pub(crate) fn dominates(&self, a: usize, b: usize) -> bool {
        if a >= self.tin.len() || b >= self.tin.len() {
            return false;
        }
        let ta = self.tin[a];
        let tb = self.tin[b];
        ta != 0 && tb != 0 && ta <= tb && self.tout[b] <= self.tout[a]
    }
}

pub(crate) fn analyze_sccs_and_loops(
    blocks: &[CfgBlock],
    rpo: &[usize],
    rpo_pos: &[usize],
    dom: &DomEuler,
) -> (bool, FxHashSet<usize>) {
    let n = blocks.len();
    let mut index_counter = 0u32;
    let mut disc = vec![u32::MAX; n];
    let mut low = vec![u32::MAX; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for &start in rpo {
        if disc[start] != u32::MAX {
            continue;
        }
        let mut dfs: Vec<(usize, usize)> = Vec::new();
        disc[start] = index_counter;
        low[start] = index_counter;
        index_counter += 1;
        on_stack[start] = true;
        tarjan_stack.push(start);
        dfs.push((start, 0));

        while let Some((u, idx)) = dfs.last_mut() {
            let u_val = *u;
            if *idx < blocks[u_val].succs.len() {
                let v = blocks[u_val].succs[*idx];
                *idx += 1;
                if rpo_pos[v] == usize::MAX {
                    continue;
                }
                if disc[v] == u32::MAX {
                    disc[v] = index_counter;
                    low[v] = index_counter;
                    index_counter += 1;
                    on_stack[v] = true;
                    tarjan_stack.push(v);
                    dfs.push((v, 0));
                } else if on_stack[v] {
                    low[u_val] = low[u_val].min(disc[v]);
                }
            } else {
                dfs.pop();
                if let Some((parent, _)) = dfs.last() {
                    low[*parent] = low[*parent].min(low[u_val]);
                }
                if low[u_val] == disc[u_val] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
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

    let mut is_reducible = true;
    let mut loop_headers = FxHashSet::default();

    for comp in &sccs {
        if comp.len() == 1 {
            let b = comp[0];
            if blocks[b].succs.contains(&b) {
                loop_headers.insert(b);
            }
            continue;
        }
        let in_comp: FxHashSet<usize> = comp.iter().copied().collect();
        let mut entries = Vec::new();
        for &b in comp {
            if b == 0 || blocks[b].preds.iter().any(|p| !in_comp.contains(p)) {
                entries.push(b);
            }
        }
        if entries.len() != 1
            || !comp
                .iter()
                .all(|&b| dom.dominates(entries[0], b))
        {
            is_reducible = false;
        } else {
            loop_headers.insert(entries[0]);
        }
    }

    // Also record any direct back-edge target as a loop header.
    for &u in rpo {
        for &v in &blocks[u].succs {
            if dom.dominates(v, u) {
                loop_headers.insert(v);
            }
        }
    }

    (is_reducible, loop_headers)
}

pub(crate) fn compute_ipdom(blocks: &[CfgBlock], rpo: &[usize]) -> Vec<Option<usize>> {
    let n = blocks.len();
    let virtual_exit = n;
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); n + 1];

    for &b in rpo {
        if blocks[b].succs.is_empty() {
            rev_succs[virtual_exit].push(b);
            rev_preds[b].push(virtual_exit);
        } else {
            for &s in &blocks[b].succs {
                rev_succs[s].push(b);
                rev_preds[b].push(s);
            }
        }
    }

    // RPO on reversed CFG from virtual_exit.
    let mut visited = vec![false; n + 1];
    let mut postorder = Vec::with_capacity(n + 1);
    let mut stack = vec![(virtual_exit, 0usize)];
    visited[virtual_exit] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let cur = *u;
        if *idx < rev_succs[cur].len() {
            let next = rev_succs[cur][*idx];
            *idx += 1;
            if !visited[next] {
                visited[next] = true;
                stack.push((next, 0));
            }
        } else {
            stack.pop();
            postorder.push(cur);
        }
    }
    postorder.reverse();

    let mut pos = vec![usize::MAX; n + 1];
    for (i, &u) in postorder.iter().enumerate() {
        pos[u] = i;
    }

    let rlen = postorder.len();
    let mut idom_r = vec![usize::MAX; rlen];
    if rlen > 0 {
        idom_r[0] = 0;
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
        for i in 1..rlen {
            let u = postorder[i];
            let mut new_idom = usize::MAX;
            for &p in &rev_preds[u] {
                let pr = pos[p];
                if pr == usize::MAX || idom_r[pr] == usize::MAX {
                    continue;
                }
                new_idom = if new_idom == usize::MAX {
                    pr
                } else {
                    intersect(pr, new_idom, &idom_r)
                };
            }
            if new_idom != usize::MAX && idom_r[i] != new_idom {
                idom_r[i] = new_idom;
                changed = true;
            }
        }
    }

    let mut ipdom = vec![None; n];
    for (i, &u) in postorder.iter().enumerate() {
        if u < n && idom_r[i] != usize::MAX {
            let p = postorder[idom_r[i]];
            if p < n {
                ipdom[u] = Some(p);
            }
        }
    }
    ipdom
}

/// Computes immediate post-dominators restricted to `loop_blocks`, treating any back-edge to
/// `header` or exit edge leaving `loop_blocks` as a jump to the loop's virtual exit.
fn compute_loop_ipdom(
    blocks: &[CfgBlock],
    loop_blocks: &FxHashSet<usize>,
    header: usize,
) -> FxHashMap<usize, Option<usize>> {
    let mut members: Vec<usize> = loop_blocks.iter().copied().collect();
    members.sort_unstable();
    let k = members.len();
    let mut local_idx: FxHashMap<usize, usize> = FxHashMap::default();
    for (i, &b) in members.iter().enumerate() {
        local_idx.insert(b, i);
    }

    let virtual_exit = k;
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); k + 1];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); k + 1];

    for (ui, &b) in members.iter().enumerate() {
        let mut has_internal_succ = false;
        let mut hits_boundary = false;
        for &s in &blocks[b].succs {
            if s != header
                && let Some(&si) = local_idx.get(&s)
            {
                rev_succs[si].push(ui);
                rev_preds[ui].push(si);
                has_internal_succ = true;
            } else {
                hits_boundary = true;
            }
        }
        if !has_internal_succ || hits_boundary {
            rev_succs[virtual_exit].push(ui);
            rev_preds[ui].push(virtual_exit);
        }
    }

    let mut visited = vec![false; k + 1];
    let mut postorder = Vec::with_capacity(k + 1);
    let mut stack = vec![(virtual_exit, 0usize)];
    visited[virtual_exit] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let cur = *u;
        if *idx < rev_succs[cur].len() {
            let next = rev_succs[cur][*idx];
            *idx += 1;
            if !visited[next] {
                visited[next] = true;
                stack.push((next, 0));
            }
        } else {
            stack.pop();
            postorder.push(cur);
        }
    }
    postorder.reverse();

    let mut pos = vec![usize::MAX; k + 1];
    for (i, &u) in postorder.iter().enumerate() {
        pos[u] = i;
    }

    let rlen = postorder.len();
    let mut idom_r = vec![usize::MAX; rlen];
    if rlen > 0 {
        idom_r[0] = 0;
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
        for i in 1..rlen {
            let u = postorder[i];
            let mut new_idom = usize::MAX;
            for &p in &rev_preds[u] {
                let pr = pos[p];
                if pr == usize::MAX || idom_r[pr] == usize::MAX {
                    continue;
                }
                new_idom = if new_idom == usize::MAX {
                    pr
                } else {
                    intersect(pr, new_idom, &idom_r)
                };
            }
            if new_idom != usize::MAX && idom_r[i] != new_idom {
                idom_r[i] = new_idom;
                changed = true;
            }
        }
    }

    let mut out = FxHashMap::default();
    for (i, &u) in postorder.iter().enumerate() {
        if u < k && idom_r[i] != usize::MAX {
            let p = postorder[idom_r[i]];
            out.insert(members[u], (p < k).then(|| members[p]));
        }
    }
    out
}

/// Computes the lowest common post-dominator of `exits` (strictly outside `excluded`),
/// returning `None` if the exits only reconverge at virtual exit / outside the enclosing region.
#[allow(clippy::too_many_arguments)]
fn postdom_lca(
    exits: &[usize],
    excluded: &FxHashSet<usize>,
    rpo_pos: &[usize],
    ipdom: &[Option<usize>],
    loop_ipdom: Option<&FxHashMap<usize, Option<usize>>>,
    active_loop: Option<usize>,
    loop_exit: Option<usize>,
    outer_loop_blocks: Option<&FxHashSet<usize>>,
) -> Option<usize> {
    if exits.is_empty() {
        return None;
    }
    let next_pdom = |b: usize| -> Option<usize> {
        if let Some(lm) = loop_ipdom {
            lm.get(&b).copied().flatten()
        } else {
            ipdom.get(b).copied().flatten()
        }
    };
    let collect_chain = |start: usize| -> Vec<usize> {
        let mut chain = Vec::new();
        let mut seen = FxHashSet::default();
        let mut cur = Some(start);
        while let Some(b) = cur {
            if !seen.insert(b) {
                break;
            }
            chain.push(b);
            cur = next_pdom(b);
        }
        chain
    };

    let mut common = collect_chain(exits[0]);
    for &ex in &exits[1..] {
        let chain = collect_chain(ex);
        let set: FxHashSet<usize> = chain.into_iter().collect();
        let pos = common.iter().position(|b| set.contains(b))?;
        common.drain(..pos);
    }

    common.into_iter().find(|&m| {
        !excluded.contains(&m)
            && rpo_pos.get(m).copied().unwrap_or(usize::MAX) != usize::MAX
            && Some(m) != active_loop
            && Some(m) != loop_exit
            && outer_loop_blocks.is_none_or(|lb| lb.contains(&m))
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn structurize_region(
    blocks: &[CfgBlock],
    rpo_pos: &[usize],
    dom: &DomEuler,
    ipdom: &[Option<usize>],
    loop_ipdom: Option<&FxHashMap<usize, Option<usize>>>,
    loop_headers: &FxHashSet<usize>,
    start: usize,
    stop: Option<usize>,
    active_loop: Option<usize>,
    loop_exit: Option<usize>,
    loop_blocks: Option<&FxHashSet<usize>>,
    depth: usize,
    max_depth: usize,
    emitted_blocks: &mut usize,
    max_emitted_blocks: usize,
) -> Option<Vec<RegionNode>> {
    if depth > max_depth || *emitted_blocks > max_emitted_blocks {
        return None;
    }
    let mut out = Vec::new();
    let mut cur = start;
    let mut seen = FxHashSet::default();

    let lookup_ipdom = |b: usize| -> Option<usize> {
        let raw = if let Some(lm) = loop_ipdom {
            lm.get(&b).copied().flatten()
        } else {
            ipdom[b]
        };
        raw.filter(|&m| {
            rpo_pos[m] != usize::MAX
                && Some(m) != active_loop
                && Some(m) != loop_exit
                && loop_blocks.is_none_or(|lb| lb.contains(&m))
        })
    };

    loop {
        if Some(cur) == stop {
            break;
        }
        if active_loop == Some(cur) && !out.is_empty() {
            // Back-edge to active loop header.
            break;
        }
        if !seen.insert(cur) {
            return None;
        }

        // Loop header (not currently inside its own body emission).
        if loop_headers.contains(&cur) && active_loop != Some(cur) {
            let inner_loop_blocks = collect_natural_loop(blocks, cur, dom);
            if inner_loop_blocks.iter().any(|&b| {
                matches!(
                    blocks[b].term,
                    CfgTerm::Call { .. } | CfgTerm::IndirectReturn { .. }
                )
            }) {
                return None;
            }
            let mut exits: Vec<usize> = Vec::new();
            for &lb in &inner_loop_blocks {
                for &s in &blocks[lb].succs {
                    if !inner_loop_blocks.contains(&s)
                        && rpo_pos[s] != usize::MAX
                        && !exits.contains(&s)
                    {
                        exits.push(s);
                    }
                }
            }
            exits.sort_by_key(|&b| rpo_pos[b]);

            let mut loop_blks_rpo: Vec<usize> = inner_loop_blocks
                .iter()
                .copied()
                .filter(|&b| rpo_pos[b] != usize::MAX)
                .collect();
            loop_blks_rpo.sort_by_key(|&b| rpo_pos[b]);

            if exits.len() <= 1 {
                let exit = exits.first().copied();
                let saved_emitted = *emitted_blocks;
                let inner_ipdom = compute_loop_ipdom(blocks, &inner_loop_blocks, cur);
                if let Some(body) = structurize_region(
                    blocks,
                    rpo_pos,
                    dom,
                    ipdom,
                    Some(&inner_ipdom),
                    loop_headers,
                    cur,
                    exit,
                    Some(cur),
                    exit,
                    Some(&inner_loop_blocks),
                    depth + 1,
                    max_depth,
                    emitted_blocks,
                    max_emitted_blocks,
                ) {
                    out.push(RegionNode::Loop {
                        header: cur,
                        exit,
                        body,
                    });
                    match exit {
                        Some(next) if Some(next) == active_loop => {
                            out.push(RegionNode::LoopContinue);
                            break;
                        }
                        Some(next) if Some(next) == loop_exit => {
                            out.push(RegionNode::LoopBreak);
                            break;
                        }
                        Some(next) if Some(next) != stop => {
                            if let Some(lb) = loop_blocks
                                && !lb.contains(&next)
                            {
                                return None;
                            }
                            cur = next;
                            continue;
                        }
                        _ => break,
                    }
                }

                // Local SESE fallback for an unstructurable single-exit loop (avoids failing the entire shader).
                *emitted_blocks = saved_emitted.saturating_add(loop_blks_rpo.len());
                if *emitted_blocks > max_emitted_blocks {
                    return None;
                }
                let local_exits = match exit {
                    Some(ex) if Some(ex) == active_loop => {
                        vec![(ex, vec![RegionNode::LoopContinue])]
                    }
                    Some(ex) if Some(ex) == loop_exit => {
                        vec![(ex, vec![RegionNode::LoopBreak])]
                    }
                    Some(ex) => vec![(ex, Vec::new())],
                    None => Vec::new(),
                };
                out.push(RegionNode::LocalDispatchLoop {
                    entry: cur,
                    blocks: loop_blks_rpo,
                    exits: local_exits,
                });
                match exit {
                    Some(next)
                        if Some(next) != stop
                            && Some(next) != active_loop
                            && Some(next) != loop_exit =>
                    {
                        if let Some(lb) = loop_blocks
                            && !lb.contains(&next)
                        {
                            return None;
                        }
                        cur = next;
                        continue;
                    }
                    _ => break,
                }
            }

            // Multi-exit natural loop (`exits.len() > 1`): wrap ONLY this loop in a local SESE
            // dispatch loop and structurize each exit continuation up to the lowest common
            // post-dominator `after_merge` of all exits (guaranteed outside `inner_loop_blocks`).
            *emitted_blocks = emitted_blocks.saturating_add(loop_blks_rpo.len());
            if *emitted_blocks > max_emitted_blocks {
                return None;
            }
            let after_merge = postdom_lca(
                &exits,
                &inner_loop_blocks,
                rpo_pos,
                ipdom,
                loop_ipdom,
                active_loop,
                loop_exit,
                loop_blocks,
            );
            let eff_stop = after_merge.or(stop);
            let mut exit_entries: Vec<(usize, Vec<RegionNode>)> = Vec::with_capacity(exits.len());
            for &ex in &exits {
                let cont = if Some(ex) == active_loop {
                    vec![RegionNode::LoopContinue]
                } else if Some(ex) == loop_exit {
                    vec![RegionNode::LoopBreak]
                } else if Some(ex) == eff_stop {
                    Vec::new()
                } else if let Some(lb) = loop_blocks
                    && !lb.contains(&ex)
                {
                    return None;
                } else {
                    structurize_region(
                        blocks,
                        rpo_pos,
                        dom,
                        ipdom,
                        loop_ipdom,
                        loop_headers,
                        ex,
                        eff_stop,
                        active_loop,
                        loop_exit,
                        loop_blocks,
                        depth + 1,
                        max_depth,
                        emitted_blocks,
                        max_emitted_blocks,
                    )?
                };
                exit_entries.push((ex, cont));
            }
            out.push(RegionNode::LocalDispatchLoop {
                entry: cur,
                blocks: loop_blks_rpo,
                exits: exit_entries,
            });
            match after_merge {
                Some(m) if Some(m) != stop => {
                    cur = m;
                    continue;
                }
                _ => break,
            }
        }

        *emitted_blocks += 1;
        if *emitted_blocks > max_emitted_blocks {
            return None;
        }

        match blocks[cur].term {
            CfgTerm::EndPgm => {
                out.push(RegionNode::Block(cur));
                break;
            }
            CfgTerm::Call { .. } | CfgTerm::IndirectReturn { .. } => {
                return None;
            }
            CfgTerm::Fallthrough(next) | CfgTerm::Jump(next) => {
                out.push(RegionNode::Block(cur));
                if Some(next) == active_loop || Some(next) == loop_exit || Some(next) == stop {
                    break;
                }
                // Multi-level break out of an inner loop to an outer block: fall back locally.
                if let Some(lb) = loop_blocks
                    && !lb.contains(&next)
                {
                    return None;
                }
                cur = next;
            }
            CfgTerm::CondBranch {
                cond,
                taken,
                fallthrough,
            } => {
                let is_loop_boundary = |b: usize| -> bool {
                    active_loop.is_some() && (Some(b) == active_loop || Some(b) == loop_exit)
                };
                let t_bound = is_loop_boundary(taken);
                let f_bound = is_loop_boundary(fallthrough);

                if t_bound && f_bound {
                    out.push(RegionNode::Block(cur));
                    break;
                }
                if t_bound && !f_bound {
                    let then_node = if Some(taken) == active_loop {
                        RegionNode::LoopContinue
                    } else {
                        RegionNode::LoopBreak
                    };
                    out.push(RegionNode::Selection {
                        header: cur,
                        cond,
                        then_region: vec![then_node],
                        else_region: Vec::new(),
                    });
                    if Some(fallthrough) == stop {
                        break;
                    }
                    if let Some(lb) = loop_blocks
                        && !lb.contains(&fallthrough)
                    {
                        return None;
                    }
                    cur = fallthrough;
                    continue;
                }
                if f_bound && !t_bound {
                    let else_node = if Some(fallthrough) == active_loop {
                        RegionNode::LoopContinue
                    } else {
                        RegionNode::LoopBreak
                    };
                    out.push(RegionNode::Selection {
                        header: cur,
                        cond,
                        then_region: Vec::new(),
                        else_region: vec![else_node],
                    });
                    if Some(taken) == stop {
                        break;
                    }
                    if let Some(lb) = loop_blocks
                        && !lb.contains(&taken)
                    {
                        return None;
                    }
                    cur = taken;
                    continue;
                }

                let merge = lookup_ipdom(cur);
                let eff_stop = merge.or(stop);
                let then_region = if Some(taken) == eff_stop {
                    Vec::new()
                } else if let Some(lb) = loop_blocks
                    && !lb.contains(&taken)
                {
                    return None;
                } else {
                    structurize_region(
                        blocks,
                        rpo_pos,
                        dom,
                        ipdom,
                        loop_ipdom,
                        loop_headers,
                        taken,
                        eff_stop,
                        active_loop,
                        loop_exit,
                        loop_blocks,
                        depth + 1,
                        max_depth,
                        emitted_blocks,
                        max_emitted_blocks,
                    )?
                };
                let else_region = if Some(fallthrough) == eff_stop {
                    Vec::new()
                } else if let Some(lb) = loop_blocks
                    && !lb.contains(&fallthrough)
                {
                    return None;
                } else {
                    structurize_region(
                        blocks,
                        rpo_pos,
                        dom,
                        ipdom,
                        loop_ipdom,
                        loop_headers,
                        fallthrough,
                        eff_stop,
                        active_loop,
                        loop_exit,
                        loop_blocks,
                        depth + 1,
                        max_depth,
                        emitted_blocks,
                        max_emitted_blocks,
                    )?
                };
                out.push(RegionNode::Selection {
                    header: cur,
                    cond,
                    then_region,
                    else_region,
                });
                match merge {
                    Some(m) if Some(m) != stop => {
                        cur = m;
                    }
                    _ => break,
                }
            }
        }
    }

    Some(out)
}

fn collect_natural_loop(blocks: &[CfgBlock], header: usize, dom: &DomEuler) -> FxHashSet<usize> {
    let mut loop_set = FxHashSet::default();
    loop_set.insert(header);
    let mut worklist = Vec::new();
    for &p in &blocks[header].preds {
        if dom.dominates(header, p) && loop_set.insert(p) {
            worklist.push(p);
        }
    }
    while let Some(b) = worklist.pop() {
        for &p in &blocks[b].preds {
            if loop_set.insert(p) {
                worklist.push(p);
            }
        }
    }
    loop_set
}

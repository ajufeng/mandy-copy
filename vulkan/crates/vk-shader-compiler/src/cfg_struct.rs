//! Dominator tree, Tarjan SCC reducibility, post-dominator, and SESE region structurizer.

use rustc_hash::FxHashSet;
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn structurize_region(
    blocks: &[CfgBlock],
    rpo_pos: &[usize],
    dom: &DomEuler,
    ipdom: &[Option<usize>],
    loop_headers: &FxHashSet<usize>,
    start: usize,
    stop: Option<usize>,
    active_loop: Option<usize>,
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
            let loop_blocks = collect_natural_loop(blocks, cur, dom);
            let mut exits: Vec<usize> = Vec::new();
            for &lb in &loop_blocks {
                for &s in &blocks[lb].succs {
                    if !loop_blocks.contains(&s) && !exits.contains(&s) {
                        exits.push(s);
                    }
                }
            }
            if exits.len() > 1 {
                return None;
            }
            let exit = exits.first().copied();
            let body = structurize_loop_body(
                blocks,
                rpo_pos,
                dom,
                ipdom,
                loop_headers,
                cur,
                exit,
                &loop_blocks,
                depth + 1,
                max_depth,
                emitted_blocks,
                max_emitted_blocks,
            )?;
            out.push(RegionNode::Loop {
                header: cur,
                exit,
                body,
            });
            match exit {
                Some(next) if Some(next) != stop => {
                    cur = next;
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
                if Some(next) == active_loop || Some(next) == stop {
                    break;
                }
                // Multi-level break out of an inner loop to an outer block: fall back to DispatchLoop.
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
                // Inside a loop body, a back-edge/exit branch is handled at loop level ONLY when
                // both targets are loop header / loop exit; otherwise fall back to DispatchLoop
                // so no loop interior block can ever be dropped.
                if active_loop.is_some()
                    && (Some(taken) == active_loop
                        || Some(fallthrough) == active_loop
                        || Some(taken) == stop
                        || Some(fallthrough) == stop)
                {
                    let both_boundary = (Some(taken) == active_loop || Some(taken) == stop)
                        && (Some(fallthrough) == active_loop || Some(fallthrough) == stop);
                    if both_boundary {
                        out.push(RegionNode::Block(cur));
                        break;
                    } else {
                        return None;
                    }
                }
                let merge = ipdom[cur];
                let then_region = if Some(taken) == merge {
                    Vec::new()
                } else {
                    structurize_region(
                        blocks,
                        rpo_pos,
                        dom,
                        ipdom,
                        loop_headers,
                        taken,
                        merge.or(stop),
                        active_loop,
                        loop_blocks,
                        depth + 1,
                        max_depth,
                        emitted_blocks,
                        max_emitted_blocks,
                    )?
                };
                let else_region = if Some(fallthrough) == merge {
                    Vec::new()
                } else {
                    structurize_region(
                        blocks,
                        rpo_pos,
                        dom,
                        ipdom,
                        loop_headers,
                        fallthrough,
                        merge.or(stop),
                        active_loop,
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
                        if rpo_pos[m] == usize::MAX {
                            break;
                        }
                        if let Some(lb) = loop_blocks
                            && !lb.contains(&m)
                        {
                            break;
                        }
                        cur = m;
                    }
                    _ => break,
                }
            }
        }
    }

    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn structurize_loop_body(
    blocks: &[CfgBlock],
    rpo_pos: &[usize],
    dom: &DomEuler,
    ipdom: &[Option<usize>],
    loop_headers: &FxHashSet<usize>,
    header: usize,
    exit: Option<usize>,
    loop_blocks: &FxHashSet<usize>,
    depth: usize,
    max_depth: usize,
    emitted_blocks: &mut usize,
    max_emitted_blocks: usize,
) -> Option<Vec<RegionNode>> {
    structurize_region(
        blocks,
        rpo_pos,
        dom,
        ipdom,
        loop_headers,
        header,
        exit,
        Some(header),
        Some(loop_blocks),
        depth,
        max_depth,
        emitted_blocks,
        max_emitted_blocks,
    )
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

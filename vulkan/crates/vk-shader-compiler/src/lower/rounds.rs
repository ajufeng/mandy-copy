//! Uniform top-level round scheduler for [`ScheduleMode::BarrierRounds`] and multi-block
//! [`ScheduleMode::Wave64EmulateRounds`].
//!
//! Every `OpControlBarrier(Scope::Workgroup)` emitted inside basic blocks (both explicit
//! `s_barrier` instructions and cross-lane `Workgroup` exchange barriers from `EmulatedXbuf` /
//! `SplitHalves` Wave64) is hoisted out of divergent branches/switch arms to the top-level
//! uniform outer round loop so all invocations in the workgroup execute barriers in lockstep.

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, FuncId, InstFlags, InstId, IrInst, LoopControl, MemoryAccess, MemorySemantics, Op,
    Scope, SelectionControl, Terminator, ValueDef, ValueId,
};

use super::LowerCtx;
use crate::cfg::CfgTerm;
use crate::error::CompileError;
use crate::passes::remap::{remap_op_operands, remap_terminator_operands};

impl LowerCtx<'_> {
    /// Lowers the entire CFG inside a uniform outer round loop where every workgroup barrier
    /// executes uniformly at the top level of the round loop.
    pub(crate) fn lower_barrier_rounds(&mut self) -> Result<(), CompileError> {
        self.invalidate_ssa_cache();
        let wg_any_alive = self.abi.ensure_wg_any_alive(&mut self.b);
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let c0 = self.b.const_u32(0);
        let c1 = self.b.const_u32(1);
        let c_done = self.b.const_u32(u32::MAX);
        let c_false = self.b.const_bool(false);
        let c_true = self.b.const_bool(true);

        let cur_func = self.b.current_func();
        let (_, pc_var) = self.b.module_mut().add_local_var(
            cur_func,
            u32_ty,
            Some("rnd_pc".to_string()),
            Some(c0),
        );
        let (_, hit_bar_var) = self.b.module_mut().add_local_var(
            cur_func,
            bool_ty,
            Some("rnd_hit_bar".to_string()),
            Some(c_false),
        );
        let (_, outer_trip_var) = self.b.module_mut().add_local_var(
            cur_func,
            u32_ty,
            Some("rnd_outer_trip".to_string()),
            Some(c0),
        );
        let (_, inner_trip_var) = self.b.module_mut().add_local_var(
            cur_func,
            u32_ty,
            Some("rnd_inner_trip".to_string()),
            Some(c0),
        );
        self.b.store(pc_var, c0, MemoryAccess::NONE);
        self.b.store(hit_bar_var, c_false, MemoryAccess::NONE);
        self.b.store(outer_trip_var, c0, MemoryAccess::NONE);
        self.b.store(inner_trip_var, c0, MemoryAccess::NONE);

        let outer_hdr = self.b.create_block(Some("rnd_outer_hdr"));
        let outer_check = self.b.create_block(Some("rnd_outer_chk"));
        let outer_body = self.b.create_block(Some("rnd_outer_body"));
        let outer_cont = self.b.create_block(Some("rnd_outer_cont"));
        let outer_merge = self.b.create_block(Some("rnd_outer_merge"));

        self.b.branch(outer_hdr);

        // Outer uniform round loop header.
        self.b.switch_to_block(outer_hdr);
        self.b
            .loop_merge(outer_merge, outer_cont, LoopControl::None);
        self.b.branch(outer_check);

        // Uniform workgroup-wide termination check via `wg_any_alive`:
        //   if local_index == 0 { wg_any_alive = 0; }
        //   barrier(Workgroup)
        //   if pc != DONE { atomic_or(wg_any_alive, 1); }
        //   barrier(Workgroup)
        //   if wg_any_alive == 0 || outer_trip >= limit { break; }
        self.b.switch_to_block(outer_check);
        let lidx = load_wg_local_index(self);
        let is_lane0 = self.b.iequal(lidx, c0);
        let rst_blk = self.b.create_block(Some("rnd_rst_alive"));
        let rst_merge = self.b.create_block(Some("rnd_rst_merge"));
        self.b.selection_merge(rst_merge, SelectionControl::None);
        self.b.branch_cond(is_lane0, rst_blk, rst_merge);

        self.b.switch_to_block(rst_blk);
        self.b.store(wg_any_alive, c0, MemoryAccess::NONE);
        self.b.branch(rst_merge);

        self.b.switch_to_block(rst_merge);
        self.b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );
        let pc_chk = self
            .b
            .load(u32_ty, pc_var, MemoryAccess::NONE, InstFlags::NONE);
        let alive_here = self
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(pc_chk, c_done));
        let mark_blk = self.b.create_block(Some("rnd_mark_alive"));
        let mark_merge = self.b.create_block(Some("rnd_mark_merge"));
        self.b.selection_merge(mark_merge, SelectionControl::None);
        self.b.branch_cond(alive_here, mark_blk, mark_merge);

        self.b.switch_to_block(mark_blk);
        let _ = self.b.emit_val(
            u32_ty,
            InstFlags::NONE,
            Op::AtomicOr {
                ptr: wg_any_alive,
                scope: Scope::Workgroup,
                semantics: MemorySemantics::NONE,
                value: c1,
            },
        );
        self.b.branch(mark_merge);

        self.b.switch_to_block(mark_merge);
        self.b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );
        let any_val = self
            .b
            .load(u32_ty, wg_any_alive, MemoryAccess::NONE, InstFlags::NONE);
        let any_alive = self
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(any_val, c0));
        let keep_going = if self.key.loop_limit > 0 {
            let ot = self
                .b
                .load(u32_ty, outer_trip_var, MemoryAccess::NONE, InstFlags::NONE);
            let lim = self.b.const_u32(self.key.loop_limit);
            let under = self.b.uless_than(ot, lim);
            self.b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(any_alive, under))
        } else {
            any_alive
        };
        self.b.branch_cond(keep_going, outer_body, outer_merge);

        // Outer body: inner per-invocation execution loop until `pc == DONE || hit_bar`,
        // followed by a single uniform top-level workgroup barrier.
        self.b.switch_to_block(outer_body);
        self.b.store(inner_trip_var, c0, MemoryAccess::NONE);

        let inner_hdr = self.b.create_block(Some("rnd_in_hdr"));
        let inner_body = self.b.create_block(Some("rnd_in_body"));
        let inner_cont = self.b.create_block(Some("rnd_in_cont"));
        let inner_merge = self.b.create_block(Some("rnd_in_merge"));
        let sw_merge = self.b.create_block(Some("rnd_sw_merge"));
        let sw_default = self.b.create_block(Some("rnd_sw_default"));

        self.b.branch(inner_hdr);

        self.b.switch_to_block(inner_hdr);
        let cur_pc = self
            .b
            .load(u32_ty, pc_var, MemoryAccess::NONE, InstFlags::NONE);
        let hb = self
            .b
            .load(bool_ty, hit_bar_var, MemoryAccess::NONE, InstFlags::NONE);
        let not_done = self
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::INotEqual(cur_pc, c_done));
        let not_hb = self.b.emit_val(bool_ty, InstFlags::NONE, Op::LogicalNot(hb));
        let mut run_step = self
            .b
            .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(not_done, not_hb));
        if self.key.loop_limit > 0 {
            let it = self
                .b
                .load(u32_ty, inner_trip_var, MemoryAccess::NONE, InstFlags::NONE);
            let lim = self.b.const_u32(self.key.loop_limit);
            let under = self.b.uless_than(it, lim);
            run_step = self
                .b
                .emit_val(bool_ty, InstFlags::NONE, Op::LogicalAnd(run_step, under));
        }
        self.b
            .loop_merge(inner_merge, inner_cont, LoopControl::None);
        self.b.branch_cond(run_step, inner_body, inner_merge);

        // Lower all reachable CFG blocks into switch cases and split any Workgroup barriers
        // out of each case into continuation cases that yield to the outer uniform barrier.
        let rpo = self.cfg.rpo.clone();
        let mut next_case_id = self.cfg.blocks.len() as u32;
        let mut case_targets: Vec<(u32, BlockId)> = Vec::with_capacity(rpo.len() * 2);

        for bid in rpo {
            let seg_start_idx = self.b.module().func(cur_func).blocks.len();
            let name = format!("rnd_b{bid}");
            let cb = self.b.create_block(Some(&name));
            case_targets.push((bid as u32, cb));

            self.b.switch_to_block(cb);
            self.invalidate_ssa_cache();
            self.lower_basic_block_body(bid)?;

            let next_pc = match self.cfg.blocks[bid].term {
                CfgTerm::Fallthrough(s) | CfgTerm::Jump(s) => self.b.const_u32(s as u32),
                CfgTerm::CondBranch {
                    cond,
                    taken,
                    fallthrough,
                } => {
                    let cv = self.eval_branch_cond(cond);
                    let t = self.b.const_u32(taken as u32);
                    let f = self.b.const_u32(fallthrough as u32);
                    self.b.select(cv, t, f)
                }
                CfgTerm::Call {
                    target,
                    ret_pc,
                    link_dst,
                    ..
                } => {
                    self.write_pc_offset_to_reg(link_dst, ret_pc);
                    self.b.const_u32(target as u32)
                }
                CfgTerm::IndirectReturn { src } => self.resolve_indirect_return_pc(src, c_done),
                CfgTerm::EndPgm => c_done,
            };
            self.b.store(pc_var, next_pc, MemoryAccess::NONE);
            self.invalidate_ssa_cache();
            self.b.branch(sw_merge);

            let seg_end_idx = self.b.module().func(cur_func).blocks.len();
            let mut seg_blocks: Vec<BlockId> = (seg_start_idx..seg_end_idx)
                .map(|i| BlockId(i as u32))
                .collect();
            split_workgroup_barriers_in_segment(
                self,
                cur_func,
                &mut seg_blocks,
                pc_var,
                hit_bar_var,
                c_true,
                sw_merge,
                &mut next_case_id,
                &mut case_targets,
            );
        }

        self.b.switch_to_block(inner_body);
        self.b.selection_merge(sw_merge, SelectionControl::None);
        self.b.switch(cur_pc, sw_default, &case_targets);

        self.b.switch_to_block(sw_default);
        self.b.store(pc_var, c_done, MemoryAccess::NONE);
        self.b.branch(sw_merge);

        self.b.switch_to_block(sw_merge);
        self.b.branch(inner_cont);

        self.b.switch_to_block(inner_cont);
        let cur_it = self
            .b
            .load(u32_ty, inner_trip_var, MemoryAccess::NONE, InstFlags::NONE);
        let next_it = self.b.iadd(cur_it, c1);
        self.b.store(inner_trip_var, next_it, MemoryAccess::NONE);
        self.b.branch(inner_hdr);

        // Top-level uniform barrier executed by EVERY invocation in the workgroup.
        self.b.switch_to_block(inner_merge);
        self.b.store(hit_bar_var, c_false, MemoryAccess::NONE);
        self.b.control_barrier(
            Scope::Workgroup,
            Scope::Workgroup,
            MemorySemantics::WORKGROUP_GLSL450,
        );
        self.b.branch(outer_cont);

        self.b.switch_to_block(outer_cont);
        let cur_ot = self
            .b
            .load(u32_ty, outer_trip_var, MemoryAccess::NONE, InstFlags::NONE);
        let next_ot = self.b.iadd(cur_ot, c1);
        self.b.store(outer_trip_var, next_ot, MemoryAccess::NONE);
        self.b.branch(outer_hdr);

        self.b.switch_to_block(outer_merge);
        self.invalidate_ssa_cache();
        Ok(())
    }
}

fn load_wg_local_index(ctx: &mut LowerCtx<'_>) -> ValueId {
    let u32_ty = ctx.b.ty_u32();
    if let Some(v) = ctx.abi.local_invocation_index {
        return ctx.b.load(u32_ty, v, MemoryAccess::NONE, InstFlags::NONE);
    }
    ctx.wave_state.load_local_invocation_index(&mut ctx.b)
}

/// Repeatedly splits any block in `seg_blocks` containing `Op::ControlBarrier { exec_scope: Workgroup }`
/// into a pre-barrier case (yielding to the uniform outer barrier via `hit_bar_var = true`) and a
/// post-barrier continuation case, spilling/rematerializing any SSA values live across the split.
#[allow(clippy::too_many_arguments)]
fn split_workgroup_barriers_in_segment(
    ctx: &mut LowerCtx<'_>,
    func: FuncId,
    seg_blocks: &mut Vec<BlockId>,
    pc_var: ValueId,
    hit_bar_var: ValueId,
    c_true: ValueId,
    sw_merge: BlockId,
    next_case_id: &mut u32,
    case_targets: &mut Vec<(u32, BlockId)>,
) {
    loop {
        let found = find_first_wg_barrier(ctx, func, seg_blocks);
        let Some((blk, bar_pos)) = found else {
            break;
        };

        let new_case_id = *next_case_id;
        *next_case_id += 1;
        let case_const = ctx.b.const_u32(new_case_id);
        let post_name = format!("rnd_c{new_case_id}");
        let post_blk = ctx.b.create_block(Some(&post_name));
        case_targets.push((new_case_id, post_blk));
        seg_blocks.push(post_blk);

        // Move instructions after `bar_pos`, merge annotation, and terminator from `blk` to `post_blk`.
        let (moved_insts, moved_merge, moved_term) = {
            let f = ctx.b.module_mut().func_mut(func);
            let b = f.block_mut(blk);
            let tail: Vec<InstId> = b.insts.drain(bar_pos..).collect();
            let moved = tail[1..].to_vec(); // drop the ControlBarrier itself
            let merge = b.merge.take();
            let term = b.terminator.take();
            (moved, merge, term)
        };

        // Update ValueDef::Inst block ownership for moved instructions.
        {
            let m = ctx.b.module_mut();
            for &iid in &moved_insts {
                if let Some(res) = m.func(func).inst(iid).result {
                    m.values[res.index()].def = ValueDef::Inst {
                        func,
                        block: post_blk,
                        inst: iid,
                    };
                }
            }
            let pb = m.func_mut(func).block_mut(post_blk);
            pb.insts = moved_insts;
            pb.merge = moved_merge;
            pb.terminator = moved_term;
        }

        // Terminate `blk` by storing `pc_var = new_case_id`, `hit_bar_var = true`, and branching to `sw_merge`.
        ctx.b.switch_to_block(blk);
        ctx.b.store(pc_var, case_const, MemoryAccess::NONE);
        ctx.b.store(hit_bar_var, c_true, MemoryAccess::NONE);
        ctx.b.branch(sw_merge);

        // Find all blocks reachable from `post_blk` (before `sw_merge`).
        let post_set = collect_reachable_before(ctx, func, post_blk, sw_merge);

        // Rewrite any OpPhi in `post_set` whose incoming block was `blk` to `post_blk`.
        {
            let m = ctx.b.module_mut();
            let f = m.func_mut(func);
            for &pb in &post_set {
                let iids: Vec<InstId> = f.block(pb).insts.clone();
                for iid in iids {
                    if let Op::Phi(ref mut pairs) = f.inst_mut(iid).op {
                        for (_, inc_blk) in pairs.iter_mut() {
                            if *inc_blk == blk {
                                *inc_blk = post_blk;
                            }
                        }
                    }
                }
            }
        }

        // Spill / rematerialize every SSA value defined in `pre` blocks and used in `post_set`.
        spill_live_values_into_post(ctx, func, post_blk, &post_set);
    }
}

fn find_first_wg_barrier(
    ctx: &LowerCtx<'_>,
    func: FuncId,
    seg_blocks: &[BlockId],
) -> Option<(BlockId, usize)> {
    let f = ctx.b.module().func(func);
    for &bid in seg_blocks {
        let blk = f.block(bid);
        for (pos, &iid) in blk.insts.iter().enumerate() {
            if matches!(
                f.inst(iid).op,
                Op::ControlBarrier {
                    exec_scope: Scope::Workgroup,
                    ..
                }
            ) {
                return Some((bid, pos));
            }
        }
    }
    None
}

fn collect_reachable_before(
    ctx: &LowerCtx<'_>,
    func: FuncId,
    start: BlockId,
    stop: BlockId,
) -> FxHashSet<BlockId> {
    let f = ctx.b.module().func(func);
    let mut visited = FxHashSet::default();
    let mut stack = vec![start];
    while let Some(b) = stack.pop() {
        if b == stop || !visited.insert(b) {
            continue;
        }
        if let Some(term) = &f.block(b).terminator {
            term.for_each_successor(|s| stack.push(s));
        }
    }
    visited
}

fn collect_op_uses(op: &Op, out: &mut Vec<ValueId>) {
    match op {
        Op::Phi(inc) => {
            for &(v, _) in inc {
                out.push(v);
            }
        }
        other => other.for_each_non_phi_operand(|v| out.push(v)),
    }
}

fn collect_term_uses(term: &Terminator, out: &mut Vec<ValueId>) {
    match term {
        Terminator::BranchConditional { cond, .. } => out.push(*cond),
        Terminator::Switch { selector, .. } => out.push(*selector),
        Terminator::ReturnValue(v) => out.push(*v),
        Terminator::Branch(_) | Terminator::Return | Terminator::Kill | Terminator::Unreachable => {}
    }
}

fn spill_live_values_into_post(
    ctx: &mut LowerCtx<'_>,
    func: FuncId,
    post_blk: BlockId,
    post_set: &FxHashSet<BlockId>,
) {
    let mut remap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut prepended: Vec<InstId> = Vec::new();

    // Collect every ValueId used inside `post_set`.
    let mut used = Vec::new();
    {
        let f = ctx.b.module().func(func);
        for &pb in post_set {
            let b = f.block(pb);
            for &iid in &b.insts {
                collect_op_uses(&f.inst(iid).op, &mut used);
            }
            if let Some(term) = &b.terminator {
                collect_term_uses(term, &mut used);
            }
        }
    }

    for v in used {
        ensure_available_in_post(ctx, func, post_blk, post_set, v, &mut remap, &mut prepended);
    }

    if !prepended.is_empty() {
        let m = ctx.b.module_mut();
        let f = m.func_mut(func);
        let insert_at = f
            .block(post_blk)
            .insts
            .iter()
            .take_while(|&&id| matches!(f.inst(id).op, Op::Phi(_)))
            .count();
        let pb = f.block_mut(post_blk);
        pb.insts.splice(insert_at..insert_at, prepended);
    }

    if !remap.is_empty() {
        let f = ctx.b.module_mut().func_mut(func);
        for &pb in post_set {
            let iids: Vec<InstId> = f.block(pb).insts.clone();
            for iid in iids {
                remap_op_operands(&mut f.inst_mut(iid).op, &remap);
            }
            if let Some(ref mut term) = f.block_mut(pb).terminator {
                remap_terminator_operands(term, &remap);
            }
        }
    }
}

fn ensure_available_in_post(
    ctx: &mut LowerCtx<'_>,
    func: FuncId,
    post_blk: BlockId,
    post_set: &FxHashSet<BlockId>,
    val: ValueId,
    remap: &mut FxHashMap<ValueId, ValueId>,
    prepended: &mut Vec<InstId>,
) -> ValueId {
    if let Some(&mapped) = remap.get(&val) {
        return mapped;
    }
    let (def_blk, def_iid, val_ty) = {
        let m = ctx.b.module();
        let info = m.value(val);
        match info.def {
            ValueDef::Inst {
                func: df,
                block: db,
                inst: di,
            } if df == func && !post_set.contains(&db) => (db, di, info.ty),
            _ => return val,
        }
    };

    // Never store Workgroup/Storage pointers in Function vars; rematerialize AccessChain in `post_blk`.
    let op_clone = ctx.b.module().func(func).inst(def_iid).op.clone();
    if let Op::AccessChain { base, indices } = op_clone {
        let new_base =
            ensure_available_in_post(ctx, func, post_blk, post_set, base, remap, prepended);
        let mut new_indices = SmallVec::with_capacity(indices.len());
        for idx in indices {
            new_indices.push(ensure_available_in_post(
                ctx, func, post_blk, post_set, idx, remap, prepended,
            ));
        }
        let flags = ctx.b.module().func(func).inst(def_iid).flags;
        let new_op = Op::AccessChain {
            base: new_base,
            indices: new_indices,
        };
        let (new_iid, new_val) = append_detached_inst(ctx, func, post_blk, Some(val_ty), flags, new_op);
        prepended.push(new_iid);
        let nv = new_val.expect("AccessChain produces value");
        remap.insert(val, nv);
        return nv;
    }

    // Spill ordinary SSA value into a Function local var right after its def in `def_blk`.
    let (_, spill_var) = ctx
        .b
        .module_mut()
        .add_local_var(func, val_ty, Some("bar_spill".to_string()), None);
    let (store_iid, _) = append_detached_inst(
        ctx,
        func,
        def_blk,
        None,
        InstFlags::NONE,
        Op::Store {
            ptr: spill_var,
            value: val,
            access: MemoryAccess::NONE,
        },
    );
    {
        let f = ctx.b.module_mut().func_mut(func);
        let first_non_phi = f
            .block(def_blk)
            .insts
            .iter()
            .take_while(|&&id| matches!(f.inst(id).op, Op::Phi(_)))
            .count();
        let blk = f.block_mut(def_blk);
        if let Some(pos) = blk.insts.iter().position(|&id| id == def_iid) {
            let insert_at = (pos + 1).max(first_non_phi);
            blk.insts.insert(insert_at, store_iid);
        } else {
            blk.insts.push(store_iid);
        }
    }

    let (load_iid, loaded_val) = append_detached_inst(
        ctx,
        func,
        post_blk,
        Some(val_ty),
        InstFlags::NONE,
        Op::Load {
            ptr: spill_var,
            access: MemoryAccess::NONE,
        },
    );
    prepended.push(load_iid);
    let lv = loaded_val.expect("Load produces value");
    remap.insert(val, lv);
    lv
}

fn append_detached_inst(
    ctx: &mut LowerCtx<'_>,
    func: FuncId,
    block: BlockId,
    result_ty: Option<vk_spv_ir::TypeId>,
    flags: InstFlags,
    op: Op,
) -> (InstId, Option<ValueId>) {
    let m = ctx.b.module_mut();
    let iid = InstId(m.functions[func.index()].insts.len() as u32);
    let result = result_ty.map(|ty| {
        let vid = ValueId(m.values.len() as u32);
        m.values.push(vk_spv_ir::ValueInfo {
            ty,
            def: ValueDef::Inst {
                func,
                block,
                inst: iid,
            },
            name: None,
        });
        vid
    });
    m.functions[func.index()].insts.push(IrInst {
        id: iid,
        result,
        flags,
        op,
    });
    (iid, result)
}

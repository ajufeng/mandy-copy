//! Stage 1 — Pre-lowering CFG discovery, dominance/SCC analysis, structurization, and
//! explicit `ScheduleMode` selection.
//!
//! Scheduling mode (`DirectStructured | Wave64EmulateRounds | BarrierRounds`) is ALWAYS decided
//! here BEFORE instruction lowering begins.

use std::collections::BTreeSet;
use std::ops::Range;

use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;
use vk_rdna_decode::{DecodedProgram, HwReg, MachineInst, Opcode, Operand, OperandKind};
use vk_spv_ir::{ScheduleMode, SpecializationKey, WaveLoweringMode};

use crate::cfg_struct::{
    DomEuler, analyze_sccs_and_loops, compute_idom, compute_ipdom, compute_rpo, structurize_region,
};
use crate::error::CompileError;

/// Scalar branch condition kind on a conditional SOPP terminator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BranchCond {
    Scc0,
    Scc1,
    VccZ,
    VccNz,
    ExecZ,
    ExecNz,
}

/// Basic block terminator in the pre-lowering machine CFG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgTerm {
    /// Implicit fallthrough to the next sequential basic block.
    Fallthrough(usize),
    /// Unconditional branch (`s_branch` or resolved far jump `s_setpc_b64`).
    Jump(usize),
    /// Conditional branch (`s_cbranch_*`).
    CondBranch {
        cond: BranchCond,
        taken: usize,
        fallthrough: usize,
    },
    /// Resolved in-blob subroutine call (`s_swappc_b64` or `s_call_b64`): writes `code_base + ret_pc`
    /// into `link_dst` and transfers control to `target`.
    Call {
        target: usize,
        ret_block: Option<usize>,
        ret_pc: u32,
        link_dst: Operand,
    },
    /// Unresolved indirect return (`s_setpc_b64 s[src:src+1]`): dynamically dispatches
    /// `src - code_base` against [`CfgAnalysis::call_return_sites`].
    IndirectReturn {
        src: Operand,
    },
    /// Program termination (`s_endpgm*` / `s_code_end` / end of stream).
    EndPgm,
}

/// One basic block in the decoded RDNA2 program.
#[derive(Clone, Debug)]
pub struct CfgBlock {
    pub id: usize,
    pub start_pc: u32,
    /// Instruction index range inside [`DecodedProgram::insts`] (inclusive of terminator).
    pub inst_range: Range<usize>,
    /// Instruction index range excluding the branch/`endpgm` terminator itself.
    pub body_range: Range<usize>,
    pub term: CfgTerm,
    pub succs: SmallVec<[usize; 2]>,
    pub preds: SmallVec<[usize; 4]>,
    pub has_barrier: bool,
    pub has_wave_exchange: bool,
}

/// Structured CFG region tree ready for SESE `OpSelectionMerge` / `OpLoopMerge` emission.
#[derive(Clone, Debug)]
pub enum RegionNode {
    /// Single straight-line basic block whose terminator is handled by enclosing structure.
    Block(usize),
    /// SESE conditional selection (`if (cond) then_region else else_region`).
    Selection {
        header: usize,
        cond: BranchCond,
        then_region: Vec<RegionNode>,
        else_region: Vec<RegionNode>,
    },
    /// Structured natural loop with single entry `header`, optional single `exit`,
    /// and back-edges routed to continue.
    Loop {
        header: usize,
        exit: Option<usize>,
        body: Vec<RegionNode>,
    },
    /// Explicit branch to the enclosing structured loop's merge block (`break`).
    LoopBreak,
    /// Explicit branch to the enclosing structured loop's continue block (`continue`).
    LoopContinue,
    /// Structured `%pc`-driven dispatch loop fallback for irreducible CFGs, deep nesting,
    /// or `force_dispatch_loop`.
    DispatchLoop {
        blocks: Vec<usize>,
    },
    /// Local SESE `%pc`-driven dispatch loop for a single natural loop whose body cannot be
    /// directly structurized (e.g., multi-exit loop or multi-level break), with structured
    /// exit continuations routed up to the loop's post-dominating merge block.
    LocalDispatchLoop {
        entry: usize,
        blocks: Vec<usize>,
        exits: Vec<(usize, Vec<RegionNode>)>,
    },
}

/// Complete Stage 1 CFG, pre-lowering analyses, structured tree, and chosen [`ScheduleMode`].
#[derive(Clone, Debug)]
pub struct CfgAnalysis {
    pub blocks: Vec<CfgBlock>,
    pub rpo: Vec<usize>,
    pub idom: Vec<usize>,
    dom_euler: DomEuler,
    pub loop_headers: FxHashSet<usize>,
    pub is_reducible: bool,
    pub schedule_mode: ScheduleMode,
    pub region_tree: Vec<RegionNode>,
    /// `(ret_pc, ret_block_id)` return dispatch table for in-blob `s_swappc_b64` / `s_call_b64` calls.
    pub call_return_sites: Vec<(u32, usize)>,
    pub has_barrier: bool,
    pub has_wqm: bool,
    pub disables_ftz32: bool,
    pub uses_lds: bool,
    pub max_vgpr: u16,
    pub max_sgpr: u16,
}

impl CfgAnalysis {
    /// Builds basic blocks, computes dominance/SCCs, structurizes the CFG, and selects
    /// the exact pre-lowering [`ScheduleMode`].
    pub fn build(program: &DecodedProgram, key: &SpecializationKey) -> Result<Self, CompileError> {
        if program.insts.is_empty() {
            return Err(CompileError::EmptyProgram);
        }

        let mut pc_to_inst: FxHashMap<u32, usize> = FxHashMap::default();
        for (i, inst) in program.insts.iter().enumerate() {
            pc_to_inst.insert(inst.pc, i);
        }

        // Pre-scan program-wide flags (WQM, FTZ32 disable, LDS use, register counts).
        let mut has_wqm = false;
        let mut disables_ftz32 = false;
        let mut uses_lds = false;
        let mut max_vgpr = 0u16;
        let mut max_sgpr = 0u16;

        for inst in &program.insts {
            scan_inst_properties(
                inst,
                &mut has_wqm,
                &mut disables_ftz32,
                &mut uses_lds,
                &mut max_vgpr,
                &mut max_sgpr,
            );
        }

        // 1. Discover basic-block leader instruction indices.
        let mut leaders = BTreeSet::new();
        leaders.insert(0usize);

        let mut resolved_targets: FxHashMap<usize, u32> = FxHashMap::default();
        let mut resolved_calls: FxHashMap<usize, u32> = FxHashMap::default();
        for (idx, inst) in program.insts.iter().enumerate() {
            if inst.opcode == Opcode::SBranch || inst.opcode.is_sopp_branch() {
                let target_pc = resolve_rel16_target(inst)?;
                let target_idx = *pc_to_inst.get(&target_pc).ok_or_else(|| {
                    CompileError::InvalidCfg {
                        pc: inst.pc,
                        detail: format!("branch target pc {target_pc:#x} not found in decoded instructions"),
                    }
                })?;
                leaders.insert(target_idx);
                resolved_targets.insert(idx, target_pc);
                if idx + 1 < program.insts.len() {
                    leaders.insert(idx + 1);
                }
            } else if inst.opcode == Opcode::SCallB64 {
                let target_pc = resolve_rel16_target(inst)?;
                if let Some(&target_idx) = pc_to_inst.get(&target_pc) {
                    leaders.insert(target_idx);
                    resolved_calls.insert(idx, target_pc);
                    if idx + 1 < program.insts.len() {
                        leaders.insert(idx + 1);
                    }
                }
            } else if inst.opcode == Opcode::SSwappcB64 {
                if let Some(target_pc) = resolve_pc_rel_target(program, idx)
                    && let Some(&target_idx) = pc_to_inst.get(&target_pc)
                {
                    leaders.insert(target_idx);
                    resolved_calls.insert(idx, target_pc);
                    if idx + 1 < program.insts.len() {
                        leaders.insert(idx + 1);
                    }
                }
            } else if inst.opcode == Opcode::SSetpcB64 {
                if let Some(target_pc) = resolve_pc_rel_target(program, idx)
                    && let Some(&target_idx) = pc_to_inst.get(&target_pc)
                {
                    leaders.insert(target_idx);
                    resolved_targets.insert(idx, target_pc);
                }
                if idx + 1 < program.insts.len() {
                    leaders.insert(idx + 1);
                }
            } else if (inst.opcode.is_endpgm() || is_halt_terminator(inst))
                && idx + 1 < program.insts.len()
            {
                leaders.insert(idx + 1);
            }
        }

        let leader_vec: Vec<usize> = leaders.into_iter().collect();
        let mut inst_to_block: FxHashMap<usize, usize> = FxHashMap::default();
        let mut pc_to_block: FxHashMap<u32, usize> = FxHashMap::default();
        for (bid, &start_idx) in leader_vec.iter().enumerate() {
            inst_to_block.insert(start_idx, bid);
            pc_to_block.insert(program.insts[start_idx].pc, bid);
        }

        // 2. Construct CfgBlock array and CFG edges.
        let num_blocks = leader_vec.len();
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut has_barrier = false;
        let mut call_return_sites: Vec<(u32, usize)> = Vec::new();

        for bid in 0..num_blocks {
            let start = leader_vec[bid];
            let end = if bid + 1 < num_blocks {
                leader_vec[bid + 1]
            } else {
                program.insts.len()
            };
            let last_idx = end - 1;
            let last = &program.insts[last_idx];

            let mut blk_barrier = false;
            let mut blk_wave_xchg = false;
            for inst in &program.insts[start..end] {
                if inst.opcode == Opcode::SBarrier {
                    blk_barrier = true;
                    has_barrier = true;
                }
                if is_cross_lane_op(inst.opcode) {
                    blk_wave_xchg = true;
                }
            }

            let fallthrough_bid = if bid + 1 < num_blocks {
                Some(bid + 1)
            } else {
                None
            };

            let (body_end, term) = if last.opcode.is_endpgm() || is_halt_terminator(last) {
                (last_idx, CfgTerm::EndPgm)
            } else if last.opcode == Opcode::SBranch {
                let tpc = resolved_targets[&last_idx];
                (last_idx, CfgTerm::Jump(pc_to_block[&tpc]))
            } else if let Some(&tpc) = resolved_calls.get(&last_idx) {
                let target = pc_to_block[&tpc];
                let ret_pc = last.next_pc();
                let ret_block = pc_to_block.get(&ret_pc).copied();
                if let Some(rb) = ret_block {
                    call_return_sites.push((ret_pc, rb));
                }
                (
                    last_idx,
                    CfgTerm::Call {
                        target,
                        ret_block,
                        ret_pc,
                        link_dst: last.dst,
                    },
                )
            } else if last.opcode == Opcode::SSetpcB64 {
                if let Some(&tpc) = resolved_targets.get(&last_idx) {
                    (last_idx, CfgTerm::Jump(pc_to_block[&tpc]))
                } else if !resolved_calls.is_empty() {
                    (last_idx, CfgTerm::IndirectReturn { src: last.src[0] })
                } else {
                    return Err(CompileError::InvalidCfg {
                        pc: last.pc,
                        detail: "unresolved s_setpc_b64 indirect jump target".to_string(),
                    });
                }
            } else if let Some(cond) = sopp_branch_cond(last.opcode) {
                let tpc = resolved_targets[&last_idx];
                let taken = pc_to_block[&tpc];
                let ft = fallthrough_bid.ok_or_else(|| CompileError::InvalidCfg {
                    pc: last.pc,
                    detail: "conditional branch at end of program has no fallthrough block"
                        .to_string(),
                })?;
                (
                    last_idx,
                    CfgTerm::CondBranch {
                        cond,
                        taken,
                        fallthrough: ft,
                    },
                )
            } else if let Some(ft) = fallthrough_bid {
                (end, CfgTerm::Fallthrough(ft))
            } else {
                (end, CfgTerm::EndPgm)
            };

            let mut succs = SmallVec::new();
            match term {
                CfgTerm::Fallthrough(s) | CfgTerm::Jump(s) => succs.push(s),
                CfgTerm::CondBranch {
                    taken, fallthrough, ..
                } => {
                    succs.push(taken);
                    if fallthrough != taken {
                        succs.push(fallthrough);
                    }
                }
                CfgTerm::Call {
                    target, ret_block, ..
                } => {
                    succs.push(target);
                    if let Some(rb) = ret_block
                        && rb != target
                    {
                        succs.push(rb);
                    }
                }
                CfgTerm::IndirectReturn { .. } | CfgTerm::EndPgm => {}
            }

            blocks.push(CfgBlock {
                id: bid,
                start_pc: program.insts[start].pc,
                inst_range: start..end,
                body_range: start..body_end,
                term,
                succs,
                preds: SmallVec::new(),
                has_barrier: blk_barrier,
                has_wave_exchange: blk_wave_xchg,
            });
        }

        // 3. Compute reachable RPO and predecessors.
        let rpo = compute_rpo(&blocks);
        let mut rpo_pos = vec![usize::MAX; num_blocks];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_pos[b] = pos;
        }
        for &b in &rpo {
            let succs: SmallVec<[usize; 2]> = blocks[b].succs.clone();
            for s in succs {
                if rpo_pos[s] != usize::MAX && !blocks[s].preds.contains(&b) {
                    blocks[s].preds.push(b);
                }
            }
        }

        // 4. Dominators (Cooper-Harvey-Kennedy + O(1) Euler tour) & Tarjan SCC reducibility check.
        let idom = compute_idom(&blocks, &rpo, &rpo_pos);
        let dom_euler = DomEuler::build(&idom);
        let (is_reducible, loop_headers) =
            analyze_sccs_and_loops(&blocks, &rpo, &rpo_pos, &dom_euler);

        // 5. Post-dominators for SESE selection merge discovery.
        let ipdom = compute_ipdom(&blocks, &rpo);

        // 6. Structurize into RegionNode tree (falling back to DispatchLoop when needed,
        //    and bounding `ipdom == None` tail duplication to at most `2 * rpo.len() + 32` blocks).
        let max_depth = if key.max_structured_depth == 0 {
            usize::MAX
        } else {
            usize::from(key.max_structured_depth)
        };
        let max_emitted_blocks = rpo.len().saturating_mul(2).saturating_add(32);
        let region_tree = if key.force_dispatch_loop || !is_reducible || !call_return_sites.is_empty() {
            vec![RegionNode::DispatchLoop {
                blocks: rpo.clone(),
            }]
        } else {
            let mut emitted_blocks = 0usize;
            match structurize_region(
                &blocks,
                &rpo_pos,
                &dom_euler,
                &ipdom,
                None,
                &loop_headers,
                0,
                None,
                None,
                None,
                None,
                0,
                max_depth,
                &mut emitted_blocks,
                max_emitted_blocks,
            ) {
                Some(nodes) => nodes,
                None => vec![RegionNode::DispatchLoop {
                    blocks: rpo.clone(),
                }],
            }
        };

        // 7. Pre-lowering ScheduleMode selection (explicitly BEFORE lowering!).
        let schedule_mode = select_schedule_mode(key, &blocks, &region_tree, has_barrier);

        Ok(Self {
            blocks,
            rpo,
            idom,
            dom_euler,
            loop_headers,
            is_reducible,
            schedule_mode,
            region_tree,
            call_return_sites,
            has_barrier,
            has_wqm,
            disables_ftz32,
            uses_lds,
            max_vgpr,
            max_sgpr,
        })
    }

    /// Returns `true` if block `a` dominates block `b` in O(1) via Euler-tour intervals.
    #[inline]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        self.dom_euler.dominates(a, b)
    }
}

fn select_schedule_mode(
    key: &SpecializationKey,
    blocks: &[CfgBlock],
    region_tree: &[RegionNode],
    has_barrier: bool,
) -> ScheduleMode {
    if key.wave_mode == WaveLoweringMode::EmulatedXbuf && key.stage.has_workgroup_memory() {
        return ScheduleMode::Wave64EmulateRounds;
    }
    if key.stage.has_workgroup_memory()
        && key.wave_mode == WaveLoweringMode::SplitHalves
        && key.program_wave == vk_spv_ir::WaveSize::Wave64
        && blocks.len() > 1
    {
        return ScheduleMode::BarrierRounds;
    }
    if key.stage.has_workgroup_memory() && has_barrier {
        // If any barrier resides inside a non-top-level construct (Selection / Loop / DispatchLoop),
        // BarrierRounds schedules barriers at top-level uniform convergence points.
        let barrier_nested = region_tree
            .iter()
            .any(|n| node_has_nested_barrier(n, blocks, false));
        if barrier_nested {
            return ScheduleMode::BarrierRounds;
        }
    }
    ScheduleMode::DirectStructured
}

fn node_has_nested_barrier(node: &RegionNode, blocks: &[CfgBlock], inside_branch: bool) -> bool {
    match node {
        RegionNode::Block(b) => inside_branch && blocks[*b].has_barrier,
        RegionNode::Selection {
            header,
            then_region,
            else_region,
            ..
        } => {
            (inside_branch && blocks[*header].has_barrier)
                || then_region
                    .iter()
                    .any(|n| node_has_nested_barrier(n, blocks, true))
                || else_region
                    .iter()
                    .any(|n| node_has_nested_barrier(n, blocks, true))
        }
        RegionNode::Loop { header, body, .. } => {
            blocks[*header].has_barrier
                || body
                    .iter()
                    .any(|n| node_has_nested_barrier(n, blocks, true))
        }
        RegionNode::LoopBreak | RegionNode::LoopContinue => false,
        RegionNode::DispatchLoop { blocks: bs } => bs.iter().any(|&b| blocks[b].has_barrier),
        RegionNode::LocalDispatchLoop {
            blocks: bs, exits, ..
        } => {
            bs.iter().any(|&b| blocks[b].has_barrier)
                || exits
                    .iter()
                    .any(|(_, reg)| reg.iter().any(|n| node_has_nested_barrier(n, blocks, true)))
        }
    }
}

fn scan_inst_properties(
    inst: &MachineInst,
    has_wqm: &mut bool,
    disables_ftz32: &mut bool,
    uses_lds: &mut bool,
    max_vgpr: &mut u16,
    max_sgpr: &mut u16,
) {
    match inst.opcode {
        Opcode::SWqmB32 | Opcode::SWqmB64 => *has_wqm = true,
        Opcode::VDivScaleF32 | Opcode::VDivFmasF32 | Opcode::SDenormMode => *disables_ftz32 = true,
        Opcode::SSetregB32 | Opcode::SSetregImm32B32 => {
            if let Some(imm) = inst.src[0].imm_i32() {
                let hw = HwReg::decode(imm as u16);
                // HW_REG_MODE (id == 1), bits [5:4] control fp32 denorm mode.
                if hw.id == 1 && hw.offset <= 5 && hw.offset + hw.size > 4 {
                    *disables_ftz32 = true;
                }
            }
        }
        _ => {}
    }

    if inst.encoding == vk_rdna_decode::Encoding::Ds
        && !matches!(
            inst.opcode,
            Opcode::DsSwizzleB32 | Opcode::DsPermuteB32 | Opcode::DsBpermuteB32
        )
    {
        *uses_lds = true;
    }

    let mut touch_op = |op: Operand| match op.kind() {
        OperandKind::Vgpr { reg, dwords } => {
            let end = u16::from(reg) + u16::from(dwords.max(1));
            *max_vgpr = (*max_vgpr).max(end);
        }
        OperandKind::Sgpr { reg, dwords } => {
            let end = u16::from(reg) + u16::from(dwords.max(1));
            *max_sgpr = (*max_sgpr).max(end);
        }
        _ => {}
    };
    touch_op(inst.dst);
    touch_op(inst.dst2);
    for s in inst.src {
        touch_op(s);
    }
}

/// Returns `true` if `inst` is `s_sethalt` with bit 0 set (`imm & 1 != 0`), which halts the wave.
#[inline]
fn is_halt_terminator(inst: &MachineInst) -> bool {
    inst.opcode == Opcode::SSethalt && (inst.src[0].imm_i32().unwrap_or(0) & 1) != 0
}

fn is_cross_lane_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::VReadfirstlaneB32
            | Opcode::VReadlaneB32
            | Opcode::VWritelaneB32
            | Opcode::DsSwizzleB32
            | Opcode::DsPermuteB32
            | Opcode::DsBpermuteB32
            | Opcode::VPermlane16B32
            | Opcode::VPermlanex16B32
            | Opcode::SWqmB32
            | Opcode::SWqmB64
    )
}

fn sopp_branch_cond(op: Opcode) -> Option<BranchCond> {
    match op {
        Opcode::SCbranchScc0 => Some(BranchCond::Scc0),
        Opcode::SCbranchScc1 => Some(BranchCond::Scc1),
        Opcode::SCbranchVccz => Some(BranchCond::VccZ),
        Opcode::SCbranchVccnz => Some(BranchCond::VccNz),
        Opcode::SCbranchExecz => Some(BranchCond::ExecZ),
        Opcode::SCbranchExecnz => Some(BranchCond::ExecNz),
        _ => None,
    }
}

fn resolve_rel16_target(inst: &MachineInst) -> Result<u32, CompileError> {
    let delta = i64::from(inst.src[0].imm_i32().unwrap_or(0)) * 4;
    let target = i64::from(inst.next_pc()) + delta;
    u32::try_from(target).map_err(|_| CompileError::InvalidCfg {
        pc: inst.pc,
        detail: format!("branch target {target} underflow/overflow"),
    })
}

/// Delegates to [`vk_rdna_decode::resolve_pc_relative_target`] so CFG and decoder stay 100% aligned.
fn resolve_pc_rel_target(program: &DecodedProgram, inst_idx: usize) -> Option<u32> {
    let target = vk_rdna_decode::resolve_pc_relative_target(
        &program.insts,
        inst_idx,
        &program.literals,
    )?;
    u32::try_from(target).ok()
}


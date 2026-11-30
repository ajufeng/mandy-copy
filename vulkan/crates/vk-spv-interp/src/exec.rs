//! Multi-invocation lockstep SPIR-V 1.5 execution VM with RPO structured reconvergence,
//! `OpPhi` parallel copy, subgroup/quad lockstep ops, barriers, and fuel limiting.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::decode::{ParsedModule, spv};
use crate::exec_mem::InvMemContext;
use crate::exec_step::step_single_lane;
use crate::memory::{DispatchEnv, MemoryState};
use crate::subgroup::{LaneView, eval_subgroup_op};
use crate::value::{Addr, PointerVal, Value};
use crate::{ExecResult, InterpConfig, InterpError, InvocationResult};

/// Per-invocation call frame for `OpFunctionCall` and entry execution.
#[derive(Clone, Debug)]
pub(crate) struct CallFrame {
    pub func_id: u32,
    pub current_block: u32,
    pub prev_block: u32,
    pub inst_idx: usize,
    pub values: FxHashMap<u32, Value>,
    pub locals: FxHashMap<u32, Value>,
    pub ret_dest: Option<u32>,
}

/// Runtime state for a single shader invocation (lane).
#[derive(Clone, Debug)]
pub(crate) struct Invocation {
    pub index: usize,
    pub lane_id: u32,
    pub subgroup_id: u32,
    pub local_id: [u32; 3],
    pub global_id: [u32; 3],
    pub local_index: u32,
    pub frag_coord: [f32; 4],
    pub initial_is_helper: bool,
    pub is_helper: bool,
    pub alive: bool,
    pub killed: bool,
    pub at_barrier: Option<(u32, u32, usize, u32)>,
    pub call_stack: Vec<CallFrame>,
    pub private_vars: FxHashMap<u32, Value>,
    pub output_vars: FxHashMap<u32, Value>,
    pub location_outputs: FxHashMap<u32, Value>,
    pub frag_depth: Option<f32>,
    pub final_values: FxHashMap<u32, Value>,
}

impl Invocation {
    pub(crate) fn cur_frame(&self) -> Result<&CallFrame, InterpError> {
        self.call_stack.last().ok_or_else(|| {
            InterpError::Decode(format!(
                "lane {} executed with empty call stack",
                self.lane_id
            ))
        })
    }

    pub(crate) fn cur_frame_mut(&mut self) -> Result<&mut CallFrame, InterpError> {
        let lane_id = self.lane_id;
        self.call_stack.last_mut().ok_or_else(|| {
            InterpError::Decode(format!("lane {lane_id} executed with empty call stack"))
        })
    }

    pub(crate) fn pop_frame(&mut self) -> Result<CallFrame, InterpError> {
        let lane_id = self.lane_id;
        self.call_stack.pop().ok_or_else(|| {
            InterpError::Decode(format!("lane {lane_id} returned with empty call stack"))
        })
    }
}

/// Launch descriptor for one invocation in a dispatch.
#[derive(Clone, Debug)]
pub struct LaunchInvocation {
    pub lane_id: u32,
    pub subgroup_id: u32,
    pub local_id: [u32; 3],
    pub global_id: [u32; 3],
    pub local_index: u32,
    pub frag_coord: [f32; 4],
    pub is_helper: bool,
}

/// Executes a parsed SPIR-V module across the specified launched invocations in lockstep.
pub fn execute_module(
    module: &ParsedModule,
    entry_name: Option<&str>,
    config: &InterpConfig,
    env: &DispatchEnv,
    launches: &[LaunchInvocation],
) -> Result<ExecResult, InterpError> {
    if config.subgroup_size == 0 || config.subgroup_size > 128 {
        return Err(InterpError::InvalidConfig(format!(
            "subgroup_size must be in 1..=128, got {}",
            config.subgroup_size
        )));
    }
    if launches.is_empty() {
        return Err(InterpError::InvalidConfig(
            "dispatch must launch at least 1 invocation".to_string(),
        ));
    }

    let ep = module.find_entry_point(entry_name)?;
    let entry_func = module
        .functions
        .get(&ep.func_id)
        .ok_or(InterpError::MissingId(ep.func_id))?;
    let entry_block = entry_func
        .blocks
        .first()
        .ok_or_else(|| {
            InterpError::Decode(format!("entry function %{} has no blocks", ep.func_id))
        })?
        .label_id;
    let local_size = module.local_size(ep.func_id);

    let mut const_cache = FxHashMap::default();
    for &cid in module.constants.keys() {
        const_cache.insert(cid, module.resolve_const(cid, &env.spec_overrides)?);
    }

    let mut mem = MemoryState::from_env(env, module);

    let mut init_privates = FxHashMap::default();
    let mut init_outputs = FxHashMap::default();
    for g in module.globals.values() {
        match g.storage_class {
            spv::sc::PRIVATE => {
                let v = match g.initializer {
                    Some(init_id) => const_cache.get(&init_id).cloned().unwrap_or_else(|| {
                        module
                            .zero_value(g.pointee_ty, &env.spec_overrides)
                            .unwrap_or(Value::Poison)
                    }),
                    None => module.zero_value(g.pointee_ty, &env.spec_overrides)?,
                };
                init_privates.insert(g.id, v);
            }
            spv::sc::OUTPUT => {
                init_outputs.insert(g.id, module.zero_value(g.pointee_ty, &env.spec_overrides)?);
            }
            _ => {}
        }
    }

    let num_subgroups = launches
        .iter()
        .map(|l| l.subgroup_id)
        .max()
        .map(|m| m + 1)
        .unwrap_or(1);

    let mut invs: Vec<Invocation> = launches
        .iter()
        .enumerate()
        .map(|(idx, l)| Invocation {
            index: idx,
            lane_id: l.lane_id,
            subgroup_id: l.subgroup_id,
            local_id: l.local_id,
            global_id: l.global_id,
            local_index: l.local_index,
            frag_coord: l.frag_coord,
            initial_is_helper: l.is_helper,
            is_helper: l.is_helper,
            alive: true,
            killed: false,
            at_barrier: None,
            call_stack: vec![CallFrame {
                func_id: ep.func_id,
                current_block: entry_block,
                prev_block: 0,
                inst_idx: 0,
                values: FxHashMap::default(),
                locals: FxHashMap::default(),
                ret_dest: None,
            }],
            private_vars: init_privates.clone(),
            output_vars: init_outputs.clone(),
            location_outputs: FxHashMap::default(),
            frag_depth: None,
            final_values: FxHashMap::default(),
        })
        .collect();

    let mut steps: u64 = 0;

    loop {
        let mut best_key: Option<(usize, usize, u32, u32, usize)> = None;
        let mut any_alive = false;
        let mut any_at_barrier = false;

        for inv in &invs {
            if !inv.alive {
                continue;
            }
            any_alive = true;
            if inv.at_barrier.is_some() {
                any_at_barrier = true;
                continue;
            }
            let depth = inv.call_stack.len();
            let frame = inv.cur_frame()?;
            let func = module
                .functions
                .get(&frame.func_id)
                .ok_or(InterpError::MissingId(frame.func_id))?;
            let rpo = *func.rpo_rank.get(&frame.current_block).unwrap_or(&usize::MAX);
            let key = (
                usize::MAX - depth,
                rpo,
                frame.func_id,
                frame.current_block,
                frame.inst_idx,
            );
            if best_key.is_none_or(|b| key < b) {
                best_key = Some(key);
            }
        }

        if !any_alive {
            break;
        }

        let Some((inv_depth, _, func_id, block_id, inst_idx)) = best_key else {
            if !any_at_barrier {
                break;
            }
            release_stalled_barriers(&mut invs, &mut mem)?;
            continue;
        };

        steps += 1;
        if steps > config.fuel_limit {
            return Err(InterpError::FuelExhausted {
                steps,
                limit: config.fuel_limit,
            });
        }

        let depth_target = usize::MAX - inv_depth;
        let mut cohort: Vec<usize> = invs
            .iter()
            .enumerate()
            .filter_map(|(i, inv)| {
                if !inv.alive || inv.at_barrier.is_some() || inv.call_stack.len() != depth_target {
                    return None;
                }
                let f = inv.call_stack.last()?;
                (f.func_id == func_id && f.current_block == block_id && f.inst_idx == inst_idx)
                    .then_some(i)
            })
            .collect();
        cohort.sort_by_key(|&i| (invs[i].subgroup_id, invs[i].lane_id));

        let func = module
            .functions
            .get(&func_id)
            .ok_or(InterpError::MissingId(func_id))?;
        let bidx = *func
            .block_index
            .get(&block_id)
            .ok_or(InterpError::MissingId(block_id))?;
        let block = &func.blocks[bidx];
        let inst = block.insts.get(inst_idx).ok_or_else(|| {
            InterpError::Decode(format!(
                "block %{block_id} in func %{func_id} missing terminator at inst {inst_idx}"
            ))
        })?;

        if inst.opcode == spv::op::PHI {
            step_phi_run(&mut invs, &cohort, &block.insts, inst_idx, block_id, &const_cache, module)?;
            continue;
        }

        if is_subgroup_opcode(inst.opcode) {
            step_subgroup_cohort(&mut invs, &cohort, inst, module, config, &const_cache)?;
            continue;
        }

        if inst.opcode == spv::op::CONTROL_BARRIER {
            step_control_barrier(&mut invs, &cohort, func_id, block_id, inst_idx, inst.operands[0], &const_cache, module)?;
            continue;
        }

        for &i in &cohort {
            let ctx = InvMemContext {
                index: invs[i].index,
                lane_id: invs[i].lane_id,
                subgroup_id: invs[i].subgroup_id,
                num_subgroups,
                local_id: invs[i].local_id,
                global_id: invs[i].global_id,
                local_index: invs[i].local_index,
                initial_is_helper: invs[i].initial_is_helper,
                is_helper: invs[i].is_helper,
                exec_model: ep.exec_model,
                local_size,
                workgroup_id: env.workgroup_id,
                num_workgroups: env.num_workgroups,
                subgroup_size: config.subgroup_size,
                base_vertex: env.base_vertex,
                base_instance: env.base_instance,
                draw_index: env.draw_index,
                frag_coord: invs[i].frag_coord,
                location_inputs: &env.location_inputs,
                check_workgroup_races: config.check_workgroup_races,
                trap_on_poison_store: config.trap_on_poison_store,
            };
            step_single_lane(
                &mut invs[i],
                inst.opcode,
                inst.word_offset,
                &inst.operands,
                module,
                &const_cache,
                env,
                &mut mem,
                &ctx,
                steps,
            )?;
        }
    }

    Ok(ExecResult {
        steps,
        invocations: invs
            .into_iter()
            .map(|inv| InvocationResult {
                index: inv.index,
                lane_id: inv.lane_id,
                subgroup_id: inv.subgroup_id,
                local_id: inv.local_id,
                global_id: inv.global_id,
                is_helper: inv.is_helper,
                killed: inv.killed,
                location_outputs: inv.location_outputs,
                frag_depth: inv.frag_depth,
                final_values: inv.final_values,
            })
            .collect(),
        memory: mem,
    })
}

fn release_stalled_barriers(
    invs: &mut [Invocation],
    mem: &mut MemoryState,
) -> Result<(), InterpError> {
    let alive_barriers: Vec<(usize, (u32, u32, usize, u32))> = invs
        .iter()
        .enumerate()
        .filter_map(|(i, inv)| {
            inv.alive
                .then_some(inv.at_barrier.map(|b| (i, b)))
                .flatten()
        })
        .collect();
    if alive_barriers.is_empty() {
        return Ok(());
    }
    let total_expected = invs.len();
    let first = alive_barriers[0].1;

    if first.3 == spv::scope::SUBGROUP {
        // Every subgroup with a waiting invocation must have ALL originally launched lanes
        // alive and waiting at the exact same subgroup barrier site.
        let mut waiting_sgs: Vec<u32> = alive_barriers
            .iter()
            .map(|&(i, _)| invs[i].subgroup_id)
            .collect();
        waiting_sgs.sort_unstable();
        waiting_sgs.dedup();
        for sg in waiting_sgs {
            let sg_total = invs.iter().filter(|inv| inv.subgroup_id == sg).count();
            let sg_waiting: Vec<(usize, (u32, u32, usize, u32))> = alive_barriers
                .iter()
                .copied()
                .filter(|&(i, _)| invs[i].subgroup_id == sg)
                .collect();
            let target = sg_waiting[0].1;
            if sg_waiting.len() != sg_total || !sg_waiting.iter().all(|(_, b)| *b == target) {
                return Err(InterpError::BarrierDivergence {
                    arrived: sg_waiting.len(),
                    expected: sg_total,
                });
            }
            for (i, _) in sg_waiting {
                invs[i].at_barrier = None;
            }
        }
        return Ok(());
    }

    // Workgroup / Device / CrossDevice / QueueFamily barrier: ALL originally launched
    // invocations must be alive and waiting at the exact same barrier site!
    if alive_barriers.len() != total_expected || !alive_barriers.iter().all(|(_, b)| *b == first) {
        return Err(InterpError::BarrierDivergence {
            arrived: alive_barriers.len(),
            expected: total_expected,
        });
    }
    mem.clear_workgroup_barrier_epochs();
    for (i, _) in alive_barriers {
        invs[i].at_barrier = None;
    }
    Ok(())
}

fn step_phi_run(
    invs: &mut [Invocation],
    cohort: &[usize],
    insts: &[crate::decode::SpvInst],
    inst_idx: usize,
    block_id: u32,
    const_cache: &FxHashMap<u32, Value>,
    module: &ParsedModule,
) -> Result<(), InterpError> {
    let mut phi_end = inst_idx;
    while phi_end < insts.len() && insts[phi_end].opcode == spv::op::PHI {
        phi_end += 1;
    }
    for &i in cohort {
        let prev = invs[i].cur_frame()?.prev_block;
        let mut updates: Vec<(u32, Value)> = Vec::with_capacity(phi_end - inst_idx);
        for phi_inst in &insts[inst_idx..phi_end] {
            let res_id = phi_inst.operands[1];
            let mut chosen = None;
            let mut k = 2;
            while k + 1 < phi_inst.operands.len() {
                if phi_inst.operands[k + 1] == prev {
                    chosen = Some(phi_inst.operands[k]);
                    break;
                }
                k += 2;
            }
            let val_id = chosen.ok_or_else(|| {
                InterpError::Decode(format!(
                    "OpPhi %{res_id} in block %{block_id} missing incoming edge for predecessor %{prev}"
                ))
            })?;
            updates.push((res_id, resolve_operand(&invs[i], val_id, const_cache, module)?));
        }
        let frame = invs[i].cur_frame_mut()?;
        for (id, v) in updates {
            frame.values.insert(id, v);
        }
        frame.inst_idx = phi_end;
    }
    Ok(())
}

fn step_subgroup_cohort(
    invs: &mut [Invocation],
    cohort: &[usize],
    inst: &crate::decode::SpvInst,
    module: &ParsedModule,
    config: &InterpConfig,
    const_cache: &FxHashMap<u32, Value>,
) -> Result<(), InterpError> {
    let res_ty = inst.operands[0];
    let res_id = inst.operands[1];
    let mut subgroups: Vec<u32> = cohort.iter().map(|&i| invs[i].subgroup_id).collect();
    subgroups.sort_unstable();
    subgroups.dedup();

    for sg_id in subgroups {
        let sg_inv_indices: Vec<usize> = invs
            .iter()
            .enumerate()
            .filter_map(|(idx, inv)| (inv.subgroup_id == sg_id).then_some(idx))
            .collect();
        let lane_views: Vec<LaneView> = sg_inv_indices
            .iter()
            .map(|&idx| LaneView {
                lane_id: invs[idx].lane_id,
                active: cohort.contains(&idx),
                is_helper: invs[idx].is_helper,
            })
            .collect();
        let results = eval_subgroup_op(
            inst.opcode,
            res_ty,
            &inst.operands,
            module,
            config.subgroup_size,
            config.helper_ballot_policy,
            &lane_views,
            |local_i, op_id| resolve_operand(&invs[sg_inv_indices[local_i]], op_id, const_cache, module),
        )?;
        for (local_i, val) in results.into_iter().enumerate() {
            if lane_views[local_i].active {
                let frame = invs[sg_inv_indices[local_i]].cur_frame_mut()?;
                frame.values.insert(res_id, val);
                frame.inst_idx += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn step_control_barrier(
    invs: &mut [Invocation],
    cohort: &[usize],
    func_id: u32,
    block_id: u32,
    inst_idx: usize,
    scope_id: u32,
    const_cache: &FxHashMap<u32, Value>,
    module: &ParsedModule,
) -> Result<(), InterpError> {
    let exec_scope = resolve_operand(&invs[cohort[0]], scope_id, const_cache, module)?
        .as_u32()
        .unwrap_or(spv::scope::WORKGROUP);
    for &i in cohort {
        invs[i].cur_frame_mut()?.inst_idx += 1;
        invs[i].at_barrier = Some((func_id, block_id, inst_idx, exec_scope));
    }
    if exec_scope == spv::scope::SUBGROUP {
        let mut sg_ids: Vec<u32> = cohort.iter().map(|&i| invs[i].subgroup_id).collect();
        sg_ids.sort_unstable();
        sg_ids.dedup();
        for sg in sg_ids {
            // Every originally launched lane in the subgroup must be alive and at this barrier.
            let all_arrived = invs
                .iter()
                .filter(|inv| inv.subgroup_id == sg)
                .all(|inv| inv.alive && inv.at_barrier == Some((func_id, block_id, inst_idx, exec_scope)));
            if all_arrived {
                for inv in invs.iter_mut() {
                    if inv.subgroup_id == sg {
                        inv.at_barrier = None;
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn resolve_operand(
    inv: &Invocation,
    id: u32,
    const_cache: &FxHashMap<u32, Value>,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if let Some(frame) = inv.call_stack.last()
        && let Some(v) = frame.values.get(&id)
    {
        return Ok(v.clone());
    }
    if let Some(v) = const_cache.get(&id) {
        return Ok(v.clone());
    }
    if let Some(g) = module.globals.get(&id) {
        let addr = match g.storage_class {
            spv::sc::PUSH_CONSTANT
            | spv::sc::UNIFORM
            | spv::sc::STORAGE_BUFFER
            | spv::sc::WORKGROUP => Addr::ByteOffset(0),
            _ => Addr::Path(SmallVec::new()),
        };
        return Ok(Value::Pointer(PointerVal {
            storage_class: g.storage_class,
            ptr_ty: g.ptr_ty,
            base_id: g.id,
            pointee_ty: g.pointee_ty,
            frame_idx: 0,
            addr,
        }));
    }
    Err(InterpError::MissingId(id))
}

fn is_subgroup_opcode(opc: u16) -> bool {
    matches!(
        opc,
        spv::op::GROUP_NON_UNIFORM_ELECT
            | spv::op::GROUP_NON_UNIFORM_ALL
            | spv::op::GROUP_NON_UNIFORM_ANY
            | spv::op::GROUP_NON_UNIFORM_ALL_EQUAL
            | spv::op::GROUP_NON_UNIFORM_BROADCAST
            | spv::op::GROUP_NON_UNIFORM_BROADCAST_FIRST
            | spv::op::GROUP_NON_UNIFORM_BALLOT
            | spv::op::GROUP_NON_UNIFORM_INVERSE_BALLOT
            | spv::op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT
            | spv::op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT
            | spv::op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB
            | spv::op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB
            | spv::op::GROUP_NON_UNIFORM_SHUFFLE
            | spv::op::GROUP_NON_UNIFORM_SHUFFLE_XOR
            | spv::op::GROUP_NON_UNIFORM_SHUFFLE_UP
            | spv::op::GROUP_NON_UNIFORM_SHUFFLE_DOWN
            | spv::op::GROUP_NON_UNIFORM_I_ADD
            | spv::op::GROUP_NON_UNIFORM_F_ADD
            | spv::op::GROUP_NON_UNIFORM_I_MUL
            | spv::op::GROUP_NON_UNIFORM_F_MUL
            | spv::op::GROUP_NON_UNIFORM_S_MIN
            | spv::op::GROUP_NON_UNIFORM_U_MIN
            | spv::op::GROUP_NON_UNIFORM_F_MIN
            | spv::op::GROUP_NON_UNIFORM_S_MAX
            | spv::op::GROUP_NON_UNIFORM_U_MAX
            | spv::op::GROUP_NON_UNIFORM_F_MAX
            | spv::op::GROUP_NON_UNIFORM_BITWISE_AND
            | spv::op::GROUP_NON_UNIFORM_BITWISE_OR
            | spv::op::GROUP_NON_UNIFORM_BITWISE_XOR
            | spv::op::GROUP_NON_UNIFORM_QUAD_BROADCAST
            | spv::op::GROUP_NON_UNIFORM_QUAD_SWAP
    )
}

//! Stage 4 — Invocation-Invariant Load Hoisting (`hoist_invariant`).
//!
//! Deduplicates and hoists repeated non-volatile reads of strictly invocation-invariant
//! module globals (`PushConstant`, `Uniform` tail-UBO with constant indices, and immutable
//! `Input` builtins such as `SubgroupLocalInvocationId` / `LocalInvocationIndex`) to the top
//! of each function's entry block (`BlockId(0)`), which strictly dominates every reachable
//! block in the function.

use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use vk_spv_ir::{
    BlockId, BuiltIn, ConstValue, FuncId, InstFlags, InstId, IrInst, IrModule, MemoryAccess, Op,
    StorageClass, TypeId, ValueDef, ValueId, VarId,
};

use super::remap::{remap_op_operands, remap_terminator_operands};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HoistKey {
    var: VarId,
    /// Constant integer indices for `AccessChain` (empty for direct global loads).
    indices: SmallVec<[u64; 2]>,
    result_ty: TypeId,
}

/// Hoists and deduplicates invocation-invariant `PushConstant`, `Uniform`, and immutable
/// `Input` builtin loads into `BlockId(0)` of every function.
///
/// Returns the number of redundant loads eliminated.
pub fn run_hoist_invariant(module: &mut IrModule) -> usize {
    let mut total_hoisted = 0usize;
    let num_funcs = module.functions.len();
    for fi in 0..num_funcs {
        total_hoisted += hoist_func(module, FuncId(fi as u32));
    }
    total_hoisted
}

fn is_immutable_builtin(bi: BuiltIn) -> bool {
    matches!(
        bi,
        BuiltIn::SubgroupLocalInvocationId
            | BuiltIn::SubgroupSize
            | BuiltIn::SubgroupId
            | BuiltIn::NumSubgroups
            | BuiltIn::LocalInvocationId
            | BuiltIn::LocalInvocationIndex
            | BuiltIn::WorkgroupId
            | BuiltIn::NumWorkgroups
            | BuiltIn::GlobalInvocationId
            | BuiltIn::VertexIndex
            | BuiltIn::BaseVertex
            | BuiltIn::InstanceIndex
            | BuiltIn::BaseInstance
    )
}

type AcSpec = (TypeId, SmallVec<[ValueId; 2]>);
type HoistSpec = (HoistKey, Option<AcSpec>);

fn classify_invariant_load(
    module: &IrModule,
    fid: FuncId,
    inst_id: InstId,
) -> Option<HoistSpec> {
    let func = module.func(fid);
    let inst = func.inst(inst_id);
    if inst.flags.contains(InstFlags::NON_UNIFORM) {
        return None;
    }
    let res_val = inst.result?;
    let Op::Load { ptr, access } = inst.op else {
        return None;
    };
    if access != MemoryAccess::NONE {
        return None;
    }
    let result_ty = module.value_ty(res_val);

    match module.value(ptr).def {
        ValueDef::GlobalVar(vid) => {
            let g = module.global(vid);
            if g.storage_class == StorageClass::Input
                && g.decorations.builtin.is_some_and(is_immutable_builtin)
            {
                Some((
                    HoistKey {
                        var: vid,
                        indices: SmallVec::new(),
                        result_ty,
                    },
                    None,
                ))
            } else {
                None
            }
        }
        ValueDef::Inst {
            func: def_f,
            inst: def_i,
            ..
        } if def_f == fid => {
            let ac_inst = func.inst(def_i);
            if ac_inst.flags.contains(InstFlags::NON_UNIFORM) {
                return None;
            }
            let Op::AccessChain { base, ref indices } = ac_inst.op else {
                return None;
            };
            let ValueDef::GlobalVar(vid) = module.value(base).def else {
                return None;
            };
            let g = module.global(vid);
            if !matches!(
                g.storage_class,
                StorageClass::PushConstant | StorageClass::Uniform
            ) {
                return None;
            }
            let mut key_indices = SmallVec::<[u64; 2]>::with_capacity(indices.len());
            let mut val_indices = SmallVec::<[ValueId; 2]>::with_capacity(indices.len());
            for &idx_v in indices {
                match module.value(idx_v).def {
                    ValueDef::Const(ConstValue::Int(k)) => {
                        key_indices.push(k);
                        val_indices.push(idx_v);
                    }
                    ValueDef::Const(ConstValue::Null) => {
                        key_indices.push(0);
                        val_indices.push(idx_v);
                    }
                    _ => return None,
                }
            }
            let ptr_ty = module.value_ty(ptr);
            Some((
                HoistKey {
                    var: vid,
                    indices: key_indices,
                    result_ty,
                },
                Some((ptr_ty, val_indices)),
            ))
        }
        _ => None,
    }
}

fn hoist_func(module: &mut IrModule, fid: FuncId) -> usize {
    if module.func(fid).blocks.is_empty() {
        return 0;
    }

    let rpo = compute_func_rpo(module, fid);
    let mut counts: FxHashMap<HoistKey, (usize, bool)> = FxHashMap::default();
    let mut specs: Vec<HoistSpec> = Vec::new();
    let mut seen_keys: FxHashMap<HoistKey, usize> = FxHashMap::default();
    let mut candidates: Vec<(BlockId, InstId, ValueId, HoistKey)> = Vec::new();

    for &bid in &rpo {
        let in_non_entry = bid != BlockId(0);
        let insts = &module.func(fid).block(bid).insts;
        for &iid in insts {
            if let Some((key, ac_info)) = classify_invariant_load(module, fid, iid) {
                let res_val = module.func(fid).inst(iid).result.unwrap();
                let entry = counts.entry(key.clone()).or_insert((0, false));
                entry.0 += 1;
                entry.1 |= in_non_entry;
                if !seen_keys.contains_key(&key) {
                    let idx = specs.len();
                    seen_keys.insert(key.clone(), idx);
                    specs.push((key.clone(), ac_info));
                }
                candidates.push((bid, iid, res_val, key));
            }
        }
    }

    // Hoist any invariant load that occurs multiple times OR occurs outside the entry block.
    let mut hoisted_vals: FxHashMap<HoistKey, ValueId> = FxHashMap::default();
    let mut prepended: Vec<InstId> = Vec::new();

    for (key, ac_info) in specs {
        let (cnt, in_non_entry) = counts[&key];
        if cnt < 2 && !in_non_entry {
            continue;
        }
        let global_val = module.global(key.var).value;
        let load_ptr = if let Some((ptr_ty, idx_vals)) = ac_info {
            let (ac_iid, ac_val) = append_detached_val(
                module,
                fid,
                BlockId(0),
                ptr_ty,
                InstFlags::NONE,
                Op::AccessChain {
                    base: global_val,
                    indices: SmallVec::from_slice(&idx_vals),
                },
            );
            prepended.push(ac_iid);
            ac_val
        } else {
            global_val
        };

        let (ld_iid, ld_val) = append_detached_val(
            module,
            fid,
            BlockId(0),
            key.result_ty,
            InstFlags::NONE,
            Op::Load {
                ptr: load_ptr,
                access: MemoryAccess::NONE,
            },
        );
        prepended.push(ld_iid);
        hoisted_vals.insert(key, ld_val);
    }

    if hoisted_vals.is_empty() {
        return 0;
    }

    // Prepend hoisted instructions at the very start of BlockId(0) (entry block has no OpPhi).
    let entry_insts = &mut module.func_mut(fid).blocks[0].insts;
    entry_insts.splice(0..0, prepended);

    let mut subst: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_loads: rustc_hash::FxHashSet<InstId> = rustc_hash::FxHashSet::default();
    for (_bid, iid, res_val, key) in candidates {
        if let Some(&new_val) = hoisted_vals.get(&key) {
            subst.insert(res_val, new_val);
            dead_loads.insert(iid);
        }
    }

    // Rewrite operands and drop replaced original OpLoads.
    for &bid in &rpo {
        let bi = bid.index();
        let old_insts = std::mem::take(&mut module.func_mut(fid).blocks[bi].insts);
        let mut kept = Vec::with_capacity(old_insts.len());
        for iid in old_insts {
            if dead_loads.contains(&iid) {
                continue;
            }
            remap_op_operands(&mut module.func_mut(fid).inst_mut(iid).op, &subst);
            kept.push(iid);
        }
        let blk = &mut module.func_mut(fid).blocks[bi];
        blk.insts = kept;
        if let Some(term) = &mut blk.terminator {
            remap_terminator_operands(term, &subst);
        }
    }

    dead_loads.len()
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

fn compute_func_rpo(module: &IrModule, fid: FuncId) -> Vec<BlockId> {
    let func = module.func(fid);
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(BlockId, bool)> = Vec::with_capacity(n);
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
            let mut succs = SmallVec::<[BlockId; 4]>::new();
            term.for_each_successor(|s| succs.push(s));
            for s in succs {
                if s.index() < n && !visited[s.index()] {
                    stack.push((s, false));
                }
            }
        }
    }
    postorder.reverse();
    postorder
}

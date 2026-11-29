//! Structural SSA, dominance, CFG reducibility, merge, Logical-Wave-Uniform CF, and type verifier.

use rustc_hash::{FxHashMap, FxHashSet};
use thiserror::Error;

use crate::caps::{ShaderStage, WaveLoweringMode};
use crate::ir::{
    ConstValue, IrFunction, IrModule, MergeInfo, Op, SpecConstDefault, Terminator, ValueDef,
};
use crate::types::{
    BlockId, ExecutionMode, FuncId, InstId, IrType, MemoryModel, StorageClass, TypeId, ValueId,
};
use crate::verify_types::{verify_inst_types_and_contracts, verify_terminator_types};

/// Structural IR verification error.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum VerifyError {
    #[error("invalid entry function {0:?}")]
    InvalidEntryFunc(FuncId),

    #[error("function {func:?} has no basic blocks")]
    EmptyFunction { func: FuncId },

    #[error("function {func:?} entry block {entry:?} has a predecessor {pred:?}")]
    EntryBlockHasPredecessor {
        func: FuncId,
        entry: BlockId,
        pred: BlockId,
    },

    #[error("function {func:?} block {block:?} is missing a terminator")]
    MissingTerminator { func: FuncId, block: BlockId },

    #[error("function {func:?} block {block:?} references invalid target block {target:?}")]
    InvalidBlockTarget {
        func: FuncId,
        block: BlockId,
        target: BlockId,
    },

    #[error("function {func:?} block {block:?} references invalid value {value:?}")]
    InvalidValueId {
        func: FuncId,
        block: BlockId,
        value: ValueId,
    },

    #[error("function {func:?} block {block:?} references invalid type {ty:?}")]
    InvalidTypeId {
        func: FuncId,
        block: BlockId,
        ty: TypeId,
    },

    #[error("function {func:?} block {block:?} references invalid instruction {inst:?}")]
    InvalidInstId {
        func: FuncId,
        block: BlockId,
        inst: InstId,
    },

    #[error("function {func:?} block {block:?} references invalid function {callee:?}")]
    InvalidFuncId {
        func: FuncId,
        block: BlockId,
        callee: FuncId,
    },

    #[error("function {func:?} block {block:?} inst {inst:?} uses value {value:?} not dominated by its definition")]
    DominanceViolation {
        func: FuncId,
        block: BlockId,
        inst: Option<InstId>,
        value: ValueId,
    },

    #[error("function {func:?} block {block:?} has OpPhi {inst:?} after a non-Phi instruction")]
    PhiNotAtBlockStart {
        func: FuncId,
        block: BlockId,
        inst: InstId,
    },

    #[error("function {func:?} entry block {block:?} cannot contain OpPhi {inst:?}")]
    PhiInEntryBlock {
        func: FuncId,
        block: BlockId,
        inst: InstId,
    },

    #[error("function {func:?} block {block:?} OpPhi {inst:?} incoming blocks do not match predecessors: {detail}")]
    InvalidPhiPredecessors {
        func: FuncId,
        block: BlockId,
        inst: InstId,
        detail: String,
    },

    #[error("function {func:?} block {block:?} has invalid structured merge: {detail}")]
    InvalidMerge {
        func: FuncId,
        block: BlockId,
        detail: String,
    },

    #[error("Logical-Wave-Uniform CF violation in function {func:?} block {block:?} inst {inst:?}: {detail}")]
    UniformCfViolation {
        func: FuncId,
        block: BlockId,
        inst: InstId,
        detail: &'static str,
    },

    #[error("stage/memory-model rule violation in function {func:?} block {block:?}: {detail}")]
    ContractViolation {
        func: FuncId,
        block: BlockId,
        detail: String,
    },

    #[error("type mismatch in function {func:?} block {block:?} inst {inst:?}: {detail}")]
    TypeMismatch {
        func: FuncId,
        block: BlockId,
        inst: Option<InstId>,
        detail: String,
    },
}

/// Verifies all structural, bounds, cycle, SSA dominance, `OpPhi`, CFG reducibility, SESE merge,
/// Logical-Wave-Uniform CF, stage/memory-model, and type invariants on an [`IrModule`].
pub fn verify_module(module: &IrModule) -> Result<(), VerifyError> {
    if module.entry_func.index() >= module.functions.len() {
        return Err(VerifyError::InvalidEntryFunc(module.entry_func));
    }

    verify_module_tables(module)?;

    let has_early_depth = module
        .execution_modes
        .contains(&ExecutionMode::EarlyFragmentTests);
    if has_early_depth
        && module
            .execution_modes
            .contains(&ExecutionMode::DepthReplacing)
    {
        return Err(VerifyError::ContractViolation {
            func: module.entry_func,
            block: BlockId(0),
            detail: "EarlyFragmentTests cannot be combined with DepthReplacing".to_string(),
        });
    }

    for func in &module.functions {
        verify_function(module, func, has_early_depth)?;
    }
    Ok(())
}

/// Upfront arena bounds, type-cycle, spec-const, and global-variable sanity verification so no
/// subsequent verifier or emitter pass can panic on malformed/OOB arena indices.
fn verify_module_tables(module: &IrModule) -> Result<(), VerifyError> {
    let ef = module.entry_func;
    let b0 = BlockId(0);
    let num_types = module.types.len();
    let num_vals = module.values.len();
    let num_globals = module.globals.len();
    let num_funcs = module.functions.len();

    let check_ty = |ty: TypeId| -> Result<(), VerifyError> {
        if ty.index() >= num_types {
            Err(VerifyError::InvalidTypeId {
                func: ef,
                block: b0,
                ty,
            })
        } else {
            Ok(())
        }
    };
    let check_val = |value: ValueId| -> Result<(), VerifyError> {
        if value.index() >= num_vals {
            Err(VerifyError::InvalidValueId {
                func: ef,
                block: b0,
                value,
            })
        } else {
            Ok(())
        }
    };

    // 1. Validate every IrType child index and Vec/scalar width bounds.
    for (i, ty) in module.types.iter().enumerate() {
        match ty {
            IrType::Void | IrType::Bool | IrType::Sampler => {}
            IrType::Int { width, .. } => {
                if !matches!(width, 8 | 16 | 32 | 64) {
                    return Err(VerifyError::ContractViolation {
                        func: ef,
                        block: b0,
                        detail: format!("type {:?} has unsupported integer width {}", TypeId(i as u32), width),
                    });
                }
            }
            IrType::Float { width } => {
                if !matches!(width, 16 | 32 | 64) {
                    return Err(VerifyError::ContractViolation {
                        func: ef,
                        block: b0,
                        detail: format!("type {:?} has unsupported float width {}", TypeId(i as u32), width),
                    });
                }
            }
            IrType::Vec { elem, len } => {
                check_ty(*elem)?;
                if !(2..=4).contains(len) {
                    return Err(VerifyError::ContractViolation {
                        func: ef,
                        block: b0,
                        detail: format!("Vec length {} out of valid range 2..=4", len),
                    });
                }
            }
            IrType::Array { elem, len, .. } => {
                check_ty(*elem)?;
                check_val(*len)?;
            }
            IrType::RuntimeArray { elem, .. } => check_ty(*elem)?,
            IrType::Struct(st) => {
                for m in &st.members {
                    check_ty(m.ty)?;
                }
            }
            IrType::Pointer { pointee, .. } => check_ty(*pointee)?,
            IrType::Image(img) => check_ty(img.sampled_type)?,
            IrType::SampledImage { image } => check_ty(*image)?,
            IrType::Function { ret, params } => {
                check_ty(*ret)?;
                for &p in params {
                    check_ty(p)?;
                }
            }
        }
    }

    // 2. Reject cyclic IrTypes via 3-color iterative DFS (0=white, 1=gray, 2=black).
    let mut color = vec![0u8; num_types];
    for start in 0..num_types {
        if color[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, bool)> = vec![(start, false)];
        while let Some((tid, exiting)) = stack.pop() {
            if exiting {
                color[tid] = 2;
                continue;
            }
            if color[tid] == 2 {
                continue;
            }
            color[tid] = 1;
            stack.push((tid, true));
            let mut push_child = |child: TypeId| -> Result<(), VerifyError> {
                let c = child.index();
                if color[c] == 1 {
                    return Err(VerifyError::ContractViolation {
                        func: ef,
                        block: b0,
                        detail: format!("cyclic IrType detected involving {:?}", child),
                    });
                }
                if color[c] == 0 {
                    stack.push((c, false));
                }
                Ok(())
            };
            match &module.types[tid] {
                IrType::Vec { elem, .. }
                | IrType::Array { elem, .. }
                | IrType::RuntimeArray { elem, .. } => push_child(*elem)?,
                IrType::Struct(st) => {
                    for m in &st.members {
                        push_child(m.ty)?;
                    }
                }
                IrType::Pointer { pointee, .. } => push_child(*pointee)?,
                IrType::Image(img) => push_child(img.sampled_type)?,
                IrType::SampledImage { image } => push_child(*image)?,
                IrType::Function { ret, params } => {
                    push_child(*ret)?;
                    for &p in params {
                        push_child(p)?;
                    }
                }
                IrType::Void | IrType::Bool | IrType::Int { .. } | IrType::Float { .. } | IrType::Sampler => {}
            }
        }
    }

    // 3. Validate all ValueInfo entries, SpecConst uniqueness/widths, and GlobalVars.
    let mut seen_spec_ids = FxHashSet::default();
    for (idx, info) in module.values.iter().enumerate() {
        check_ty(info.ty)?;
        match &info.def {
            ValueDef::Const(ConstValue::Composite(elems)) => {
                for &e in elems {
                    check_val(e)?;
                }
            }
            ValueDef::Const(_) | ValueDef::Undef => {}
            ValueDef::SpecConst { spec_id, default } => {
                if !seen_spec_ids.insert(*spec_id) {
                    return Err(VerifyError::ContractViolation {
                        func: ef,
                        block: b0,
                        detail: format!("duplicate SpecId {} across module", spec_id),
                    });
                }
                let ty = module.ty(info.ty);
                let width_ok = match default {
                    SpecConstDefault::Bool(_) => *ty == IrType::Bool,
                    SpecConstDefault::Scalar32(_) => matches!(
                        ty,
                        IrType::Int {
                            width: 8 | 16 | 32,
                            ..
                        } | IrType::Float { width: 16 | 32 }
                    ),
                    SpecConstDefault::Scalar64(_) => {
                        matches!(ty, IrType::Int { width: 64, .. } | IrType::Float { width: 64 })
                    }
                };
                if !width_ok {
                    return Err(VerifyError::TypeMismatch {
                        func: ef,
                        block: b0,
                        inst: None,
                        detail: format!(
                            "SpecConst {:?} default {:?} does not match type {:?}",
                            ValueId(idx as u32),
                            default,
                            ty
                        ),
                    });
                }
            }
            ValueDef::GlobalVar(vid) => {
                if vid.index() >= num_globals {
                    return Err(VerifyError::InvalidValueId {
                        func: ef,
                        block: b0,
                        value: ValueId(idx as u32),
                    });
                }
            }
            ValueDef::LocalVar { func, var } => {
                if func.index() >= num_funcs || var.index() >= module.functions[func.index()].local_vars.len() {
                    return Err(VerifyError::InvalidValueId {
                        func: ef,
                        block: b0,
                        value: ValueId(idx as u32),
                    });
                }
            }
            ValueDef::FuncParam { func, index } => {
                if func.index() >= num_funcs || (*index as usize) >= module.functions[func.index()].params.len() {
                    return Err(VerifyError::InvalidValueId {
                        func: ef,
                        block: b0,
                        value: ValueId(idx as u32),
                    });
                }
            }
            ValueDef::Inst { func, block, inst } => {
                if func.index() >= num_funcs
                    || block.index() >= module.functions[func.index()].blocks.len()
                    || inst.index() >= module.functions[func.index()].insts.len()
                {
                    return Err(VerifyError::InvalidValueId {
                        func: ef,
                        block: b0,
                        value: ValueId(idx as u32),
                    });
                }
            }
        }
    }

    for g in &module.globals {
        check_ty(g.pointee_ty)?;
        check_val(g.value)?;
        if let Some(init) = g.initializer {
            check_val(init)?;
        }
        if matches!(
            g.storage_class,
            StorageClass::Function | StorageClass::Image | StorageClass::PhysicalStorageBuffer
        ) {
            return Err(VerifyError::ContractViolation {
                func: ef,
                block: b0,
                detail: format!(
                    "global {:?} uses forbidden module-scope storage class {:?}",
                    g.id, g.storage_class
                ),
            });
        }
        if module.memory_model == MemoryModel::Vulkan && g.decorations.coherent {
            return Err(VerifyError::ContractViolation {
                func: ef,
                block: b0,
                detail: format!(
                    "global {:?} uses Coherent decoration under VulkanMemoryModel (use NonPrivatePointer/NonPrivateTexel instead)",
                    g.id
                ),
            });
        }
    }

    Ok(())
}

/// Dominator tree over reachable basic blocks (Cooper-Harvey-Kennedy).
struct DomInfo {
    rpo_index: Vec<Option<usize>>,
    rpo: Vec<BlockId>,
    preds: Vec<Vec<BlockId>>,
    idom: Vec<usize>,
}

impl DomInfo {
    fn compute(func: &IrFunction) -> Self {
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

        Self {
            rpo_index,
            rpo,
            preds,
            idom,
        }
    }

    #[inline]
    fn is_reachable(&self, b: BlockId) -> bool {
        self.rpo_index.get(b.index()).copied().flatten().is_some()
    }

    fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (Some(a_rpo), Some(mut cur)) = (
            self.rpo_index.get(a.index()).copied().flatten(),
            self.rpo_index.get(b.index()).copied().flatten(),
        ) else {
            return false;
        };
        while cur > a_rpo {
            let next = self.idom[cur];
            if next == cur || next == usize::MAX {
                break;
            }
            cur = next;
        }
        cur == a_rpo
    }
}

fn verify_function(
    module: &IrModule,
    func: &IrFunction,
    has_early_depth: bool,
) -> Result<(), VerifyError> {
    if func.blocks.is_empty() {
        return Err(VerifyError::EmptyFunction { func: func.id });
    }
    if func.ret_ty.index() >= module.types.len() {
        return Err(VerifyError::InvalidTypeId {
            func: func.id,
            block: BlockId(0),
            ty: func.ret_ty,
        });
    }
    for &p in &func.params {
        if p.index() >= module.values.len() {
            return Err(VerifyError::InvalidValueId {
                func: func.id,
                block: BlockId(0),
                value: p,
            });
        }
    }
    for lv in &func.local_vars {
        if lv.pointee_ty.index() >= module.types.len() {
            return Err(VerifyError::InvalidTypeId {
                func: func.id,
                block: BlockId(0),
                ty: lv.pointee_ty,
            });
        }
        if lv.value.index() >= module.values.len() {
            return Err(VerifyError::InvalidValueId {
                func: func.id,
                block: BlockId(0),
                value: lv.value,
            });
        }
        if let Some(init) = lv.initializer
            && init.index() >= module.values.len()
        {
            return Err(VerifyError::InvalidValueId {
                func: func.id,
                block: BlockId(0),
                value: init,
            });
        }
    }

    let block_count = func.blocks.len();
    for block in &func.blocks {
        for &inst_id in &block.insts {
            if inst_id.index() >= func.insts.len() {
                return Err(VerifyError::InvalidInstId {
                    func: func.id,
                    block: block.id,
                    inst: inst_id,
                });
            }
            if let Some(res) = func.inst(inst_id).result
                && res.index() >= module.values.len()
            {
                return Err(VerifyError::InvalidValueId {
                    func: func.id,
                    block: block.id,
                    value: res,
                });
            }
        }
        let Some(term) = &block.terminator else {
            return Err(VerifyError::MissingTerminator {
                func: func.id,
                block: block.id,
            });
        };
        let mut bad_target = None;
        let mut entry_pred = false;
        term.for_each_successor(|target| {
            if target.index() >= block_count {
                bad_target = Some(target);
            } else if target == BlockId(0) {
                entry_pred = true;
            }
        });
        if let Some(target) = bad_target {
            return Err(VerifyError::InvalidBlockTarget {
                func: func.id,
                block: block.id,
                target,
            });
        }
        if entry_pred {
            return Err(VerifyError::EntryBlockHasPredecessor {
                func: func.id,
                entry: BlockId(0),
                pred: block.id,
            });
        }
    }

    let dom = DomInfo::compute(func);

    let mut inst_pos: Vec<(BlockId, usize)> = vec![(BlockId(u32::MAX), usize::MAX); func.insts.len()];
    for block in &func.blocks {
        for (pos, &inst_id) in block.insts.iter().enumerate() {
            inst_pos[inst_id.index()] = (block.id, pos);
        }
    }

    verify_reducibility_and_merges(func, &dom)?;

    for &block_id in &dom.rpo {
        let block = func.block(block_id);
        let mut seen_non_phi = false;

        for (pos, &inst_id) in block.insts.iter().enumerate() {
            let inst = func.inst(inst_id);

            if has_early_depth
                && module.stage == ShaderStage::Fragment
                && matches!(inst.op, Op::DemoteToHelperInvocation)
            {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block: block_id,
                    detail: "EarlyFragmentTests cannot be combined with OpDemoteToHelperInvocation"
                        .to_string(),
                });
            }

            if let Op::Phi(incoming) = &inst.op {
                if block_id == BlockId(0) {
                    return Err(VerifyError::PhiInEntryBlock {
                        func: func.id,
                        block: block_id,
                        inst: inst_id,
                    });
                }
                if seen_non_phi {
                    return Err(VerifyError::PhiNotAtBlockStart {
                        func: func.id,
                        block: block_id,
                        inst: inst_id,
                    });
                }
                let res_val = inst.result.ok_or_else(|| VerifyError::TypeMismatch {
                    func: func.id,
                    block: block_id,
                    inst: Some(inst_id),
                    detail: "OpPhi must produce a result value".to_string(),
                })?;
                verify_phi_incoming(
                    module,
                    func,
                    &dom,
                    &inst_pos,
                    block_id,
                    inst_id,
                    module.value_ty(res_val),
                    incoming,
                )?;
            } else {
                seen_non_phi = true;
            }

            verify_uniform_cf(
                module,
                func.id,
                block_id,
                block.is_lane_divergent_guard,
                inst_id,
                &inst.op,
            )?;

            let mut dom_err = None;
            inst.op.for_each_non_phi_operand(|val| {
                if dom_err.is_none()
                    && let Err(e) = check_value_dominates(
                        module,
                        func.id,
                        &dom,
                        &inst_pos,
                        block_id,
                        Some((inst_id, pos)),
                        val,
                    )
                {
                    dom_err = Some(e);
                }
            });
            if let Some(e) = dom_err {
                return Err(e);
            }

            verify_inst_types_and_contracts(module, func, block_id, inst_id)?;
        }

        if let Some(term) = &block.terminator {
            if has_early_depth
                && module.stage == ShaderStage::Fragment
                && matches!(term, Terminator::Kill)
            {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block: block_id,
                    detail: "EarlyFragmentTests cannot be combined with OpKill".to_string(),
                });
            }
            let mut term_err = None;
            term.for_each_operand(|val| {
                if term_err.is_none()
                    && let Err(e) = check_value_dominates(
                        module,
                        func.id,
                        &dom,
                        &inst_pos,
                        block_id,
                        None,
                        val,
                    )
                {
                    term_err = Some(e);
                }
            });
            if let Some(e) = term_err {
                return Err(e);
            }
            verify_terminator_types(module, func, block_id, term)?;
        }
    }

    Ok(())
}

/// Computes Tarjan SCCs over reachable blocks and rejects irreducible CFGs, unmarked back-edges,
/// and invalid `SelectionMerge` / `LoopMerge` targets.
fn verify_reducibility_and_merges(func: &IrFunction, dom: &DomInfo) -> Result<(), VerifyError> {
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
fn verify_phi_incoming(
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

fn check_value_dominates(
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

fn verify_uniform_cf(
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

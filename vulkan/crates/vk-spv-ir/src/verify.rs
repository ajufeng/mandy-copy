//! Structural SSA, dominance, CFG reducibility, merge, Logical-Wave-Uniform CF, and type verifier.

use rustc_hash::FxHashSet;
use thiserror::Error;

use crate::caps::ShaderStage;
use crate::ir::{
    ConstValue, IrFunction, IrModule, Op, SpecConstDefault, Terminator, ValueDef,
};
use crate::types::{
    BlockId, ExecutionMode, FuncId, InstId, IrType, MemoryModel, StorageClass, TypeId, ValueId,
};
use crate::verify_cfg::{
    DomInfo, check_value_dominates, verify_phi_incoming, verify_reducibility_and_merges,
    verify_uniform_cf,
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

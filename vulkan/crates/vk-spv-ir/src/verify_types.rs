//! Instruction & terminator type checking and stage/memory-model contract checks.

use crate::caps::ShaderStage;
use crate::ir::{IrFunction, IrModule, Terminator, ValueDef};
use crate::op::Op;
use crate::types::{
    AddressingModel, BlockId, InstId, IrType, MemoryModel, MemorySemantics, Scope, StorageClass,
    TypeId,
};
use crate::verify::VerifyError;

pub(crate) fn verify_terminator_types(
    module: &IrModule,
    func: &IrFunction,
    block: BlockId,
    term: &Terminator,
) -> Result<(), VerifyError> {
    match term {
        Terminator::BranchConditional { cond, .. } => {
            if *module.ty(module.value_ty(*cond)) != IrType::Bool {
                return Err(VerifyError::TypeMismatch {
                    func: func.id,
                    block,
                    inst: None,
                    detail: "BranchConditional condition must have Bool type".to_string(),
                });
            }
        }
        Terminator::Switch { selector, .. } => {
            // Switch case literals are encoded as 32-bit words; restrict selector to <= 32-bit int.
            if !matches!(
                module.ty(module.value_ty(*selector)),
                IrType::Int {
                    width: 8 | 16 | 32,
                    ..
                }
            ) {
                return Err(VerifyError::TypeMismatch {
                    func: func.id,
                    block,
                    inst: None,
                    detail: "Switch selector must be an 8-, 16-, or 32-bit integer scalar"
                        .to_string(),
                });
            }
        }
        Terminator::Return => {
            if *module.ty(func.ret_ty) != IrType::Void {
                return Err(VerifyError::TypeMismatch {
                    func: func.id,
                    block,
                    inst: None,
                    detail: "Return used in non-void function".to_string(),
                });
            }
        }
        Terminator::ReturnValue(val) => {
            let val_ty = module.value_ty(*val);
            if val_ty != func.ret_ty {
                return Err(VerifyError::TypeMismatch {
                    func: func.id,
                    block,
                    inst: None,
                    detail: format!(
                        "ReturnValue type {:?} does not match function return type {:?}",
                        val_ty, func.ret_ty
                    ),
                });
            }
        }
        Terminator::Kill => {
            if module.stage != ShaderStage::Fragment {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "OpKill is only valid in Fragment shaders".to_string(),
                });
            }
        }
        Terminator::Branch(_) | Terminator::Unreachable => {}
    }
    Ok(())
}

fn int_vec_shape(module: &IrModule, ty: TypeId) -> Option<u8> {
    match module.ty(ty) {
        IrType::Int { .. } => Some(1),
        IrType::Vec { elem, len } if matches!(module.ty(*elem), IrType::Int { .. }) => Some(*len),
        _ => None,
    }
}

fn is_int_or_int_vec(module: &IrModule, ty: TypeId) -> bool {
    int_vec_shape(module, ty).is_some()
}

fn is_float_or_float_vec(module: &IrModule, ty: TypeId) -> bool {
    match module.ty(ty) {
        IrType::Float { .. } => true,
        IrType::Vec { elem, .. } => matches!(module.ty(*elem), IrType::Float { .. }),
        _ => false,
    }
}

fn is_bool_matching_shape(module: &IrModule, operand_ty: TypeId, bool_ty: TypeId) -> bool {
    match (module.ty(operand_ty), module.ty(bool_ty)) {
        (IrType::Vec { len: n1, .. }, IrType::Vec { elem, len: n2 }) => {
            n1 == n2 && *module.ty(*elem) == IrType::Bool
        }
        (IrType::Vec { .. }, _) | (_, IrType::Vec { .. }) => false,
        (_, IrType::Bool) => true,
        _ => false,
    }
}

pub(crate) fn check_vmm_scope_and_semantics(
    module: &IrModule,
    func: &IrFunction,
    block: BlockId,
    scope: Scope,
    sem: MemorySemantics,
) -> Result<(), VerifyError> {
    if module.memory_model != MemoryModel::Vulkan {
        let vmm_only = MemorySemantics::MAKE_AVAILABLE
            .union(MemorySemantics::MAKE_VISIBLE)
            .union(MemorySemantics::VOLATILE);
        if (sem.bits() & vmm_only.bits()) != 0 {
            return Err(VerifyError::ContractViolation {
                func: func.id,
                block,
                detail: "MakeAvailable/MakeVisible/Volatile memory semantics require MemoryModel::Vulkan"
                    .to_string(),
            });
        }
        if scope == Scope::QueueFamily {
            return Err(VerifyError::ContractViolation {
                func: func.id,
                block,
                detail: "Scope::QueueFamily requires MemoryModel::Vulkan".to_string(),
            });
        }
    }
    Ok(())
}

pub(crate) fn check_psb_access(
    module: &IrModule,
    func: &IrFunction,
    block: BlockId,
    storage_class: StorageClass,
    aligned: Option<u32>,
    op_name: &str,
) -> Result<(), VerifyError> {
    if storage_class == StorageClass::PhysicalStorageBuffer {
        if module.addressing_model != AddressingModel::PhysicalStorageBuffer64 {
            return Err(VerifyError::ContractViolation {
                func: func.id,
                block,
                detail: format!(
                    "PhysicalStorageBuffer {op_name} requires AddressingModel::PhysicalStorageBuffer64"
                ),
            });
        }
        match aligned {
            Some(a) if a > 0 && a.is_power_of_two() => {}
            Some(a) => {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: format!(
                        "PhysicalStorageBuffer {op_name} alignment {a} must be a non-zero power of two"
                    ),
                });
            }
            None => {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: format!(
                        "PhysicalStorageBuffer {op_name} must specify Aligned memory access"
                    ),
                });
            }
        }
    }
    Ok(())
}

pub(crate) fn traverse_access_chain(
    module: &IrModule,
    mut cur_ty: TypeId,
    indices: &[crate::types::ValueId],
    err: &impl Fn(String) -> VerifyError,
) -> Result<TypeId, VerifyError> {
    for &idx_val in indices {
        if !module.ty(module.value_ty(idx_val)).is_int_scalar() {
            return Err(err(
                "AccessChain index must be an integer scalar".to_string(),
            ));
        }
        cur_ty = match module.ty(cur_ty) {
            IrType::Array { elem, .. }
            | IrType::RuntimeArray { elem, .. }
            | IrType::Vec { elem, .. } => *elem,
            IrType::Struct(st) => {
                let member_idx = match module.value(idx_val).def {
                    ValueDef::Const(crate::ir::ConstValue::Int(v)) => v as usize,
                    _ => {
                        return Err(err(
                            "AccessChain index into Struct must be a constant integer".to_string(),
                        ));
                    }
                };
                st.members
                    .get(member_idx)
                    .ok_or_else(|| {
                        err(format!(
                            "AccessChain struct member index {} out of bounds",
                            member_idx
                        ))
                    })?
                    .ty
            }
            other => {
                return Err(err(format!(
                    "AccessChain cannot index into non-composite type {:?}",
                    other
                )));
            }
        };
    }
    Ok(cur_ty)
}

pub(crate) fn verify_inst_types_and_contracts(
    module: &IrModule,
    func: &IrFunction,
    block: BlockId,
    inst_id: InstId,
) -> Result<(), VerifyError> {
    let inst = func.inst(inst_id);
    let err = |detail: String| VerifyError::TypeMismatch {
        func: func.id,
        block,
        inst: Some(inst_id),
        detail,
    };
    let require_res = || {
        inst.result
            .map(|v| module.value_ty(v))
            .ok_or_else(|| err("instruction requires a result value".to_string()))
    };

    match &inst.op {
        Op::Phi(_) => {}

        Op::Select {
            cond,
            true_val,
            false_val,
        } => {
            let res_ty = require_res()?;
            let t_ty = module.value_ty(*true_val);
            let f_ty = module.value_ty(*false_val);
            let c_ty = module.value_ty(*cond);
            if t_ty != res_ty || f_ty != res_ty {
                return Err(err(format!(
                    "Select true/false types ({:?}, {:?}) must match result {:?}",
                    t_ty, f_ty, res_ty
                )));
            }
            if !is_bool_matching_shape(module, res_ty, c_ty) && *module.ty(c_ty) != IrType::Bool {
                return Err(err(
                    "Select condition must be Bool or matching Bool vector".to_string(),
                ));
            }
        }

        Op::CompositeConstruct(elems) => {
            let res_ty = require_res()?;
            match module.ty(res_ty) {
                IrType::Vec { elem, len } => {
                    let mut count = 0u8;
                    for &v in elems {
                        let vt = module.value_ty(v);
                        if vt == *elem {
                            count = count.saturating_add(1);
                        } else if let IrType::Vec { elem: ve, len: vl } = module.ty(vt)
                            && *ve == *elem
                        {
                            count = count.saturating_add(*vl);
                        } else {
                            return Err(err(format!(
                                "CompositeConstruct vector operand {:?} incompatible with {:?}",
                                vt, res_ty
                            )));
                        }
                    }
                    if count != *len {
                        return Err(err(format!(
                            "CompositeConstruct produced {} components for vec{}",
                            count, len
                        )));
                    }
                }
                IrType::Struct(st) => {
                    if elems.len() != st.members.len() {
                        return Err(err("CompositeConstruct struct arity mismatch".to_string()));
                    }
                    for (&v, m) in elems.iter().zip(st.members.iter()) {
                        if module.value_ty(v) != m.ty {
                            return Err(err("CompositeConstruct struct member type mismatch".to_string()));
                        }
                    }
                }
                IrType::Array { elem, .. } => {
                    for &v in elems {
                        if module.value_ty(v) != *elem {
                            return Err(err("CompositeConstruct array element type mismatch".to_string()));
                        }
                    }
                }
                _ => return Err(err("CompositeConstruct result must be composite".to_string())),
            }
        }

        Op::CompositeExtract { composite, indices } => {
            let res_ty = require_res()?;
            let mut cur = module.value_ty(*composite);
            for &idx in indices {
                cur = match module.ty(cur) {
                    IrType::Vec { elem, len } if idx < *len as u32 => *elem,
                    IrType::Array { elem, .. } => *elem,
                    IrType::Struct(st) => st
                        .members
                        .get(idx as usize)
                        .ok_or_else(|| err(format!("CompositeExtract index {idx} out of bounds")))?
                        .ty,
                    _ => return Err(err("CompositeExtract invalid composite or index".to_string())),
                };
            }
            if cur != res_ty {
                return Err(err(format!(
                    "CompositeExtract result {:?} does not match extracted type {:?}",
                    res_ty, cur
                )));
            }
        }

        Op::CompositeInsert {
            object,
            composite,
            indices,
        } => {
            let res_ty = require_res()?;
            let comp_ty = module.value_ty(*composite);
            if res_ty != comp_ty {
                return Err(err("CompositeInsert result must match composite type".to_string()));
            }
            let mut cur = comp_ty;
            for &idx in indices {
                cur = match module.ty(cur) {
                    IrType::Vec { elem, len } if idx < *len as u32 => *elem,
                    IrType::Array { elem, .. } => *elem,
                    IrType::Struct(st) => st
                        .members
                        .get(idx as usize)
                        .ok_or_else(|| err(format!("CompositeInsert index {idx} out of bounds")))?
                        .ty,
                    _ => return Err(err("CompositeInsert invalid composite or index".to_string())),
                };
            }
            if module.value_ty(*object) != cur {
                return Err(err("CompositeInsert object type mismatch".to_string()));
            }
        }

        Op::VectorShuffle { v1, v2, components } => {
            let res_ty = require_res()?;
            match (
                module.ty(module.value_ty(*v1)),
                module.ty(module.value_ty(*v2)),
                module.ty(res_ty),
            ) {
                (
                    IrType::Vec { elem: e1, len: l1 },
                    IrType::Vec { elem: e2, len: l2 },
                    IrType::Vec { elem: er, len: lr },
                ) if e1 == e2 && e1 == er && components.len() == *lr as usize => {
                    let total = (*l1 as u32) + (*l2 as u32);
                    for &c in components {
                        if c != u32::MAX && c >= total {
                            return Err(err(format!("VectorShuffle component {c} out of range")));
                        }
                    }
                }
                _ => return Err(err("VectorShuffle operand/result type mismatch".to_string())),
            }
        }

        Op::IAdd(a, b)
        | Op::ISub(a, b)
        | Op::IMul(a, b)
        | Op::UDiv(a, b)
        | Op::SDiv(a, b)
        | Op::UMod(a, b)
        | Op::SMod(a, b)
        | Op::SRem(a, b)
        | Op::BitwiseAnd(a, b)
        | Op::BitwiseOr(a, b)
        | Op::BitwiseXor(a, b) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            let b_ty = module.value_ty(*b);
            if !is_int_or_int_vec(module, res_ty) || a_ty != res_ty || b_ty != res_ty {
                return Err(err(format!(
                    "integer binary op expects identical integer types, got res={:?}, a={:?}, b={:?}",
                    res_ty, a_ty, b_ty
                )));
            }
        }

        Op::ShiftLeftLogical(a, b)
        | Op::ShiftRightLogical(a, b)
        | Op::ShiftRightArithmetic(a, b) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            let b_ty = module.value_ty(*b);
            let res_shape = int_vec_shape(module, res_ty);
            let b_shape = int_vec_shape(module, b_ty);
            if res_shape.is_none() || a_ty != res_ty || b_shape != res_shape {
                return Err(err(format!(
                    "shift op expects matching integer shapes, got res={:?}, a={:?}, b={:?}",
                    res_ty, a_ty, b_ty
                )));
            }
        }

        Op::FAdd(a, b) | Op::FSub(a, b) | Op::FMul(a, b) | Op::FDiv(a, b) | Op::FRem(a, b) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            let b_ty = module.value_ty(*b);
            if !is_float_or_float_vec(module, res_ty) || a_ty != res_ty || b_ty != res_ty {
                return Err(err(format!(
                    "float binary op expects matching float types, got res={:?}, a={:?}, b={:?}",
                    res_ty, a_ty, b_ty
                )));
            }
        }

        Op::IEqual(a, b)
        | Op::INotEqual(a, b)
        | Op::ULessThan(a, b)
        | Op::ULessThanEqual(a, b)
        | Op::UGreaterThan(a, b)
        | Op::UGreaterThanEqual(a, b)
        | Op::SLessThan(a, b)
        | Op::SLessThanEqual(a, b)
        | Op::SGreaterThan(a, b)
        | Op::SGreaterThanEqual(a, b) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            let b_ty = module.value_ty(*b);
            if a_ty != b_ty
                || !is_int_or_int_vec(module, a_ty)
                || !is_bool_matching_shape(module, a_ty, res_ty)
            {
                return Err(err(format!(
                    "integer comparison type mismatch: a={:?}, b={:?}, res={:?}",
                    a_ty, b_ty, res_ty
                )));
            }
        }

        Op::FOrdEqual(a, b)
        | Op::FOrdNotEqual(a, b)
        | Op::FUnordNotEqual(a, b)
        | Op::FOrdLessThan(a, b)
        | Op::FUnordLessThan(a, b)
        | Op::FOrdLessThanEqual(a, b)
        | Op::FOrdGreaterThan(a, b)
        | Op::FUnordGreaterThan(a, b)
        | Op::FOrdGreaterThanEqual(a, b) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            let b_ty = module.value_ty(*b);
            if a_ty != b_ty
                || !is_float_or_float_vec(module, a_ty)
                || !is_bool_matching_shape(module, a_ty, res_ty)
            {
                return Err(err(format!(
                    "float comparison type mismatch: a={:?}, b={:?}, res={:?}",
                    a_ty, b_ty, res_ty
                )));
            }
        }

        Op::LogicalEqual(a, b)
        | Op::LogicalNotEqual(a, b)
        | Op::LogicalOr(a, b)
        | Op::LogicalAnd(a, b) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            let b_ty = module.value_ty(*b);
            if a_ty != res_ty || b_ty != res_ty || !is_bool_matching_shape(module, res_ty, res_ty) {
                return Err(err(format!(
                    "logical binary op expects matching Bool types, got a={:?}, b={:?}, res={:?}",
                    a_ty, b_ty, res_ty
                )));
            }
        }

        Op::LogicalNot(a) => {
            let res_ty = require_res()?;
            let a_ty = module.value_ty(*a);
            if a_ty != res_ty || !is_bool_matching_shape(module, res_ty, res_ty) {
                return Err(err("LogicalNot expects Bool or Bool vector".to_string()));
            }
        }

        Op::Bitcast(src) => {
            let res_ty = require_res()?;
            let src_ty = module.value_ty(*src);
            let w_src = module.type_bit_width(src_ty);
            let w_res = module.type_bit_width(res_ty);
            if w_src.is_none() || w_src != w_res {
                return Err(err(format!(
                    "Bitcast bit-width mismatch: src={:?} ({:?}b) -> res={:?} ({:?}b)",
                    src_ty, w_src, res_ty, w_res
                )));
            }
        }

        _ => {
            crate::verify_types_ext::verify_mem_and_ext_inst(module, func, block, inst_id)?;
        }
    }

    Ok(())
}

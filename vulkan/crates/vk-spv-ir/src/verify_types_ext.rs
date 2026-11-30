//! Memory, atomic, image, stage-specific, and function-call type & contract verification.

use crate::caps::ShaderStage;
use crate::ir::{IrFunction, IrModule};
use crate::op::Op;
use crate::types::{BlockId, InstId, IrType, MemoryModel, StorageClass};
use crate::verify::VerifyError;
use crate::verify_types::{
    check_psb_access, check_vmm_scope_and_semantics, traverse_access_chain,
};

pub(crate) fn verify_mem_and_ext_inst(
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
    let require_void = || {
        if inst.result.is_some() {
            Err(err(
                "void instruction must not produce a result value".to_string(),
            ))
        } else {
            Ok(())
        }
    };

    match &inst.op {
        Op::Load { ptr, access } => {
            let res_ty = require_res()?;
            if access.uses_vulkan_memory_model() && module.memory_model != MemoryModel::Vulkan {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "Load uses VulkanMemoryModel flags but module memory_model is Glsl450"
                        .to_string(),
                });
            }
            if access.make_pointer_available.is_some() {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "MakePointerAvailable is invalid on OpLoad (use MakePointerVisible)"
                        .to_string(),
                });
            }
            let ptr_ty = module.value_ty(*ptr);
            match module.ty(ptr_ty) {
                IrType::Pointer {
                    storage_class,
                    pointee,
                    ..
                } => {
                    if *pointee != res_ty {
                        return Err(err(format!(
                            "Load result type {:?} does not match pointer pointee {:?}",
                            res_ty, pointee
                        )));
                    }
                    check_psb_access(module, func, block, *storage_class, access.aligned, "Load")?;
                }
                _ => return Err(err(format!("Load operand {:?} is not a pointer", ptr))),
            }
        }

        Op::Store { ptr, value, access } => {
            require_void()?;
            if access.uses_vulkan_memory_model() && module.memory_model != MemoryModel::Vulkan {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "Store uses VulkanMemoryModel flags but module memory_model is Glsl450"
                        .to_string(),
                });
            }
            if access.make_pointer_visible.is_some() {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "MakePointerVisible is invalid on OpStore (use MakePointerAvailable)"
                        .to_string(),
                });
            }
            let ptr_ty = module.value_ty(*ptr);
            let val_ty = module.value_ty(*value);
            match module.ty(ptr_ty) {
                IrType::Pointer {
                    storage_class,
                    pointee,
                    ..
                } => {
                    if *pointee != val_ty {
                        return Err(err(format!(
                            "Store value type {:?} does not match pointer pointee {:?}",
                            val_ty, pointee
                        )));
                    }
                    check_psb_access(module, func, block, *storage_class, access.aligned, "Store")?;
                }
                _ => return Err(err(format!("Store target {:?} is not a pointer", ptr))),
            }
        }

        Op::AccessChain { base, indices } => {
            let res_ty = require_res()?;
            let (base_sc, pointee) = match module.ty(module.value_ty(*base)) {
                IrType::Pointer {
                    storage_class,
                    pointee,
                    ..
                } => (*storage_class, *pointee),
                _ => return Err(err("AccessChain base must be a pointer".to_string())),
            };
            let cur_ty = traverse_access_chain(module, pointee, indices, &err)?;
            match module.ty(res_ty) {
                IrType::Pointer {
                    storage_class,
                    pointee,
                    ..
                } if *storage_class == base_sc && *pointee == cur_ty => {}
                _ => {
                    return Err(err(format!(
                        "AccessChain result type {:?} does not match expected Pointer({:?}, {:?})",
                        res_ty, base_sc, cur_ty
                    )));
                }
            }
        }

        Op::PtrAccessChain {
            base,
            element,
            indices,
        } => {
            let res_ty = require_res()?;
            if !module.ty(module.value_ty(*element)).is_int_scalar() {
                return Err(err(
                    "PtrAccessChain element must be an integer scalar".to_string(),
                ));
            }
            let (base_sc, pointee) = match module.ty(module.value_ty(*base)) {
                IrType::Pointer {
                    storage_class,
                    pointee,
                    ..
                } => (*storage_class, *pointee),
                _ => return Err(err("PtrAccessChain base must be a pointer".to_string())),
            };
            let cur_ty = traverse_access_chain(module, pointee, indices, &err)?;
            match module.ty(res_ty) {
                IrType::Pointer {
                    storage_class,
                    pointee,
                    ..
                } if *storage_class == base_sc && *pointee == cur_ty => {}
                _ => {
                    return Err(err(format!(
                        "PtrAccessChain result type {:?} does not match expected Pointer({:?}, {:?})",
                        res_ty, base_sc, cur_ty
                    )));
                }
            }
        }

        Op::ControlBarrier {
            mem_scope,
            semantics,
            ..
        }
        | Op::MemoryBarrier {
            mem_scope,
            semantics,
        } => {
            require_void()?;
            check_vmm_scope_and_semantics(module, func, block, *mem_scope, *semantics)?;
        }

        Op::AtomicLoad {
            ptr,
            scope,
            semantics,
        } => {
            let res_ty = require_res()?;
            check_vmm_scope_and_semantics(module, func, block, *scope, *semantics)?;
            match module.ty(module.value_ty(*ptr)) {
                IrType::Pointer { pointee, .. } if *pointee == res_ty => {}
                _ => {
                    return Err(err(
                        "AtomicLoad pointer pointee must match result".to_string(),
                    ));
                }
            }
        }

        Op::AtomicStore {
            ptr,
            scope,
            semantics,
            value,
        } => {
            require_void()?;
            check_vmm_scope_and_semantics(module, func, block, *scope, *semantics)?;
            let val_ty = module.value_ty(*value);
            match module.ty(module.value_ty(*ptr)) {
                IrType::Pointer { pointee, .. } if *pointee == val_ty => {}
                _ => {
                    return Err(err(
                        "AtomicStore pointer pointee must match value".to_string(),
                    ));
                }
            }
        }

        Op::AtomicCompareExchange {
            ptr,
            scope,
            equal_sem,
            unequal_sem,
            value,
            comparator,
        } => {
            let res_ty = require_res()?;
            check_vmm_scope_and_semantics(module, func, block, *scope, *equal_sem)?;
            check_vmm_scope_and_semantics(module, func, block, *scope, *unequal_sem)?;
            let val_ty = module.value_ty(*value);
            let cmp_ty = module.value_ty(*comparator);
            match module.ty(module.value_ty(*ptr)) {
                IrType::Pointer { pointee, .. }
                    if *pointee == res_ty && val_ty == res_ty && cmp_ty == res_ty => {}
                _ => {
                    return Err(err(
                        "AtomicCompareExchange pointer/value/comparator must match result"
                            .to_string(),
                    ));
                }
            }
        }

        Op::AtomicIAdd {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicISub {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicExchange {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicSMin {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicUMin {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicSMax {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicUMax {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicAnd {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicOr {
            ptr,
            scope,
            semantics,
            value,
        }
        | Op::AtomicXor {
            ptr,
            scope,
            semantics,
            value,
        } => {
            let res_ty = require_res()?;
            check_vmm_scope_and_semantics(module, func, block, *scope, *semantics)?;
            let val_ty = module.value_ty(*value);
            match module.ty(module.value_ty(*ptr)) {
                IrType::Pointer { pointee, .. } if *pointee == res_ty && val_ty == res_ty => {}
                _ => {
                    return Err(err(format!(
                        "Atomic op pointer pointee and value {:?} must match result {:?}",
                        val_ty, res_ty
                    )));
                }
            }
        }

        Op::ImageTexelPointer { image_ptr, .. } => {
            let res_ty = require_res()?;
            match module.ty(module.value_ty(*image_ptr)) {
                IrType::Pointer { pointee, .. } => match module.ty(*pointee) {
                    IrType::Image(img) => match module.ty(res_ty) {
                        IrType::Pointer {
                            storage_class: StorageClass::Image,
                            pointee: res_elem,
                            ..
                        } if *res_elem == img.sampled_type => {}
                        _ => {
                            return Err(err(
                                "ImageTexelPointer must return Pointer(Image, sampled_type)"
                                    .to_string(),
                            ));
                        }
                    },
                    _ => {
                        return Err(err(
                            "ImageTexelPointer base must point to Image".to_string(),
                        ));
                    }
                },
                _ => {
                    return Err(err(
                        "ImageTexelPointer base must be a pointer".to_string(),
                    ));
                }
            }
        }

        Op::ImageSampleImplicitLod { operands, .. }
        | Op::ImageSampleDrefImplicitLod { operands, .. } => {
            let _ = require_res()?;
            if module.stage != ShaderStage::Fragment {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "ImageSampleImplicitLod is only valid in Fragment shaders".to_string(),
                });
            }
            if operands.uses_vulkan_memory_model() && module.memory_model != MemoryModel::Vulkan {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "ImageOperands uses VulkanMemoryModel flags under Glsl450".to_string(),
                });
            }
        }

        Op::ImageQueryLod { .. } => {
            if module.stage != ShaderStage::Fragment {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "ImageQueryLod is only valid in Fragment shaders".to_string(),
                });
            }
        }

        Op::ImageRead { operands, .. } => {
            let _ = require_res()?;
            if operands.uses_vulkan_memory_model() && module.memory_model != MemoryModel::Vulkan {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "ImageRead uses VulkanMemoryModel flags under Glsl450".to_string(),
                });
            }
            if operands.make_texel_available.is_some() {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "MakeTexelAvailable is invalid on OpImageRead (use MakeTexelVisible)"
                        .to_string(),
                });
            }
        }

        Op::ImageWrite { operands, .. } => {
            require_void()?;
            if operands.uses_vulkan_memory_model() && module.memory_model != MemoryModel::Vulkan {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "ImageWrite uses VulkanMemoryModel flags under Glsl450".to_string(),
                });
            }
            if operands.make_texel_visible.is_some() {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "MakeTexelVisible is invalid on OpImageWrite (use MakeTexelAvailable)"
                        .to_string(),
                });
            }
        }

        Op::ImageSampleExplicitLod { operands, .. }
        | Op::ImageSampleDrefExplicitLod { operands, .. }
        | Op::ImageFetch { operands, .. }
        | Op::ImageGather { operands, .. }
        | Op::ImageDrefGather { operands, .. } => {
            let _ = require_res()?;
            if operands.uses_vulkan_memory_model() && module.memory_model != MemoryModel::Vulkan {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "ImageOperands uses VulkanMemoryModel flags under Glsl450".to_string(),
                });
            }
        }

        Op::DemoteToHelperInvocation => {
            require_void()?;
            if module.stage != ShaderStage::Fragment {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "DemoteToHelperInvocation is only valid in Fragment shaders"
                        .to_string(),
                });
            }
        }

        Op::IsHelperInvocationEXT => {
            if module.stage != ShaderStage::Fragment {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "IsHelperInvocationEXT is only valid in Fragment shaders".to_string(),
                });
            }
            let res_ty = require_res()?;
            if *module.ty(res_ty) != IrType::Bool {
                return Err(err("IsHelperInvocationEXT must return Bool".to_string()));
            }
        }

        Op::SetMeshOutputsEXT {
            vertex_count,
            primitive_count,
        } => {
            require_void()?;
            if module.stage != ShaderStage::Mesh {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "SetMeshOutputsEXT is only valid in Mesh shaders".to_string(),
                });
            }
            if *module.ty(module.value_ty(*vertex_count)) != IrType::U32
                || *module.ty(module.value_ty(*primitive_count)) != IrType::U32
            {
                return Err(err(
                    "SetMeshOutputsEXT vertex_count and primitive_count must be U32".to_string(),
                ));
            }
        }

        Op::EmitVertex | Op::EndPrimitive => {
            require_void()?;
            if module.stage != ShaderStage::Geometry {
                return Err(VerifyError::ContractViolation {
                    func: func.id,
                    block,
                    detail: "EmitVertex/EndPrimitive are only valid in Geometry shaders"
                        .to_string(),
                });
            }
        }

        Op::FunctionCall { func: callee, args } => {
            if callee.index() >= module.functions.len() {
                return Err(VerifyError::InvalidFuncId {
                    func: func.id,
                    block,
                    callee: *callee,
                });
            }
            let callee_fn = module.func(*callee);
            let res_ty = require_res()?;
            if res_ty != callee_fn.ret_ty {
                return Err(err(format!(
                    "FunctionCall result type {:?} does not match callee {:?} return type {:?}",
                    res_ty, callee, callee_fn.ret_ty
                )));
            }
            if args.len() != callee_fn.params.len() {
                return Err(err(format!(
                    "FunctionCall to {:?} expected {} args, got {}",
                    callee,
                    callee_fn.params.len(),
                    args.len()
                )));
            }
            for (&arg, &param) in args.iter().zip(callee_fn.params.iter()) {
                if module.value_ty(arg) != module.value_ty(param) {
                    return Err(err(format!(
                        "FunctionCall arg type {:?} does not match param type {:?}",
                        module.value_ty(arg),
                        module.value_ty(param)
                    )));
                }
            }
        }

        _ => {}
    }

    Ok(())
}

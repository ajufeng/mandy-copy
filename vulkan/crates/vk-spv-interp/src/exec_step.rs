//! Single-lane SPIR-V instruction execution helper for [`crate::exec`].

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::InterpError;
use crate::alu::eval_pure_op;
use crate::decode::{ParsedModule, SpvType, spv};
use crate::exec::{CallFrame, Invocation, resolve_operand};
use crate::exec_atomic::{
    eval_atomic, extract_align_from_mem_ops, extract_fcoord, extract_icoord, image_dim_and_arrayed,
};
use crate::exec_mem::{InvMemContext, eval_access_chain, eval_load, eval_store};
use crate::glsl::eval_glsl_ext;
use crate::image::normalize_texel_coord;
use crate::memory::{DispatchEnv, MemoryState};
use crate::value::{Addr, PointerVal, Scalar, Value};

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_single_lane(
    inv: &mut Invocation,
    opcode: u16,
    word_offset: usize,
    ops: &[u32],
    module: &ParsedModule,
    const_cache: &FxHashMap<u32, Value>,
    env: &DispatchEnv,
    mem: &mut MemoryState,
    ctx: &InvMemContext<'_>,
    steps: u64,
) -> Result<(), InterpError> {
    match opcode {
        spv::op::SELECTION_MERGE | spv::op::LOOP_MERGE | spv::op::MEMORY_BARRIER | spv::op::NOP => {
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::UNDEF => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, module.poison_for_type(res_ty));
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::VARIABLE => {
            let ptr_ty = ops[0];
            let res_id = ops[1];
            let sc = ops[2];
            let pointee_ty = match module.types.get(&ptr_ty) {
                Some(SpvType::Pointer { pointee, .. }) => *pointee,
                _ => return Err(InterpError::MissingId(ptr_ty)),
            };
            let init_val = if let Some(&init_id) = ops.get(3) {
                resolve_operand(inv, init_id, const_cache, module)?
            } else {
                module.zero_value(pointee_ty, &env.spec_overrides)?
            };
            let frame_idx = inv.call_stack.len() - 1;
            let frame = inv.call_stack.last_mut().unwrap();
            frame.locals.insert(res_id, init_val);
            frame.values.insert(
                res_id,
                Value::Pointer(PointerVal {
                    storage_class: sc,
                    ptr_ty,
                    base_id: res_id,
                    pointee_ty,
                    frame_idx,
                    addr: Addr::Path(SmallVec::new()),
                }),
            );
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::ACCESS_CHAIN | spv::op::IN_BOUNDS_ACCESS_CHAIN | spv::op::PTR_ACCESS_CHAIN => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let base = resolve_operand(inv, ops[2], const_cache, module)?;
            let mut idxs = SmallVec::<[Value; 4]>::new();
            for &id in &ops[3..] {
                idxs.push(resolve_operand(inv, id, const_cache, module)?);
            }
            let ptr = eval_access_chain(
                opcode == spv::op::PTR_ACCESS_CHAIN,
                res_ty,
                &base,
                &idxs,
                module,
                &env.spec_overrides,
                ctx.lane_id,
            )?;
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, ptr);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::LOAD => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let ptr = resolve_operand(inv, ops[2], const_cache, module)?;
            let align = extract_align_from_mem_ops(ops, 3);
            let val = eval_load(
                res_ty,
                &ptr,
                align,
                module,
                &env.spec_overrides,
                mem,
                &inv.call_stack,
                &inv.private_vars,
                &inv.output_vars,
                ctx,
            )?;
            let frame_mut = inv.call_stack.last_mut().unwrap();
            frame_mut.values.insert(res_id, val);
            frame_mut.inst_idx += 1;
            Ok(())
        }

        spv::op::STORE => {
            let ptr = resolve_operand(inv, ops[0], const_cache, module)?;
            let val = resolve_operand(inv, ops[1], const_cache, module)?;
            let align = extract_align_from_mem_ops(ops, 2);
            eval_store(
                &ptr,
                &val,
                align,
                module,
                &env.spec_overrides,
                mem,
                &mut inv.call_stack,
                &mut inv.private_vars,
                &mut inv.output_vars,
                &mut inv.location_outputs,
                &mut inv.frag_depth,
                ctx,
            )?;
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_TEXEL_POINTER => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let img_ptr = resolve_operand(inv, ops[2], const_cache, module)?;
            let coord_v = resolve_operand(inv, ops[3], const_cache, module)?;
            let sample_v = resolve_operand(inv, ops[4], const_cache, module)?;
            if img_ptr.is_poison() || coord_v.is_poison() || sample_v.is_poison() {
                return Err(InterpError::PoisonTrap {
                    context: "OpImageTexelPointer",
                    lane: ctx.lane_id,
                });
            }
            let Value::Pointer(p) = img_ptr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpImageTexelPointer",
                    detail: format!("expected image pointer, got {img_ptr:?}"),
                });
            };
            let (set, binding) = module.get_set_binding(p.base_id).unwrap_or((0, 0));
            let array_idx = match &p.addr {
                Addr::Path(path) => path.first().copied().unwrap_or(0),
                _ => 0,
            };
            let (dim, arrayed) = image_dim_and_arrayed(module, p.pointee_ty);
            let pointee_ty = match module.types.get(&res_ty) {
                Some(SpvType::Pointer { pointee, .. }) => *pointee,
                _ => 0,
            };
            let texel_ptr = Value::Pointer(PointerVal {
                storage_class: spv::sc::IMAGE,
                ptr_ty: res_ty,
                base_id: p.base_id,
                pointee_ty,
                frame_idx: 0,
                addr: Addr::Texel {
                    set,
                    binding,
                    array_idx,
                    coord: normalize_texel_coord(extract_icoord(&coord_v), dim, arrayed),
                    sample: sample_v.as_u32().unwrap_or(0),
                },
            });
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, texel_ptr);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::ATOMIC_LOAD
        | spv::op::ATOMIC_STORE
        | spv::op::ATOMIC_EXCHANGE
        | spv::op::ATOMIC_COMPARE_EXCHANGE
        | spv::op::ATOMIC_I_INCREMENT
        | spv::op::ATOMIC_I_DECREMENT
        | spv::op::ATOMIC_I_ADD
        | spv::op::ATOMIC_I_SUB
        | spv::op::ATOMIC_S_MIN
        | spv::op::ATOMIC_U_MIN
        | spv::op::ATOMIC_S_MAX
        | spv::op::ATOMIC_U_MAX
        | spv::op::ATOMIC_AND
        | spv::op::ATOMIC_OR
        | spv::op::ATOMIC_XOR => {
            let (res_ty, res_id, ptr_id, val_id, cmp_id) = match opcode {
                spv::op::ATOMIC_STORE => (None, None, ops[0], Some(ops[3]), None),
                spv::op::ATOMIC_LOAD
                | spv::op::ATOMIC_I_INCREMENT
                | spv::op::ATOMIC_I_DECREMENT => (Some(ops[0]), Some(ops[1]), ops[2], None, None),
                spv::op::ATOMIC_COMPARE_EXCHANGE => {
                    (Some(ops[0]), Some(ops[1]), ops[2], Some(ops[6]), Some(ops[7]))
                }
                _ => (Some(ops[0]), Some(ops[1]), ops[2], Some(ops[5]), None),
            };
            let ptr = resolve_operand(inv, ptr_id, const_cache, module)?;
            let v_op = val_id
                .map(|id| resolve_operand(inv, id, const_cache, module))
                .transpose()?;
            let c_op = cmp_id
                .map(|id| resolve_operand(inv, id, const_cache, module))
                .transpose()?;
            let res = eval_atomic(
                opcode,
                res_ty,
                &ptr,
                v_op.as_ref(),
                c_op.as_ref(),
                module,
                mem,
                ctx,
            )?;
            let frame = inv.call_stack.last_mut().unwrap();
            if let (Some(rid), Some(rv)) = (res_id, res) {
                frame.values.insert(rid, rv);
            }
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::SAMPLED_IMAGE => {
            let res_id = ops[1];
            let img = resolve_operand(inv, ops[2], const_cache, module)?;
            let samp = resolve_operand(inv, ops[3], const_cache, module)?;
            let val = match (img, samp) {
                (Value::Image(i), Value::Sampler(s)) => Value::SampledImage(i, s),
                _ => Value::Poison,
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_SAMPLE_IMPLICIT_LOD
        | spv::op::IMAGE_SAMPLE_EXPLICIT_LOD
        | spv::op::IMAGE_GATHER => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let simg = resolve_operand(inv, ops[2], const_cache, module)?;
            let coord = resolve_operand(inv, ops[3], const_cache, module)?;
            let val = if simg.is_poison() || coord.is_poison() {
                module.poison_for_type(res_ty)
            } else if let Value::SampledImage(iref, _) = simg {
                let (dim, arrayed) = image_dim_and_arrayed(module, iref.image_ty);
                let rty = module.types.get(&res_ty).ok_or(InterpError::MissingId(res_ty))?;
                match mem.images.get(&(iref.set, iref.binding, iref.array_idx)) {
                    Some(img) => {
                        img.sample_nearest(extract_fcoord(&coord), dim, arrayed, res_ty, rty, module)
                    }
                    None => module.zero_value(res_ty, &env.spec_overrides)?,
                }
            } else {
                module.poison_for_type(res_ty)
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
        | spv::op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
        | spv::op::IMAGE_DREF_GATHER => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let simg = resolve_operand(inv, ops[2], const_cache, module)?;
            let coord = resolve_operand(inv, ops[3], const_cache, module)?;
            let dref_v = resolve_operand(inv, ops[4], const_cache, module)?;
            let is_gather = opcode == spv::op::IMAGE_DREF_GATHER;
            let val = if simg.is_poison() || coord.is_poison() || dref_v.is_poison() {
                module.poison_for_type(res_ty)
            } else if let Value::SampledImage(iref, _) = simg {
                let dref = dref_v.as_f32().unwrap_or(0.0);
                let (dim, arrayed) = image_dim_and_arrayed(module, iref.image_ty);
                let cmp = match mem.images.get(&(iref.set, iref.binding, iref.array_idx)) {
                    Some(img) => img.sample_dref_nearest(extract_fcoord(&coord), dim, arrayed, dref),
                    None => 0.0,
                };
                if is_gather {
                    Value::Composite(vec![Value::F32(cmp); 4])
                } else {
                    Value::F32(cmp)
                }
            } else {
                module.poison_for_type(res_ty)
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_FETCH | spv::op::IMAGE_READ => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let img_v = resolve_operand(inv, ops[2], const_cache, module)?;
            let coord = resolve_operand(inv, ops[3], const_cache, module)?;
            let val = if img_v.is_poison() || coord.is_poison() {
                module.poison_for_type(res_ty)
            } else if let Value::Image(iref) = img_v {
                let (dim, arrayed) = image_dim_and_arrayed(module, iref.image_ty);
                let nc = normalize_texel_coord(extract_icoord(&coord), dim, arrayed);
                let rty = module.types.get(&res_ty).ok_or(InterpError::MissingId(res_ty))?;
                match mem.images.get(&(iref.set, iref.binding, iref.array_idx)) {
                    Some(img) => img.read_texel_typed(nc, res_ty, rty, module),
                    None => module.zero_value(res_ty, &env.spec_overrides)?,
                }
            } else {
                module.poison_for_type(res_ty)
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_WRITE => {
            let img_v = resolve_operand(inv, ops[0], const_cache, module)?;
            let coord = resolve_operand(inv, ops[1], const_cache, module)?;
            let texel = resolve_operand(inv, ops[2], const_cache, module)?;
            if img_v.is_poison() || coord.is_poison() {
                return Err(InterpError::PoisonTrap {
                    context: "OpImageWrite",
                    lane: ctx.lane_id,
                });
            }
            if !inv.is_helper {
                if texel.is_poison() && ctx.trap_on_poison_store {
                    return Err(InterpError::PoisonTrap {
                        context: "OpImageWrite",
                        lane: ctx.lane_id,
                    });
                }
                if let Value::Image(iref) = img_v {
                    let (dim, arrayed) = image_dim_and_arrayed(module, iref.image_ty);
                    let nc = normalize_texel_coord(extract_icoord(&coord), dim, arrayed);
                    if let Some(img) = mem.images.get_mut(&(iref.set, iref.binding, iref.array_idx)) {
                        img.write_texel(nc, &texel);
                    }
                }
            }
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_QUERY_SIZE | spv::op::IMAGE_QUERY_SIZE_LOD => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let img_v = resolve_operand(inv, ops[2], const_cache, module)?;
            let val = if let Value::Image(iref) = img_v
                && let Some(img) = mem.images.get(&(iref.set, iref.binding, iref.array_idx))
            {
                match module.types.get(&res_ty) {
                    Some(SpvType::Int { .. }) => Value::U32(img.width),
                    Some(SpvType::Vector { count: 2, .. }) => Value::uvec2([img.width, img.height]),
                    Some(SpvType::Vector { count: 3, .. }) => {
                        Value::uvec3([img.width, img.height, img.depth_or_layers])
                    }
                    _ => Value::U32(img.width),
                }
            } else {
                module.zero_value(res_ty, &env.spec_overrides)?
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_QUERY_LEVELS => {
            let res_id = ops[1];
            let img_v = resolve_operand(inv, ops[2], const_cache, module)?;
            let lvls = if let Value::Image(iref) = img_v
                && let Some(img) = mem.images.get(&(iref.set, iref.binding, iref.array_idx))
            {
                img.mip_levels
            } else {
                1
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, Value::U32(lvls));
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::IMAGE_QUERY_LOD => {
            let res_id = ops[1];
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(
                res_id,
                Value::Vec(smallvec::smallvec![Scalar::F32(0.0), Scalar::F32(0.0)]),
            );
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::DEMOTE_TO_HELPER_INVOCATION => {
            inv.is_helper = true;
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::IS_HELPER_INVOCATION_EXT => {
            let res_id = ops[1];
            let is_h = inv.is_helper;
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, Value::Bool(is_h));
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::SET_MESH_OUTPUTS_EXT => {
            let vc = resolve_operand(inv, ops[0], const_cache, module)?;
            let pc = resolve_operand(inv, ops[1], const_cache, module)?;
            if vc.is_poison() || pc.is_poison() {
                return Err(InterpError::PoisonTrap {
                    context: "OpSetMeshOutputsEXT",
                    lane: ctx.lane_id,
                });
            }
            mem.mesh_output.set_mesh_outputs_called = true;
            mem.mesh_output.vertex_count = vc.as_u32();
            mem.mesh_output.primitive_count = pc.as_u32();
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::EMIT_VERTEX => {
            mem.geometry_output.vertices.push(inv.location_outputs.clone());
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::END_PRIMITIVE => {
            let cur = mem.geometry_output.vertices.len();
            mem.geometry_output.primitive_ends.push(cur);
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            Ok(())
        }

        spv::op::READ_CLOCK_KHR => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let val = match module.types.get(&res_ty) {
                Some(SpvType::Vector { .. }) => Value::uvec2([steps as u32, (steps >> 32) as u32]),
                _ => Value::U64(steps),
            };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::EXT_INST => {
            let res_ty = ops[0];
            let res_id = ops[1];
            let ext_set = ops[2];
            let ext_op = ops[3];
            let ext_name = module
                .ext_inst_imports
                .get(&ext_set)
                .map(String::as_str)
                .unwrap_or("<unknown>");
            if ext_name != "GLSL.std.450" {
                return Err(InterpError::UnsupportedExtInst {
                    ext: ext_name.to_string(),
                    op: ext_op,
                });
            }
            let mut args = SmallVec::<[Value; 4]>::new();
            for &aid in &ops[4..] {
                args.push(resolve_operand(inv, aid, const_cache, module)?);
            }
            let val = eval_glsl_ext(ext_op, res_ty, &args, module)?;
            let frame = inv.call_stack.last_mut().unwrap();
            frame.values.insert(res_id, val);
            frame.inst_idx += 1;
            Ok(())
        }

        spv::op::FUNCTION_CALL => {
            let res_id = ops[1];
            let callee_id = ops[2];
            let callee = module
                .functions
                .get(&callee_id)
                .ok_or(InterpError::MissingId(callee_id))?;
            let entry_blk = callee
                .blocks
                .first()
                .ok_or_else(|| InterpError::Decode(format!("callee %{callee_id} has no blocks")))?
                .label_id;
            let mut callee_vals = FxHashMap::default();
            for (idx, &(param_id, _)) in callee.params.iter().enumerate() {
                let arg_id = *ops.get(3 + idx).ok_or_else(|| {
                    InterpError::Decode(format!("OpFunctionCall %{callee_id} missing arg {idx}"))
                })?;
                callee_vals.insert(param_id, resolve_operand(inv, arg_id, const_cache, module)?);
            }
            inv.call_stack.last_mut().unwrap().inst_idx += 1;
            inv.call_stack.push(CallFrame {
                func_id: callee_id,
                current_block: entry_blk,
                prev_block: 0,
                inst_idx: 0,
                values: callee_vals,
                locals: FxHashMap::default(),
                ret_dest: Some(res_id),
            });
            Ok(())
        }

        spv::op::BRANCH => {
            let target = ops[0];
            let frame = inv.call_stack.last_mut().unwrap();
            frame.prev_block = frame.current_block;
            frame.current_block = target;
            frame.inst_idx = 0;
            Ok(())
        }

        spv::op::BRANCH_CONDITIONAL => {
            let cond = resolve_operand(inv, ops[0], const_cache, module)?;
            if cond.is_poison() {
                return Err(InterpError::PoisonTrap {
                    context: "OpBranchConditional",
                    lane: ctx.lane_id,
                });
            }
            let b = cond.as_bool().ok_or_else(|| InterpError::TypeMismatch {
                context: "OpBranchConditional",
                detail: format!("expected bool, got {cond:?}"),
            })?;
            let target = if b { ops[1] } else { ops[2] };
            let frame = inv.call_stack.last_mut().unwrap();
            frame.prev_block = frame.current_block;
            frame.current_block = target;
            frame.inst_idx = 0;
            Ok(())
        }

        spv::op::SWITCH => {
            let sel = resolve_operand(inv, ops[0], const_cache, module)?;
            if sel.is_poison() {
                return Err(InterpError::PoisonTrap {
                    context: "OpSwitch",
                    lane: ctx.lane_id,
                });
            }
            let is_64 = matches!(sel, Value::U64(_) | Value::I64(_));
            let sv = sel.as_u64().unwrap_or(0);
            let mut target = ops[1];
            let mut k = 2;
            if is_64 {
                while k + 2 < ops.len() {
                    let lit = (ops[k] as u64) | ((ops[k + 1] as u64) << 32);
                    if lit == sv {
                        target = ops[k + 2];
                        break;
                    }
                    k += 3;
                }
            } else {
                while k + 1 < ops.len() {
                    if ops[k] as u64 == sv {
                        target = ops[k + 1];
                        break;
                    }
                    k += 2;
                }
            }
            let frame = inv.call_stack.last_mut().unwrap();
            frame.prev_block = frame.current_block;
            frame.current_block = target;
            frame.inst_idx = 0;
            Ok(())
        }

        spv::op::RETURN => {
            let popped = inv.call_stack.pop().unwrap();
            if inv.call_stack.is_empty() {
                inv.final_values = popped.values;
                inv.alive = false;
            }
            Ok(())
        }

        spv::op::RETURN_VALUE => {
            let val = resolve_operand(inv, ops[0], const_cache, module)?;
            let popped = inv.call_stack.pop().unwrap();
            if let Some(caller) = inv.call_stack.last_mut() {
                if let Some(dst) = popped.ret_dest {
                    caller.values.insert(dst, val);
                }
            } else {
                inv.final_values = popped.values;
                inv.alive = false;
            }
            Ok(())
        }

        spv::op::KILL => {
            inv.killed = true;
            inv.is_helper = true;
            inv.alive = false;
            if let Some(popped) = inv.call_stack.pop() {
                inv.final_values = popped.values;
            }
            Ok(())
        }

        spv::op::UNREACHABLE => Err(InterpError::UnreachableExecuted { lane: ctx.lane_id }),

        _ => {
            if ops.len() >= 2
                && let Some(val) = eval_pure_op(opcode, ops[0], ops, module, |id| {
                    resolve_operand(inv, id, const_cache, module)
                })?
            {
                let res_id = ops[1];
                let frame = inv.call_stack.last_mut().unwrap();
                frame.values.insert(res_id, val);
                frame.inst_idx += 1;
                return Ok(());
            }
            Err(InterpError::UnsupportedOpcode {
                opcode,
                word_offset,
            })
        }
    }
}

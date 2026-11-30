//! Access-chain, load, store, built-in input, and stage output helpers for the lockstep VM.

use rustc_hash::FxHashMap;

use crate::InterpError;
use crate::decode::{ParsedModule, SpecOverride, SpvType, spv};
use crate::exec::CallFrame;
use crate::memory::MemoryState;
use crate::value::{Addr, ImageRef, PointerVal, SamplerRef, Scalar, Value};

fn index_as_i128(v: &Value) -> i128 {
    match *v {
        Value::U8(x) => x as i128,
        Value::U16(x) => x as i128,
        Value::U32(x) => x as i128,
        Value::U64(x) => x as i128,
        Value::I8(x) => x as i128,
        Value::I16(x) => x as i128,
        Value::I32(x) => x as i128,
        Value::I64(x) => x as i128,
        _ => 0,
    }
}

/// Per-invocation context passed into memory/output operations.
#[derive(Clone, Debug)]
pub struct InvMemContext<'a> {
    pub index: usize,
    pub lane_id: u32,
    pub subgroup_id: u32,
    pub num_subgroups: u32,
    pub local_id: [u32; 3],
    pub global_id: [u32; 3],
    pub local_index: u32,
    pub initial_is_helper: bool,
    pub is_helper: bool,
    pub exec_model: u32,
    pub local_size: [u32; 3],
    pub workgroup_id: [u32; 3],
    pub num_workgroups: [u32; 3],
    pub subgroup_size: u32,
    pub base_vertex: u32,
    pub base_instance: u32,
    pub draw_index: u32,
    pub frag_coord: [f32; 4],
    pub location_inputs: &'a FxHashMap<(u32, u32), Value>,
    pub check_workgroup_races: bool,
    pub trap_on_poison_store: bool,
}

pub fn eval_access_chain(
    is_ptr_chain: bool,
    result_ptr_ty: u32,
    base_val: &Value,
    idx_vals: &[Value],
    module: &ParsedModule,
    spec: &FxHashMap<u32, SpecOverride>,
    lane: u32,
) -> Result<Value, InterpError> {
    if base_val.is_poison() || idx_vals.iter().any(Value::is_poison) {
        return Err(InterpError::PoisonTrap {
            context: "OpAccessChain",
            lane,
        });
    }
    let Value::Pointer(base_ptr) = base_val else {
        return Err(InterpError::TypeMismatch {
            context: "OpAccessChain",
            detail: format!("expected pointer base, got {base_val:?}"),
        });
    };
    let result_pointee = match module.types.get(&result_ptr_ty) {
        Some(SpvType::Pointer { pointee, .. }) => *pointee,
        _ => base_ptr.pointee_ty,
    };

    match &base_ptr.addr {
        Addr::ByteOffset(start_off) => {
            let mut off = *start_off;
            let mut cur_ty = base_ptr.pointee_ty;
            let mut iter = idx_vals.iter();

            if is_ptr_chain
                && let Some(elem_idx) = iter.next()
            {
                let stride = module
                    .get_array_stride(base_ptr.ptr_ty)
                    .or_else(|| module.get_array_stride(result_ptr_ty))
                    .or_else(|| module.type_byte_size(cur_ty, spec))
                    .unwrap_or(4);
                let step = index_as_i128(elem_idx);
                off = off.wrapping_add((step.wrapping_mul(stride as i128)) as u64);
            }

            for iv in iter {
                let idx = index_as_i128(iv);
                match module.types.get(&cur_ty) {
                    Some(SpvType::Struct { members }) => {
                        let m_idx = u32::try_from(idx).map_err(|_| InterpError::OutOfBounds {
                            space: "StructMember",
                            addr: idx as u64,
                            size: 1,
                            limit: members.len(),
                        })?;
                        let m_off = module.struct_member_offset(cur_ty, m_idx, spec).unwrap_or(0);
                        off = off.wrapping_add(m_off);
                        cur_ty = *members.get(m_idx as usize).ok_or(InterpError::OutOfBounds {
                            space: "StructMember",
                            addr: m_idx as u64,
                            size: 1,
                            limit: members.len(),
                        })?;
                    }
                    Some(SpvType::Array { elem, .. }) | Some(SpvType::RuntimeArray { elem }) => {
                        let stride = module
                            .get_array_stride(cur_ty)
                            .or_else(|| module.type_byte_size(*elem, spec))
                            .unwrap_or(4);
                        off = off.wrapping_add((idx.wrapping_mul(stride as i128)) as u64);
                        cur_ty = *elem;
                    }
                    Some(SpvType::Vector { elem, .. }) => {
                        let esz = module.type_byte_size(*elem, spec).unwrap_or(4);
                        off = off.wrapping_add((idx.wrapping_mul(esz as i128)) as u64);
                        cur_ty = *elem;
                    }
                    Some(SpvType::Matrix { col, .. }) => {
                        let csz = module.type_byte_size(*col, spec).unwrap_or(16);
                        off = off.wrapping_add((idx.wrapping_mul(csz as i128)) as u64);
                        cur_ty = *col;
                    }
                    _ => break,
                }
            }

            Ok(Value::Pointer(PointerVal {
                storage_class: base_ptr.storage_class,
                ptr_ty: result_ptr_ty,
                base_id: base_ptr.base_id,
                pointee_ty: result_pointee,
                frame_idx: base_ptr.frame_idx,
                addr: Addr::ByteOffset(off),
            }))
        }
        Addr::Path(base_path) => {
            let mut path = base_path.clone();
            let mut iter = idx_vals.iter();
            if is_ptr_chain {
                let _ = iter.next();
            }
            for iv in iter {
                path.push(iv.as_u32().unwrap_or(0));
            }
            Ok(Value::Pointer(PointerVal {
                storage_class: base_ptr.storage_class,
                ptr_ty: result_ptr_ty,
                base_id: base_ptr.base_id,
                pointee_ty: result_pointee,
                frame_idx: base_ptr.frame_idx,
                addr: Addr::Path(path),
            }))
        }
        Addr::Texel { .. } => Err(InterpError::TypeMismatch {
            context: "OpAccessChain",
            detail: "cannot access-chain into texel pointer".to_string(),
        }),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_load(
    result_ty: u32,
    ptr_val: &Value,
    align: u32,
    module: &ParsedModule,
    spec: &FxHashMap<u32, SpecOverride>,
    mem: &mut MemoryState,
    call_stack: &[CallFrame],
    privates: &FxHashMap<u32, Value>,
    outputs: &FxHashMap<u32, Value>,
    ctx: &InvMemContext<'_>,
) -> Result<Value, InterpError> {
    if ptr_val.is_poison() {
        return Err(InterpError::PoisonTrap {
            context: "OpLoad",
            lane: ctx.lane_id,
        });
    }
    let Value::Pointer(ptr) = ptr_val else {
        return Err(InterpError::TypeMismatch {
            context: "OpLoad",
            detail: format!("expected pointer, got {ptr_val:?}"),
        });
    };

    match ptr.storage_class {
        spv::sc::PHYSICAL_STORAGE_BUFFER => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpLoad(PSB)",
                    detail: "non-byte-offset PSB pointer".to_string(),
                });
            };
            let sz = module.type_byte_size(result_ty, spec).unwrap_or(4) as usize;
            let buf = mem.find_psb(addr, sz)?;
            buf.read_value(module, spec, "PhysicalStorageBuffer", result_ty, addr, align)
        }
        spv::sc::PUSH_CONSTANT => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpLoad(PushConstant)",
                    detail: "non-byte-offset PushConstant pointer".to_string(),
                });
            };
            mem.push_constants
                .read_value(module, spec, "PushConstant", result_ty, addr, align)
        }
        spv::sc::UNIFORM => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpLoad(Uniform)",
                    detail: "non-byte-offset Uniform pointer".to_string(),
                });
            };
            let key = module.get_set_binding(ptr.base_id).unwrap_or((0, 0));
            let buf = mem.uniform_buffers.get(&key).ok_or(InterpError::OutOfBounds {
                space: "Uniform",
                addr,
                size: 4,
                limit: 0,
            })?;
            buf.read_value(module, spec, "Uniform", result_ty, addr, align)
        }
        spv::sc::STORAGE_BUFFER => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpLoad(StorageBuffer)",
                    detail: "non-byte-offset StorageBuffer pointer".to_string(),
                });
            };
            let key = module.get_set_binding(ptr.base_id).unwrap_or((0, 0));
            let buf = mem.storage_buffers.get(&key).ok_or(InterpError::OutOfBounds {
                space: "StorageBuffer",
                addr,
                size: 4,
                limit: 0,
            })?;
            buf.read_value(module, spec, "StorageBuffer", result_ty, addr, align)
        }
        spv::sc::WORKGROUP => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpLoad(Workgroup)",
                    detail: "non-byte-offset Workgroup pointer".to_string(),
                });
            };
            let sz = module.type_byte_size(result_ty, spec).unwrap_or(4) as usize;
            let wg = mem
                .workgroup
                .get_mut(&ptr.base_id)
                .ok_or(InterpError::MissingId(ptr.base_id))?;
            wg.buffer.check_bounds("Workgroup", addr, sz, align)?;
            wg.record_read(addr, sz, ctx.local_index, ctx.check_workgroup_races)?;
            wg.buffer
                .read_value(module, spec, "Workgroup", result_ty, addr, align)
        }
        spv::sc::FUNCTION => {
            let root = call_stack
                .get(ptr.frame_idx)
                .and_then(|f| f.locals.get(&ptr.base_id))
                .or_else(|| call_stack.iter().rev().find_map(|f| f.locals.get(&ptr.base_id)))
                .ok_or(InterpError::MissingId(ptr.base_id))?;
            extract_logical(root, &ptr.addr)
        }
        spv::sc::PRIVATE => {
            let root = privates.get(&ptr.base_id).ok_or(InterpError::MissingId(ptr.base_id))?;
            extract_logical(root, &ptr.addr)
        }
        spv::sc::OUTPUT => {
            let root = outputs.get(&ptr.base_id).ok_or(InterpError::MissingId(ptr.base_id))?;
            extract_logical(root, &ptr.addr)
        }
        spv::sc::INPUT => eval_input_load(ptr, module, spec, ctx),
        spv::sc::UNIFORM_CONSTANT => {
            let (set, binding) = module.get_set_binding(ptr.base_id).unwrap_or((0, 0));
            let array_idx = match &ptr.addr {
                Addr::Path(p) => p.first().copied().unwrap_or(0),
                _ => 0,
            };
            match module.types.get(&result_ty) {
                Some(SpvType::Image { .. }) => Ok(Value::Image(ImageRef {
                    set,
                    binding,
                    array_idx,
                    image_ty: result_ty,
                })),
                Some(SpvType::Sampler) => Ok(Value::Sampler(SamplerRef {
                    set,
                    binding,
                    array_idx,
                })),
                _ => Ok(Value::Poison),
            }
        }
        other => Err(InterpError::TypeMismatch {
            context: "OpLoad",
            detail: format!("unsupported storage class {other}"),
        }),
    }
}

fn extract_logical(root: &Value, addr: &Addr) -> Result<Value, InterpError> {
    match addr {
        Addr::Path(p) if p.is_empty() => Ok(root.clone()),
        Addr::Path(p) => root.extract_path(p).ok_or_else(|| InterpError::OutOfBounds {
            space: "LogicalVar",
            addr: p[0] as u64,
            size: 1,
            limit: 0,
        }),
        _ => Ok(root.clone()),
    }
}

fn eval_input_load(
    ptr: &PointerVal,
    module: &ParsedModule,
    spec: &FxHashMap<u32, SpecOverride>,
    ctx: &InvMemContext<'_>,
) -> Result<Value, InterpError> {
    let val = if let Some(bi) = module.get_builtin(ptr.base_id) {
        eval_builtin_value(bi, ctx)
    } else if let Some(loc) = module.get_location(ptr.base_id) {
        ctx.location_inputs
            .get(&(ctx.index as u32, loc))
            .cloned()
            .unwrap_or_else(|| {
                let gty = module
                    .globals
                    .get(&ptr.base_id)
                    .map(|g| g.pointee_ty)
                    .unwrap_or(ptr.pointee_ty);
                module.zero_value(gty, spec).unwrap_or(Value::U32(0))
            })
    } else {
        let gty = module
            .globals
            .get(&ptr.base_id)
            .map(|g| g.pointee_ty)
            .unwrap_or(ptr.pointee_ty);
        module.zero_value(gty, spec)?
    };
    extract_logical(&val, &ptr.addr)
}

pub fn eval_builtin_value(bi: u32, ctx: &InvMemContext<'_>) -> Value {
    let mask_to_uvec4 = |m: u128| -> Value {
        Value::uvec4([m as u32, (m >> 32) as u32, (m >> 64) as u32, (m >> 96) as u32])
    };
    let eq = 1u128.checked_shl(ctx.lane_id).unwrap_or(0);
    let lt = eq.wrapping_sub(1);
    let le = lt | eq;
    match bi {
        spv::builtin::GLOBAL_INVOCATION_ID => Value::uvec3(ctx.global_id),
        spv::builtin::LOCAL_INVOCATION_ID => Value::uvec3(ctx.local_id),
        spv::builtin::LOCAL_INVOCATION_INDEX => Value::U32(ctx.local_index),
        spv::builtin::WORKGROUP_ID => Value::uvec3(ctx.workgroup_id),
        spv::builtin::NUM_WORKGROUPS => Value::uvec3(ctx.num_workgroups),
        spv::builtin::WORKGROUP_SIZE => Value::uvec3(ctx.local_size),
        spv::builtin::SUBGROUP_SIZE => Value::U32(ctx.subgroup_size),
        spv::builtin::NUM_SUBGROUPS => Value::U32(ctx.num_subgroups),
        spv::builtin::SUBGROUP_ID => Value::U32(ctx.subgroup_id),
        spv::builtin::SUBGROUP_LOCAL_INVOCATION_ID => Value::U32(ctx.lane_id),
        spv::builtin::SUBGROUP_EQ_MASK => mask_to_uvec4(eq),
        spv::builtin::SUBGROUP_LT_MASK => mask_to_uvec4(lt),
        spv::builtin::SUBGROUP_LE_MASK => mask_to_uvec4(le),
        spv::builtin::SUBGROUP_GT_MASK => mask_to_uvec4(!le),
        spv::builtin::SUBGROUP_GE_MASK => mask_to_uvec4(!lt),
        spv::builtin::FRAG_COORD => Value::vec4(ctx.frag_coord),
        spv::builtin::HELPER_INVOCATION => Value::Bool(ctx.initial_is_helper),
        spv::builtin::FRONT_FACING => Value::Bool(true),
        spv::builtin::SAMPLE_ID => Value::I32(0),
        spv::builtin::LAYER => Value::I32(0),
        spv::builtin::SAMPLE_MASK => Value::Composite(vec![Value::U32(1)]),
        spv::builtin::VERTEX_INDEX => Value::U32(ctx.index as u32 + ctx.base_vertex),
        spv::builtin::INSTANCE_INDEX => Value::U32(ctx.base_instance),
        spv::builtin::BASE_VERTEX => Value::U32(ctx.base_vertex),
        spv::builtin::BASE_INSTANCE => Value::U32(ctx.base_instance),
        spv::builtin::DRAW_INDEX => Value::U32(ctx.draw_index),
        spv::builtin::BARY_COORD_KHR => Value::Vec(smallvec::smallvec![
            Scalar::F32(1.0),
            Scalar::F32(0.0),
            Scalar::F32(0.0)
        ]),
        spv::builtin::BARY_COORD_NO_PERSP_KHR => Value::Vec(smallvec::smallvec![
            Scalar::F32(0.5),
            Scalar::F32(0.25),
            Scalar::F32(0.25)
        ]),
        _ => Value::U32(0),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_store(
    ptr_val: &Value,
    val: &Value,
    align: u32,
    module: &ParsedModule,
    spec: &FxHashMap<u32, SpecOverride>,
    mem: &mut MemoryState,
    call_stack: &mut [CallFrame],
    privates: &mut FxHashMap<u32, Value>,
    outputs: &mut FxHashMap<u32, Value>,
    location_outputs: &mut FxHashMap<u32, Value>,
    frag_depth: &mut Option<f32>,
    ctx: &InvMemContext<'_>,
) -> Result<(), InterpError> {
    if ptr_val.is_poison() {
        return Err(InterpError::PoisonTrap {
            context: "OpStore",
            lane: ctx.lane_id,
        });
    }
    let Value::Pointer(ptr) = ptr_val else {
        return Err(InterpError::TypeMismatch {
            context: "OpStore",
            detail: format!("expected pointer, got {ptr_val:?}"),
        });
    };

    if ctx.is_helper
        && matches!(
            ptr.storage_class,
            spv::sc::PHYSICAL_STORAGE_BUFFER
                | spv::sc::STORAGE_BUFFER
                | spv::sc::WORKGROUP
                | spv::sc::OUTPUT
                | spv::sc::IMAGE
        )
    {
        return Ok(());
    }

    match ptr.storage_class {
        spv::sc::PHYSICAL_STORAGE_BUFFER => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpStore(PSB)",
                    detail: "non-byte-offset PSB pointer".to_string(),
                });
            };
            let sz = module.type_byte_size(ptr.pointee_ty, spec).unwrap_or(4) as usize;
            let buf = mem.find_psb_mut(addr, sz)?;
            buf.write_value(
                module,
                spec,
                "PhysicalStorageBuffer",
                ptr.pointee_ty,
                addr,
                align,
                val,
                ctx.trap_on_poison_store,
                ctx.lane_id,
            )
        }
        spv::sc::STORAGE_BUFFER => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpStore(StorageBuffer)",
                    detail: "non-byte-offset StorageBuffer pointer".to_string(),
                });
            };
            let key = module.get_set_binding(ptr.base_id).unwrap_or((0, 0));
            let buf = mem.storage_buffers.get_mut(&key).ok_or(InterpError::OutOfBounds {
                space: "StorageBuffer",
                addr,
                size: 4,
                limit: 0,
            })?;
            buf.write_value(
                module,
                spec,
                "StorageBuffer",
                ptr.pointee_ty,
                addr,
                align,
                val,
                ctx.trap_on_poison_store,
                ctx.lane_id,
            )
        }
        spv::sc::WORKGROUP => {
            let Addr::ByteOffset(addr) = ptr.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpStore(Workgroup)",
                    detail: "non-byte-offset Workgroup pointer".to_string(),
                });
            };
            let sz = module.type_byte_size(ptr.pointee_ty, spec).unwrap_or(4) as usize;
            let wg = mem
                .workgroup
                .get_mut(&ptr.base_id)
                .ok_or(InterpError::MissingId(ptr.base_id))?;
            wg.buffer.check_bounds("Workgroup", addr, sz, align)?;
            wg.record_write(addr, sz, ctx.local_index, ctx.check_workgroup_races)?;
            wg.buffer.write_value(
                module,
                spec,
                "Workgroup",
                ptr.pointee_ty,
                addr,
                align,
                val,
                ctx.trap_on_poison_store,
                ctx.lane_id,
            )
        }
        spv::sc::FUNCTION => {
            let root = if call_stack
                .get(ptr.frame_idx)
                .is_some_and(|f| f.locals.contains_key(&ptr.base_id))
            {
                call_stack[ptr.frame_idx].locals.get_mut(&ptr.base_id)
            } else {
                call_stack
                    .iter_mut()
                    .rev()
                    .find_map(|f| f.locals.get_mut(&ptr.base_id))
            }
            .ok_or(InterpError::MissingId(ptr.base_id))?;
            insert_logical(root, &ptr.addr, val.clone())
        }
        spv::sc::PRIVATE => {
            let root = privates.get_mut(&ptr.base_id).ok_or(InterpError::MissingId(ptr.base_id))?;
            insert_logical(root, &ptr.addr, val.clone())
        }
        spv::sc::OUTPUT => {
            if val.is_poison() && ctx.trap_on_poison_store {
                return Err(InterpError::PoisonTrap {
                    context: "Output",
                    lane: ctx.lane_id,
                });
            }
            if let Some(root) = outputs.get_mut(&ptr.base_id) {
                let _ = insert_logical(root, &ptr.addr, val.clone());
            }
            record_stage_output(ptr, val, module, mem, location_outputs, frag_depth, ctx);
            Ok(())
        }
        other => Err(InterpError::TypeMismatch {
            context: "OpStore",
            detail: format!("cannot store to storage class {other}"),
        }),
    }
}

fn insert_logical(root: &mut Value, addr: &Addr, val: Value) -> Result<(), InterpError> {
    match addr {
        Addr::Path(p) => {
            if !root.insert_path(p, val) {
                return Err(InterpError::OutOfBounds {
                    space: "LogicalVar",
                    addr: p.first().copied().unwrap_or(0) as u64,
                    size: 1,
                    limit: 0,
                });
            }
            Ok(())
        }
        _ => {
            *root = val;
            Ok(())
        }
    }
}

fn record_stage_output(
    ptr: &PointerVal,
    val: &Value,
    module: &ParsedModule,
    mem: &mut MemoryState,
    location_outputs: &mut FxHashMap<u32, Value>,
    frag_depth: &mut Option<f32>,
    ctx: &InvMemContext<'_>,
) {
    if ctx.exec_model == spv::exec_model::MESH_EXT {
        let path: &[u32] = match &ptr.addr {
            Addr::Path(p) => p,
            _ => &[],
        };
        if let Some(bi) = module.get_builtin(ptr.base_id) {
            let idx = path.first().copied().unwrap_or(0);
            match bi {
                spv::builtin::PRIMITIVE_TRIANGLE_INDICES_EXT
                | spv::builtin::PRIMITIVE_LINE_INDICES_EXT
                | spv::builtin::PRIMITIVE_POINT_INDICES_EXT => {
                    let indices = val
                        .to_scalars()
                        .unwrap_or_default()
                        .into_iter()
                        .map(|s| s.as_u64_bits().unwrap_or(0) as u32)
                        .collect();
                    mem.mesh_output.primitive_indices.insert(idx, indices);
                }
                spv::builtin::CULL_PRIMITIVE_EXT => {
                    if let Some(b) = val.as_bool() {
                        mem.mesh_output.cull_primitive.insert(idx, b);
                    }
                }
                spv::builtin::LAYER => {
                    if let Some(v) = val.as_u64() {
                        mem.mesh_output.primitive_layers.insert(idx, v as i32);
                    }
                }
                spv::builtin::VIEWPORT_INDEX => {
                    if let Some(v) = val.as_u64() {
                        mem.mesh_output.primitive_viewports.insert(idx, v as i32);
                    }
                }
                _ => {}
            }
            return;
        }
        if let Some(g) = module.globals.get(&ptr.base_id)
            && let Some(SpvType::Array { elem, .. }) = module.types.get(&g.pointee_ty)
            && path.len() >= 2
            && let Some(bi) = module.get_member_builtin(*elem, path[1])
        {
            let idx = path[0];
            match bi {
                spv::builtin::POSITION => {
                    if let Some(s) = val.to_scalars()
                        && s.len() == 4
                    {
                        mem.mesh_output.vertex_positions.insert(
                            idx,
                            [
                                s[0].as_f64().unwrap_or(0.0) as f32,
                                s[1].as_f64().unwrap_or(0.0) as f32,
                                s[2].as_f64().unwrap_or(0.0) as f32,
                                s[3].as_f64().unwrap_or(0.0) as f32,
                            ],
                        );
                    }
                }
                spv::builtin::CULL_PRIMITIVE_EXT => {
                    if let Some(b) = val.as_bool() {
                        mem.mesh_output.cull_primitive.insert(idx, b);
                    }
                }
                spv::builtin::LAYER => {
                    if let Some(v) = val.as_u64() {
                        mem.mesh_output.primitive_layers.insert(idx, v as i32);
                    }
                }
                spv::builtin::VIEWPORT_INDEX => {
                    if let Some(v) = val.as_u64() {
                        mem.mesh_output.primitive_viewports.insert(idx, v as i32);
                    }
                }
                _ => {}
            }
            return;
        }
        if let Some(loc) = module.get_location(ptr.base_id) {
            let idx = path.first().copied().unwrap_or(0);
            if module.is_per_primitive(ptr.base_id, 0, None) {
                mem.mesh_output.primitive_outputs.insert((idx, loc), val.clone());
            } else {
                mem.mesh_output.vertex_outputs.insert((idx, loc), val.clone());
            }
        }
        return;
    }

    if let Some(loc) = module.get_location(ptr.base_id) {
        location_outputs.insert(loc, val.clone());
    } else if module.get_builtin(ptr.base_id) == Some(spv::builtin::FRAG_DEPTH) {
        *frag_depth = val.as_f32();
    }
}

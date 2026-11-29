//! Atomic execution and image coordinate helpers for the lockstep SPIR-V VM.

use crate::InterpError;
use crate::decode::{ParsedModule, SpvType, spv};
use crate::exec_mem::InvMemContext;
use crate::image::ImageData;
use crate::memory::{AtomicOp, MemoryState};
use crate::value::{Addr, Scalar, Value};

#[allow(clippy::too_many_arguments)]
pub fn eval_atomic(
    opcode: u16,
    result_ty: Option<u32>,
    ptr_val: &Value,
    val_op: Option<&Value>,
    cmp_op: Option<&Value>,
    module: &ParsedModule,
    mem: &mut MemoryState,
    ctx: &InvMemContext<'_>,
) -> Result<Option<Value>, InterpError> {
    if ptr_val.is_poison() {
        return Err(InterpError::PoisonTrap {
            context: "OpAtomic",
            lane: ctx.lane_id,
        });
    }
    if ctx.is_helper {
        return Ok(result_ty.map(|_| Value::Poison));
    }
    if val_op.is_some_and(Value::is_poison) || cmp_op.is_some_and(Value::is_poison) {
        return Err(InterpError::PoisonTrap {
            context: "OpAtomicOperand",
            lane: ctx.lane_id,
        });
    }
    let Value::Pointer(ptr) = ptr_val else {
        return Err(InterpError::TypeMismatch {
            context: "OpAtomic",
            detail: format!("expected pointer, got {ptr_val:?}"),
        });
    };

    let (width, signed) = match module.types.get(&ptr.pointee_ty) {
        Some(SpvType::Int { width, signed }) => (*width, *signed),
        _ => (32, false),
    };
    if !matches!(width, 32 | 64) {
        return Err(InterpError::Decode(format!(
            "unsupported atomic integer width {width}"
        )));
    }
    let byte_len = (width / 8) as usize;

    let wrap = |bits: u64| -> Value {
        Scalar::from_int_bits(width, signed, bits)
            .unwrap_or(Scalar::U32(bits as u32))
            .into_value()
    };

    if let Addr::Texel {
        set,
        binding,
        array_idx,
        coord,
        ..
    } = ptr.addr
    {
        let img = mem
            .images
            .get_mut(&(set, binding, array_idx))
            .ok_or(InterpError::OutOfBounds {
                space: "Image",
                addr: binding as u64,
                size: 1,
                limit: 0,
            })?;
        return eval_texel_atomic(opcode, width, img, coord, val_op, cmp_op, ctx.lane_id, wrap);
    }

    let Addr::ByteOffset(addr) = ptr.addr else {
        return Err(InterpError::TypeMismatch {
            context: "OpAtomic",
            detail: "unsupported logical atomic pointer".to_string(),
        });
    };
    let (space, buf) = match ptr.storage_class {
        spv::sc::PHYSICAL_STORAGE_BUFFER => (
            "PhysicalStorageBuffer",
            mem.find_psb_mut(addr, byte_len)?,
        ),
        spv::sc::STORAGE_BUFFER => {
            let key = module.get_set_binding(ptr.base_id).unwrap_or((0, 0));
            let b = mem.storage_buffers.get_mut(&key).ok_or(InterpError::OutOfBounds {
                space: "StorageBuffer",
                addr,
                size: byte_len,
                limit: 0,
            })?;
            ("StorageBuffer", b)
        }
        spv::sc::WORKGROUP => {
            let wg = mem
                .workgroup
                .get_mut(&ptr.base_id)
                .ok_or(InterpError::MissingId(ptr.base_id))?;
            wg.buffer
                .check_bounds("Workgroup", addr, byte_len, byte_len as u32)?;
            wg.record_atomic(addr, byte_len, ctx.local_index, ctx.check_workgroup_races)?;
            ("Workgroup", &mut wg.buffer)
        }
        other => {
            return Err(InterpError::TypeMismatch {
                context: "OpAtomic",
                detail: format!("atomic unsupported on storage class {other}"),
            });
        }
    };

    match opcode {
        spv::op::ATOMIC_LOAD => {
            let (b, p) = buf.read_bytes(space, addr, byte_len, byte_len as u32)?;
            if p {
                return Ok(Some(Value::Poison));
            }
            let mut tmp = [0u8; 8];
            tmp[..byte_len].copy_from_slice(b);
            Ok(Some(wrap(u64::from_le_bytes(tmp))))
        }
        spv::op::ATOMIC_STORE => {
            let v = val_op.and_then(Value::as_u64).unwrap_or(0);
            buf.write_bytes(
                space,
                addr,
                &v.to_le_bytes()[..byte_len],
                false,
                byte_len as u32,
            )?;
            Ok(None)
        }
        spv::op::ATOMIC_COMPARE_EXCHANGE => {
            let v = val_op.and_then(Value::as_u64).unwrap_or(0);
            let c = cmp_op.and_then(Value::as_u64).unwrap_or(0);
            let old = if width == 64 {
                buf.atomic_cmpxchg_u64(space, addr, c, v, ctx.lane_id)?
            } else {
                buf.atomic_cmpxchg_u32(space, addr, c as u32, v as u32, ctx.lane_id)? as u64
            };
            Ok(Some(wrap(old)))
        }
        _ => {
            let (aop, operand) = atomic_rmw_op_and_val(opcode, val_op)?;
            let old = if width == 64 {
                buf.atomic_rmw_u64(space, addr, aop, operand, ctx.lane_id)?
            } else {
                buf.atomic_rmw_u32(space, addr, aop, operand as u32, ctx.lane_id)? as u64
            };
            Ok(Some(wrap(old)))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_texel_atomic(
    opcode: u16,
    width: u32,
    img: &mut ImageData,
    coord: [i32; 4],
    val_op: Option<&Value>,
    cmp_op: Option<&Value>,
    lane: u32,
    wrap: impl Fn(u64) -> Value,
) -> Result<Option<Value>, InterpError> {
    match opcode {
        spv::op::ATOMIC_LOAD => {
            let old = if width == 64 {
                img.atomic_rmw_u64(coord, AtomicOp::Or, 0, lane)?
            } else {
                img.atomic_rmw_u32(coord, AtomicOp::Or, 0, lane)? as u64
            };
            Ok(Some(wrap(old)))
        }
        spv::op::ATOMIC_STORE => {
            let v = val_op.and_then(Value::as_u64).unwrap_or(0);
            if width == 64 {
                let _ = img.atomic_rmw_u64(coord, AtomicOp::Exchange, v, lane)?;
            } else {
                let _ = img.atomic_rmw_u32(coord, AtomicOp::Exchange, v as u32, lane)?;
            }
            Ok(None)
        }
        spv::op::ATOMIC_COMPARE_EXCHANGE => {
            let v = val_op.and_then(Value::as_u64).unwrap_or(0);
            let c = cmp_op.and_then(Value::as_u64).unwrap_or(0);
            let old = if width == 64 {
                img.atomic_cmpxchg_u64(coord, c, v, lane)?
            } else {
                img.atomic_cmpxchg_u32(coord, c as u32, v as u32, lane)? as u64
            };
            Ok(Some(wrap(old)))
        }
        _ => {
            let (aop, operand) = atomic_rmw_op_and_val(opcode, val_op)?;
            let old = if width == 64 {
                img.atomic_rmw_u64(coord, aop, operand, lane)?
            } else {
                img.atomic_rmw_u32(coord, aop, operand as u32, lane)? as u64
            };
            Ok(Some(wrap(old)))
        }
    }
}

fn atomic_rmw_op_and_val(
    opcode: u16,
    val_op: Option<&Value>,
) -> Result<(AtomicOp, u64), InterpError> {
    let v = val_op.and_then(Value::as_u64).unwrap_or(0);
    Ok(match opcode {
        spv::op::ATOMIC_EXCHANGE => (AtomicOp::Exchange, v),
        spv::op::ATOMIC_I_ADD => (AtomicOp::IAdd, v),
        spv::op::ATOMIC_I_SUB => (AtomicOp::ISub, v),
        spv::op::ATOMIC_I_INCREMENT => (AtomicOp::IAdd, 1),
        spv::op::ATOMIC_I_DECREMENT => (AtomicOp::ISub, 1),
        spv::op::ATOMIC_S_MIN => (AtomicOp::SMin, v),
        spv::op::ATOMIC_U_MIN => (AtomicOp::UMin, v),
        spv::op::ATOMIC_S_MAX => (AtomicOp::SMax, v),
        spv::op::ATOMIC_U_MAX => (AtomicOp::UMax, v),
        spv::op::ATOMIC_AND => (AtomicOp::And, v),
        spv::op::ATOMIC_OR => (AtomicOp::Or, v),
        spv::op::ATOMIC_XOR => (AtomicOp::Xor, v),
        _ => {
            return Err(InterpError::UnsupportedOpcode {
                opcode,
                word_offset: 0,
            });
        }
    })
}

pub fn extract_icoord(val: &Value) -> [i32; 4] {
    let mut out = [0i32; 4];
    if let Some(s) = val.to_scalars() {
        for (i, lane) in s.iter().take(4).enumerate() {
            out[i] = lane.as_i64_sext().unwrap_or(0) as i32;
        }
    }
    out
}

pub fn extract_fcoord(val: &Value) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    if let Some(s) = val.to_scalars() {
        for (i, lane) in s.iter().take(4).enumerate() {
            out[i] = lane.as_f64().unwrap_or(0.0) as f32;
        }
    }
    out
}

pub fn image_dim_and_arrayed(module: &ParsedModule, img_ty: u32) -> (u32, bool) {
    match module.types.get(&img_ty) {
        Some(SpvType::Image { dim, arrayed, .. }) => (*dim, *arrayed),
        _ => (1, false),
    }
}

pub fn extract_align_from_mem_ops(operands: &[u32], mask_pos: usize) -> u32 {
    if let Some(&mask) = operands.get(mask_pos)
        && (mask & 0x02) != 0
    {
        return operands.get(mask_pos + 1).copied().unwrap_or(1);
    }
    1
}

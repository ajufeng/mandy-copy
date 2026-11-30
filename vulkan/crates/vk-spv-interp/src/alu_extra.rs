//! Bitcast (`uvec2 <-> PhysicalStorageBuffer`), bitfield extract/insert, and integer dot product
//! (`OpSDot`/`OpUDot`/`OpSUDot`/`*AccSat`) evaluators with strict Poison propagation.

use smallvec::SmallVec;

use crate::InterpError;
use crate::decode::{ParsedModule, SpvType, spv};
use crate::value::{Addr, PointerVal, Scalar, Value};

pub(crate) fn int_shape(ty: &SpvType) -> (u32, bool) {
    match *ty {
        SpvType::Int { width, signed } => (width, signed),
        _ => (32, false),
    }
}

pub(crate) fn float_width(ty: &SpvType) -> u32 {
    match *ty {
        SpvType::Float { width } => width,
        _ => 32,
    }
}

pub(crate) fn unpack_result_shape<'a>(
    rty: &'a SpvType,
    module: &'a ParsedModule,
) -> Result<(&'a SpvType, bool, usize), InterpError> {
    match rty {
        SpvType::Vector { elem, count } => Ok((
            module.types.get(elem).ok_or(InterpError::MissingId(*elem))?,
            true,
            *count as usize,
        )),
        other => Ok((other, false, 1)),
    }
}

/// Bit-exact `OpBitcast`, including `uvec2 <-> PhysicalStorageBuffer` and `u64 <-> uvec2`.
pub fn eval_bitcast(
    src: &Value,
    dst_ty_id: u32,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if src.is_poison() {
        return Ok(Value::Poison);
    }
    let dst_ty = module
        .types
        .get(&dst_ty_id)
        .ok_or(InterpError::MissingId(dst_ty_id))?;

    let mut bytes = Vec::with_capacity(16);
    match src {
        Value::Pointer(p) => {
            let Addr::ByteOffset(raw) = p.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpBitcast",
                    detail: "cannot bitcast non-physical pointer".to_string(),
                });
            };
            bytes.extend_from_slice(&raw.to_le_bytes());
        }
        Value::Vec(lanes) => {
            for &s in lanes {
                if !s.write_le_bytes(&mut bytes) {
                    return Ok(Value::Poison);
                }
            }
        }
        other => {
            let Some(s) = other.as_scalar() else {
                return Err(InterpError::TypeMismatch {
                    context: "OpBitcast",
                    detail: format!("unsupported bitcast source {other:?}"),
                });
            };
            if !s.write_le_bytes(&mut bytes) {
                return Ok(Value::Poison);
            }
        }
    }

    decode_bitcast_bytes(&bytes, dst_ty_id, dst_ty, module)
}

fn decode_bitcast_bytes(
    bytes: &[u8],
    dst_ty_id: u32,
    dst_ty: &SpvType,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    match *dst_ty {
        SpvType::Pointer {
            storage_class: spv::sc::PHYSICAL_STORAGE_BUFFER,
            pointee,
        } => {
            if bytes.len() != 8 {
                return Err(InterpError::TypeMismatch {
                    context: "OpBitcast",
                    detail: format!("PSB pointer bitcast needs 8 bytes, got {}", bytes.len()),
                });
            }
            let raw: [u8; 8] = bytes.try_into().map_err(|_| InterpError::TypeMismatch {
                context: "OpBitcast",
                detail: format!("PSB pointer bitcast needs 8 bytes, got {}", bytes.len()),
            })?;
            let addr = u64::from_le_bytes(raw);
            Ok(Value::Pointer(PointerVal {
                storage_class: spv::sc::PHYSICAL_STORAGE_BUFFER,
                ptr_ty: dst_ty_id,
                base_id: 0,
                pointee_ty: pointee,
                frame_idx: 0,
                addr: Addr::ByteOffset(addr),
            }))
        }
        SpvType::Int { width, signed } => {
            let n = (width as usize).div_ceil(8);
            if n == 0 || n > 8 || bytes.len() != n {
                return Err(InterpError::TypeMismatch {
                    context: "OpBitcast",
                    detail: format!("int{width} bitcast size mismatch ({} vs {n})", bytes.len()),
                });
            }
            let mut buf = [0u8; 8];
            buf[..n].copy_from_slice(bytes);
            Ok(Scalar::from_int_bits(width, signed, u64::from_le_bytes(buf))
                .ok_or_else(|| InterpError::Decode(format!("unsupported int width {width}")))?
                .into_value())
        }
        SpvType::Float { width } => {
            let n = (width as usize).div_ceil(8);
            if !matches!(width, 16 | 32 | 64) || bytes.len() != n {
                return Err(InterpError::TypeMismatch {
                    context: "OpBitcast",
                    detail: format!("float{width} bitcast size mismatch ({} vs {n})", bytes.len()),
                });
            }
            Ok(match width {
                16 => Value::F16(u16::from_le_bytes(bytes.try_into().map_err(|_| {
                    InterpError::TypeMismatch {
                        context: "OpBitcast",
                        detail: format!("float16 bitcast size mismatch ({})", bytes.len()),
                    }
                })?)),
                32 => Value::F32(f32::from_le_bytes(bytes.try_into().map_err(|_| {
                    InterpError::TypeMismatch {
                        context: "OpBitcast",
                        detail: format!("float32 bitcast size mismatch ({})", bytes.len()),
                    }
                })?)),
                64 => Value::F64(f64::from_le_bytes(bytes.try_into().map_err(|_| {
                    InterpError::TypeMismatch {
                        context: "OpBitcast",
                        detail: format!("float64 bitcast size mismatch ({})", bytes.len()),
                    }
                })?)),
                _ => unreachable!(),
            })
        }
        SpvType::Vector { elem, count } => {
            let elem_ty = module.types.get(&elem).ok_or(InterpError::MissingId(elem))?;
            let elem_sz = match *elem_ty {
                SpvType::Int { width, .. } | SpvType::Float { width } => {
                    (width as usize).div_ceil(8)
                }
                _ => {
                    return Err(InterpError::TypeMismatch {
                        context: "OpBitcast",
                        detail: "vector bitcast non-scalar element".to_string(),
                    });
                }
            };
            if bytes.len() != elem_sz.saturating_mul(count as usize) {
                return Err(InterpError::TypeMismatch {
                    context: "OpBitcast",
                    detail: format!(
                        "vector bitcast size mismatch ({} vs {})",
                        bytes.len(),
                        elem_sz.saturating_mul(count as usize)
                    ),
                });
            }
            let mut lanes = SmallVec::with_capacity((count as usize).min(4));
            for i in 0..count as usize {
                let chunk = &bytes[i * elem_sz..(i + 1) * elem_sz];
                let v = decode_bitcast_bytes(chunk, elem, elem_ty, module)?;
                lanes.push(v.as_scalar().unwrap_or(Scalar::Poison));
            }
            Ok(Value::Vec(lanes))
        }
        _ => Err(InterpError::TypeMismatch {
            context: "OpBitcast",
            detail: format!("unsupported bitcast target {dst_ty:?}"),
        }),
    }
}

pub(crate) fn eval_bitfield_extract(
    signed_extract: bool,
    rty: &SpvType,
    base: &Value,
    off: &Value,
    cnt: &Value,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if base.is_poison() || off.is_poison() || cnt.is_poison() {
        return Ok(Value::Poison);
    }
    let (elem_ty, is_vec, len) = unpack_result_shape(rty, module)?;
    let (w, signed_ty) = int_shape(elem_ty);
    let sb = base.to_scalars().unwrap_or_default();
    if sb.len() < len {
        return Err(InterpError::TypeMismatch {
            context: "BitFieldExtract",
            detail: format!("operand lane count {} < result {len}", sb.len()),
        });
    }
    let offset = off.as_u32().unwrap_or(0);
    let count = cnt.as_u32().unwrap_or(0);
    let mut out = SmallVec::with_capacity(len);
    for &b in sb.iter().take(len) {
        if count == 0 {
            out.push(Scalar::from_int_bits(w, signed_ty, 0).unwrap_or(Scalar::Poison));
        } else if offset.saturating_add(count) > w {
            out.push(Scalar::Poison);
        } else {
            let bits = b.as_u64_bits().unwrap_or(0);
            let shifted = bits >> offset;
            let mask = if count >= 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            let mut extracted = shifted & mask;
            if signed_extract && count < 64 && ((extracted >> (count - 1)) & 1) != 0 {
                extracted |= !mask;
            }
            out.push(Scalar::from_int_bits(w, signed_ty, extracted).unwrap_or(Scalar::Poison));
        }
    }
    Ok(Value::from_scalars(out, is_vec))
}

pub(crate) fn eval_bitfield_insert(
    rty: &SpvType,
    base: &Value,
    insert: &Value,
    off: &Value,
    cnt: &Value,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if base.is_poison() || insert.is_poison() || off.is_poison() || cnt.is_poison() {
        return Ok(Value::Poison);
    }
    let (elem_ty, is_vec, len) = unpack_result_shape(rty, module)?;
    let (w, signed_ty) = int_shape(elem_ty);
    let sb = base.to_scalars().unwrap_or_default();
    let si = insert.to_scalars().unwrap_or_default();
    if sb.len() < len || si.len() < len {
        return Err(InterpError::TypeMismatch {
            context: "BitFieldInsert",
            detail: format!("operand lane counts ({}, {}) < result {len}", sb.len(), si.len()),
        });
    }
    let offset = off.as_u32().unwrap_or(0);
    let count = cnt.as_u32().unwrap_or(0);
    let mut out = SmallVec::with_capacity(len);
    for i in 0..len {
        let bv = sb[i].as_u64_bits().unwrap_or(0);
        let iv = si[i].as_u64_bits().unwrap_or(0);
        if count == 0 {
            out.push(Scalar::from_int_bits(w, signed_ty, bv).unwrap_or(Scalar::Poison));
        } else if offset.saturating_add(count) > w {
            out.push(Scalar::Poison);
        } else {
            let mask = if count >= 64 {
                u64::MAX
            } else {
                (1u64 << count) - 1
            };
            let shifted_mask = mask << offset;
            let res = (bv & !shifted_mask) | ((iv & mask) << offset);
            out.push(Scalar::from_int_bits(w, signed_ty, res).unwrap_or(Scalar::Poison));
        }
    }
    Ok(Value::from_scalars(out, is_vec))
}

pub(crate) fn eval_int_dot(
    opcode: u16,
    rty: &SpvType,
    a: &Value,
    b: &Value,
    acc: Option<&Value>,
    packed_fmt: Option<u32>,
) -> Result<Value, InterpError> {
    if a.is_poison() || b.is_poison() || acc.is_some_and(Value::is_poison) {
        return Ok(Value::Poison);
    }
    let (w, signed_out) = int_shape(rty);
    if !matches!(w, 8 | 16 | 32 | 64) {
        return Err(InterpError::Decode(format!("unsupported dot result int width {w}")));
    }
    let a_signed = matches!(
        opcode,
        spv::op::S_DOT | spv::op::SU_DOT | spv::op::S_DOT_ACC_SAT | spv::op::SU_DOT_ACC_SAT
    );
    let b_signed = matches!(opcode, spv::op::S_DOT | spv::op::S_DOT_ACC_SAT);
    let is_sat = matches!(
        opcode,
        spv::op::S_DOT_ACC_SAT | spv::op::U_DOT_ACC_SAT | spv::op::SU_DOT_ACC_SAT
    );
    // Per SPV_KHR_integer_dot_product, AccSat signedness is dictated by the OPCODE
    // (SDotAccSat/SUDotAccSat -> signed saturation, UDotAccSat -> unsigned saturation),
    // independent of Result Type's Signedness bit.
    let acc_signed = matches!(opcode, spv::op::S_DOT_ACC_SAT | spv::op::SU_DOT_ACC_SAT);

    let sum_i128: i128 =
        if packed_fmt.is_some() || (!matches!(a, Value::Vec(_)) && !matches!(b, Value::Vec(_))) {
            let aw = a.as_u32().ok_or_else(|| InterpError::TypeMismatch {
                context: "OpSDot/OpUDot",
                detail: format!("expected 32-bit packed integer, got {a:?}"),
            })?;
            let bw = b.as_u32().ok_or_else(|| InterpError::TypeMismatch {
                context: "OpSDot/OpUDot",
                detail: format!("expected 32-bit packed integer, got {b:?}"),
            })?;
            let mut total = 0i128;
            for byte_idx in 0..4 {
                let ab = ((aw >> (byte_idx * 8)) & 0xFF) as u8;
                let bb = ((bw >> (byte_idx * 8)) & 0xFF) as u8;
                let av = if a_signed { ab as i8 as i128 } else { ab as i128 };
                let bv = if b_signed { bb as i8 as i128 } else { bb as i128 };
                total += av * bv;
            }
            total
        } else {
            let sa = a.to_scalars().unwrap_or_default();
            let sb = b.to_scalars().unwrap_or_default();
            let mut total = 0i128;
            for (&x, &y) in sa.iter().zip(sb.iter()) {
                let av = if a_signed {
                    x.as_i64_sext().unwrap_or(0) as i128
                } else {
                    x.as_u64_bits().unwrap_or(0) as i128
                };
                let bv = if b_signed {
                    y.as_i64_sext().unwrap_or(0) as i128
                } else {
                    y.as_u64_bits().unwrap_or(0) as i128
                };
                total += av * bv;
            }
            total
        };

    let total = if let Some(ac) = acc {
        let av = if acc_signed {
            ac.as_i64().unwrap_or(0) as i128
        } else {
            ac.as_u64().unwrap_or(0) as i128
        };
        let combined = sum_i128 + av;
        if is_sat {
            if acc_signed {
                let min_v = -(1i128 << (w - 1));
                let max_v = (1i128 << (w - 1)) - 1;
                combined.clamp(min_v, max_v)
            } else {
                let max_v = if w >= 64 {
                    u64::MAX as i128
                } else {
                    (1i128 << w) - 1
                };
                combined.clamp(0, max_v)
            }
        } else {
            combined
        }
    } else {
        sum_i128
    };

    Ok(Scalar::from_int_bits(w, signed_out, total as u64)
        .unwrap_or(Scalar::Poison)
        .into_value())
}

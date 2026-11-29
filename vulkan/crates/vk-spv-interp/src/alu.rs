//! Core SPIR-V scalar/vector ALU, comparison, conversion, and composite evaluator with strict
//! Poison propagation.

use smallvec::SmallVec;

use crate::InterpError;
use crate::alu_extra::{
    eval_bitcast, eval_bitfield_extract, eval_bitfield_insert, eval_int_dot, float_width,
    int_shape, unpack_result_shape,
};
use crate::decode::{ParsedModule, SpvType, spv};
use crate::value::{Addr, PointerVal, Scalar, Value, f16_to_f32, f32_to_f16};

/// Evaluates pure per-lane SPIR-V SSA instructions (returns `Ok(None)` if `opcode` is handled
/// by the VM control-flow / memory / image / subgroup dispatcher instead).
pub fn eval_pure_op(
    opcode: u16,
    result_ty_id: u32,
    operands: &[u32],
    module: &ParsedModule,
    read_val: impl Fn(u32) -> Result<Value, InterpError>,
) -> Result<Option<Value>, InterpError> {
    let rty = module
        .types
        .get(&result_ty_id)
        .ok_or(InterpError::MissingId(result_ty_id))?;

    match opcode {
        spv::op::COPY_OBJECT => Ok(Some(read_val(operands[2])?)),

        spv::op::SELECT => {
            let cond = read_val(operands[2])?;
            let tv = read_val(operands[3])?;
            let fv = read_val(operands[4])?;
            match cond {
                Value::Poison => Ok(Some(module.poison_for_type(result_ty_id))),
                Value::Bool(b) => Ok(Some(if b { tv } else { fv })),
                Value::Vec(cvec) => {
                    let a = tv.to_scalars().unwrap_or_default();
                    let b = fv.to_scalars().unwrap_or_default();
                    let mut out = SmallVec::with_capacity(cvec.len());
                    for i in 0..cvec.len() {
                        match cvec[i] {
                            Scalar::Poison => out.push(Scalar::Poison),
                            Scalar::Bool(true) => out.push(*a.get(i).unwrap_or(&Scalar::Poison)),
                            Scalar::Bool(false) => out.push(*b.get(i).unwrap_or(&Scalar::Poison)),
                            _ => {
                                return Err(InterpError::TypeMismatch {
                                    context: "OpSelect",
                                    detail: "non-bool vector selector".to_string(),
                                });
                            }
                        }
                    }
                    Ok(Some(Value::Vec(out)))
                }
                _ => Err(InterpError::TypeMismatch {
                    context: "OpSelect",
                    detail: format!("invalid selector {cond:?}"),
                }),
            }
        }

        spv::op::COMPOSITE_CONSTRUCT => {
            let mut elems = Vec::with_capacity(operands.len().saturating_sub(2));
            for &id in &operands[2..] {
                elems.push(read_val(id)?);
            }
            if let SpvType::Vector { count, .. } = *rty {
                let target_len = count as usize;
                let mut lanes = SmallVec::with_capacity(target_len);
                let mut saw_bare_poison = false;
                for e in elems {
                    match e {
                        Value::Vec(v) => lanes.extend(v),
                        Value::Poison => {
                            saw_bare_poison = true;
                            lanes.push(Scalar::Poison);
                        }
                        other => lanes.push(other.as_scalar().unwrap_or(Scalar::Poison)),
                    }
                }
                if saw_bare_poison && lanes.len() != target_len {
                    // Bare scalar Poison stood in for a multi-lane vector operand; poison all lanes.
                    return Ok(Some(module.poison_for_type(result_ty_id)));
                }
                Ok(Some(Value::Vec(lanes)))
            } else {
                Ok(Some(Value::Composite(elems)))
            }
        }

        spv::op::COMPOSITE_EXTRACT => {
            let comp = read_val(operands[2])?;
            let indices = &operands[3..];
            if matches!(comp, Value::Poison) {
                return Ok(Some(Value::Poison));
            }
            comp.extract_path(indices)
                .map(Some)
                .ok_or_else(|| InterpError::TypeMismatch {
                    context: "OpCompositeExtract",
                    detail: format!("invalid indices {indices:?} for {comp:?}"),
                })
        }

        spv::op::COMPOSITE_INSERT => {
            let obj = read_val(operands[2])?;
            let mut comp = read_val(operands[3])?;
            let indices = &operands[4..];
            if matches!(comp, Value::Poison) {
                return Ok(Some(Value::Poison));
            }
            if !comp.insert_path(indices, obj) {
                return Err(InterpError::TypeMismatch {
                    context: "OpCompositeInsert",
                    detail: format!("invalid indices {indices:?}"),
                });
            }
            Ok(Some(comp))
        }

        spv::op::VECTOR_SHUFFLE => {
            let v1 = read_val(operands[2])?;
            let v2 = read_val(operands[3])?;
            let comps = &operands[4..];
            // If v1 is bare Poison (unknown lane count), conservatively poison the whole result
            // so indices into v1 cannot mis-index v2!
            if matches!(v1, Value::Poison) {
                return Ok(Some(module.poison_for_type(result_ty_id)));
            }
            let s1 = v1.to_scalars().unwrap_or_default();
            let n1 = s1.len();
            let s2 = if matches!(v2, Value::Poison) {
                SmallVec::new()
            } else {
                v2.to_scalars().unwrap_or_default()
            };
            let mut out = SmallVec::with_capacity(comps.len());
            for &c in comps {
                if c == u32::MAX {
                    out.push(Scalar::Poison);
                } else if (c as usize) < n1 {
                    out.push(s1[c as usize]);
                } else if (c as usize) - n1 < s2.len() {
                    out.push(s2[(c as usize) - n1]);
                } else {
                    out.push(Scalar::Poison);
                }
            }
            Ok(Some(Value::Vec(out)))
        }

        spv::op::VECTOR_EXTRACT_DYNAMIC => {
            let vec = read_val(operands[2])?;
            let idx = read_val(operands[3])?;
            if vec.is_poison() || idx.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let s = vec.to_scalars().unwrap_or_default();
            let i = idx.as_u32().unwrap_or(u32::MAX) as usize;
            Ok(Some(
                s.get(i).copied().unwrap_or(Scalar::Poison).into_value(),
            ))
        }

        spv::op::VECTOR_INSERT_DYNAMIC => {
            let vec = read_val(operands[2])?;
            let comp = read_val(operands[3])?;
            let idx = read_val(operands[4])?;
            if idx.is_poison() || matches!(vec, Value::Poison) {
                return Ok(Some(module.poison_for_type(result_ty_id)));
            }
            let mut s = vec.to_scalars().unwrap_or_default();
            let i = idx.as_u32().unwrap_or(u32::MAX) as usize;
            if i < s.len() {
                s[i] = comp.as_scalar().unwrap_or(Scalar::Poison);
            }
            Ok(Some(Value::Vec(s)))
        }

        spv::op::BITCAST => Ok(Some(eval_bitcast(&read_val(operands[2])?, result_ty_id, module)?)),

        spv::op::CONVERT_U_TO_PTR => {
            let src = read_val(operands[2])?;
            if src.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let addr = src.as_u64().ok_or_else(|| InterpError::TypeMismatch {
                context: "OpConvertUToPtr",
                detail: format!("expected integer, got {src:?}"),
            })?;
            let SpvType::Pointer {
                storage_class,
                pointee,
            } = *rty
            else {
                return Err(InterpError::TypeMismatch {
                    context: "OpConvertUToPtr",
                    detail: format!("expected pointer result type %{result_ty_id}"),
                });
            };
            Ok(Some(Value::Pointer(PointerVal {
                storage_class,
                ptr_ty: result_ty_id,
                base_id: 0,
                pointee_ty: pointee,
                frame_idx: 0,
                addr: Addr::ByteOffset(addr),
            })))
        }

        spv::op::CONVERT_PTR_TO_U => {
            let src = read_val(operands[2])?;
            if src.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let Value::Pointer(p) = src else {
                return Err(InterpError::TypeMismatch {
                    context: "OpConvertPtrToU",
                    detail: format!("expected pointer, got {src:?}"),
                });
            };
            let Addr::ByteOffset(raw) = p.addr else {
                return Err(InterpError::TypeMismatch {
                    context: "OpConvertPtrToU",
                    detail: "pointer is not a physical pointer".to_string(),
                });
            };
            let (width, signed) = int_shape(rty);
            Ok(Some(
                Scalar::from_int_bits(width, signed, raw)
                    .unwrap_or(Scalar::U64(raw))
                    .into_value(),
            ))
        }

        spv::op::VECTOR_TIMES_SCALAR => {
            let v = read_val(operands[2])?;
            let s = read_val(operands[3])?;
            if v.is_poison() || s.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let sf = s.as_scalar().and_then(Scalar::as_f64).unwrap_or(f64::NAN);
            let lanes = v.to_scalars().unwrap_or_default();
            let elem_w = match rty {
                SpvType::Vector { elem, .. } => module
                    .types
                    .get(elem)
                    .map(float_width)
                    .unwrap_or(32),
                _ => 32,
            };
            let mut out = SmallVec::with_capacity(lanes.len());
            for l in lanes {
                out.push(
                    Scalar::from_f64(elem_w, l.as_f64().unwrap_or(f64::NAN) * sf)
                        .unwrap_or(Scalar::Poison),
                );
            }
            Ok(Some(Value::Vec(out)))
        }

        spv::op::DOT => {
            let a = read_val(operands[2])?;
            let b = read_val(operands[3])?;
            if a.is_poison() || b.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let sa = a.to_scalars().unwrap_or_default();
            let sb = b.to_scalars().unwrap_or_default();
            let sum: f64 = sa
                .iter()
                .zip(sb.iter())
                .map(|(x, y)| x.as_f64().unwrap_or(f64::NAN) * y.as_f64().unwrap_or(f64::NAN))
                .sum();
            let w = float_width(rty);
            Ok(Some(
                Scalar::from_f64(w, sum)
                    .unwrap_or(Scalar::F32(sum as f32))
                    .into_value(),
            ))
        }

        spv::op::ANY | spv::op::ALL => {
            let v = read_val(operands[2])?;
            if v.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let lanes = v.to_scalars().unwrap_or_default();
            let b = if opcode == spv::op::ANY {
                lanes.iter().any(|s| matches!(s, Scalar::Bool(true)))
            } else {
                lanes.iter().all(|s| matches!(s, Scalar::Bool(true)))
            };
            Ok(Some(Value::Bool(b)))
        }

        spv::op::I_ADD_CARRY | spv::op::I_SUB_BORROW => {
            let a = read_val(operands[2])?;
            let b = read_val(operands[3])?;
            if a.is_poison() || b.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let sa = a.to_scalars().unwrap_or_default();
            let sb = b.to_scalars().unwrap_or_default();
            if sa.len() != sb.len() {
                return Err(InterpError::TypeMismatch {
                    context: "OpIAddCarry/OpISubBorrow",
                    detail: format!("mismatched lane counts ({}, {})", sa.len(), sb.len()),
                });
            }
            let is_vec = matches!(a, Value::Vec(_));
            let mut r_lanes = SmallVec::with_capacity(sa.len());
            let mut c_lanes = SmallVec::with_capacity(sa.len());
            for (&x, &y) in sa.iter().zip(sb.iter()) {
                let w = x.bit_width().unwrap_or(32);
                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                let xu = x.as_u64_bits().unwrap_or(0) & mask;
                let yu = y.as_u64_bits().unwrap_or(0) & mask;
                let (res, ov) = if opcode == spv::op::I_ADD_CARRY {
                    let s = (xu as u128) + (yu as u128);
                    ((s as u64) & mask, (s >> w) != 0)
                } else {
                    (xu.wrapping_sub(yu) & mask, xu < yu)
                };
                r_lanes.push(Scalar::from_int_bits(w, false, res).unwrap_or(Scalar::Poison));
                c_lanes.push(Scalar::from_int_bits(w, false, u64::from(ov)).unwrap_or(Scalar::Poison));
            }
            Ok(Some(Value::Composite(vec![
                Value::from_scalars(r_lanes, is_vec),
                Value::from_scalars(c_lanes, is_vec),
            ])))
        }

        spv::op::U_MUL_EXTENDED | spv::op::S_MUL_EXTENDED => {
            let a = read_val(operands[2])?;
            let b = read_val(operands[3])?;
            if a.is_poison() || b.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let signed = opcode == spv::op::S_MUL_EXTENDED;
            let sa = a.to_scalars().unwrap_or_default();
            let sb = b.to_scalars().unwrap_or_default();
            if sa.len() != sb.len() {
                return Err(InterpError::TypeMismatch {
                    context: "OpUMulExtended/OpSMulExtended",
                    detail: format!("mismatched lane counts ({}, {})", sa.len(), sb.len()),
                });
            }
            let is_vec = matches!(a, Value::Vec(_));
            let mut lo_l = SmallVec::with_capacity(sa.len());
            let mut hi_l = SmallVec::with_capacity(sa.len());
            for (&x, &y) in sa.iter().zip(sb.iter()) {
                let w = x.bit_width().unwrap_or(32);
                let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
                let (lo_bits, hi_bits) = if signed {
                    let prod = (x.as_i64_sext().unwrap_or(0) as i128)
                        * (y.as_i64_sext().unwrap_or(0) as i128);
                    ((prod as u64) & mask, ((prod >> w) as u64) & mask)
                } else {
                    let prod = ((x.as_u64_bits().unwrap_or(0) & mask) as u128)
                        * ((y.as_u64_bits().unwrap_or(0) & mask) as u128);
                    ((prod as u64) & mask, ((prod >> w) as u64) & mask)
                };
                lo_l.push(Scalar::from_int_bits(w, signed, lo_bits).unwrap_or(Scalar::Poison));
                hi_l.push(Scalar::from_int_bits(w, signed, hi_bits).unwrap_or(Scalar::Poison));
            }
            Ok(Some(Value::Composite(vec![
                Value::from_scalars(lo_l, is_vec),
                Value::from_scalars(hi_l, is_vec),
            ])))
        }

        spv::op::S_DOT
        | spv::op::U_DOT
        | spv::op::SU_DOT
        | spv::op::S_DOT_ACC_SAT
        | spv::op::U_DOT_ACC_SAT
        | spv::op::SU_DOT_ACC_SAT => {
            let a = read_val(operands[2])?;
            let b = read_val(operands[3])?;
            let is_acc = matches!(
                opcode,
                spv::op::S_DOT_ACC_SAT | spv::op::U_DOT_ACC_SAT | spv::op::SU_DOT_ACC_SAT
            );
            let acc = if is_acc { Some(read_val(operands[4])?) } else { None };
            let fmt = if is_acc { operands.get(5).copied() } else { operands.get(4).copied() };
            Ok(Some(eval_int_dot(opcode, rty, &a, &b, acc.as_ref(), fmt)?))
        }

        spv::op::FMA_KHR => {
            let (a, b, c) = (read_val(operands[2])?, read_val(operands[3])?, read_val(operands[4])?);
            if a.is_poison() || b.is_poison() || c.is_poison() {
                return Ok(Some(Value::Poison));
            }
            let (elem_ty, is_vec, len) = unpack_result_shape(rty, module)?;
            let (sa, sb, sc) = (
                a.to_scalars().unwrap_or_default(),
                b.to_scalars().unwrap_or_default(),
                c.to_scalars().unwrap_or_default(),
            );
            if sa.len() < len || sb.len() < len || sc.len() < len {
                return Err(InterpError::TypeMismatch {
                    context: "OpFmaKHR",
                    detail: format!(
                        "mismatched lane counts ({}, {}, {}) < {len}",
                        sa.len(),
                        sb.len(),
                        sc.len()
                    ),
                });
            }
            let mut out = SmallVec::with_capacity(len);
            for i in 0..len {
                let (x, y, z) = (
                    sa[i].as_f64().unwrap_or(f64::NAN),
                    sb[i].as_f64().unwrap_or(f64::NAN),
                    sc[i].as_f64().unwrap_or(f64::NAN),
                );
                out.push(match elem_ty {
                    SpvType::Float { width: 32 } => Scalar::F32((x as f32).mul_add(y as f32, z as f32)),
                    SpvType::Float { width: 64 } => Scalar::F64(x.mul_add(y, z)),
                    SpvType::Float { width: 16 } => {
                        Scalar::F16(f32_to_f16((x as f32).mul_add(y as f32, z as f32)))
                    }
                    _ => Scalar::Poison,
                });
            }
            Ok(Some(Value::from_scalars(out, is_vec)))
        }

        spv::op::BIT_FIELD_U_EXTRACT | spv::op::BIT_FIELD_S_EXTRACT => {
            let (base, off, cnt) = (read_val(operands[2])?, read_val(operands[3])?, read_val(operands[4])?);
            Ok(Some(eval_bitfield_extract(
                opcode == spv::op::BIT_FIELD_S_EXTRACT,
                rty,
                &base,
                &off,
                &cnt,
                module,
            )?))
        }

        spv::op::BIT_FIELD_INSERT => {
            let (base, ins, off, cnt) = (
                read_val(operands[2])?,
                read_val(operands[3])?,
                read_val(operands[4])?,
                read_val(operands[5])?,
            );
            Ok(Some(eval_bitfield_insert(rty, &base, &ins, &off, &cnt, module)?))
        }

        spv::op::S_NEGATE
        | spv::op::F_NEGATE
        | spv::op::NOT
        | spv::op::LOGICAL_NOT
        | spv::op::BIT_COUNT
        | spv::op::BIT_REVERSE
        | spv::op::IS_NAN
        | spv::op::IS_INF
        | spv::op::CONVERT_F_TO_U
        | spv::op::CONVERT_F_TO_S
        | spv::op::CONVERT_U_TO_F
        | spv::op::CONVERT_S_TO_F
        | spv::op::U_CONVERT
        | spv::op::S_CONVERT
        | spv::op::F_CONVERT => Ok(Some(eval_unary(opcode, rty, &read_val(operands[2])?, module)?)),

        spv::op::I_ADD
        | spv::op::I_SUB
        | spv::op::I_MUL
        | spv::op::U_DIV
        | spv::op::S_DIV
        | spv::op::U_MOD
        | spv::op::S_MOD
        | spv::op::S_REM
        | spv::op::F_ADD
        | spv::op::F_SUB
        | spv::op::F_MUL
        | spv::op::F_DIV
        | spv::op::F_REM
        | spv::op::F_MOD
        | spv::op::BITWISE_AND
        | spv::op::BITWISE_OR
        | spv::op::BITWISE_XOR
        | spv::op::SHIFT_LEFT_LOGICAL
        | spv::op::SHIFT_RIGHT_LOGICAL
        | spv::op::SHIFT_RIGHT_ARITHMETIC
        | spv::op::LOGICAL_EQUAL
        | spv::op::LOGICAL_NOT_EQUAL
        | spv::op::LOGICAL_OR
        | spv::op::LOGICAL_AND
        | spv::op::I_EQUAL
        | spv::op::I_NOT_EQUAL
        | spv::op::U_LESS_THAN
        | spv::op::U_LESS_THAN_EQUAL
        | spv::op::U_GREATER_THAN
        | spv::op::U_GREATER_THAN_EQUAL
        | spv::op::S_LESS_THAN
        | spv::op::S_LESS_THAN_EQUAL
        | spv::op::S_GREATER_THAN
        | spv::op::S_GREATER_THAN_EQUAL
        | spv::op::F_ORD_EQUAL
        | spv::op::F_UNORD_EQUAL
        | spv::op::F_ORD_NOT_EQUAL
        | spv::op::F_UNORD_NOT_EQUAL
        | spv::op::F_ORD_LESS_THAN
        | spv::op::F_UNORD_LESS_THAN
        | spv::op::F_ORD_LESS_THAN_EQUAL
        | spv::op::F_UNORD_LESS_THAN_EQUAL
        | spv::op::F_ORD_GREATER_THAN
        | spv::op::F_UNORD_GREATER_THAN
        | spv::op::F_ORD_GREATER_THAN_EQUAL
        | spv::op::F_UNORD_GREATER_THAN_EQUAL => Ok(Some(eval_binary(
            opcode,
            rty,
            &read_val(operands[2])?,
            &read_val(operands[3])?,
            module,
        )?)),

        _ => Ok(None),
    }
}

fn eval_unary(
    opcode: u16,
    rty: &SpvType,
    a: &Value,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if a.is_poison() {
        return Ok(Value::Poison);
    }
    let (elem_ty, is_vec, len) = unpack_result_shape(rty, module)?;
    let sa = a.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
        context: "unary op",
        detail: format!("expected scalar/vec, got {a:?}"),
    })?;
    if sa.len() < len {
        return Err(InterpError::TypeMismatch {
            context: "unary op",
            detail: format!("operand lane count {} < result {len}", sa.len()),
        });
    }
    let mut out = SmallVec::with_capacity(len);
    for &x in sa.iter().take(len) {
        if x.is_poison() {
            out.push(Scalar::Poison);
            continue;
        }
        let (w, signed) = int_shape(elem_ty);
        let fw = float_width(elem_ty);
        let s = match opcode {
            spv::op::S_NEGATE => {
                Scalar::from_int_bits(w, signed, (0u64).wrapping_sub(x.as_u64_bits().unwrap_or(0)))
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::F_NEGATE => match x {
                Scalar::F16(bits) => Scalar::F16(bits ^ 0x8000),
                Scalar::F32(v) => Scalar::F32(-v),
                Scalar::F64(v) => Scalar::F64(-v),
                _ => Scalar::Poison,
            },
            spv::op::NOT => {
                Scalar::from_int_bits(w, signed, !x.as_u64_bits().unwrap_or(0))
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::LOGICAL_NOT => Scalar::Bool(!matches!(x, Scalar::Bool(true))),
            spv::op::BIT_COUNT => {
                let src_w = x.bit_width().unwrap_or(32);
                let mask = if src_w >= 64 { u64::MAX } else { (1u64 << src_w) - 1 };
                Scalar::from_int_bits(w, signed, (x.as_u64_bits().unwrap_or(0) & mask).count_ones() as u64)
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::BIT_REVERSE => {
                let bits = x.as_u64_bits().unwrap_or(0);
                let rev = match w {
                    8 => (bits as u8).reverse_bits() as u64,
                    16 => (bits as u16).reverse_bits() as u64,
                    32 => (bits as u32).reverse_bits() as u64,
                    64 => bits.reverse_bits(),
                    _ => 0,
                };
                Scalar::from_int_bits(w, signed, rev).unwrap_or(Scalar::Poison)
            }
            spv::op::IS_NAN => Scalar::Bool(x.as_f64().is_some_and(f64::is_nan)),
            spv::op::IS_INF => Scalar::Bool(x.as_f64().is_some_and(f64::is_infinite)),
            spv::op::CONVERT_F_TO_U => {
                Scalar::from_int_bits(w, signed, x.as_f64().unwrap_or(0.0) as u64)
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::CONVERT_F_TO_S => {
                Scalar::from_int_bits(w, signed, x.as_f64().unwrap_or(0.0) as i64 as u64)
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::CONVERT_U_TO_F => {
                Scalar::from_f64(fw, x.as_u64_bits().unwrap_or(0) as f64).unwrap_or(Scalar::Poison)
            }
            spv::op::CONVERT_S_TO_F => {
                Scalar::from_f64(fw, x.as_i64_sext().unwrap_or(0) as f64).unwrap_or(Scalar::Poison)
            }
            spv::op::U_CONVERT => {
                Scalar::from_int_bits(w, signed, x.as_u64_bits().unwrap_or(0))
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::S_CONVERT => {
                Scalar::from_int_bits(w, signed, x.as_i64_sext().unwrap_or(0) as u64)
                    .unwrap_or(Scalar::Poison)
            }
            spv::op::F_CONVERT => match (x, fw) {
                (Scalar::F16(bits), 32) => Scalar::F32(f16_to_f32(bits)),
                (Scalar::F16(bits), 64) => Scalar::F64(f16_to_f32(bits) as f64),
                (Scalar::F32(v), 16) => Scalar::F16(f32_to_f16(v)),
                (Scalar::F32(v), 64) => Scalar::F64(v as f64),
                (Scalar::F64(v), 16) => Scalar::F16(f32_to_f16(v as f32)),
                (Scalar::F64(v), 32) => Scalar::F32(v as f32),
                _ => Scalar::from_f64(fw, x.as_f64().unwrap_or(f64::NAN)).unwrap_or(Scalar::Poison),
            },
            _ => Scalar::Poison,
        };
        out.push(s);
    }
    Ok(Value::from_scalars(out, is_vec))
}

fn eval_binary(
    opcode: u16,
    rty: &SpvType,
    a: &Value,
    b: &Value,
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if a.is_poison() || b.is_poison() {
        return Ok(Value::Poison);
    }
    let (elem_ty, is_vec, len) = unpack_result_shape(rty, module)?;
    let sa = a.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
        context: "binary op",
        detail: format!("expected scalar/vec lhs, got {a:?}"),
    })?;
    let sb = b.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
        context: "binary op",
        detail: format!("expected scalar/vec rhs, got {b:?}"),
    })?;
    if sa.len() < len || sb.len() < len {
        return Err(InterpError::TypeMismatch {
            context: "binary op",
            detail: format!(
                "operand lane counts ({}, {}) < result {len}",
                sa.len(),
                sb.len()
            ),
        });
    }
    let mut out = SmallVec::with_capacity(len);
    for i in 0..len {
        let (x, y) = (sa[i], sb[i]);
        if x.is_poison() || y.is_poison() {
            out.push(Scalar::Poison);
        } else {
            out.push(eval_binary_lane(opcode, elem_ty, x, y));
        }
    }
    Ok(Value::from_scalars(out, is_vec))
}

fn eval_binary_lane(opcode: u16, elem_ty: &SpvType, x: Scalar, y: Scalar) -> Scalar {
    let (xu, yu) = (x.as_u64_bits().unwrap_or(0), y.as_u64_bits().unwrap_or(0));
    let (xi, yi) = (x.as_i64_sext().unwrap_or(0), y.as_i64_sext().unwrap_or(0));
    let (xf, yf) = (x.as_f64().unwrap_or(f64::NAN), y.as_f64().unwrap_or(f64::NAN));
    let (w, signed) = int_shape(elem_ty);
    let fw = float_width(elem_ty);
    let mk_i = |bits: u64| Scalar::from_int_bits(w, signed, bits).unwrap_or(Scalar::Poison);
    let mk_f = |v: f64| Scalar::from_f64(fw, v).unwrap_or(Scalar::Poison);

    match opcode {
        spv::op::I_ADD => mk_i(xu.wrapping_add(yu)),
        spv::op::I_SUB => mk_i(xu.wrapping_sub(yu)),
        spv::op::I_MUL => mk_i(xu.wrapping_mul(yu)),
        spv::op::U_DIV => xu.checked_div(yu).map_or(Scalar::Poison, mk_i),
        spv::op::S_DIV => if yi == 0 { Scalar::Poison } else { mk_i(xi.wrapping_div(yi) as u64) },
        spv::op::U_MOD => xu.checked_rem(yu).map_or(Scalar::Poison, mk_i),
        spv::op::S_REM => if yi == 0 { Scalar::Poison } else { mk_i(xi.wrapping_rem(yi) as u64) },
        spv::op::S_MOD => {
            if yi == 0 {
                Scalar::Poison
            } else {
                let r = xi.wrapping_rem(yi);
                mk_i((if r != 0 && ((r < 0) != (yi < 0)) { r.wrapping_add(yi) } else { r }) as u64)
            }
        }
        spv::op::F_ADD => match fw {
            32 => Scalar::F32((xf as f32) + (yf as f32)),
            16 => Scalar::F16(f32_to_f16((xf as f32) + (yf as f32))),
            _ => mk_f(xf + yf),
        },
        spv::op::F_SUB => match fw {
            32 => Scalar::F32((xf as f32) - (yf as f32)),
            16 => Scalar::F16(f32_to_f16((xf as f32) - (yf as f32))),
            _ => mk_f(xf - yf),
        },
        spv::op::F_MUL => match fw {
            32 => Scalar::F32((xf as f32) * (yf as f32)),
            16 => Scalar::F16(f32_to_f16((xf as f32) * (yf as f32))),
            _ => mk_f(xf * yf),
        },
        spv::op::F_DIV => match fw {
            32 => Scalar::F32((xf as f32) / (yf as f32)),
            16 => Scalar::F16(f32_to_f16((xf as f32) / (yf as f32))),
            _ => mk_f(xf / yf),
        },
        spv::op::F_REM => mk_f(xf % yf),
        spv::op::F_MOD => mk_f(xf - yf * (xf / yf).floor()),
        spv::op::BITWISE_AND => mk_i(xu & yu),
        spv::op::BITWISE_OR => mk_i(xu | yu),
        spv::op::BITWISE_XOR => mk_i(xu ^ yu),
        spv::op::SHIFT_LEFT_LOGICAL => mk_i(xu.wrapping_shl((yu as u32) & w.saturating_sub(1))),
        spv::op::SHIFT_RIGHT_LOGICAL => {
            let mask = if w >= 64 { u64::MAX } else { (1u64 << w) - 1 };
            mk_i((xu & mask).wrapping_shr((yu as u32) & w.saturating_sub(1)))
        }
        spv::op::SHIFT_RIGHT_ARITHMETIC => {
            mk_i(xi.wrapping_shr((yu as u32) & w.saturating_sub(1)) as u64)
        }
        spv::op::LOGICAL_EQUAL => Scalar::Bool(matches!(x, Scalar::Bool(true)) == matches!(y, Scalar::Bool(true))),
        spv::op::LOGICAL_NOT_EQUAL => Scalar::Bool(matches!(x, Scalar::Bool(true)) != matches!(y, Scalar::Bool(true))),
        spv::op::LOGICAL_OR => Scalar::Bool(matches!(x, Scalar::Bool(true)) || matches!(y, Scalar::Bool(true))),
        spv::op::LOGICAL_AND => Scalar::Bool(matches!(x, Scalar::Bool(true)) && matches!(y, Scalar::Bool(true))),
        spv::op::I_EQUAL => Scalar::Bool(xu == yu),
        spv::op::I_NOT_EQUAL => Scalar::Bool(xu != yu),
        spv::op::U_LESS_THAN => Scalar::Bool(xu < yu),
        spv::op::U_LESS_THAN_EQUAL => Scalar::Bool(xu <= yu),
        spv::op::U_GREATER_THAN => Scalar::Bool(xu > yu),
        spv::op::U_GREATER_THAN_EQUAL => Scalar::Bool(xu >= yu),
        spv::op::S_LESS_THAN => Scalar::Bool(xi < yi),
        spv::op::S_LESS_THAN_EQUAL => Scalar::Bool(xi <= yi),
        spv::op::S_GREATER_THAN => Scalar::Bool(xi > yi),
        spv::op::S_GREATER_THAN_EQUAL => Scalar::Bool(xi >= yi),
        spv::op::F_ORD_EQUAL => Scalar::Bool(!xf.is_nan() && !yf.is_nan() && xf == yf),
        spv::op::F_UNORD_EQUAL => Scalar::Bool(xf.is_nan() || yf.is_nan() || xf == yf),
        spv::op::F_ORD_NOT_EQUAL => Scalar::Bool(!xf.is_nan() && !yf.is_nan() && xf != yf),
        spv::op::F_UNORD_NOT_EQUAL => Scalar::Bool(xf.is_nan() || yf.is_nan() || xf != yf),
        spv::op::F_ORD_LESS_THAN => Scalar::Bool(xf < yf),
        spv::op::F_UNORD_LESS_THAN => Scalar::Bool(xf.is_nan() || yf.is_nan() || xf < yf),
        spv::op::F_ORD_LESS_THAN_EQUAL => Scalar::Bool(xf <= yf),
        spv::op::F_UNORD_LESS_THAN_EQUAL => Scalar::Bool(xf.is_nan() || yf.is_nan() || xf <= yf),
        spv::op::F_ORD_GREATER_THAN => Scalar::Bool(xf > yf),
        spv::op::F_UNORD_GREATER_THAN => Scalar::Bool(xf.is_nan() || yf.is_nan() || xf > yf),
        spv::op::F_ORD_GREATER_THAN_EQUAL => Scalar::Bool(xf >= yf),
        spv::op::F_UNORD_GREATER_THAN_EQUAL => Scalar::Bool(xf.is_nan() || yf.is_nan() || xf >= yf),
        _ => Scalar::Poison,
    }
}

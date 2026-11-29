//! Wavefront / Subgroup execution engine with configurable wave size (`32` | `64`),
//! partial-wave absent-lane Poisoning, 2x2 quad operations, and dual helper-lane ballot policies.

use smallvec::SmallVec;

use crate::InterpError;
use crate::decode::{ParsedModule, SpvType, spv};
use crate::value::{Scalar, Value, f32_to_f16};

/// Policy controlling how helper invocations participate in `OpGroupNonUniformBallot` and
/// subgroup vote/reduction operations.
///
/// Running a shader under BOTH policies catches driver-dependent helper-lane UB before it hits
/// hardware (Vulkan drivers differ on whether active helper invocations are excluded from
/// `OpGroupNonUniformBallot` or can report `1` alongside covered quad lanes; see plan §5.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HelperBallotPolicy {
    /// Strict exclusion: helper invocations report `0` in `OpGroupNonUniformBallot` and are
    /// excluded from `Elect`/`All`/`Any`/`AllEqual`/`BroadcastFirst`/arithmetic reductions.
    #[default]
    StrictNonHelperZero,
    /// Permissive inclusion: active helper invocations may report `1` in
    /// `OpGroupNonUniformBallot` and participate in votes/reductions while still suppressing
    /// memory/output side effects.
    RadvHelperOne,
}

/// Snapshot of a single subgroup invocation at the current lockstep instruction.
#[derive(Clone, Debug)]
pub struct LaneView {
    /// Physical subgroup lane index (`0..subgroup_size`).
    pub lane_id: u32,
    /// Whether this lane is actively executing the current instruction (not diverged/terminated).
    pub active: bool,
    /// Dynamic helper status (`true` for initial helpers or after `OpDemoteToHelperInvocation`).
    pub is_helper: bool,
}

/// Evaluates any `OpGroupNonUniform*` instruction across a subgroup cohort, returning one
/// result [`Value`] per entry in `lanes` (indexed identically to `lanes`).
#[allow(clippy::too_many_arguments)]
pub fn eval_subgroup_op(
    opcode: u16,
    result_ty_id: u32,
    operands: &[u32],
    module: &ParsedModule,
    subgroup_size: u32,
    policy: HelperBallotPolicy,
    lanes: &[LaneView],
    read_operand: impl Fn(usize, u32) -> Result<Value, InterpError>,
) -> Result<Vec<Value>, InterpError> {
    let n = lanes.len();
    // Helper closure: does lane `i` participate in ballot/vote/arithmetic?
    let participates = |lv: &LaneView| -> bool {
        lv.active
            && match policy {
                HelperBallotPolicy::StrictNonHelperZero => !lv.is_helper,
                HelperBallotPolicy::RadvHelperOne => true,
            }
    };

    // Map physical subgroup lane ID -> index in `lanes` if active at current instruction.
    let find_active_lane = |phys_lane: u32| -> Option<usize> {
        if phys_lane >= subgroup_size {
            return None;
        }
        lanes
            .iter()
            .position(|lv| lv.active && lv.lane_id == phys_lane)
    };

    let poison_res = module.poison_for_type(result_ty_id);
    let mut out = vec![poison_res.clone(); n];

    match opcode {
        spv::op::GROUP_NON_UNIFORM_ELECT => {
            let elected = lanes
                .iter()
                .filter(|lv| participates(lv))
                .map(|lv| lv.lane_id)
                .min();
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = Value::Bool(elected == Some(lv.lane_id));
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_ALL => {
            let pred_id = operands[3];
            let mut all_true = true;
            let mut any_poison = false;
            for (i, lv) in lanes.iter().enumerate() {
                if participates(lv) {
                    let v = read_operand(i, pred_id)?;
                    match v {
                        Value::Poison => any_poison = true,
                        Value::Bool(b) => all_true &= b,
                        _ => {
                            return Err(InterpError::TypeMismatch {
                                context: "OpGroupNonUniformAll",
                                detail: format!("expected bool predicate, got {v:?}"),
                            });
                        }
                    }
                }
            }
            let res = if any_poison {
                Value::Poison
            } else {
                Value::Bool(all_true)
            };
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = res.clone();
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_ANY => {
            let pred_id = operands[3];
            let mut any_true = false;
            let mut any_poison = false;
            for (i, lv) in lanes.iter().enumerate() {
                if participates(lv) {
                    let v = read_operand(i, pred_id)?;
                    match v {
                        Value::Poison => any_poison = true,
                        Value::Bool(b) => any_true |= b,
                        _ => {
                            return Err(InterpError::TypeMismatch {
                                context: "OpGroupNonUniformAny",
                                detail: format!("expected bool predicate, got {v:?}"),
                            });
                        }
                    }
                }
            }
            let res = if any_poison {
                Value::Poison
            } else {
                Value::Bool(any_true)
            };
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = res.clone();
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_ALL_EQUAL => {
            let val_id = operands[3];
            let mut first: Option<Value> = None;
            let mut eq = true;
            let mut any_poison = false;
            for (i, lv) in lanes.iter().enumerate() {
                if participates(lv) {
                    let v = read_operand(i, val_id)?;
                    if v.is_poison() {
                        any_poison = true;
                    } else if let Some(ref f) = first {
                        if !f.ord_eq(&v) {
                            eq = false;
                        }
                    } else {
                        // Even a single NaN lane fails OpFOrdEqual(x, x) -> false.
                        if !v.ord_eq(&v) {
                            eq = false;
                        }
                        first = Some(v);
                    }
                }
            }
            let res = if any_poison {
                Value::Poison
            } else {
                Value::Bool(eq)
            };
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = res.clone();
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BALLOT => {
            let pred_id = operands[3];
            let mut mask = 0u128;
            let mut any_poison = false;
            for (i, lv) in lanes.iter().enumerate() {
                if participates(lv) {
                    let v = read_operand(i, pred_id)?;
                    match v {
                        Value::Poison => any_poison = true,
                        Value::Bool(true) if lv.lane_id < subgroup_size => {
                            mask |= 1u128 << lv.lane_id;
                        }
                        Value::Bool(false) | Value::Bool(true) => {}
                        _ => {
                            return Err(InterpError::TypeMismatch {
                                context: "OpGroupNonUniformBallot",
                                detail: format!("expected bool predicate, got {v:?}"),
                            });
                        }
                    }
                }
            }
            let res = if any_poison {
                Value::Poison
            } else {
                Value::uvec4([
                    mask as u32,
                    (mask >> 32) as u32,
                    (mask >> 64) as u32,
                    (mask >> 96) as u32,
                ])
            };
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = res.clone();
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_INVERSE_BALLOT => {
            let val_id = operands[3];
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let v = read_operand(i, val_id)?;
                    out[i] = if v.is_poison() {
                        Value::Poison
                    } else {
                        let mask = ballot_u128(&v)?;
                        Value::Bool(lv.lane_id < 128 && ((mask >> lv.lane_id) & 1) != 0)
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BALLOT_BIT_EXTRACT => {
            let val_id = operands[3];
            let bit_id = operands[4];
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let v = read_operand(i, val_id)?;
                    let idx = read_operand(i, bit_id)?;
                    out[i] = if v.is_poison() || idx.is_poison() {
                        Value::Poison
                    } else {
                        let mask = ballot_u128(&v)?;
                        let b = idx.as_u32().unwrap_or(128);
                        if b >= subgroup_size || b >= 128 {
                            Value::Poison
                        } else {
                            Value::Bool(((mask >> b) & 1) != 0)
                        }
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => {
            let gop = operands[3];
            let val_id = operands[4];
            let valid_mask = subgroup_mask(subgroup_size);
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let v = read_operand(i, val_id)?;
                    out[i] = if v.is_poison() {
                        Value::Poison
                    } else {
                        let bits = ballot_u128(&v)? & valid_mask;
                        let count = match gop {
                            0 => bits.count_ones(), // Reduce
                            1 => {
                                // InclusiveScan: bits 0..=lane_id
                                let m = if lv.lane_id >= 127 {
                                    u128::MAX
                                } else {
                                    (1u128 << (lv.lane_id + 1)) - 1
                                };
                                (bits & m).count_ones()
                            }
                            2 => {
                                // ExclusiveScan: bits 0..lane_id
                                let m = if lv.lane_id == 0 {
                                    0
                                } else if lv.lane_id >= 128 {
                                    u128::MAX
                                } else {
                                    (1u128 << lv.lane_id) - 1
                                };
                                (bits & m).count_ones()
                            }
                            other => {
                                return Err(InterpError::Decode(format!(
                                    "unknown GroupOperation {other}"
                                )));
                            }
                        };
                        Value::U32(count)
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB => {
            let val_id = operands[3];
            let valid_mask = subgroup_mask(subgroup_size);
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let v = read_operand(i, val_id)?;
                    out[i] = if v.is_poison() {
                        Value::Poison
                    } else {
                        let bits = ballot_u128(&v)? & valid_mask;
                        if bits == 0 {
                            Value::Poison
                        } else {
                            Value::U32(bits.trailing_zeros())
                        }
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BALLOT_FIND_MSB => {
            let val_id = operands[3];
            let valid_mask = subgroup_mask(subgroup_size);
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let v = read_operand(i, val_id)?;
                    out[i] = if v.is_poison() {
                        Value::Poison
                    } else {
                        let bits = ballot_u128(&v)? & valid_mask;
                        if bits == 0 {
                            Value::Poison
                        } else {
                            Value::U32(127 - bits.leading_zeros())
                        }
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BROADCAST_FIRST => {
            let val_id = operands[3];
            let first_idx = lanes
                .iter()
                .enumerate()
                .filter(|(_, lv)| participates(lv))
                .min_by_key(|(_, lv)| lv.lane_id)
                .map(|(i, _)| i);
            let bval = match first_idx {
                Some(idx) => read_operand(idx, val_id)?,
                None => poison_res.clone(),
            };
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = bval.clone();
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_BROADCAST => {
            let val_id = operands[3];
            let id_op = operands[4];
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let id_val = read_operand(i, id_op)?;
                    out[i] = if id_val.is_poison() {
                        poison_res.clone()
                    } else {
                        let target = id_val.as_u32().unwrap_or(u32::MAX);
                        match find_active_lane(target) {
                            Some(src_i) => read_operand(src_i, val_id)?,
                            None => poison_res.clone(),
                        }
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_SHUFFLE
        | spv::op::GROUP_NON_UNIFORM_SHUFFLE_XOR
        | spv::op::GROUP_NON_UNIFORM_SHUFFLE_UP
        | spv::op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => {
            let val_id = operands[3];
            let id_op = operands[4];
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let idx_val = read_operand(i, id_op)?;
                    if idx_val.is_poison() {
                        out[i] = poison_res.clone();
                        continue;
                    }
                    let arg = idx_val.as_u32().unwrap_or(u32::MAX);
                    let target: Option<u32> = match opcode {
                        spv::op::GROUP_NON_UNIFORM_SHUFFLE => Some(arg),
                        spv::op::GROUP_NON_UNIFORM_SHUFFLE_XOR => Some(lv.lane_id ^ arg),
                        spv::op::GROUP_NON_UNIFORM_SHUFFLE_UP => lv.lane_id.checked_sub(arg),
                        spv::op::GROUP_NON_UNIFORM_SHUFFLE_DOWN => lv.lane_id.checked_add(arg),
                        _ => None,
                    };
                    out[i] = match target.and_then(find_active_lane) {
                        Some(src_i) => read_operand(src_i, val_id)?,
                        None => poison_res.clone(),
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_QUAD_BROADCAST => {
            let val_id = operands[3];
            let idx_op = operands[4];
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let idx_val = read_operand(i, idx_op)?;
                    if idx_val.is_poison() {
                        out[i] = poison_res.clone();
                        continue;
                    }
                    let qidx = idx_val.as_u32().unwrap_or(u32::MAX);
                    let target = if qidx < 4 {
                        Some((lv.lane_id & !3) | qidx)
                    } else {
                        None
                    };
                    out[i] = match target.and_then(find_active_lane) {
                        Some(src_i) => read_operand(src_i, val_id)?,
                        None => poison_res.clone(),
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_QUAD_SWAP => {
            let val_id = operands[3];
            let dir_op = operands[4];
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    let dir_val = read_operand(i, dir_op)?;
                    if dir_val.is_poison() {
                        out[i] = poison_res.clone();
                        continue;
                    }
                    let xor_mask = match dir_val.as_u32() {
                        Some(0) => Some(1u32), // Horizontal
                        Some(1) => Some(2u32), // Vertical
                        Some(2) => Some(3u32), // Diagonal
                        _ => None,
                    };
                    out[i] = match xor_mask.and_then(|m| find_active_lane(lv.lane_id ^ m)) {
                        Some(src_i) => read_operand(src_i, val_id)?,
                        None => poison_res.clone(),
                    };
                }
            }
        }

        spv::op::GROUP_NON_UNIFORM_I_ADD
        | spv::op::GROUP_NON_UNIFORM_F_ADD
        | spv::op::GROUP_NON_UNIFORM_I_MUL
        | spv::op::GROUP_NON_UNIFORM_F_MUL
        | spv::op::GROUP_NON_UNIFORM_S_MIN
        | spv::op::GROUP_NON_UNIFORM_U_MIN
        | spv::op::GROUP_NON_UNIFORM_F_MIN
        | spv::op::GROUP_NON_UNIFORM_S_MAX
        | spv::op::GROUP_NON_UNIFORM_U_MAX
        | spv::op::GROUP_NON_UNIFORM_F_MAX
        | spv::op::GROUP_NON_UNIFORM_BITWISE_AND
        | spv::op::GROUP_NON_UNIFORM_BITWISE_OR
        | spv::op::GROUP_NON_UNIFORM_BITWISE_XOR => {
            let gop = operands[3];
            let val_id = operands[4];
            let result_ty = module
                .types
                .get(&result_ty_id)
                .ok_or(InterpError::MissingId(result_ty_id))?;
            eval_subgroup_arithmetic(
                opcode,
                gop,
                result_ty,
                module,
                lanes,
                participates,
                |i| read_operand(i, val_id),
                &mut out,
            )?;
        }

        _ => {
            return Err(InterpError::UnsupportedOpcode {
                opcode,
                word_offset: 0,
            });
        }
    }

    Ok(out)
}

fn subgroup_mask(subgroup_size: u32) -> u128 {
    if subgroup_size >= 128 {
        u128::MAX
    } else {
        (1u128 << subgroup_size) - 1
    }
}

fn ballot_u128(v: &Value) -> Result<u128, InterpError> {
    let w = v.as_uvec4().ok_or_else(|| InterpError::TypeMismatch {
        context: "ballot_u128",
        detail: format!("expected uvec4 ballot, got {v:?}"),
    })?;
    Ok((w[0] as u128)
        | ((w[1] as u128) << 32)
        | ((w[2] as u128) << 64)
        | ((w[3] as u128) << 96))
}

#[allow(clippy::too_many_arguments)]
fn eval_subgroup_arithmetic(
    opcode: u16,
    gop: u32,
    result_ty: &SpvType,
    module: &ParsedModule,
    lanes: &[LaneView],
    participates: impl Fn(&LaneView) -> bool,
    read_val: impl Fn(usize) -> Result<Value, InterpError>,
    out: &mut [Value],
) -> Result<(), InterpError> {
    let (elem_ty, is_vec, count) = match result_ty {
        SpvType::Vector { elem, count } => (
            module.types.get(elem).ok_or(InterpError::MissingId(*elem))?,
            true,
            *count as usize,
        ),
        other => (other, false, 1),
    };

    // Sort participating lane indices by physical lane_id ascending for scans.
    let mut part: Vec<(u32, usize, SmallVec<[Scalar; 4]>)> = Vec::new();
    for (i, lv) in lanes.iter().enumerate() {
        if participates(lv) {
            let v = read_val(i)?;
            let scalars = if v.is_poison() {
                smallvec::smallvec![Scalar::Poison; count]
            } else {
                v.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
                    context: "GroupNonUniformArithmetic",
                    detail: format!("expected scalar/vec, got {v:?}"),
                })?
            };
            part.push((lv.lane_id, i, scalars));
        }
    }
    part.sort_by_key(|(lid, _, _)| *lid);

    let id_scalar = identity_scalar(opcode, elem_ty)?;
    let id_vec: SmallVec<[Scalar; 4]> = smallvec::smallvec![id_scalar; count];

    match gop {
        0 => {
            // Reduce
            let mut acc = id_vec;
            for (_, _, vals) in &part {
                acc = combine_vec(opcode, elem_ty, &acc, vals)?;
            }
            let res = Value::from_scalars(acc, is_vec);
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    out[i] = res.clone();
                }
            }
        }
        1 | 2 => {
            // InclusiveScan (1) / ExclusiveScan (2)
            let mut running = id_vec;
            let mut by_lane_id: Vec<(u32, Value)> = Vec::with_capacity(part.len());
            for (lid, _, vals) in &part {
                if gop == 2 {
                    by_lane_id.push((*lid, Value::from_scalars(running.clone(), is_vec)));
                    running = combine_vec(opcode, elem_ty, &running, vals)?;
                } else {
                    running = combine_vec(opcode, elem_ty, &running, vals)?;
                    by_lane_id.push((*lid, Value::from_scalars(running.clone(), is_vec)));
                }
            }
            for (i, lv) in lanes.iter().enumerate() {
                if lv.active {
                    if let Some((_, val)) = by_lane_id.iter().find(|(lid, _)| *lid == lv.lane_id) {
                        out[i] = val.clone();
                    } else {
                        out[i] = Value::Poison;
                    }
                }
            }
        }
        other => {
            return Err(InterpError::Decode(format!(
                "unsupported GroupOperation {other}"
            )));
        }
    }

    Ok(())
}

fn identity_scalar(opcode: u16, elem_ty: &SpvType) -> Result<Scalar, InterpError> {
    match elem_ty {
        SpvType::Int { width, signed } => {
            let bits = match opcode {
                spv::op::GROUP_NON_UNIFORM_I_ADD
                | spv::op::GROUP_NON_UNIFORM_BITWISE_OR
                | spv::op::GROUP_NON_UNIFORM_BITWISE_XOR
                | spv::op::GROUP_NON_UNIFORM_U_MAX => 0u64,
                spv::op::GROUP_NON_UNIFORM_I_MUL => 1u64,
                spv::op::GROUP_NON_UNIFORM_BITWISE_AND | spv::op::GROUP_NON_UNIFORM_U_MIN => u64::MAX,
                spv::op::GROUP_NON_UNIFORM_S_MIN => match width {
                    8 => i8::MAX as u8 as u64,
                    16 => i16::MAX as u16 as u64,
                    32 => i32::MAX as u32 as u64,
                    64 => i64::MAX as u64,
                    _ => u64::MAX,
                },
                spv::op::GROUP_NON_UNIFORM_S_MAX => match width {
                    8 => i8::MIN as u8 as u64,
                    16 => i16::MIN as u16 as u64,
                    32 => i32::MIN as u32 as u64,
                    64 => i64::MIN as u64,
                    _ => 0,
                },
                _ => 0,
            };
            Scalar::from_int_bits(*width, *signed, bits)
                .ok_or_else(|| InterpError::Decode(format!("unsupported int width {width}")))
        }
        SpvType::Float { width } => {
            let v = match opcode {
                spv::op::GROUP_NON_UNIFORM_F_ADD => 0.0,
                spv::op::GROUP_NON_UNIFORM_F_MUL => 1.0,
                spv::op::GROUP_NON_UNIFORM_F_MIN => f64::INFINITY,
                spv::op::GROUP_NON_UNIFORM_F_MAX => f64::NEG_INFINITY,
                _ => 0.0,
            };
            Scalar::from_f64(*width, v)
                .ok_or_else(|| InterpError::Decode(format!("unsupported float width {width}")))
        }
        _ => Err(InterpError::TypeMismatch {
            context: "identity_scalar",
            detail: format!("non-arithmetic type {elem_ty:?}"),
        }),
    }
}

fn combine_vec(
    opcode: u16,
    elem_ty: &SpvType,
    a: &[Scalar],
    b: &[Scalar],
) -> Result<SmallVec<[Scalar; 4]>, InterpError> {
    let mut out = SmallVec::with_capacity(a.len());
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.is_poison() || y.is_poison() {
            out.push(Scalar::Poison);
            continue;
        }
        out.push(combine_scalar(opcode, elem_ty, x, y)?);
    }
    Ok(out)
}

fn combine_scalar(
    opcode: u16,
    elem_ty: &SpvType,
    a: Scalar,
    b: Scalar,
) -> Result<Scalar, InterpError> {
    match elem_ty {
        SpvType::Int { width, signed } => {
            let au = a.as_u64_bits().unwrap_or(0);
            let bu = b.as_u64_bits().unwrap_or(0);
            let ai = a.as_i64_sext().unwrap_or(0);
            let bi = b.as_i64_sext().unwrap_or(0);
            let bits = match opcode {
                spv::op::GROUP_NON_UNIFORM_I_ADD => au.wrapping_add(bu),
                spv::op::GROUP_NON_UNIFORM_I_MUL => au.wrapping_mul(bu),
                spv::op::GROUP_NON_UNIFORM_S_MIN => ai.min(bi) as u64,
                spv::op::GROUP_NON_UNIFORM_U_MIN => au.min(bu),
                spv::op::GROUP_NON_UNIFORM_S_MAX => ai.max(bi) as u64,
                spv::op::GROUP_NON_UNIFORM_U_MAX => au.max(bu),
                spv::op::GROUP_NON_UNIFORM_BITWISE_AND => au & bu,
                spv::op::GROUP_NON_UNIFORM_BITWISE_OR => au | bu,
                spv::op::GROUP_NON_UNIFORM_BITWISE_XOR => au ^ bu,
                _ => {
                    return Err(InterpError::UnsupportedOpcode {
                        opcode,
                        word_offset: 0,
                    });
                }
            };
            Scalar::from_int_bits(*width, *signed, bits)
                .ok_or_else(|| InterpError::Decode(format!("unsupported int width {width}")))
        }
        SpvType::Float { width } => {
            let af = a.as_f64().unwrap_or(f64::NAN);
            let bf = b.as_f64().unwrap_or(f64::NAN);
            let r = match opcode {
                spv::op::GROUP_NON_UNIFORM_F_ADD => af + bf,
                spv::op::GROUP_NON_UNIFORM_F_MUL => af * bf,
                spv::op::GROUP_NON_UNIFORM_F_MIN => af.min(bf),
                spv::op::GROUP_NON_UNIFORM_F_MAX => af.max(bf),
                _ => {
                    return Err(InterpError::UnsupportedOpcode {
                        opcode,
                        word_offset: 0,
                    });
                }
            };
            Ok(match width {
                16 => Scalar::F16(f32_to_f16(r as f32)),
                32 => Scalar::F32(r as f32),
                64 => Scalar::F64(r),
                _ => return Err(InterpError::Decode(format!("unsupported float width {width}"))),
            })
        }
        _ => Err(InterpError::TypeMismatch {
            context: "combine_scalar",
            detail: format!("non-arithmetic element type {elem_ty:?}"),
        }),
    }
}

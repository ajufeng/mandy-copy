//! `GLSL.std.450` extended instruction evaluator with strict Poison propagation.

use smallvec::{SmallVec, smallvec};

use crate::InterpError;
use crate::decode::{ParsedModule, SpvType};
use crate::value::{Scalar, Value, f16_to_f32, f32_to_f16};

/// Evaluates a `GLSL.std.450` extended instruction (`OpExtInst`) for a single invocation.
pub fn eval_glsl_ext(
    glsl_op: u32,
    result_ty_id: u32,
    args: &[Value],
    module: &ParsedModule,
) -> Result<Value, InterpError> {
    if args.iter().any(Value::is_poison) {
        return Ok(module.poison_for_type(result_ty_id));
    }

    let need = |idx: usize, name: &'static str| -> Result<&Value, InterpError> {
        args.get(idx).ok_or_else(|| InterpError::TypeMismatch {
            context: name,
            detail: format!("GLSL.std.450#{glsl_op} missing operand {idx}"),
        })
    };

    // Special non-componentwise ops first.
    match glsl_op {
        58 => {
            // PackHalf2x16(vec2) -> u32
            let a0 = need(0, "PackHalf2x16")?;
            let v = a0.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
                context: "PackHalf2x16",
                detail: format!("expected vec2, got {a0:?}"),
            })?;
            if v.len() != 2 {
                return Err(InterpError::TypeMismatch {
                    context: "PackHalf2x16",
                    detail: format!("expected 2 lanes, got {}", v.len()),
                });
            }
            let lo = f32_to_f16(v[0].as_f64().unwrap_or(0.0) as f32) as u32;
            let hi = f32_to_f16(v[1].as_f64().unwrap_or(0.0) as f32) as u32;
            return Ok(Value::U32(lo | (hi << 16)));
        }
        62 => {
            // UnpackHalf2x16(u32) -> vec2
            let a0 = need(0, "UnpackHalf2x16")?;
            let bits = a0.as_u32().ok_or_else(|| InterpError::TypeMismatch {
                context: "UnpackHalf2x16",
                detail: format!("expected u32, got {a0:?}"),
            })?;
            let a = f16_to_f32((bits & 0xFFFF) as u16);
            let b = f16_to_f32((bits >> 16) as u16);
            return Ok(Value::Vec(smallvec![Scalar::F32(a), Scalar::F32(b)]));
        }
        55 => {
            // PackUnorm4x8(vec4) -> u32
            let v = need(0, "PackUnorm4x8")?.to_scalars().unwrap_or_default();
            let mut out = 0u32;
            for (i, s) in v.iter().take(4).enumerate() {
                let f = s.as_f64().unwrap_or(0.0).clamp(0.0, 1.0);
                let b = (f * 255.0).round() as u32;
                out |= (b & 0xFF) << (i * 8);
            }
            return Ok(Value::U32(out));
        }
        64 => {
            // UnpackUnorm4x8(u32) -> vec4
            let bits = need(0, "UnpackUnorm4x8")?.as_u32().unwrap_or(0);
            let mut lanes = SmallVec::with_capacity(4);
            for i in 0..4 {
                lanes.push(Scalar::F32(((bits >> (i * 8)) & 0xFF) as f32 / 255.0));
            }
            return Ok(Value::Vec(lanes));
        }
        54 => {
            // PackSnorm4x8(vec4) -> u32
            let v = need(0, "PackSnorm4x8")?.to_scalars().unwrap_or_default();
            let mut out = 0u32;
            for (i, s) in v.iter().take(4).enumerate() {
                let f = s.as_f64().unwrap_or(0.0).clamp(-1.0, 1.0);
                let b = (f * 127.0).round() as i8 as u8 as u32;
                out |= (b & 0xFF) << (i * 8);
            }
            return Ok(Value::U32(out));
        }
        63 => {
            // UnpackSnorm4x8(u32) -> vec4
            let bits = need(0, "UnpackSnorm4x8")?.as_u32().unwrap_or(0);
            let mut lanes = SmallVec::with_capacity(4);
            for i in 0..4 {
                let b = ((bits >> (i * 8)) & 0xFF) as u8 as i8;
                lanes.push(Scalar::F32((b as f32 / 127.0).clamp(-1.0, 1.0)));
            }
            return Ok(Value::Vec(lanes));
        }
        66 => {
            // Length(v)
            let v = need(0, "Length")?.to_scalars().unwrap_or_default();
            let sum: f64 = v.iter().map(|s| s.as_f64().unwrap_or(0.0).powi(2)).sum();
            return scalar_float_result(result_ty_id, module, sum.sqrt());
        }
        67 => {
            // Distance(a, b)
            let a = need(0, "Distance")?.to_scalars().unwrap_or_default();
            let b = need(1, "Distance")?.to_scalars().unwrap_or_default();
            let sum: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x.as_f64().unwrap_or(0.0) - y.as_f64().unwrap_or(0.0)).powi(2))
                .sum();
            return scalar_float_result(result_ty_id, module, sum.sqrt());
        }
        68 => {
            // Cross(a, b) -> vec3
            let a = need(0, "Cross")?.to_scalars().unwrap_or_default();
            let b = need(1, "Cross")?.to_scalars().unwrap_or_default();
            if a.len() < 3 || b.len() < 3 {
                return Err(InterpError::TypeMismatch {
                    context: "Cross",
                    detail: format!("Cross requires vec3 args, got ({}, {})", a.len(), b.len()),
                });
            }
            let ax = a[0].as_f64().unwrap_or(0.0);
            let ay = a[1].as_f64().unwrap_or(0.0);
            let az = a[2].as_f64().unwrap_or(0.0);
            let bx = b[0].as_f64().unwrap_or(0.0);
            let by = b[1].as_f64().unwrap_or(0.0);
            let bz = b[2].as_f64().unwrap_or(0.0);
            return Ok(Value::Vec(smallvec![
                Scalar::F32((ay * bz - az * by) as f32),
                Scalar::F32((az * bx - ax * bz) as f32),
                Scalar::F32((ax * by - ay * bx) as f32),
            ]));
        }
        69 => {
            // Normalize(v)
            let a0 = need(0, "Normalize")?;
            let v = a0.to_scalars().unwrap_or_default();
            let len = v
                .iter()
                .map(|s| s.as_f64().unwrap_or(0.0).powi(2))
                .sum::<f64>()
                .sqrt();
            let res: SmallVec<[Scalar; 4]> = v
                .iter()
                .map(|s| Scalar::F32((s.as_f64().unwrap_or(0.0) / len) as f32))
                .collect();
            return Ok(Value::from_scalars(res, matches!(a0, Value::Vec(_))));
        }
        59 => {
            // PackDouble2x32: uvec2(lo, hi) -> f64
            let a0 = args.first().ok_or_else(|| InterpError::TypeMismatch {
                context: "PackDouble2x32",
                detail: "missing operand".to_string(),
            })?;
            let sc = a0.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
                context: "PackDouble2x32",
                detail: format!("expected uvec2, got {a0:?}"),
            })?;
            if sc.len() < 2 {
                return Err(InterpError::TypeMismatch {
                    context: "PackDouble2x32",
                    detail: format!("expected 2 components, got {}", sc.len()),
                });
            }
            let lo = sc[0].as_u64_bits().unwrap_or(0) & 0xFFFF_FFFF;
            let hi = sc[1].as_u64_bits().unwrap_or(0) & 0xFFFF_FFFF;
            return Ok(Value::F64(f64::from_bits(lo | (hi << 32))));
        }
        65 => {
            // UnpackDouble2x32: f64 -> uvec2(lo, hi)
            let a0 = args.first().ok_or_else(|| InterpError::TypeMismatch {
                context: "UnpackDouble2x32",
                detail: "missing operand".to_string(),
            })?;
            let bits = match *a0 {
                Value::F64(d) => d.to_bits(),
                _ => {
                    return Err(InterpError::TypeMismatch {
                        context: "UnpackDouble2x32",
                        detail: format!("expected f64, got {a0:?}"),
                    });
                }
            };
            let lo = Scalar::U32(bits as u32);
            let hi = Scalar::U32((bits >> 32) as u32);
            return Ok(Value::Vec(SmallVec::from_slice(&[lo, hi])));
        }
        _ => {}
    }

    let rty = module
        .types
        .get(&result_ty_id)
        .ok_or(InterpError::MissingId(result_ty_id))?;
    let (elem_ty, is_vec, len) = match rty {
        SpvType::Vector { elem, count } => (
            module.types.get(elem).ok_or(InterpError::MissingId(*elem))?,
            true,
            *count as usize,
        ),
        other => (other, false, 1),
    };

    let arg_vecs: Vec<SmallVec<[Scalar; 4]>> = args
        .iter()
        .map(|a| {
            a.to_scalars().ok_or_else(|| InterpError::TypeMismatch {
                context: "GLSL.std.450",
                detail: format!("expected scalar/vec arg, got {a:?}"),
            })
        })
        .collect::<Result<_, _>>()?;

    let min_args = match glsl_op {
        43 | 44 | 45 | 46 | 49 | 50 | 81 => 3,
        25 | 26 | 37 | 38 | 39 | 40 | 41 | 42 | 48 | 79 | 80 => 2,
        _ => 1,
    };
    if arg_vecs.len() < min_args {
        return Err(InterpError::TypeMismatch {
            context: "GLSL.std.450",
            detail: format!("GLSL.std.450#{glsl_op} needs {min_args} args, got {}", arg_vecs.len()),
        });
    }
    for (idx, v) in arg_vecs.iter().enumerate() {
        if v.len() != 1 && v.len() < len {
            return Err(InterpError::TypeMismatch {
                context: "GLSL.std.450",
                detail: format!("arg {idx} lane count {} < result {len}", v.len()),
            });
        }
    }

    let mut out = SmallVec::with_capacity(len);
    for lane in 0..len {
        let get = |i: usize| -> Scalar {
            let v = &arg_vecs[i];
            if v.len() == 1 { v[0] } else { v[lane] }
        };
        let s = eval_glsl_lane(glsl_op, elem_ty, args.len(), &get)?;
        out.push(s);
    }

    Ok(Value::from_scalars(out, is_vec))
}

fn scalar_float_result(
    ty_id: u32,
    module: &ParsedModule,
    val: f64,
) -> Result<Value, InterpError> {
    match module.types.get(&ty_id) {
        Some(SpvType::Float { width }) => Ok(Scalar::from_f64(*width, val)
            .unwrap_or(Scalar::F32(val as f32))
            .into_value()),
        _ => Ok(Value::F32(val as f32)),
    }
}

fn eval_glsl_lane(
    glsl_op: u32,
    elem_ty: &SpvType,
    nargs: usize,
    get: &impl Fn(usize) -> Scalar,
) -> Result<Scalar, InterpError> {
    let f = |i: usize| -> f64 { get(i).as_f64().unwrap_or(f64::NAN) };
    let u = |i: usize| -> u64 { get(i).as_u64_bits().unwrap_or(0) };
    let s = |i: usize| -> i64 { get(i).as_i64_sext().unwrap_or(0) };
    let make_f = |v: f64| -> Result<Scalar, InterpError> {
        let w = match *elem_ty {
            SpvType::Float { width } => width,
            _ => 32,
        };
        Scalar::from_f64(w, v)
            .ok_or_else(|| InterpError::Decode(format!("unsupported float width {w}")))
    };
    let make_i = |bits: u64| -> Result<Scalar, InterpError> {
        let (w, signed) = match *elem_ty {
            SpvType::Int { width, signed } => (width, signed),
            _ => (32, false),
        };
        Scalar::from_int_bits(w, signed, bits)
            .ok_or_else(|| InterpError::Decode(format!("unsupported int width {w}")))
    };

    if nargs == 0 {
        return Err(InterpError::UnsupportedExtInst {
            ext: "GLSL.std.450".to_string(),
            op: glsl_op,
        });
    }

    match glsl_op {
        1 => make_f(f(0).round()),                  // Round
        2 => make_f(f(0).round_ties_even()),        // RoundEven
        3 => make_f(f(0).trunc()),                  // Trunc
        4 => make_f(f(0).abs()),                    // FAbs
        5 => make_i(s(0).wrapping_abs() as u64),    // SAbs
        6 => {
            let x = f(0);
            make_f(if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            })
        } // FSign
        7 => make_i(s(0).signum() as u64),          // SSign
        8 => make_f(f(0).floor()),                  // Floor
        9 => make_f(f(0).ceil()),                   // Ceil
        10 => {
            let x = f(0);
            make_f(x - x.floor())
        } // Fract
        13 => make_f(f(0).sin()),                   // Sin
        14 => make_f(f(0).cos()),                   // Cos
        15 => make_f(f(0).tan()),                   // Tan
        16 => make_f(f(0).asin()),                  // Asin
        17 => make_f(f(0).acos()),                  // Acos
        18 => make_f(f(0).atan()),                  // Atan
        25 => make_f(f(0).atan2(f(1))),             // Atan2
        26 => make_f(f(0).powf(f(1))),              // Pow
        27 => make_f(f(0).exp()),                   // Exp
        28 => make_f(f(0).ln()),                    // Log
        29 => make_f(f(0).exp2()),                  // Exp2
        30 => make_f(f(0).log2()),                  // Log2
        31 => make_f(f(0).sqrt()),                  // Sqrt
        32 => make_f(1.0 / f(0).sqrt()),            // InverseSqrt
        37 | 79 => {
            // FMin / NMin
            let (a, b) = (f(0), f(1));
            make_f(if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else {
                a.min(b)
            })
        }
        38 => make_i(u(0).min(u(1))),               // UMin
        39 => make_i(s(0).min(s(1)) as u64),        // SMin
        40 | 80 => {
            // FMax / NMax
            let (a, b) = (f(0), f(1));
            make_f(if a.is_nan() {
                b
            } else if b.is_nan() {
                a
            } else {
                a.max(b)
            })
        }
        41 => make_i(u(0).max(u(1))),               // UMax
        42 => make_i(s(0).max(s(1)) as u64),        // SMax
        43 | 81 => {
            // FClamp / NClamp
            let (x, lo, hi) = (f(0), f(1), f(2));
            let m = if x.is_nan() { lo } else { x.max(lo) };
            make_f(if m.is_nan() { hi } else { m.min(hi) })
        }
        44 => make_i(u(0).max(u(1)).min(u(2))),     // UClamp
        45 => make_i(s(0).max(s(1)).min(s(2)) as u64), // SClamp
        46 => {
            // FMix(x, y, a) = x*(1-a) + y*a
            let (x, y, a) = (f(0), f(1), f(2));
            make_f(x * (1.0 - a) + y * a)
        }
        48 => make_f(if f(1) < f(0) { 0.0 } else { 1.0 }), // Step(edge, x)
        49 => {
            // SmoothStep(e0, e1, x)
            let (e0, e1, x) = (f(0), f(1), f(2));
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            make_f(t * t * (3.0 - 2.0 * t))
        }
        50 => {
            // Fma(a, b, c)
            match *elem_ty {
                SpvType::Float { width: 32 } => Ok(Scalar::F32(
                    (f(0) as f32).mul_add(f(1) as f32, f(2) as f32),
                )),
                SpvType::Float { width: 64 } => Ok(Scalar::F64(f(0).mul_add(f(1), f(2)))),
                SpvType::Float { width: 16 } => Ok(Scalar::F16(f32_to_f16(
                    (f(0) as f32).mul_add(f(1) as f32, f(2) as f32),
                ))),
                _ => make_f(f(0).mul_add(f(1), f(2))),
            }
        }
        73 => {
            // FindILsb
            let v = u(0) as u32;
            let r = if v == 0 { -1i32 } else { v.trailing_zeros() as i32 };
            make_i(r as u32 as u64)
        }
        74 => {
            // FindSMsb
            let v = s(0) as i32;
            let r = if v == 0 || v == -1 {
                -1i32
            } else {
                let adj = if v < 0 { !v as u32 } else { v as u32 };
                (31 - adj.leading_zeros()) as i32
            };
            make_i(r as u32 as u64)
        }
        75 => {
            // FindUMsb
            let v = u(0) as u32;
            let r = if v == 0 {
                -1i32
            } else {
                (31 - v.leading_zeros()) as i32
            };
            make_i(r as u32 as u64)
        }
        _ => Err(InterpError::UnsupportedExtInst {
            ext: "GLSL.std.450".to_string(),
            op: glsl_op,
        }),
    }
}

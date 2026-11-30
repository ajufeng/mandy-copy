//! SPIR-V type, constant, specialization-constant, and undef emission helpers for [`Encoder`].

use vk_spv_ir::{ConstValue, IrType, SpecConstDefault, StorageClass, TypeId, ValueDef, ValueId};

use crate::constants::{builtin_word, dec, dim_word, emit_inst, image_format_word, op, storage_class_word};
use crate::encode::{EmitError, Encoder};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum NonStructTypeKey {
    Void,
    Bool,
    Int {
        width: u8,
        signed: bool,
    },
    Float {
        width: u8,
    },
    Vec {
        elem: u32,
        len: u8,
    },
    Array {
        elem: u32,
        len: u32,
        stride: Option<u32>,
    },
    RuntimeArray {
        elem: u32,
        stride: Option<u32>,
    },
    Pointer {
        sc: StorageClass,
        pointee: u32,
        stride: Option<u32>,
    },
    Image {
        sampled_type: u32,
        dim: u32,
        depth: u8,
        arrayed: bool,
        ms: bool,
        sampled: u8,
        fmt: u32,
    },
    Sampler,
    SampledImage {
        image: u32,
    },
    Function {
        ret: u32,
        params: Vec<u32>,
    },
}

impl<'a> Encoder<'a> {
    pub(crate) fn intern_spv_type(&mut self, key: NonStructTypeKey) -> u32 {
        if let Some(&id) = self.type_cache.get(&key) {
            return id;
        }
        let id = self.alloc_id();
        match &key {
            NonStructTypeKey::Void => emit_inst(&mut self.sec_types_consts, op::TYPE_VOID, &[id]),
            NonStructTypeKey::Bool => emit_inst(&mut self.sec_types_consts, op::TYPE_BOOL, &[id]),
            NonStructTypeKey::Int { width, signed } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_INT,
                &[id, *width as u32, u32::from(*signed)],
            ),
            NonStructTypeKey::Float { width } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_FLOAT,
                &[id, *width as u32],
            ),
            NonStructTypeKey::Vec { elem, len } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_VECTOR,
                &[id, *elem, *len as u32],
            ),
            NonStructTypeKey::Array { elem, len, stride } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_ARRAY,
                    &[id, *elem, *len],
                );
                if let Some(s) = stride {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::ARRAY_STRIDE, *s]);
                }
            }
            NonStructTypeKey::RuntimeArray { elem, stride } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_RUNTIME_ARRAY,
                    &[id, *elem],
                );
                if let Some(s) = stride {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::ARRAY_STRIDE, *s]);
                }
            }
            NonStructTypeKey::Pointer {
                sc,
                pointee,
                stride,
            } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_POINTER,
                    &[id, storage_class_word(*sc), *pointee],
                );
                if let Some(s) = stride {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::ARRAY_STRIDE, *s]);
                }
            }
            NonStructTypeKey::Image {
                sampled_type,
                dim,
                depth,
                arrayed,
                ms,
                sampled,
                fmt,
            } => emit_inst(
                &mut self.sec_types_consts,
                op::TYPE_IMAGE,
                &[
                    id,
                    *sampled_type,
                    *dim,
                    *depth as u32,
                    u32::from(*arrayed),
                    u32::from(*ms),
                    *sampled as u32,
                    *fmt,
                ],
            ),
            NonStructTypeKey::Sampler => {
                emit_inst(&mut self.sec_types_consts, op::TYPE_SAMPLER, &[id]);
            }
            NonStructTypeKey::SampledImage { image } => {
                emit_inst(
                    &mut self.sec_types_consts,
                    op::TYPE_SAMPLED_IMAGE,
                    &[id, *image],
                );
            }
            NonStructTypeKey::Function { ret, params } => {
                let mut ops = Vec::with_capacity(2 + params.len());
                ops.extend_from_slice(&[id, *ret]);
                ops.extend_from_slice(params);
                emit_inst(&mut self.sec_types_consts, op::TYPE_FUNCTION, &ops);
            }
        }
        self.type_cache.insert(key, id);
        id
    }

    pub(crate) fn emit_type(&mut self, ty_id: TypeId) -> Result<u32, EmitError> {
        if let Some(id) = self.type_ids[ty_id.index()] {
            return Ok(id);
        }
        let spv_id = match self.module.ty(ty_id) {
            IrType::Void => self.intern_spv_type(NonStructTypeKey::Void),
            IrType::Bool => self.intern_spv_type(NonStructTypeKey::Bool),
            IrType::Int { width, signed } => self.intern_spv_type(NonStructTypeKey::Int {
                width: *width,
                signed: *signed,
            }),
            IrType::Float { width } => {
                self.intern_spv_type(NonStructTypeKey::Float { width: *width })
            }
            IrType::Vec { elem, len } => {
                let elem_id = self.emit_type(*elem)?;
                self.intern_spv_type(NonStructTypeKey::Vec {
                    elem: elem_id,
                    len: *len,
                })
            }
            IrType::Array { elem, len, stride } => {
                let elem_id = self.emit_type(*elem)?;
                let len_id = self.emit_module_value(*len)?;
                self.intern_spv_type(NonStructTypeKey::Array {
                    elem: elem_id,
                    len: len_id,
                    stride: *stride,
                })
            }
            IrType::RuntimeArray { elem, stride } => {
                let elem_id = self.emit_type(*elem)?;
                self.intern_spv_type(NonStructTypeKey::RuntimeArray {
                    elem: elem_id,
                    stride: *stride,
                })
            }
            IrType::Struct(st) => {
                let mut member_type_ids = Vec::with_capacity(st.members.len());
                for m in &st.members {
                    member_type_ids.push(self.emit_type(m.ty)?);
                }
                let id = self.alloc_id();
                self.emit_name(id, st.name.as_deref());
                let mut ops = Vec::with_capacity(1 + member_type_ids.len());
                ops.push(id);
                ops.extend_from_slice(&member_type_ids);
                emit_inst(&mut self.sec_types_consts, op::TYPE_STRUCT, &ops);
                if st.is_block {
                    emit_inst(&mut self.sec_annot, op::DECORATE, &[id, dec::BLOCK]);
                }
                for (idx, m) in st.members.iter().enumerate() {
                    let midx = idx as u32;
                    self.emit_member_name(id, midx, m.name.as_deref());
                    if let Some(off) = m.offset {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::OFFSET, off],
                        );
                    }
                    if let Some(bi) = m.builtin {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::BUILT_IN, builtin_word(bi)],
                        );
                    }
                    if m.per_primitive {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::PER_PRIMITIVE_EXT],
                        );
                    }
                    if m.non_writable {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::NON_WRITABLE],
                        );
                    }
                    if m.flat {
                        emit_inst(
                            &mut self.sec_annot,
                            op::MEMBER_DECORATE,
                            &[id, midx, dec::FLAT],
                        );
                    }
                }
                id
            }
            IrType::Pointer {
                storage_class,
                pointee,
                stride,
            } => {
                let pointee_id = self.emit_type(*pointee)?;
                self.intern_spv_type(NonStructTypeKey::Pointer {
                    sc: *storage_class,
                    pointee: pointee_id,
                    stride: *stride,
                })
            }
            IrType::Image(img) => {
                let sampled_type = self.emit_type(img.sampled_type)?;
                self.intern_spv_type(NonStructTypeKey::Image {
                    sampled_type,
                    dim: dim_word(img.dim),
                    depth: img.depth,
                    arrayed: img.arrayed,
                    ms: img.multisampled,
                    sampled: img.sampled,
                    fmt: image_format_word(img.format),
                })
            }
            IrType::Sampler => self.intern_spv_type(NonStructTypeKey::Sampler),
            IrType::SampledImage { image } => {
                let image_id = self.emit_type(*image)?;
                self.intern_spv_type(NonStructTypeKey::SampledImage { image: image_id })
            }
            IrType::Function { ret, params } => {
                let ret_id = self.emit_type(*ret)?;
                let mut param_ids = Vec::with_capacity(params.len());
                for &p in params {
                    param_ids.push(self.emit_type(p)?);
                }
                self.intern_spv_type(NonStructTypeKey::Function {
                    ret: ret_id,
                    params: param_ids,
                })
            }
        };
        self.type_ids[ty_id.index()] = Some(spv_id);
        Ok(spv_id)
    }

    pub(crate) fn intern_const_u32(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.const_u32_cache.get(&value) {
            return id;
        }
        let u32_ty = self.intern_spv_type(NonStructTypeKey::Int {
            width: 32,
            signed: false,
        });
        let id = self.alloc_id();
        emit_inst(
            &mut self.sec_types_consts,
            op::CONSTANT,
            &[u32_ty, id, value],
        );
        self.const_u32_cache.insert(value, id);
        id
    }

    pub(crate) fn emit_module_value(&mut self, val_id: ValueId) -> Result<u32, EmitError> {
        if let Some(id) = self.value_ids[val_id.index()] {
            return Ok(id);
        }
        let info = self.module.value(val_id);
        let ty_spv = self.emit_type(info.ty)?;
        let ir_ty = self.module.ty(info.ty);

        let spv_id = match &info.def {
            ValueDef::Const(cv) => match cv {
                ConstValue::Bool(b) => {
                    let id = self.alloc_id();
                    let opc = if *b {
                        op::CONSTANT_TRUE
                    } else {
                        op::CONSTANT_FALSE
                    };
                    emit_inst(&mut self.sec_types_consts, opc, &[ty_spv, id]);
                    id
                }
                ConstValue::Int(v) => {
                    if *ir_ty == IrType::U32 {
                        let lo = *v as u32;
                        if let Some(&existing) = self.const_u32_cache.get(&lo) {
                            existing
                        } else {
                            let id = self.alloc_id();
                            emit_inst(&mut self.sec_types_consts, op::CONSTANT, &[ty_spv, id, lo]);
                            self.const_u32_cache.insert(lo, id);
                            id
                        }
                    } else {
                        let id = self.alloc_id();
                        match ir_ty {
                            IrType::Int { width: 64, .. } => emit_inst(
                                &mut self.sec_types_consts,
                                op::CONSTANT,
                                &[ty_spv, id, *v as u32, (*v >> 32) as u32],
                            ),
                            _ => {
                                // SPIR-V 1.5 §3.32.6: sign-extend signed <32b ints, zero-extend unsigned.
                                let lit = normalize_sub32_literal(ir_ty, *v as u32);
                                emit_inst(
                                    &mut self.sec_types_consts,
                                    op::CONSTANT,
                                    &[ty_spv, id, lit],
                                );
                            }
                        }
                        id
                    }
                }
                ConstValue::Float(bits) => {
                    let id = self.alloc_id();
                    match ir_ty {
                        IrType::Float { width: 64 } => emit_inst(
                            &mut self.sec_types_consts,
                            op::CONSTANT,
                            &[ty_spv, id, *bits as u32, (*bits >> 32) as u32],
                        ),
                        _ => {
                            // SPIR-V 1.5 §3.32.6: zero-extend upper 16 bits for Float 16.
                            let lit = normalize_sub32_literal(ir_ty, *bits as u32);
                            emit_inst(
                                &mut self.sec_types_consts,
                                op::CONSTANT,
                                &[ty_spv, id, lit],
                            );
                        }
                    }
                    id
                }
                ConstValue::Composite(elems) => {
                    let mut elem_ids = Vec::with_capacity(elems.len());
                    for &e in elems {
                        elem_ids.push(self.emit_module_value(e)?);
                    }
                    let id = self.alloc_id();
                    let mut ops = Vec::with_capacity(2 + elem_ids.len());
                    ops.extend_from_slice(&[ty_spv, id]);
                    ops.extend_from_slice(&elem_ids);
                    emit_inst(&mut self.sec_types_consts, op::CONSTANT_COMPOSITE, &ops);
                    id
                }
                ConstValue::Null => {
                    let id = self.alloc_id();
                    emit_inst(&mut self.sec_types_consts, op::CONSTANT_NULL, &[ty_spv, id]);
                    id
                }
            },
            ValueDef::SpecConst { spec_id, default } => {
                let id = self.alloc_id();
                match *default {
                    SpecConstDefault::Bool(b) => {
                        let opc = if b {
                            op::SPEC_CONSTANT_TRUE
                        } else {
                            op::SPEC_CONSTANT_FALSE
                        };
                        emit_inst(&mut self.sec_types_consts, opc, &[ty_spv, id]);
                    }
                    SpecConstDefault::Scalar32(w) => {
                        let lit = normalize_sub32_literal(ir_ty, w);
                        emit_inst(
                            &mut self.sec_types_consts,
                            op::SPEC_CONSTANT,
                            &[ty_spv, id, lit],
                        );
                    }
                    SpecConstDefault::Scalar64(w) => emit_inst(
                        &mut self.sec_types_consts,
                        op::SPEC_CONSTANT,
                        &[ty_spv, id, w as u32, (w >> 32) as u32],
                    ),
                }
                emit_inst(
                    &mut self.sec_annot,
                    op::DECORATE,
                    &[id, dec::SPEC_ID, *spec_id],
                );
                self.emit_name(id, info.name.as_deref());
                id
            }
            ValueDef::Undef => {
                let id = self.alloc_id();
                emit_inst(&mut self.sec_types_consts, op::UNDEF, &[ty_spv, id]);
                id
            }
            other => {
                return Err(EmitError::Encode(format!(
                    "expected module-scope value, found {:?}",
                    other
                )));
            }
        };

        self.value_ids[val_id.index()] = Some(spv_id);
        Ok(spv_id)
    }
}

/// Normalizes a <= 32-bit SPIR-V literal constant word per SPIR-V 1.5 §3.32.6:
/// - Signed 8/16-bit integers MUST sign-extend into bits `[width..32)`.
/// - Unsigned 8/16-bit integers and 16-bit floats MUST zero-extend into bits `[width..32)`.
#[inline]
const fn normalize_sub32_literal(ty: &IrType, raw: u32) -> u32 {
    match ty {
        IrType::Int {
            width: 8,
            signed: true,
        } => (raw as i8) as i32 as u32,
        IrType::Int {
            width: 8,
            signed: false,
        } => raw & 0x0000_00FF,
        IrType::Int {
            width: 16,
            signed: true,
        } => (raw as i16) as i32 as u32,
        IrType::Int {
            width: 16,
            signed: false,
        }
        | IrType::Float { width: 16 } => raw & 0x0000_FFFF,
        _ => raw,
    }
}

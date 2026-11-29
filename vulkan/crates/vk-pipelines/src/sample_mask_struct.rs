//! SPIR-V `OpTypeStruct` byte-size validation and safe in-place extension helpers for
//! `OMSetSampleMaskX` masked twin patching.

use rustc_hash::FxHashMap;
use vk_spv_emit::constants::{dec, op};

use crate::error::PipelineError;

#[derive(Clone, Debug)]
pub(crate) enum TypeInfo {
    Int(u32),
    Float(u32),
    Vec { elem: u32, count: u32 },
    Array { len_const: u32 },
    Struct(Vec<u32>),
    Pointer { pointee: u32 },
}

pub(crate) fn make_inst(opcode: u16, operands: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(operands.len() + 1);
    v.push((((operands.len() + 1) as u32) << 16) | (opcode as u32));
    v.extend_from_slice(operands);
    v
}

pub(crate) fn type_byte_size(
    ty_id: u32,
    types: &FxHashMap<u32, TypeInfo>,
    const_u32: &FxHashMap<u32, u32>,
    array_strides: &FxHashMap<u32, u32>,
    member_offsets: &FxHashMap<(u32, u32), u32>,
    depth: u32,
) -> Option<u32> {
    if depth > 16 {
        return None;
    }
    match types.get(&ty_id)? {
        TypeInfo::Int(bits) | TypeInfo::Float(bits) => Some(bits.div_ceil(8)),
        TypeInfo::Vec { elem, count } => {
            let e = type_byte_size(*elem, types, const_u32, array_strides, member_offsets, depth + 1)?;
            e.checked_mul(*count)
        }
        TypeInfo::Array { len_const } => {
            // Block arrays in Vulkan layouts must declare explicit ArrayStride; never guess stride.
            let len = *const_u32.get(len_const)?;
            let stride = *array_strides.get(&ty_id)?;
            stride.checked_mul(len)
        }
        TypeInfo::Struct(members) => {
            let mut end = 0u32;
            for (idx, &m_ty) in members.iter().enumerate() {
                let off = *member_offsets.get(&(ty_id, idx as u32))?;
                let sz = type_byte_size(m_ty, types, const_u32, array_strides, member_offsets, depth + 1)?;
                end = end.max(off.checked_add(sz)?);
            }
            Some(end)
        }
        TypeInfo::Pointer { .. } => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn extend_or_reuse_struct_u32_member(
    insts: &mut [Vec<u32>],
    struct_ty: u32,
    owner_ptr_ty: u32,
    u32_ty: u32,
    target_offset: u32,
    types: &FxHashMap<u32, TypeInfo>,
    const_u32: &FxHashMap<u32, u32>,
    array_strides: &FxHashMap<u32, u32>,
    member_offsets: &FxHashMap<(u32, u32), u32>,
    new_decorations: &mut Vec<Vec<u32>>,
) -> Result<u32, PipelineError> {
    let Some(TypeInfo::Struct(members)) = types.get(&struct_ty) else {
        return Err(PipelineError::SampleMaskUnsupported(
            "mask block variable does not point to OpTypeStruct".into(),
        ));
    };

    for (idx, &m_ty) in members.iter().enumerate() {
        let off = *member_offsets
            .get(&(struct_ty, idx as u32))
            .ok_or_else(|| {
                PipelineError::SampleMaskUnsupported(format!(
                    "struct {struct_ty} member {idx} missing Offset decoration"
                ))
            })?;
        let sz = type_byte_size(m_ty, types, const_u32, array_strides, member_offsets, 0)
            .ok_or_else(|| {
                PipelineError::SampleMaskUnsupported(format!(
                    "cannot determine byte size of struct {struct_ty} member {idx}"
                ))
            })?;
        let end = off.saturating_add(sz);
        if off == target_offset && m_ty == u32_ty {
            return Ok(idx as u32);
        }
        if off < target_offset.saturating_add(4) && target_offset < end {
            return Err(PipelineError::SampleMaskUnsupported(format!(
                "offset {target_offset} overlaps existing struct member {idx} [{off}..{end})"
            )));
        }
    }

    // Refuse in-place mutation if `struct_ty` is shared with other pointers/composites or loaded whole.
    for inst in insts.iter() {
        let opc = (inst[0] & 0xFFFF) as u16;
        match opc {
            op::TYPE_POINTER if inst.len() == 4 && inst[3] == struct_ty && inst[1] != owner_ptr_ty => {
                return Err(PipelineError::SampleMaskUnsupported(
                    "target block OpTypeStruct is shared with another OpTypePointer".into(),
                ));
            }
            op::TYPE_STRUCT if inst.len() >= 2 && inst[1] != struct_ty && inst[2..].contains(&struct_ty) => {
                return Err(PipelineError::SampleMaskUnsupported(
                    "target block OpTypeStruct is nested inside another struct".into(),
                ));
            }
            op::TYPE_ARRAY if inst.len() == 4 && inst[2] == struct_ty => {
                return Err(PipelineError::SampleMaskUnsupported(
                    "target block OpTypeStruct is used as an array element type".into(),
                ));
            }
            op::LOAD if inst.len() >= 4 && inst[1] == struct_ty => {
                return Err(PipelineError::SampleMaskUnsupported(
                    "target block OpTypeStruct is loaded whole via OpLoad".into(),
                ));
            }
            _ => {}
        }
    }

    let new_idx = members.len() as u32;
    let struct_inst = insts
        .iter_mut()
        .find(|inst| ((inst[0] & 0xFFFF) as u16) == op::TYPE_STRUCT && inst.get(1) == Some(&struct_ty))
        .ok_or_else(|| {
            PipelineError::SampleMaskUnsupported(format!("OpTypeStruct {struct_ty} not found"))
        })?;
    struct_inst.push(u32_ty);
    let opc = struct_inst[0] & 0xFFFF;
    struct_inst[0] = ((struct_inst.len() as u32) << 16) | opc;
    new_decorations.push(make_inst(
        op::MEMBER_DECORATE,
        &[struct_ty, new_idx, dec::OFFSET, target_offset],
    ));
    Ok(new_idx)
}

//! Shared SSA operand remapping utilities for Stage 4 IR passes.

use rustc_hash::FxHashMap;
use vk_spv_ir::{Op, Terminator, ValueId};

pub(crate) fn remap_terminator_operands(term: &mut Terminator, subst: &FxHashMap<ValueId, ValueId>) {
    let sub = |v: &mut ValueId| {
        if let Some(&n) = subst.get(v) {
            *v = n;
        }
    };
    match term {
        Terminator::BranchConditional { cond, .. } => sub(cond),
        Terminator::Switch { selector, .. } => sub(selector),
        Terminator::ReturnValue(v) => sub(v),
        Terminator::Branch(_) | Terminator::Return | Terminator::Kill | Terminator::Unreachable => {}
    }
}

pub(crate) fn remap_op_operands(op: &mut Op, subst: &FxHashMap<ValueId, ValueId>) {
    let sub = |v: &mut ValueId| {
        if let Some(&n) = subst.get(v) {
            *v = n;
        }
    };
    match op {
        Op::Phi(inc) => {
            for (v, _) in inc.iter_mut() {
                sub(v);
            }
        }
        Op::Select {
            cond,
            true_val,
            false_val,
        } => {
            sub(cond);
            sub(true_val);
            sub(false_val);
        }
        Op::CompositeConstruct(vals) => {
            for v in vals.iter_mut() {
                sub(v);
            }
        }
        Op::GlslExt { args, .. } => {
            for v in args.iter_mut() {
                sub(v);
            }
        }
        Op::CompositeExtract { composite, .. } => sub(composite),
        Op::CompositeInsert {
            object, composite, ..
        } => {
            sub(object);
            sub(composite);
        }
        Op::VectorShuffle { v1, v2, .. } => {
            sub(v1);
            sub(v2);
        }
        Op::VectorExtractDynamic { vec, idx } => {
            sub(vec);
            sub(idx);
        }
        Op::VectorInsertDynamic {
            vec,
            component,
            idx,
        } => {
            sub(vec);
            sub(component);
            sub(idx);
        }
        Op::IAdd(a, b)
        | Op::ISub(a, b)
        | Op::IMul(a, b)
        | Op::UDiv(a, b)
        | Op::SDiv(a, b)
        | Op::UMod(a, b)
        | Op::SMod(a, b)
        | Op::SRem(a, b)
        | Op::IAddCarry(a, b)
        | Op::ISubBorrow(a, b)
        | Op::BitwiseAnd(a, b)
        | Op::BitwiseOr(a, b)
        | Op::BitwiseXor(a, b)
        | Op::ShiftLeftLogical(a, b)
        | Op::ShiftRightLogical(a, b)
        | Op::ShiftRightArithmetic(a, b)
        | Op::LogicalEqual(a, b)
        | Op::LogicalNotEqual(a, b)
        | Op::LogicalOr(a, b)
        | Op::LogicalAnd(a, b)
        | Op::IEqual(a, b)
        | Op::INotEqual(a, b)
        | Op::ULessThan(a, b)
        | Op::ULessThanEqual(a, b)
        | Op::UGreaterThan(a, b)
        | Op::UGreaterThanEqual(a, b)
        | Op::SLessThan(a, b)
        | Op::SLessThanEqual(a, b)
        | Op::SGreaterThan(a, b)
        | Op::SGreaterThanEqual(a, b)
        | Op::FAdd(a, b)
        | Op::FSub(a, b)
        | Op::FMul(a, b)
        | Op::FDiv(a, b)
        | Op::FRem(a, b)
        | Op::FOrdEqual(a, b)
        | Op::FOrdNotEqual(a, b)
        | Op::FUnordNotEqual(a, b)
        | Op::FOrdLessThan(a, b)
        | Op::FUnordLessThan(a, b)
        | Op::FOrdLessThanEqual(a, b)
        | Op::FOrdGreaterThan(a, b)
        | Op::FUnordGreaterThan(a, b)
        | Op::FOrdGreaterThanEqual(a, b)
        | Op::SDot { a, b, .. }
        | Op::UDot { a, b, .. } => {
            sub(a);
            sub(b);
        }
        Op::SNegate(v)
        | Op::Not(v)
        | Op::BitCount(v)
        | Op::BitReverse(v)
        | Op::LogicalNot(v)
        | Op::FNegate(v)
        | Op::IsNan(v)
        | Op::IsInf(v)
        | Op::Bitcast(v)
        | Op::ConvertFToU(v)
        | Op::ConvertFToS(v)
        | Op::ConvertUToF(v)
        | Op::ConvertSToF(v)
        | Op::UConvert(v)
        | Op::SConvert(v)
        | Op::FConvert(v)
        | Op::ConvertUToPtr(v)
        | Op::ConvertPtrToU(v)
        | Op::Load { ptr: v, .. }
        | Op::AtomicLoad { ptr: v, .. }
        | Op::GroupNonUniformAll { pred: v, .. }
        | Op::GroupNonUniformAny { pred: v, .. }
        | Op::GroupNonUniformBallot { pred: v, .. }
        | Op::GroupNonUniformBallotBitCount { value: v, .. }
        | Op::GroupNonUniformBallotFindLSB { value: v, .. }
        | Op::GroupNonUniformBroadcastFirst { value: v, .. }
        | Op::GroupNonUniformIAdd { value: v, .. }
        | Op::GroupNonUniformFAdd { value: v, .. }
        | Op::ImageQuerySize { image: v }
        | Op::ImageQueryLevels { image: v } => sub(v),
        Op::BitFieldUExtract {
            base,
            offset,
            count,
        }
        | Op::BitFieldSExtract {
            base,
            offset,
            count,
        } => {
            sub(base);
            sub(offset);
            sub(count);
        }
        Op::BitFieldInsert {
            base,
            insert,
            offset,
            count,
        } => {
            sub(base);
            sub(insert);
            sub(offset);
            sub(count);
        }
        Op::AccessChain { base, indices } => {
            sub(base);
            for i in indices.iter_mut() {
                sub(i);
            }
        }
        Op::PtrAccessChain {
            base,
            element,
            indices,
        } => {
            sub(base);
            sub(element);
            for i in indices.iter_mut() {
                sub(i);
            }
        }
        Op::Store { ptr, value, .. }
        | Op::AtomicStore { ptr, value, .. }
        | Op::AtomicExchange { ptr, value, .. }
        | Op::AtomicIAdd { ptr, value, .. }
        | Op::AtomicISub { ptr, value, .. }
        | Op::AtomicSMin { ptr, value, .. }
        | Op::AtomicUMin { ptr, value, .. }
        | Op::AtomicSMax { ptr, value, .. }
        | Op::AtomicUMax { ptr, value, .. }
        | Op::AtomicAnd { ptr, value, .. }
        | Op::AtomicOr { ptr, value, .. }
        | Op::AtomicXor { ptr, value, .. } => {
            sub(ptr);
            sub(value);
        }
        Op::AtomicCompareExchange {
            ptr,
            value,
            comparator,
            ..
        } => {
            sub(ptr);
            sub(value);
            sub(comparator);
        }
        Op::GroupNonUniformBroadcast { value, id, .. }
        | Op::GroupNonUniformShuffle { value, id, .. } => {
            sub(value);
            sub(id);
        }
        Op::GroupNonUniformQuadBroadcast { value, index, .. } => {
            sub(value);
            sub(index);
        }
        Op::GroupNonUniformQuadSwap {
            value, direction, ..
        } => {
            sub(value);
            sub(direction);
        }
        Op::SampledImage { image, sampler } => {
            sub(image);
            sub(sampler);
        }
        Op::ImageSampleImplicitLod {
            sampled_image,
            coord,
            operands,
        }
        | Op::ImageSampleExplicitLod {
            sampled_image,
            coord,
            operands,
        } => {
            sub(sampled_image);
            sub(coord);
            remap_image_operands(operands, subst);
        }
        Op::ImageSampleDrefImplicitLod {
            sampled_image,
            coord,
            dref,
            operands,
        }
        | Op::ImageSampleDrefExplicitLod {
            sampled_image,
            coord,
            dref,
            operands,
        }
        | Op::ImageDrefGather {
            sampled_image,
            coord,
            dref,
            operands,
        } => {
            sub(sampled_image);
            sub(coord);
            sub(dref);
            remap_image_operands(operands, subst);
        }
        Op::ImageFetch {
            image,
            coord,
            operands,
        }
        | Op::ImageRead {
            image,
            coord,
            operands,
        } => {
            sub(image);
            sub(coord);
            remap_image_operands(operands, subst);
        }
        Op::ImageWrite {
            image,
            coord,
            texel,
            operands,
        } => {
            sub(image);
            sub(coord);
            sub(texel);
            remap_image_operands(operands, subst);
        }
        Op::ImageTexelPointer {
            image_ptr,
            coord,
            sample,
        } => {
            sub(image_ptr);
            sub(coord);
            sub(sample);
        }
        Op::ImageQuerySizeLod { image, lod } => {
            sub(image);
            sub(lod);
        }
        Op::ImageQueryLod {
            sampled_image,
            coord,
        } => {
            sub(sampled_image);
            sub(coord);
        }
        Op::ImageGather {
            sampled_image,
            coord,
            component,
            operands,
        } => {
            sub(sampled_image);
            sub(coord);
            sub(component);
            remap_image_operands(operands, subst);
        }
        Op::SetMeshOutputsEXT {
            vertex_count,
            primitive_count,
        } => {
            sub(vertex_count);
            sub(primitive_count);
        }
        Op::FunctionCall { args, .. } => {
            for a in args.iter_mut() {
                sub(a);
            }
        }
        Op::FmaKHR { a, b, c } => {
            sub(a);
            sub(b);
            sub(c);
        }
        Op::ControlBarrier { .. }
        | Op::MemoryBarrier { .. }
        | Op::GroupNonUniformElect { .. }
        | Op::DemoteToHelperInvocation
        | Op::IsHelperInvocationEXT
        | Op::EmitVertex
        | Op::EndPrimitive
        | Op::ReadClockKHR { .. } => {}
    }
}

fn remap_image_operands(
    ops: &mut vk_spv_ir::ImageOperands,
    subst: &FxHashMap<ValueId, ValueId>,
) {
    let sub = |v: &mut ValueId| {
        if let Some(&n) = subst.get(v) {
            *v = n;
        }
    };
    if let Some(v) = &mut ops.bias {
        sub(v);
    }
    if let Some(v) = &mut ops.lod {
        sub(v);
    }
    if let Some((dx, dy)) = &mut ops.grad {
        sub(dx);
        sub(dy);
    }
    if let Some(v) = &mut ops.const_offset {
        sub(v);
    }
    if let Some(v) = &mut ops.offset {
        sub(v);
    }
    if let Some(v) = &mut ops.sample {
        sub(v);
    }
    if let Some(v) = &mut ops.min_lod {
        sub(v);
    }
}

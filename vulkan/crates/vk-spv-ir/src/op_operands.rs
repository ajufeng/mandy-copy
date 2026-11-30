//! Operand traversal and classification helpers on [`Op`].

use crate::op::Op;
use crate::types::{ImageOperands, ValueId};

fn visit_img_ops(ops: &ImageOperands, f: &mut impl FnMut(ValueId)) {
    if let Some(v) = ops.bias {
        f(v);
    }
    if let Some(v) = ops.lod {
        f(v);
    }
    if let Some((dx, dy)) = ops.grad {
        f(dx);
        f(dy);
    }
    if let Some(v) = ops.const_offset {
        f(v);
    }
    if let Some(v) = ops.offset {
        f(v);
    }
    if let Some(v) = ops.sample {
        f(v);
    }
    if let Some(v) = ops.min_lod {
        f(v);
    }
}

impl Op {
    /// Returns `true` if this instruction is any `OpGroupNonUniform*` subgroup/quad operation.
    #[inline]
    pub const fn is_subgroup_op(&self) -> bool {
        matches!(
            self,
            Self::GroupNonUniformElect { .. }
                | Self::GroupNonUniformAll { .. }
                | Self::GroupNonUniformAny { .. }
                | Self::GroupNonUniformBallot { .. }
                | Self::GroupNonUniformBallotBitCount { .. }
                | Self::GroupNonUniformBallotFindLSB { .. }
                | Self::GroupNonUniformBroadcastFirst { .. }
                | Self::GroupNonUniformBroadcast { .. }
                | Self::GroupNonUniformShuffle { .. }
                | Self::GroupNonUniformQuadBroadcast { .. }
                | Self::GroupNonUniformQuadSwap { .. }
                | Self::GroupNonUniformIAdd { .. }
                | Self::GroupNonUniformFAdd { .. }
        )
    }

    /// Returns `true` if this instruction requires implicit 2x2 derivatives.
    #[inline]
    pub const fn is_implicit_lod_op(&self) -> bool {
        matches!(
            self,
            Self::ImageSampleImplicitLod { .. }
                | Self::ImageSampleDrefImplicitLod { .. }
                | Self::ImageQueryLod { .. }
        )
    }

    /// Returns `true` if this instruction is a workgroup/subgroup execution barrier.
    #[inline]
    pub const fn is_control_barrier(&self) -> bool {
        matches!(self, Self::ControlBarrier { .. })
    }

    /// Invokes `f` on every `ValueId` operand read by this instruction (excluding `OpPhi` pairs).
    pub fn for_each_non_phi_operand(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Self::Phi(_)
            | Self::ControlBarrier { .. }
            | Self::MemoryBarrier { .. }
            | Self::GroupNonUniformElect { .. }
            | Self::DemoteToHelperInvocation
            | Self::IsHelperInvocationEXT
            | Self::EmitVertex
            | Self::EndPrimitive
            | Self::ReadClockKHR { .. } => {}

            Self::Select {
                cond,
                true_val,
                false_val,
            } => {
                f(*cond);
                f(*true_val);
                f(*false_val);
            }
            Self::CompositeConstruct(vals) => {
                for &v in vals {
                    f(v);
                }
            }
            Self::CompositeExtract { composite, .. } => f(*composite),
            Self::CompositeInsert {
                object, composite, ..
            } => {
                f(*object);
                f(*composite);
            }
            Self::VectorShuffle { v1, v2, .. } => {
                f(*v1);
                f(*v2);
            }
            Self::VectorExtractDynamic { vec, idx } => {
                f(*vec);
                f(*idx);
            }
            Self::VectorInsertDynamic {
                vec,
                component,
                idx,
            } => {
                f(*vec);
                f(*component);
                f(*idx);
            }

            Self::IAdd(a, b)
            | Self::ISub(a, b)
            | Self::IMul(a, b)
            | Self::UDiv(a, b)
            | Self::SDiv(a, b)
            | Self::UMod(a, b)
            | Self::SMod(a, b)
            | Self::SRem(a, b)
            | Self::IAddCarry(a, b)
            | Self::ISubBorrow(a, b)
            | Self::BitwiseAnd(a, b)
            | Self::BitwiseOr(a, b)
            | Self::BitwiseXor(a, b)
            | Self::ShiftLeftLogical(a, b)
            | Self::ShiftRightLogical(a, b)
            | Self::ShiftRightArithmetic(a, b)
            | Self::LogicalEqual(a, b)
            | Self::LogicalNotEqual(a, b)
            | Self::LogicalOr(a, b)
            | Self::LogicalAnd(a, b)
            | Self::IEqual(a, b)
            | Self::INotEqual(a, b)
            | Self::ULessThan(a, b)
            | Self::ULessThanEqual(a, b)
            | Self::UGreaterThan(a, b)
            | Self::UGreaterThanEqual(a, b)
            | Self::SLessThan(a, b)
            | Self::SLessThanEqual(a, b)
            | Self::SGreaterThan(a, b)
            | Self::SGreaterThanEqual(a, b)
            | Self::FAdd(a, b)
            | Self::FSub(a, b)
            | Self::FMul(a, b)
            | Self::FDiv(a, b)
            | Self::FRem(a, b)
            | Self::FOrdEqual(a, b)
            | Self::FOrdNotEqual(a, b)
            | Self::FUnordNotEqual(a, b)
            | Self::FOrdLessThan(a, b)
            | Self::FUnordLessThan(a, b)
            | Self::FOrdLessThanEqual(a, b)
            | Self::FOrdGreaterThan(a, b)
            | Self::FUnordGreaterThan(a, b)
            | Self::FOrdGreaterThanEqual(a, b)
            | Self::SDot { a, b, .. }
            | Self::UDot { a, b, .. } => {
                f(*a);
                f(*b);
            }

            Self::SNegate(v)
            | Self::Not(v)
            | Self::BitCount(v)
            | Self::BitReverse(v)
            | Self::LogicalNot(v)
            | Self::FNegate(v)
            | Self::IsNan(v)
            | Self::IsInf(v)
            | Self::Bitcast(v)
            | Self::ConvertFToU(v)
            | Self::ConvertFToS(v)
            | Self::ConvertUToF(v)
            | Self::ConvertSToF(v)
            | Self::UConvert(v)
            | Self::SConvert(v)
            | Self::FConvert(v)
            | Self::ConvertUToPtr(v)
            | Self::ConvertPtrToU(v)
            | Self::Load { ptr: v, .. }
            | Self::AtomicLoad { ptr: v, .. }
            | Self::GroupNonUniformAll { pred: v, .. }
            | Self::GroupNonUniformAny { pred: v, .. }
            | Self::GroupNonUniformBallot { pred: v, .. }
            | Self::GroupNonUniformBallotBitCount { value: v, .. }
            | Self::GroupNonUniformBallotFindLSB { value: v, .. }
            | Self::GroupNonUniformBroadcastFirst { value: v, .. }
            | Self::GroupNonUniformIAdd { value: v, .. }
            | Self::GroupNonUniformFAdd { value: v, .. }
            | Self::ImageQuerySize { image: v }
            | Self::ImageQueryLevels { image: v } => f(*v),

            Self::BitFieldUExtract {
                base,
                offset,
                count,
            }
            | Self::BitFieldSExtract {
                base,
                offset,
                count,
            } => {
                f(*base);
                f(*offset);
                f(*count);
            }
            Self::BitFieldInsert {
                base,
                insert,
                offset,
                count,
            } => {
                f(*base);
                f(*insert);
                f(*offset);
                f(*count);
            }
            Self::GlslExt { args, .. } => {
                for &v in args {
                    f(v);
                }
            }
            Self::FunctionCall { args, .. } => {
                for &v in args {
                    f(v);
                }
            }
            Self::AccessChain { base, indices } => {
                f(*base);
                for &idx in indices {
                    f(idx);
                }
            }
            Self::PtrAccessChain {
                base,
                element,
                indices,
            } => {
                f(*base);
                f(*element);
                for &idx in indices {
                    f(idx);
                }
            }
            Self::Store { ptr, value, .. }
            | Self::AtomicStore { ptr, value, .. }
            | Self::AtomicExchange { ptr, value, .. }
            | Self::AtomicIAdd { ptr, value, .. }
            | Self::AtomicISub { ptr, value, .. }
            | Self::AtomicSMin { ptr, value, .. }
            | Self::AtomicUMin { ptr, value, .. }
            | Self::AtomicSMax { ptr, value, .. }
            | Self::AtomicUMax { ptr, value, .. }
            | Self::AtomicAnd { ptr, value, .. }
            | Self::AtomicOr { ptr, value, .. }
            | Self::AtomicXor { ptr, value, .. } => {
                f(*ptr);
                f(*value);
            }
            Self::AtomicCompareExchange {
                ptr,
                value,
                comparator,
                ..
            } => {
                f(*ptr);
                f(*value);
                f(*comparator);
            }
            Self::GroupNonUniformBroadcast { value, id, .. }
            | Self::GroupNonUniformShuffle { value, id, .. } => {
                f(*value);
                f(*id);
            }
            Self::GroupNonUniformQuadBroadcast { value, index, .. } => {
                f(*value);
                f(*index);
            }
            Self::GroupNonUniformQuadSwap {
                value, direction, ..
            } => {
                f(*value);
                f(*direction);
            }
            Self::SampledImage { image, sampler } => {
                f(*image);
                f(*sampler);
            }
            Self::ImageSampleImplicitLod {
                sampled_image,
                coord,
                operands,
            }
            | Self::ImageSampleExplicitLod {
                sampled_image,
                coord,
                operands,
            } => {
                f(*sampled_image);
                f(*coord);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageSampleDrefImplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            }
            | Self::ImageSampleDrefExplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            }
            | Self::ImageDrefGather {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                f(*sampled_image);
                f(*coord);
                f(*dref);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageFetch {
                image,
                coord,
                operands,
            }
            | Self::ImageRead {
                image,
                coord,
                operands,
            } => {
                f(*image);
                f(*coord);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageWrite {
                image,
                coord,
                texel,
                operands,
            } => {
                f(*image);
                f(*coord);
                f(*texel);
                visit_img_ops(operands, &mut f);
            }
            Self::ImageTexelPointer {
                image_ptr,
                coord,
                sample,
            } => {
                f(*image_ptr);
                f(*coord);
                f(*sample);
            }
            Self::ImageQuerySizeLod { image, lod } => {
                f(*image);
                f(*lod);
            }
            Self::ImageQueryLod {
                sampled_image,
                coord,
            } => {
                f(*sampled_image);
                f(*coord);
            }
            Self::ImageGather {
                sampled_image,
                coord,
                component,
                operands,
            } => {
                f(*sampled_image);
                f(*coord);
                f(*component);
                visit_img_ops(operands, &mut f);
            }
            Self::SetMeshOutputsEXT {
                vertex_count,
                primitive_count,
            } => {
                f(*vertex_count);
                f(*primitive_count);
            }
            Self::FmaKHR { a, b, c } => {
                f(*a);
                f(*b);
                f(*c);
            }
        }
    }
}

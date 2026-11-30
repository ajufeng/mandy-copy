//! Subgroup, image, mesh/geometry, function-call, and extension instruction encoding for `vk-spv-emit`.

use vk_spv_ir::{IrInst, Op};

use crate::constants::{emit_inst, op};
use crate::encode::{EmitError, Encoder};

impl<'a> Encoder<'a> {
    pub(crate) fn emit_ext_inst(&mut self, inst: &IrInst) -> Result<(), EmitError> {
        match &inst.op {
            Op::GroupNonUniformElect { scope } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                emit_inst(&mut self.sec_funcs, op::GROUP_NON_UNIFORM_ELECT, &[rt, rid, sc]);
            }
            Op::GroupNonUniformAll { scope, pred } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let p = self.spv_val(*pred)?;
                emit_inst(&mut self.sec_funcs, op::GROUP_NON_UNIFORM_ALL, &[rt, rid, sc, p]);
            }
            Op::GroupNonUniformAny { scope, pred } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let p = self.spv_val(*pred)?;
                emit_inst(&mut self.sec_funcs, op::GROUP_NON_UNIFORM_ANY, &[rt, rid, sc, p]);
            }
            Op::GroupNonUniformBallot { scope, pred } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let p = self.spv_val(*pred)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BALLOT,
                    &[rt, rid, sc, p],
                );
            }
            Op::GroupNonUniformBallotBitCount {
                scope,
                op: gop,
                value,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BALLOT_BIT_COUNT,
                    &[rt, rid, sc, gop.to_word(), v],
                );
            }
            Op::GroupNonUniformBallotFindLSB { scope, value } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
                    &[rt, rid, sc, v],
                );
            }
            Op::GroupNonUniformBroadcastFirst { scope, value } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BROADCAST_FIRST,
                    &[rt, rid, sc, v],
                );
            }
            Op::GroupNonUniformBroadcast { scope, value, id } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, idx) = (self.spv_val(*value)?, self.spv_val(*id)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_BROADCAST,
                    &[rt, rid, sc, v, idx],
                );
            }
            Op::GroupNonUniformShuffle { scope, value, id } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, idx) = (self.spv_val(*value)?, self.spv_val(*id)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_SHUFFLE,
                    &[rt, rid, sc, v, idx],
                );
            }
            Op::GroupNonUniformQuadBroadcast {
                scope,
                value,
                index,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, idx) = (self.spv_val(*value)?, self.spv_val(*index)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_QUAD_BROADCAST,
                    &[rt, rid, sc, v, idx],
                );
            }
            Op::GroupNonUniformQuadSwap {
                scope,
                value,
                direction,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let (v, dir) = (self.spv_val(*value)?, self.spv_val(*direction)?);
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_QUAD_SWAP,
                    &[rt, rid, sc, v, dir],
                );
            }
            Op::GroupNonUniformIAdd {
                scope,
                op: gop,
                value,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_I_ADD,
                    &[rt, rid, sc, gop.to_word(), v],
                );
            }
            Op::GroupNonUniformFAdd {
                scope,
                op: gop,
                value,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                let v = self.spv_val(*value)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::GROUP_NON_UNIFORM_F_ADD,
                    &[rt, rid, sc, gop.to_word(), v],
                );
            }

            Op::DemoteToHelperInvocation => {
                emit_inst(&mut self.sec_funcs, op::DEMOTE_TO_HELPER_INVOCATION, &[]);
            }
            Op::IsHelperInvocationEXT => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::IS_HELPER_INVOCATION_EXT,
                    &[rt, rid],
                );
            }

            Op::SampledImage { image, sampler } => {
                self.emit_bin(inst, op::SAMPLED_IMAGE, *image, *sampler)?;
            }
            Op::ImageSampleImplicitLod {
                sampled_image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*sampled_image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_SAMPLE_IMPLICIT_LOD, &ops);
            }
            Op::ImageSampleExplicitLod {
                sampled_image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*sampled_image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_SAMPLE_EXPLICIT_LOD, &ops);
            }
            Op::ImageSampleDrefImplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*dref)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
                    &ops,
                );
            }
            Op::ImageSampleDrefExplicitLod {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*dref)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(
                    &mut self.sec_funcs,
                    op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                    &ops,
                );
            }
            Op::ImageFetch {
                image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_FETCH, &ops);
            }
            Op::ImageRead {
                image,
                coord,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![rt, rid, self.spv_val(*image)?, self.spv_val(*coord)?];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_READ, &ops);
            }
            Op::ImageWrite {
                image,
                coord,
                texel,
                operands,
            } => {
                let mut ops = vec![
                    self.spv_val(*image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*texel)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_WRITE, &ops);
            }
            Op::ImageTexelPointer {
                image_ptr,
                coord,
                sample,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (ip, c, s) = (
                    self.spv_val(*image_ptr)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*sample)?,
                );
                emit_inst(
                    &mut self.sec_funcs,
                    op::IMAGE_TEXEL_POINTER,
                    &[rt, rid, ip, c, s],
                );
            }
            Op::ImageQuerySizeLod { image, lod } => {
                self.emit_bin(inst, op::IMAGE_QUERY_SIZE_LOD, *image, *lod)?;
            }
            Op::ImageQuerySize { image } => self.emit_un(inst, op::IMAGE_QUERY_SIZE, *image)?,
            Op::ImageQueryLevels { image } => self.emit_un(inst, op::IMAGE_QUERY_LEVELS, *image)?,
            Op::ImageQueryLod {
                sampled_image,
                coord,
            } => self.emit_bin(inst, op::IMAGE_QUERY_LOD, *sampled_image, *coord)?,
            Op::ImageGather {
                sampled_image,
                coord,
                component,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*component)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_GATHER, &ops);
            }
            Op::ImageDrefGather {
                sampled_image,
                coord,
                dref,
                operands,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let mut ops = vec![
                    rt,
                    rid,
                    self.spv_val(*sampled_image)?,
                    self.spv_val(*coord)?,
                    self.spv_val(*dref)?,
                ];
                self.append_image_operands(operands, &mut ops)?;
                emit_inst(&mut self.sec_funcs, op::IMAGE_DREF_GATHER, &ops);
            }

            Op::SetMeshOutputsEXT {
                vertex_count,
                primitive_count,
            } => {
                let (vc, pc) = (self.spv_val(*vertex_count)?, self.spv_val(*primitive_count)?);
                emit_inst(&mut self.sec_funcs, op::SET_MESH_OUTPUTS_EXT, &[vc, pc]);
            }
            Op::EmitVertex => emit_inst(&mut self.sec_funcs, op::EMIT_VERTEX, &[]),
            Op::EndPrimitive => emit_inst(&mut self.sec_funcs, op::END_PRIMITIVE, &[]),

            Op::FunctionCall { func: callee, args } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let cf = self.func_ids[callee.index()];
                let mut ops = Vec::with_capacity(3 + args.len());
                ops.extend_from_slice(&[rt, rid, cf]);
                for &a in args {
                    ops.push(self.spv_val(a)?);
                }
                emit_inst(&mut self.sec_funcs, op::FUNCTION_CALL, &ops);
            }
            Op::SDot {
                a,
                b,
                packed_format,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (av, bv) = (self.spv_val(*a)?, self.spv_val(*b)?);
                if let Some(fmt) = packed_format {
                    emit_inst(&mut self.sec_funcs, op::S_DOT, &[rt, rid, av, bv, *fmt]);
                } else {
                    emit_inst(&mut self.sec_funcs, op::S_DOT, &[rt, rid, av, bv]);
                }
            }
            Op::UDot {
                a,
                b,
                packed_format,
            } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (av, bv) = (self.spv_val(*a)?, self.spv_val(*b)?);
                if let Some(fmt) = packed_format {
                    emit_inst(&mut self.sec_funcs, op::U_DOT, &[rt, rid, av, bv, *fmt]);
                } else {
                    emit_inst(&mut self.sec_funcs, op::U_DOT, &[rt, rid, av, bv]);
                }
            }
            Op::FmaKHR { a, b, c } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let (av, bv, cv) = (self.spv_val(*a)?, self.spv_val(*b)?, self.spv_val(*c)?);
                emit_inst(&mut self.sec_funcs, op::FMA_KHR, &[rt, rid, av, bv, cv]);
            }
            Op::ReadClockKHR { scope } => {
                let (rt, rid) = self.res_ty_and_id(inst)?;
                let sc = self.intern_const_u32(scope.to_word());
                emit_inst(&mut self.sec_funcs, op::READ_CLOCK_KHR, &[rt, rid, sc]);
            }
            _ => {
                return Err(EmitError::Encode(format!(
                    "unexpected op in emit_ext_inst: {:?}",
                    inst.op
                )));
            }
        }
        Ok(())
    }
}

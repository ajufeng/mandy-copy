//! Decoder from [`CapturedCommand`] + payload bytes into an open `vk-cmd-ir` [`CommandRecorder`].

use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, BuildRaytracingAsDesc, ClearDepthStencilFlags,
    CommandRecorder, CommandSignatureId, CompareOp, CopyTextureRegionDesc, DebugMarkerKind,
    DepthStencilView, DepthStencilViewFlags, DescriptorHeapBinding, DescriptorHeapId,
    DescriptorHeapKind, DescriptorHeapsBinding, DiscardRegionInput, ExecuteIndirectDesc, GpuVa,
    IndexBufferView, IndirectCommandKind, IndirectRootArg, IndirectRootArgKind, PipelineId,
    PipelineSyncFlags, PredicationOp, QueryHeapId, QueryKind, RaytracingAsKind,
    RaytracingGeometryInput, RenderTargetView, ResolveQueryDesc, ResolveSubresourceDesc,
    ResourceBarrier, ResourceId, ResourceStates, ScissorRect, TextureBox, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, ValueSize, VertexBufferView, Viewport,
    WriteValueFlags, XdxrBoxFormat,
};

use super::command::{CapturedCommand, resolve_span};
use super::types::*;
use crate::error::DiagError;

fn dec_rtv(v: CapturedRtv) -> RenderTargetView {
    RenderTargetView {
        resource: ResourceId(v.resource),
        base_va: GpuVa(v.base_va),
        dxgi_format: v.dxgi_format,
        mip_slice: v.mip_slice,
        first_array_slice: v.first_array_slice,
        array_size: v.array_size,
    }
}

fn dec_dsv(v: CapturedDsv) -> DepthStencilView {
    DepthStencilView {
        resource: ResourceId(v.resource),
        base_va: GpuVa(v.base_va),
        dxgi_format: v.dxgi_format,
        mip_slice: v.mip_slice,
        first_array_slice: v.first_array_slice,
        array_size: v.array_size,
        flags: DepthStencilViewFlags {
            read_only_depth: v.read_only_depth,
            read_only_stencil: v.read_only_stencil,
        },
    }
}

fn dec_rect(r: CapturedScissorRect) -> ScissorRect {
    ScissorRect {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    }
}

fn dec_heap(h: CapturedDescriptorHeapBinding) -> DescriptorHeapBinding {
    DescriptorHeapBinding {
        heap: DescriptorHeapId(h.heap),
        kind: match h.kind {
            CapturedDescriptorHeapKind::CbvSrvUav => DescriptorHeapKind::CbvSrvUav,
            CapturedDescriptorHeapKind::Sampler => DescriptorHeapKind::Sampler,
        },
        gpu_va: GpuVa(h.gpu_va),
        num_descriptors: h.num_descriptors,
        stride_bytes: h.stride_bytes,
    }
}

fn dec_loc(loc: CapturedTextureCopyLocation) -> TextureCopyLocation {
    match loc {
        CapturedTextureCopyLocation::Subresource {
            resource,
            subresource_index,
            shape,
        } => TextureCopyLocation::Subresource {
            resource: ResourceId(resource),
            subresource_index,
            shape: TextureShape {
                dxgi_format: shape.dxgi_format,
                width: shape.width,
                height: shape.height,
                depth_or_array: shape.depth_or_array,
                mip_levels: shape.mip_levels,
                is_volume: shape.is_volume,
            },
        },
        CapturedTextureCopyLocation::PlacedFootprint {
            resource,
            footprint,
        } => TextureCopyLocation::PlacedFootprint {
            resource: ResourceId(resource),
            footprint: TextureSubresourceFootprint {
                buffer_va: GpuVa(footprint.buffer_va),
                dxgi_format: footprint.dxgi_format,
                width: footprint.width,
                height: footprint.height,
                depth: footprint.depth,
                row_pitch: footprint.row_pitch,
            },
        },
    }
}

fn dec_layout(l: CapturedBarrierLayout) -> BarrierLayout {
    match l {
        CapturedBarrierLayout::Undefined => BarrierLayout::Undefined,
        CapturedBarrierLayout::Common => BarrierLayout::Common,
        CapturedBarrierLayout::GenericRead => BarrierLayout::GenericRead,
        CapturedBarrierLayout::RenderTarget => BarrierLayout::RenderTarget,
        CapturedBarrierLayout::UnorderedAccess => BarrierLayout::UnorderedAccess,
        CapturedBarrierLayout::DepthStencilWrite => BarrierLayout::DepthStencilWrite,
        CapturedBarrierLayout::DepthStencilRead => BarrierLayout::DepthStencilRead,
        CapturedBarrierLayout::ShaderResource => BarrierLayout::ShaderResource,
        CapturedBarrierLayout::CopySource => BarrierLayout::CopySource,
        CapturedBarrierLayout::CopyDest => BarrierLayout::CopyDest,
        CapturedBarrierLayout::Present => BarrierLayout::Present,
    }
}

fn dec_query_kind(k: CapturedQueryKind) -> QueryKind {
    match k {
        CapturedQueryKind::Occlusion => QueryKind::Occlusion,
        CapturedQueryKind::BinaryOcclusion => QueryKind::BinaryOcclusion,
        CapturedQueryKind::Timestamp => QueryKind::Timestamp,
        CapturedQueryKind::PipelineStatistics => QueryKind::PipelineStatistics,
    }
}

/// Replays one [`CapturedCommand`] into an open [`CommandRecorder`].
pub(crate) fn decode_command(
    cmd: &CapturedCommand,
    payload: &[u8],
    rec: &mut CommandRecorder,
) -> Result<(), DiagError> {
    match cmd {
        CapturedCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => rec.draw(*vertex_count, *instance_count, *first_vertex, *first_instance)?,
        CapturedCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => rec.draw_indexed(
            *index_count,
            *instance_count,
            *first_index,
            *vertex_offset,
            *first_instance,
        )?,
        CapturedCommand::Dispatch { x, y, z } => rec.dispatch(*x, *y, *z)?,
        CapturedCommand::DispatchMesh { x, y, z } => rec.dispatch_mesh(*x, *y, *z)?,
        CapturedCommand::ExecuteIndirect {
            signature,
            kind,
            max_command_count,
            arg_buffer_va,
            arg_stride_bytes,
            draw_arg_offset_bytes,
            count_buffer_va,
            root_args,
        } => {
            let args: Vec<IndirectRootArg> = root_args
                .iter()
                .map(|r| IndirectRootArg {
                    arg_byte_offset: r.arg_byte_offset,
                    root_dword_offset: r.root_dword_offset,
                    num_dwords: r.num_dwords,
                    kind: match r.kind {
                        CapturedIndirectRootArgKind::Constant => IndirectRootArgKind::Constant,
                        CapturedIndirectRootArgKind::Cbv => IndirectRootArgKind::Cbv,
                        CapturedIndirectRootArgKind::Srv => IndirectRootArgKind::Srv,
                        CapturedIndirectRootArgKind::Uav => IndirectRootArgKind::Uav,
                        CapturedIndirectRootArgKind::VertexBuffer => {
                            IndirectRootArgKind::VertexBuffer
                        }
                        CapturedIndirectRootArgKind::IndexBuffer => {
                            IndirectRootArgKind::IndexBuffer
                        }
                    },
                })
                .collect();
            let desc = ExecuteIndirectDesc {
                signature: CommandSignatureId(*signature),
                kind: match kind {
                    CapturedIndirectKind::Draw => IndirectCommandKind::Draw,
                    CapturedIndirectKind::DrawIndexed => IndirectCommandKind::DrawIndexed,
                    CapturedIndirectKind::Dispatch => IndirectCommandKind::Dispatch,
                    CapturedIndirectKind::DispatchMesh => IndirectCommandKind::DispatchMesh,
                },
                max_command_count: *max_command_count,
                arg_buffer_va: GpuVa(*arg_buffer_va),
                arg_stride_bytes: *arg_stride_bytes,
                draw_arg_offset_bytes: *draw_arg_offset_bytes,
                count_buffer_va: count_buffer_va.map(GpuVa),
                root_args: vk_cmd_ir::SliceRef::EMPTY,
            };
            rec.execute_indirect(desc, &args)?;
        }
        CapturedCommand::SetGraphicsPipeline { pso } => rec.set_graphics_pipeline(PipelineId(*pso))?,
        CapturedCommand::SetComputePipeline { pso } => rec.set_compute_pipeline(PipelineId(*pso))?,
        CapturedCommand::SetGraphicsRootSignature { root_sig } => {
            rec.set_graphics_root_signature(vk_cmd_ir::RootSignatureId(*root_sig))?;
        }
        CapturedCommand::SetComputeRootSignature { root_sig } => {
            rec.set_compute_root_signature(vk_cmd_ir::RootSignatureId(*root_sig))?;
        }
        CapturedCommand::SetSampleMask { quad_mask } => rec.set_sample_mask(*quad_mask)?,
        CapturedCommand::SetDepthBounds { min, max } => {
            rec.set_depth_bounds(min.to_f32(), max.to_f32())?;
        }
        CapturedCommand::SetBlendFactor { rgba } => rec.set_blend_factor(rgba.map(F32Bits::to_f32))?,
        CapturedCommand::SetStencilRef { reference } => rec.set_stencil_ref(*reference)?,
        CapturedCommand::SetFrontAndBackStencilRef { front, back } => {
            rec.set_front_and_back_stencil_ref(*front, *back)?;
        }
        CapturedCommand::SetViewports { viewports } => {
            let vps: Vec<Viewport> = viewports
                .iter()
                .map(|v| Viewport {
                    x: v.x.to_f32(),
                    y: v.y.to_f32(),
                    width: v.width.to_f32(),
                    height: v.height.to_f32(),
                    min_depth: v.min_depth.to_f32(),
                    max_depth: v.max_depth.to_f32(),
                })
                .collect();
            rec.set_viewports(&vps)?;
        }
        CapturedCommand::SetScissors { scissors } => {
            let scs: Vec<ScissorRect> = scissors.iter().copied().map(dec_rect).collect();
            rec.set_scissors(&scs)?;
        }
        CapturedCommand::SetPrimitiveTopology { topology } => {
            rec.set_primitive_topology((*topology).into())?;
        }
        CapturedCommand::SetIndexBuffer { view } => rec.set_index_buffer(IndexBufferView {
            va: GpuVa(view.va),
            size_bytes: view.size_bytes,
            format: view.format.into(),
        })?,
        CapturedCommand::SetVertexBuffers { start_slot, views } => {
            let vbs: Vec<VertexBufferView> = views
                .iter()
                .map(|v| VertexBufferView {
                    va: GpuVa(v.va),
                    size_bytes: v.size_bytes,
                    stride_bytes: v.stride_bytes,
                })
                .collect();
            rec.set_vertex_buffers(*start_slot, &vbs)?;
        }
        CapturedCommand::SetRenderTargets { rtvs, dsv } => {
            let rs: Vec<RenderTargetView> = rtvs.iter().copied().map(dec_rtv).collect();
            rec.set_render_targets(&rs, dsv.map(dec_dsv))?;
        }
        CapturedCommand::SetRootData {
            bind_point,
            offset_dwords,
            values,
        } => {
            let bytes = resolve_span(payload, *values)?;
            if !bytes.len().is_multiple_of(4) {
                return Err(DiagError::MalformedCapture {
                    reason: format!("SetRootData span len {} not multiple of 4", bytes.len()),
                });
            }
            let words: Vec<u32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            rec.set_root_data((*bind_point).into(), *offset_dwords, &words)?;
        }
        CapturedCommand::SetDescriptorHeaps(h) => {
            rec.set_descriptor_heaps(DescriptorHeapsBinding {
                cbv_srv_uav: h.cbv_srv_uav.map(dec_heap),
                sampler: h.sampler.map(dec_heap),
            })?;
        }
        CapturedCommand::SetPredication { va, op } => rec.set_predication(
            GpuVa(*va),
            match op {
                CapturedPredicationOp::EqualZero => PredicationOp::EqualZero,
                CapturedPredicationOp::NotEqualZero => PredicationOp::NotEqualZero,
            },
        )?,
        CapturedCommand::CopyBufferRegion {
            dst_va,
            src_va,
            size_bytes,
        } => rec.copy_buffer_region(GpuVa(*dst_va), GpuVa(*src_va), *size_bytes)?,
        CapturedCommand::CopyMemory {
            dst_va,
            src_va,
            size_bytes,
        } => rec.copy_memory(GpuVa(*dst_va), GpuVa(*src_va), *size_bytes)?,
        CapturedCommand::CopyTextureRegion {
            dst,
            dst_origin,
            src,
            src_box,
        } => rec.copy_texture_region(CopyTextureRegionDesc {
            dst: dec_loc(*dst),
            dst_origin: *dst_origin,
            src: dec_loc(*src),
            src_box: src_box.map(|b| TextureBox {
                left: b.left,
                top: b.top,
                front: b.front,
                right: b.right,
                bottom: b.bottom,
                back: b.back,
            }),
        })?,
        CapturedCommand::CopyResource { dst, src } => {
            rec.copy_resource(ResourceId(*dst), ResourceId(*src))?;
        }
        CapturedCommand::ResolveSubresource {
            dst,
            dst_subresource,
            src,
            src_subresource,
            dxgi_format,
        } => rec.resolve_subresource(ResolveSubresourceDesc {
            dst: ResourceId(*dst),
            dst_subresource: *dst_subresource,
            src: ResourceId(*src),
            src_subresource: *src_subresource,
            dxgi_format: *dxgi_format,
        })?,
        CapturedCommand::DiscardResource { resource, region } => match region {
            Some(r) => {
                let rs: Vec<ScissorRect> = r.rects.iter().copied().map(dec_rect).collect();
                rec.discard_resource(
                    ResourceId(*resource),
                    Some(DiscardRegionInput {
                        first_subresource: r.first_subresource,
                        num_subresources: r.num_subresources,
                        rects: &rs,
                    }),
                )?;
            }
            None => rec.discard_resource(ResourceId(*resource), None)?,
        },
        CapturedCommand::ClearRenderTarget { rtv, rgba, rects } => {
            let rs: Vec<ScissorRect> = rects.iter().copied().map(dec_rect).collect();
            rec.clear_render_target(dec_rtv(*rtv), rgba.map(F32Bits::to_f32), &rs)?;
        }
        CapturedCommand::ClearDepthStencil {
            dsv,
            clear_depth,
            clear_stencil,
            depth,
            stencil,
            rects,
        } => {
            let rs: Vec<ScissorRect> = rects.iter().copied().map(dec_rect).collect();
            rec.clear_depth_stencil(
                dec_dsv(*dsv),
                ClearDepthStencilFlags {
                    clear_depth: *clear_depth,
                    clear_stencil: *clear_stencil,
                },
                depth.to_f32(),
                *stencil,
                &rs,
            )?;
        }
        CapturedCommand::ClearUavUint {
            resource,
            gpu_descriptor_va,
            cpu_descriptor_va,
            values,
            rects,
        } => {
            let rs: Vec<ScissorRect> = rects.iter().copied().map(dec_rect).collect();
            rec.clear_uav_uint(
                ResourceId(*resource),
                GpuVa(*gpu_descriptor_va),
                GpuVa(*cpu_descriptor_va),
                *values,
                &rs,
            )?;
        }
        CapturedCommand::ClearUavFloat {
            resource,
            gpu_descriptor_va,
            cpu_descriptor_va,
            values,
            rects,
        } => {
            let rs: Vec<ScissorRect> = rects.iter().copied().map(dec_rect).collect();
            rec.clear_uav_float(
                ResourceId(*resource),
                GpuVa(*gpu_descriptor_va),
                GpuVa(*cpu_descriptor_va),
                values.map(F32Bits::to_f32),
                &rs,
            )?;
        }
        CapturedCommand::ResourceBarrier { barriers } => {
            let bs: Vec<ResourceBarrier> = barriers
                .iter()
                .map(|b| match *b {
                    CapturedResourceBarrier::Transition {
                        resource,
                        subresource,
                        before,
                        after,
                    } => ResourceBarrier::Transition {
                        resource: ResourceId(resource),
                        subresource,
                        before: ResourceStates(before),
                        after: ResourceStates(after),
                    },
                    CapturedResourceBarrier::Aliasing { before, after } => {
                        ResourceBarrier::Aliasing {
                            before: before.map(ResourceId),
                            after: after.map(ResourceId),
                        }
                    }
                    CapturedResourceBarrier::Uav { resource } => ResourceBarrier::Uav {
                        resource: resource.map(ResourceId),
                    },
                    CapturedResourceBarrier::EnhancedGlobal {
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                    } => ResourceBarrier::EnhancedGlobal {
                        sync_before: BarrierSync(sync_before),
                        sync_after: BarrierSync(sync_after),
                        access_before: BarrierAccess(access_before),
                        access_after: BarrierAccess(access_after),
                    },
                    CapturedResourceBarrier::EnhancedBuffer {
                        resource,
                        offset,
                        size,
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                    } => ResourceBarrier::EnhancedBuffer {
                        resource: ResourceId(resource),
                        offset,
                        size,
                        sync_before: BarrierSync(sync_before),
                        sync_after: BarrierSync(sync_after),
                        access_before: BarrierAccess(access_before),
                        access_after: BarrierAccess(access_after),
                    },
                    CapturedResourceBarrier::EnhancedTexture {
                        resource,
                        first_mip,
                        mip_count,
                        first_array_slice,
                        array_size,
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                        layout_before,
                        layout_after,
                    } => ResourceBarrier::EnhancedTexture {
                        resource: ResourceId(resource),
                        first_mip,
                        mip_count,
                        first_array_slice,
                        array_size,
                        sync_before: BarrierSync(sync_before),
                        sync_after: BarrierSync(sync_after),
                        access_before: BarrierAccess(access_before),
                        access_after: BarrierAccess(access_after),
                        layout_before: dec_layout(layout_before),
                        layout_after: dec_layout(layout_after),
                    },
                })
                .collect();
            rec.resource_barriers(&bs)?;
        }
        CapturedCommand::GlobalPipelineSync {
            raw_mask,
            sync_indirect_args,
        } => rec.global_pipeline_sync(PipelineSyncFlags {
            raw_mask: *raw_mask,
            sync_indirect_args: *sync_indirect_args,
        })?,
        CapturedCommand::WriteValue {
            va,
            value,
            size,
            flags,
        } => rec.write_value(
            GpuVa(*va),
            *value,
            match size {
                CapturedValueSize::U32 => ValueSize::U32,
                CapturedValueSize::U64 => ValueSize::U64,
            },
            match flags {
                CapturedWriteValueFlags::Immediate => WriteValueFlags::Immediate,
                CapturedWriteValueFlags::GpuTimestamp => WriteValueFlags::GpuTimestamp,
                CapturedWriteValueFlags::QpcTimestamp => WriteValueFlags::QpcTimestamp,
            },
        )?,
        CapturedCommand::WaitValue {
            va,
            value,
            mask,
            op,
            size,
        } => rec.wait_value(
            GpuVa(*va),
            *value,
            *mask,
            match op {
                CapturedCompareOp::Eq => CompareOp::Eq,
                CapturedCompareOp::Ne => CompareOp::Ne,
                CapturedCompareOp::Lt => CompareOp::Lt,
                CapturedCompareOp::Le => CompareOp::Le,
                CapturedCompareOp::Gt => CompareOp::Gt,
                CapturedCompareOp::Ge => CompareOp::Ge,
            },
            match size {
                CapturedValueSize::U32 => ValueSize::U32,
                CapturedValueSize::U64 => ValueSize::U64,
            },
        )?,
        CapturedCommand::BeginQuery { heap, kind, index } => {
            rec.begin_query(QueryHeapId(*heap), dec_query_kind(*kind), *index)?;
        }
        CapturedCommand::EndQuery { heap, kind, index } => {
            rec.end_query(QueryHeapId(*heap), dec_query_kind(*kind), *index)?;
        }
        CapturedCommand::ResolveQueryData {
            heap,
            kind,
            start_index,
            count,
            dst_va,
        } => rec.resolve_query_data(ResolveQueryDesc {
            heap: QueryHeapId(*heap),
            kind: dec_query_kind(*kind),
            start_index: *start_index,
            count: *count,
            dst_va: GpuVa(*dst_va),
        })?,
        CapturedCommand::BuildRaytracingAs {
            dst_va,
            scratch_va,
            src_va,
            kind,
            box_format,
            element_count,
            build_flags,
            inputs,
        } => {
            let ins: Vec<RaytracingGeometryInput> = inputs
                .iter()
                .map(|i| RaytracingGeometryInput {
                    vertex_or_instance_va: GpuVa(i.vertex_or_instance_va),
                    index_va: i.index_va.map(GpuVa),
                    transform_va: i.transform_va.map(GpuVa),
                    count: i.count,
                    vertex_stride: i.vertex_stride,
                    index_count: i.index_count,
                    index_format: i.index_format.into(),
                    flags: i.flags,
                })
                .collect();
            rec.build_raytracing_as(
                BuildRaytracingAsDesc {
                    dst_va: GpuVa(*dst_va),
                    scratch_va: GpuVa(*scratch_va),
                    src_va: src_va.map(GpuVa),
                    kind: match kind {
                        CapturedRaytracingAsKind::Tlas => RaytracingAsKind::Tlas,
                        CapturedRaytracingAsKind::Blas => RaytracingAsKind::Blas,
                    },
                    box_format: match box_format {
                        CapturedXdxrBoxFormat::Box32 => XdxrBoxFormat::Box32,
                        CapturedXdxrBoxFormat::Box16 => XdxrBoxFormat::Box16,
                    },
                    element_count: *element_count,
                    build_flags: *build_flags,
                    inputs: vk_cmd_ir::SliceRef::EMPTY,
                },
                &ins,
            )?;
        }
        CapturedCommand::DebugMarker { kind, color, text } => {
            let bytes = resolve_span(payload, *text)?;
            let text_str = std::str::from_utf8(bytes)?;
            rec.debug_marker(
                match kind {
                    CapturedDebugMarkerKind::BeginEvent => DebugMarkerKind::BeginEvent,
                    CapturedDebugMarkerKind::EndEvent => DebugMarkerKind::EndEvent,
                    CapturedDebugMarkerKind::SetMarker => DebugMarkerKind::SetMarker,
                },
                *color,
                text_str,
            )?;
        }
    }
    Ok(())
}

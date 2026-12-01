//! Encoder from `vk-cmd-ir` [`Command`] + [`CommandArena`] into [`CapturedCommand`].

use vk_cmd_ir::{
    BarrierLayout, Command, CommandArena, CompareOp, DebugMarkerKind, DepthStencilView,
    DescriptorHeapBinding, DescriptorHeapKind, IndirectCommandKind, IndirectRootArgKind,
    PredicationOp, QueryKind, RaytracingAsKind, RenderTargetView, ResourceBarrier, ScissorRect,
    TextureCopyLocation, ValueSize, WriteValueFlags, XdxrBoxFormat,
};

use super::command::{CapturedCommand, push_payload};
use super::types::*;

fn cap_rtv(v: RenderTargetView) -> CapturedRtv {
    CapturedRtv {
        resource: v.resource.0,
        base_va: v.base_va.0,
        dxgi_format: v.dxgi_format,
        mip_slice: v.mip_slice,
        first_array_slice: v.first_array_slice,
        array_size: v.array_size,
    }
}

fn cap_dsv(v: DepthStencilView) -> CapturedDsv {
    CapturedDsv {
        resource: v.resource.0,
        base_va: v.base_va.0,
        dxgi_format: v.dxgi_format,
        mip_slice: v.mip_slice,
        first_array_slice: v.first_array_slice,
        array_size: v.array_size,
        read_only_depth: v.flags.read_only_depth,
        read_only_stencil: v.flags.read_only_stencil,
    }
}

fn cap_rect(r: ScissorRect) -> CapturedScissorRect {
    CapturedScissorRect {
        left: r.left,
        top: r.top,
        right: r.right,
        bottom: r.bottom,
    }
}

fn cap_heap(h: DescriptorHeapBinding) -> CapturedDescriptorHeapBinding {
    CapturedDescriptorHeapBinding {
        heap: h.heap.0,
        kind: match h.kind {
            DescriptorHeapKind::CbvSrvUav => CapturedDescriptorHeapKind::CbvSrvUav,
            DescriptorHeapKind::Sampler => CapturedDescriptorHeapKind::Sampler,
        },
        gpu_va: h.gpu_va.0,
        num_descriptors: h.num_descriptors,
        stride_bytes: h.stride_bytes,
    }
}

fn cap_loc(loc: TextureCopyLocation) -> CapturedTextureCopyLocation {
    match loc {
        TextureCopyLocation::Subresource {
            resource,
            subresource_index,
            shape,
        } => CapturedTextureCopyLocation::Subresource {
            resource: resource.0,
            subresource_index,
            shape: CapturedTextureShape {
                dxgi_format: shape.dxgi_format,
                width: shape.width,
                height: shape.height,
                depth_or_array: shape.depth_or_array,
                mip_levels: shape.mip_levels,
                is_volume: shape.is_volume,
            },
        },
        TextureCopyLocation::PlacedFootprint {
            resource,
            footprint,
        } => CapturedTextureCopyLocation::PlacedFootprint {
            resource: resource.0,
            footprint: CapturedFootprint {
                buffer_va: footprint.buffer_va.0,
                dxgi_format: footprint.dxgi_format,
                width: footprint.width,
                height: footprint.height,
                depth: footprint.depth,
                row_pitch: footprint.row_pitch,
            },
        },
    }
}

fn cap_layout(l: BarrierLayout) -> CapturedBarrierLayout {
    match l {
        BarrierLayout::Undefined => CapturedBarrierLayout::Undefined,
        BarrierLayout::Common => CapturedBarrierLayout::Common,
        BarrierLayout::GenericRead => CapturedBarrierLayout::GenericRead,
        BarrierLayout::RenderTarget => CapturedBarrierLayout::RenderTarget,
        BarrierLayout::UnorderedAccess => CapturedBarrierLayout::UnorderedAccess,
        BarrierLayout::DepthStencilWrite => CapturedBarrierLayout::DepthStencilWrite,
        BarrierLayout::DepthStencilRead => CapturedBarrierLayout::DepthStencilRead,
        BarrierLayout::ShaderResource => CapturedBarrierLayout::ShaderResource,
        BarrierLayout::CopySource => CapturedBarrierLayout::CopySource,
        BarrierLayout::CopyDest => CapturedBarrierLayout::CopyDest,
        BarrierLayout::Present => CapturedBarrierLayout::Present,
    }
}

/// Encodes one [`Command`] and its referenced arena payloads into a [`CapturedCommand`].
pub(crate) fn encode_command(
    cmd: Command,
    arena: &CommandArena,
    payload: &mut Vec<u8>,
) -> CapturedCommand {
    match cmd {
        Command::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        } => CapturedCommand::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        },
        Command::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        } => CapturedCommand::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        },
        Command::Dispatch { x, y, z } => CapturedCommand::Dispatch { x, y, z },
        Command::DispatchMesh { x, y, z } => CapturedCommand::DispatchMesh { x, y, z },
        Command::ExecuteIndirect(dref) => {
            let d = *arena.get_one(dref);
            let root_args = arena
                .get(d.root_args)
                .iter()
                .map(|r| CapturedIndirectRootArg {
                    arg_byte_offset: r.arg_byte_offset,
                    root_dword_offset: r.root_dword_offset,
                    num_dwords: r.num_dwords,
                    kind: match r.kind {
                        IndirectRootArgKind::Constant => CapturedIndirectRootArgKind::Constant,
                        IndirectRootArgKind::Cbv => CapturedIndirectRootArgKind::Cbv,
                        IndirectRootArgKind::Srv => CapturedIndirectRootArgKind::Srv,
                        IndirectRootArgKind::Uav => CapturedIndirectRootArgKind::Uav,
                        IndirectRootArgKind::VertexBuffer => {
                            CapturedIndirectRootArgKind::VertexBuffer
                        }
                        IndirectRootArgKind::IndexBuffer => {
                            CapturedIndirectRootArgKind::IndexBuffer
                        }
                    },
                })
                .collect();
            CapturedCommand::ExecuteIndirect {
                signature: d.signature.0,
                kind: match d.kind {
                    IndirectCommandKind::Draw => CapturedIndirectKind::Draw,
                    IndirectCommandKind::DrawIndexed => CapturedIndirectKind::DrawIndexed,
                    IndirectCommandKind::Dispatch => CapturedIndirectKind::Dispatch,
                    IndirectCommandKind::DispatchMesh => CapturedIndirectKind::DispatchMesh,
                },
                max_command_count: d.max_command_count,
                arg_buffer_va: d.arg_buffer_va.0,
                arg_stride_bytes: d.arg_stride_bytes,
                draw_arg_offset_bytes: d.draw_arg_offset_bytes,
                count_buffer_va: d.count_buffer_va.map(|v| v.0),
                root_args,
            }
        }
        Command::SetGraphicsPipeline { pso } => CapturedCommand::SetGraphicsPipeline { pso: pso.0 },
        Command::SetComputePipeline { pso } => CapturedCommand::SetComputePipeline { pso: pso.0 },
        Command::SetGraphicsRootSignature { root_sig } => {
            CapturedCommand::SetGraphicsRootSignature {
                root_sig: root_sig.0,
            }
        }
        Command::SetComputeRootSignature { root_sig } => {
            CapturedCommand::SetComputeRootSignature {
                root_sig: root_sig.0,
            }
        }
        Command::SetSampleMask { quad_mask } => CapturedCommand::SetSampleMask { quad_mask },
        Command::SetDepthBounds { min, max } => CapturedCommand::SetDepthBounds {
            min: F32Bits::from_f32(min),
            max: F32Bits::from_f32(max),
        },
        Command::SetBlendFactor { rgba } => CapturedCommand::SetBlendFactor {
            rgba: rgba.map(F32Bits::from_f32),
        },
        Command::SetStencilRef { reference } => CapturedCommand::SetStencilRef { reference },
        Command::SetFrontAndBackStencilRef { front, back } => {
            CapturedCommand::SetFrontAndBackStencilRef { front, back }
        }
        Command::SetViewports { viewports } => CapturedCommand::SetViewports {
            viewports: arena
                .get(viewports)
                .iter()
                .map(|v| CapturedViewport {
                    x: F32Bits::from_f32(v.x),
                    y: F32Bits::from_f32(v.y),
                    width: F32Bits::from_f32(v.width),
                    height: F32Bits::from_f32(v.height),
                    min_depth: F32Bits::from_f32(v.min_depth),
                    max_depth: F32Bits::from_f32(v.max_depth),
                })
                .collect(),
        },
        Command::SetScissors { scissors } => CapturedCommand::SetScissors {
            scissors: arena.get(scissors).iter().copied().map(cap_rect).collect(),
        },
        Command::SetPrimitiveTopology { topology } => CapturedCommand::SetPrimitiveTopology {
            topology: topology.into(),
        },
        Command::SetIndexBuffer { view } => CapturedCommand::SetIndexBuffer {
            view: CapturedIndexBufferView {
                va: view.va.0,
                size_bytes: view.size_bytes,
                format: view.format.into(),
            },
        },
        Command::SetVertexBuffers { start_slot, views } => CapturedCommand::SetVertexBuffers {
            start_slot,
            views: arena
                .get(views)
                .iter()
                .map(|v| CapturedVertexBufferView {
                    va: v.va.0,
                    size_bytes: v.size_bytes,
                    stride_bytes: v.stride_bytes,
                })
                .collect(),
        },
        Command::SetRenderTargets(bref) => {
            let b = *arena.get_one(bref);
            CapturedCommand::SetRenderTargets {
                rtvs: arena.get(b.rtvs).iter().copied().map(cap_rtv).collect(),
                dsv: b.dsv.map(cap_dsv),
            }
        }
        Command::SetRootData {
            bind_point,
            offset_dwords,
            values,
        } => {
            let words = arena.get(values);
            let offset =
                u32::try_from(payload.len()).expect("frame capture payload offset exceeds u32::MAX");
            let byte_len = words
                .len()
                .checked_mul(4)
                .and_then(|n| u32::try_from(n).ok())
                .expect("root data byte length exceeds u32::MAX");
            for &w in words {
                payload.extend_from_slice(&w.to_le_bytes());
            }
            CapturedCommand::SetRootData {
                bind_point: bind_point.into(),
                offset_dwords,
                values: PayloadSpan {
                    offset,
                    len: byte_len,
                },
            }
        }
        Command::SetDescriptorHeaps(href) => {
            let h = *arena.get_one(href);
            CapturedCommand::SetDescriptorHeaps(CapturedDescriptorHeaps {
                cbv_srv_uav: h.cbv_srv_uav.map(cap_heap),
                sampler: h.sampler.map(cap_heap),
            })
        }
        Command::SetPredication { va, op } => CapturedCommand::SetPredication {
            va: va.0,
            op: match op {
                PredicationOp::EqualZero => CapturedPredicationOp::EqualZero,
                PredicationOp::NotEqualZero => CapturedPredicationOp::NotEqualZero,
            },
        },
        Command::CopyBufferRegion {
            dst_va,
            src_va,
            size_bytes,
        } => CapturedCommand::CopyBufferRegion {
            dst_va: dst_va.0,
            src_va: src_va.0,
            size_bytes,
        },
        Command::CopyMemory {
            dst_va,
            src_va,
            size_bytes,
        } => CapturedCommand::CopyMemory {
            dst_va: dst_va.0,
            src_va: src_va.0,
            size_bytes,
        },
        Command::CopyTextureRegion(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::CopyTextureRegion {
                dst: cap_loc(d.dst),
                dst_origin: d.dst_origin,
                src: cap_loc(d.src),
                src_box: d.src_box.map(|b| CapturedTextureBox {
                    left: b.left,
                    top: b.top,
                    front: b.front,
                    right: b.right,
                    bottom: b.bottom,
                    back: b.back,
                }),
            }
        }
        Command::CopyResource { dst, src } => CapturedCommand::CopyResource {
            dst: dst.0,
            src: src.0,
        },
        Command::ResolveSubresource(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::ResolveSubresource {
                dst: d.dst.0,
                dst_subresource: d.dst_subresource,
                src: d.src.0,
                src_subresource: d.src_subresource,
                dxgi_format: d.dxgi_format,
            }
        }
        Command::DiscardResource(dref) => {
            let d = *arena.get_one(dref);
            let region = d.region.map(|r| CapturedDiscardRegion {
                first_subresource: r.first_subresource,
                num_subresources: r.num_subresources,
                rects: arena.get(r.rects).iter().copied().map(cap_rect).collect(),
            });
            CapturedCommand::DiscardResource {
                resource: d.resource.0,
                region,
            }
        }
        Command::ClearRenderTarget(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::ClearRenderTarget {
                rtv: cap_rtv(d.rtv),
                rgba: d.rgba.map(F32Bits::from_f32),
                rects: arena.get(d.rects).iter().copied().map(cap_rect).collect(),
            }
        }
        Command::ClearDepthStencil(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::ClearDepthStencil {
                dsv: cap_dsv(d.dsv),
                clear_depth: d.flags.clear_depth,
                clear_stencil: d.flags.clear_stencil,
                depth: F32Bits::from_f32(d.depth),
                stencil: d.stencil,
                rects: arena.get(d.rects).iter().copied().map(cap_rect).collect(),
            }
        }
        Command::ClearUavUint(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::ClearUavUint {
                resource: d.resource.0,
                gpu_descriptor_va: d.gpu_descriptor_va.0,
                cpu_descriptor_va: d.cpu_descriptor_va.0,
                values: d.values,
                rects: arena.get(d.rects).iter().copied().map(cap_rect).collect(),
            }
        }
        Command::ClearUavFloat(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::ClearUavFloat {
                resource: d.resource.0,
                gpu_descriptor_va: d.gpu_descriptor_va.0,
                cpu_descriptor_va: d.cpu_descriptor_va.0,
                values: d.values.map(F32Bits::from_f32),
                rects: arena.get(d.rects).iter().copied().map(cap_rect).collect(),
            }
        }
        Command::ResourceBarrier { barriers } => CapturedCommand::ResourceBarrier {
            barriers: arena
                .get(barriers)
                .iter()
                .map(|b| match *b {
                    ResourceBarrier::Transition {
                        resource,
                        subresource,
                        before,
                        after,
                    } => CapturedResourceBarrier::Transition {
                        resource: resource.0,
                        subresource,
                        before: before.0,
                        after: after.0,
                    },
                    ResourceBarrier::Aliasing { before, after } => {
                        CapturedResourceBarrier::Aliasing {
                            before: before.map(|r| r.0),
                            after: after.map(|r| r.0),
                        }
                    }
                    ResourceBarrier::Uav { resource } => CapturedResourceBarrier::Uav {
                        resource: resource.map(|r| r.0),
                    },
                    ResourceBarrier::EnhancedGlobal {
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                    } => CapturedResourceBarrier::EnhancedGlobal {
                        sync_before: sync_before.0,
                        sync_after: sync_after.0,
                        access_before: access_before.0,
                        access_after: access_after.0,
                    },
                    ResourceBarrier::EnhancedBuffer {
                        resource,
                        offset,
                        size,
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                    } => CapturedResourceBarrier::EnhancedBuffer {
                        resource: resource.0,
                        offset,
                        size,
                        sync_before: sync_before.0,
                        sync_after: sync_after.0,
                        access_before: access_before.0,
                        access_after: access_after.0,
                    },
                    ResourceBarrier::EnhancedTexture {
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
                    } => CapturedResourceBarrier::EnhancedTexture {
                        resource: resource.0,
                        first_mip,
                        mip_count,
                        first_array_slice,
                        array_size,
                        sync_before: sync_before.0,
                        sync_after: sync_after.0,
                        access_before: access_before.0,
                        access_after: access_after.0,
                        layout_before: cap_layout(layout_before),
                        layout_after: cap_layout(layout_after),
                    },
                })
                .collect(),
        },
        Command::GlobalPipelineSync { flags } => CapturedCommand::GlobalPipelineSync {
            raw_mask: flags.raw_mask,
            sync_indirect_args: flags.sync_indirect_args,
        },
        Command::WriteValue {
            va,
            value,
            size,
            flags,
        } => CapturedCommand::WriteValue {
            va: va.0,
            value,
            size: match size {
                ValueSize::U32 => CapturedValueSize::U32,
                ValueSize::U64 => CapturedValueSize::U64,
            },
            flags: match flags {
                WriteValueFlags::Immediate => CapturedWriteValueFlags::Immediate,
                WriteValueFlags::GpuTimestamp => CapturedWriteValueFlags::GpuTimestamp,
                WriteValueFlags::QpcTimestamp => CapturedWriteValueFlags::QpcTimestamp,
            },
        },
        Command::WaitValue {
            va,
            value,
            mask,
            op,
            size,
        } => CapturedCommand::WaitValue {
            va: va.0,
            value,
            mask,
            op: match op {
                CompareOp::Eq => CapturedCompareOp::Eq,
                CompareOp::Ne => CapturedCompareOp::Ne,
                CompareOp::Lt => CapturedCompareOp::Lt,
                CompareOp::Le => CapturedCompareOp::Le,
                CompareOp::Gt => CapturedCompareOp::Gt,
                CompareOp::Ge => CapturedCompareOp::Ge,
            },
            size: match size {
                ValueSize::U32 => CapturedValueSize::U32,
                ValueSize::U64 => CapturedValueSize::U64,
            },
        },
        Command::BeginQuery { heap, kind, index } => CapturedCommand::BeginQuery {
            heap: heap.0,
            kind: cap_query_kind(kind),
            index,
        },
        Command::EndQuery { heap, kind, index } => CapturedCommand::EndQuery {
            heap: heap.0,
            kind: cap_query_kind(kind),
            index,
        },
        Command::ResolveQueryData(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::ResolveQueryData {
                heap: d.heap.0,
                kind: cap_query_kind(d.kind),
                start_index: d.start_index,
                count: d.count,
                dst_va: d.dst_va.0,
            }
        }
        Command::BuildRaytracingAs(dref) => {
            let d = *arena.get_one(dref);
            CapturedCommand::BuildRaytracingAs {
                dst_va: d.dst_va.0,
                scratch_va: d.scratch_va.0,
                src_va: d.src_va.map(|v| v.0),
                kind: match d.kind {
                    RaytracingAsKind::Tlas => CapturedRaytracingAsKind::Tlas,
                    RaytracingAsKind::Blas => CapturedRaytracingAsKind::Blas,
                },
                box_format: match d.box_format {
                    XdxrBoxFormat::Box32 => CapturedXdxrBoxFormat::Box32,
                    XdxrBoxFormat::Box16 => CapturedXdxrBoxFormat::Box16,
                },
                element_count: d.element_count,
                build_flags: d.build_flags,
                inputs: arena
                    .get(d.inputs)
                    .iter()
                    .map(|i| CapturedRaytracingInput {
                        vertex_or_instance_va: i.vertex_or_instance_va.0,
                        index_va: i.index_va.map(|v| v.0),
                        transform_va: i.transform_va.map(|v| v.0),
                        count: i.count,
                        vertex_stride: i.vertex_stride,
                        index_count: i.index_count,
                        index_format: i.index_format.into(),
                        flags: i.flags,
                    })
                    .collect(),
            }
        }
        Command::DebugMarker { kind, color, text } => {
            let span = push_payload(payload, arena.get(text));
            CapturedCommand::DebugMarker {
                kind: match kind {
                    DebugMarkerKind::BeginEvent => CapturedDebugMarkerKind::BeginEvent,
                    DebugMarkerKind::EndEvent => CapturedDebugMarkerKind::EndEvent,
                    DebugMarkerKind::SetMarker => CapturedDebugMarkerKind::SetMarker,
                },
                color,
                text: span,
            }
        }
    }
}

fn cap_query_kind(k: QueryKind) -> CapturedQueryKind {
    match k {
        QueryKind::Occlusion => CapturedQueryKind::Occlusion,
        QueryKind::BinaryOcclusion => CapturedQueryKind::BinaryOcclusion,
        QueryKind::Timestamp => CapturedQueryKind::Timestamp,
        QueryKind::PipelineStatistics => CapturedQueryKind::PipelineStatistics,
    }
}


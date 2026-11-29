//! `ListX` transfer, resolve, discard, and legacy/enhanced barrier recording helpers.

use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, CopyTextureRegionDesc, DiscardRegionInput, GpuVa,
    ResolveSubresourceDesc, ResourceBarrier, ResourceId, ResourceStates, TextureBox,
    TextureCopyLocation, TextureShape, TextureSubresourceFootprint,
};

use crate::ffi::{checked_ref, checked_slice};
use crate::list::{ListXInner, convert_rect};
use crate::objects::ResourceXObject;
use crate::types::{
    D3d12BarrierGroup, D3d12Box, D3d12BufferBarrier, D3d12DiscardRegion, D3d12GlobalBarrier,
    D3d12ResourceBarrier, D3d12TextureBarrier, D3d12TextureCopyLocation,
};

impl ListXInner {
    /// Records `CopyBufferRegion` resolving source and destination resource base VAs.
    pub(crate) fn record_copy_buffer_region(
        &self,
        dst: *mut ResourceXObject,
        dst_offset: u64,
        src: *mut ResourceXObject,
        src_offset: u64,
        num_bytes: u64,
    ) {
        if num_bytes == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(dst_obj), Some(src_obj)) =
            (unsafe { checked_ref(dst) }, unsafe { checked_ref(src) })
        else {
            return;
        };
        let dst_va = GpuVa(dst_obj.inner.gpu_va.0.saturating_add(dst_offset));
        let src_va = GpuVa(src_obj.inner.gpu_va.0.saturating_add(src_offset));
        let _ = self
            .recorder
            .lock()
            .copy_buffer_region(dst_va, src_va, num_bytes);
    }

    /// Records `CopyTextureRegion` (applying `LEONIDA_COPY_CLIP` destination-mip clipping).
    pub(crate) fn record_copy_texture_region(
        &self,
        dst: *const D3d12TextureCopyLocation,
        dst_x: u32,
        dst_y: u32,
        dst_z: u32,
        src: *const D3d12TextureCopyLocation,
        src_box: *const D3d12Box,
    ) {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dst_loc), Some(src_loc)) =
            (unsafe { checked_ref(dst) }, unsafe { checked_ref(src) })
        else {
            return;
        };
        let Some(ir_dst) = decode_copy_location(dst_loc) else {
            return;
        };
        let Some(ir_src) = decode_copy_location(src_loc) else {
            return;
        };
        // SAFETY: Validated for non-null and alignment.
        let ir_box = unsafe { checked_ref(src_box) }.map(|b| TextureBox {
            left: b.left,
            top: b.top,
            front: b.front,
            right: b.right,
            bottom: b.bottom,
            back: b.back,
        });
        let desc = CopyTextureRegionDesc {
            dst: ir_dst,
            dst_origin: [dst_x, dst_y, dst_z],
            src: ir_src,
            src_box: ir_box,
        };
        let _ = self.recorder.lock().copy_texture_region_clipped(desc);
    }

    /// Records `CopyResource`.
    pub(crate) fn record_copy_resource(&self, dst: *mut ResourceXObject, src: *mut ResourceXObject) {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dst_obj), Some(src_obj)) =
            (unsafe { checked_ref(dst) }, unsafe { checked_ref(src) })
        else {
            return;
        };
        let _ = self
            .recorder
            .lock()
            .copy_resource(dst_obj.inner.id, src_obj.inner.id);
    }

    /// Records `ResolveSubresource` (console slot 19).
    pub(crate) fn record_resolve_subresource(
        &self,
        dst: *mut ResourceXObject,
        dst_subresource: u32,
        src: *mut ResourceXObject,
        src_subresource: u32,
        dxgi_format: u32,
    ) {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dst_obj), Some(src_obj)) =
            (unsafe { checked_ref(dst) }, unsafe { checked_ref(src) })
        else {
            return;
        };
        let _ = self
            .recorder
            .lock()
            .resolve_subresource(ResolveSubresourceDesc {
                dst: dst_obj.inner.id,
                dst_subresource,
                src: src_obj.inner.id,
                src_subresource,
                dxgi_format,
            });
    }

    /// Records `DiscardResource` (slot 55).
    pub(crate) fn record_discard_resource(
        &self,
        resource: *mut ResourceXObject,
        region: *const D3d12DiscardRegion,
    ) {
        // SAFETY: Validated for non-null and alignment.
        let Some(res_obj) = (unsafe { checked_ref(resource) }) else {
            return;
        };
        let res_id = res_obj.inner.id;
        let mut rects_buf = Vec::new();
        // SAFETY: Validated for non-null and alignment.
        let region_input = unsafe { checked_ref(region) }.map(|r| {
            // SAFETY: Validated for non-null (when count > 0), alignment, and bounds.
            if let Some(slice) = unsafe { checked_slice(r.p_rects, r.num_rects as usize) } {
                rects_buf.extend(slice.iter().map(convert_rect));
            }
            DiscardRegionInput {
                first_subresource: r.first_subresource,
                num_subresources: r.num_subresources,
                rects: &rects_buf,
            }
        });
        let _ = self.recorder.lock().discard_resource(res_id, region_input);
    }

    /// Records legacy `ResourceBarrier` (dropping console-only state bits).
    pub(crate) fn record_legacy_barriers(
        &self,
        count: u32,
        p_barriers: *const D3d12ResourceBarrier,
    ) {
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(raw) = (unsafe { checked_slice(p_barriers, count as usize) }) else {
            return;
        };
        if raw.is_empty() {
            return;
        }
        let mut out = Vec::with_capacity(raw.len());
        const STANDARD_STATE_MASK: u32 = 0x03FF_FFFF;
        for b in raw {
            match b.barrier_type {
                0 => {
                    // SAFETY: `barrier_type == 0` selects `transition`.
                    let t = unsafe { b.inner.transition };
                    // SAFETY: Validated for non-null and alignment.
                    let Some(res_obj) = (unsafe { checked_ref(t.p_resource.cast::<ResourceXObject>()) })
                    else {
                        continue;
                    };
                    out.push(ResourceBarrier::Transition {
                        resource: res_obj.inner.id,
                        subresource: t.subresource,
                        before: ResourceStates(t.state_before & STANDARD_STATE_MASK),
                        after: ResourceStates(t.state_after & STANDARD_STATE_MASK),
                    });
                }
                1 => {
                    // SAFETY: `barrier_type == 1` selects `aliasing`.
                    let a = unsafe { b.inner.aliasing };
                    // SAFETY: Validated for non-null and alignment.
                    let before = unsafe { checked_ref(a.p_resource_before.cast::<ResourceXObject>()) }
                        .map(|r| r.inner.id);
                    // SAFETY: Validated for non-null and alignment.
                    let after = unsafe { checked_ref(a.p_resource_after.cast::<ResourceXObject>()) }
                        .map(|r| r.inner.id);
                    out.push(ResourceBarrier::Aliasing { before, after });
                }
                2 => {
                    // SAFETY: `barrier_type == 2` selects `uav`.
                    let u = unsafe { b.inner.uav };
                    // SAFETY: Validated for non-null and alignment.
                    let resource = unsafe { checked_ref(u.p_resource.cast::<ResourceXObject>()) }
                        .map(|r| r.inner.id);
                    out.push(ResourceBarrier::Uav { resource });
                }
                _ => {}
            }
        }
        if !out.is_empty() {
            let _ = self.recorder.lock().resource_barriers(&out);
        }
    }

    /// Records enhanced `Barrier` groups (console list slot 146).
    pub(crate) fn record_enhanced_barriers(
        &self,
        num_groups: u32,
        p_groups: *const D3d12BarrierGroup,
    ) {
        // SAFETY: Validated for non-null, alignment, and bounds.
        let Some(groups) = (unsafe { checked_slice(p_groups, num_groups as usize) }) else {
            return;
        };
        if groups.is_empty() {
            return;
        }
        let mut out = Vec::new();
        for g in groups {
            if g.num_barriers == 0 {
                continue;
            }
            match g.barrier_type {
                0 => {
                    // SAFETY: `barrier_type == 0` selects global barriers; validated via `checked_slice`.
                    let Some(slice) = (unsafe {
                        checked_slice(
                            g.p_barriers.cast::<D3d12GlobalBarrier>(),
                            g.num_barriers as usize,
                        )
                    }) else {
                        continue;
                    };
                    for b in slice {
                        out.push(ResourceBarrier::EnhancedGlobal {
                            sync_before: BarrierSync(b.sync_before),
                            sync_after: BarrierSync(b.sync_after),
                            access_before: BarrierAccess(b.access_before),
                            access_after: BarrierAccess(b.access_after),
                        });
                    }
                }
                1 => {
                    // SAFETY: `barrier_type == 1` selects texture barriers; validated via `checked_slice`.
                    let Some(slice) = (unsafe {
                        checked_slice(
                            g.p_barriers.cast::<D3d12TextureBarrier>(),
                            g.num_barriers as usize,
                        )
                    }) else {
                        continue;
                    };
                    for b in slice {
                        // SAFETY: Validated for non-null and alignment.
                        let res_id =
                            unsafe { checked_ref(b.p_resource.cast::<ResourceXObject>()) }
                                .map_or(ResourceId(0), |r| r.inner.id);
                        out.push(ResourceBarrier::EnhancedTexture {
                            resource: res_id,
                            first_mip: b.subresources.index_or_first_mip_level,
                            mip_count: b.subresources.num_mip_levels,
                            first_array_slice: b.subresources.first_array_slice,
                            array_size: b.subresources.num_array_slices,
                            sync_before: BarrierSync(b.sync_before),
                            sync_after: BarrierSync(b.sync_after),
                            access_before: BarrierAccess(b.access_before),
                            access_after: BarrierAccess(b.access_after),
                            layout_before: decode_barrier_layout(b.layout_before),
                            layout_after: decode_barrier_layout(b.layout_after),
                        });
                    }
                }
                2 => {
                    // SAFETY: `barrier_type == 2` selects buffer barriers; validated via `checked_slice`.
                    let Some(slice) = (unsafe {
                        checked_slice(
                            g.p_barriers.cast::<D3d12BufferBarrier>(),
                            g.num_barriers as usize,
                        )
                    }) else {
                        continue;
                    };
                    for b in slice {
                        // SAFETY: Validated for non-null and alignment.
                        let res_id =
                            unsafe { checked_ref(b.p_resource.cast::<ResourceXObject>()) }
                                .map_or(ResourceId(0), |r| r.inner.id);
                        out.push(ResourceBarrier::EnhancedBuffer {
                            resource: res_id,
                            offset: b.offset,
                            size: b.size,
                            sync_before: BarrierSync(b.sync_before),
                            sync_after: BarrierSync(b.sync_after),
                            access_before: BarrierAccess(b.access_before),
                            access_after: BarrierAccess(b.access_after),
                        });
                    }
                }
                _ => {}
            }
        }
        if !out.is_empty() {
            let _ = self.recorder.lock().resource_barriers(&out);
        }
    }
}

fn decode_copy_location(loc: &D3d12TextureCopyLocation) -> Option<TextureCopyLocation> {
    // SAFETY: Validated for non-null and alignment.
    let res_obj = unsafe { checked_ref(loc.p_resource.cast::<ResourceXObject>()) }?;
    let res = &res_obj.inner;
    match loc.copy_type {
        0 => {
            // SAFETY: `copy_type == 0` selects `subresource_index`.
            let subresource_index = unsafe { loc.location.subresource_index };
            let shape = res.texture_shape.unwrap_or_else(|| {
                TextureShape::flat_2d(
                    res.desc.format,
                    res.desc.width.max(1),
                    res.desc.height.max(1),
                    u32::from(res.desc.mip_levels).max(1),
                )
            });
            Some(TextureCopyLocation::Subresource {
                resource: res.id,
                subresource_index,
                shape,
            })
        }
        1 => {
            // SAFETY: `copy_type == 1` selects `placed_footprint`.
            let fp = unsafe { loc.location.placed_footprint };
            Some(TextureCopyLocation::PlacedFootprint {
                resource: res.id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(res.gpu_va.0.saturating_add(fp.offset)),
                    dxgi_format: fp.footprint.format,
                    width: fp.footprint.width,
                    height: fp.footprint.height,
                    depth: fp.footprint.depth,
                    row_pitch: fp.footprint.row_pitch,
                },
            })
        }
        _ => None,
    }
}

const fn decode_barrier_layout(raw: u32) -> BarrierLayout {
    match raw {
        0 => BarrierLayout::Common,
        1 => BarrierLayout::GenericRead,
        2 => BarrierLayout::RenderTarget,
        3 => BarrierLayout::UnorderedAccess,
        4 => BarrierLayout::DepthStencilWrite,
        5 => BarrierLayout::DepthStencilRead,
        6 => BarrierLayout::ShaderResource,
        7 => BarrierLayout::CopySource,
        8 => BarrierLayout::CopyDest,
        9 => BarrierLayout::Present,
        _ => BarrierLayout::Undefined,
    }
}

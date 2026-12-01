//! Buffer copies (`CopyMemory`, `CopyBufferRegion`), texture copies (`CopyTextureRegion` with
//! Round 9 `LEONIDA_COPY_CLIP`), `CopyResource`, `ResolveSubresource`, and `DiscardResource`.

mod texture;

pub use texture::{
    ENV_COPY_CLIP, build_image_copy_region, copy_clip_enabled, record_copy_texture_region,
};

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{DiscardResourceDesc, GpuVa, ResolveSubresourceDesc, ResourceId};

use crate::error::ReplayError;
use crate::gpu_alloc::ScratchBatch;
use crate::resources::{LayoutAccess, ReplayImageBinding, ReplayResourceTable};
use crate::scratch::EmitScratch;

/// Records `CopyMemory` (overlap-safe BDA buffer copy) or `CopyBufferRegion` strictly outside
/// dynamic rendering.
///
/// When `overlap_safe` is `true` and `(src_buf == dst_buf)` with overlapping ranges, bounces the
/// copy through `scratch_batch` with a `sync2` `COPY -> COPY` barrier so Vulkan's non-overlapping
/// `vkCmdCopyBuffer` VUID (`VUID-vkCmdCopyBuffer-pRegions-00117`) is never violated.
///
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance.
#[allow(clippy::too_many_arguments)]
pub unsafe fn record_copy_buffer(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    resources: &ReplayResourceTable,
    scratch_batch: &mut ScratchBatch,
    dst_va: GpuVa,
    src_va: GpuVa,
    size_bytes: u64,
    overlap_safe: bool,
) -> Result<(), ReplayError> {
    if size_bytes == 0 || (dst_va == src_va) {
        return Ok(());
    }
    let (src_buf, src_off, _, src_avail) = resources
        .resolve_va_bounded(src_va, size_bytes)
        .ok_or(ReplayError::UnresolvableVa(src_va))?;
    let (dst_buf, dst_off, _, dst_avail) = resources
        .resolve_va_bounded(dst_va, size_bytes)
        .ok_or(ReplayError::UnresolvableVa(dst_va))?;
    let copy_len = size_bytes.min(src_avail).min(dst_avail);
    if copy_len == 0 {
        return Ok(());
    }

    let raw = device.raw();
    let overlaps = src_buf == dst_buf
        && src_off < dst_off.saturating_add(copy_len)
        && dst_off < src_off.saturating_add(copy_len);

    if overlaps {
        // Always bounce overlapping copies through `scratch_batch` so
        // `VUID-vkCmdCopyBuffer-pRegions-00117` is never violated and copies are never dropped.
        let _ = overlap_safe;
        let bounce = scratch_batch.alloc(copy_len, 16)?;
        let r1 = [vk::BufferCopy::default()
            .src_offset(src_off)
            .dst_offset(bounce.offset)
            .size(copy_len)];
        let mid = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let mid_dep = vk::DependencyInfo::default().memory_barriers(&mid);
        let r2 = [vk::BufferCopy::default()
            .src_offset(bounce.offset)
            .dst_offset(dst_off)
            .size(copy_len)];
        // SAFETY: `bounce` is disjoint from `src_buf`/`dst_buf`; `cmd` is outside dynamic rendering.
        unsafe {
            raw.cmd_copy_buffer(cmd, src_buf, bounce.buffer, &r1);
            raw.cmd_pipeline_barrier2(cmd, &mid_dep);
            raw.cmd_copy_buffer(cmd, bounce.buffer, dst_buf, &r2);
        }
    } else {
        let region = [vk::BufferCopy::default()
            .src_offset(src_off)
            .dst_offset(dst_off)
            .size(copy_len)];
        // SAFETY: Ranges are non-overlapping and in-bounds; `cmd` is outside dynamic rendering.
        unsafe { raw.cmd_copy_buffer(cmd, src_buf, dst_buf, &region) };
    }
    Ok(())
}


/// Records `CopyResource` (full buffer or full multi-mip image copy) outside dynamic rendering.
///
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance.
#[allow(clippy::too_many_arguments)]
pub unsafe fn record_copy_resource(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    resources: &ReplayResourceTable,
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    scratch_batch: &mut ScratchBatch,
    dst: ResourceId,
    src: ResourceId,
) -> Result<(), ReplayError> {
    if dst == src {
        return Ok(());
    }
    let raw = device.raw();
    if let (Some(dst_buf), Some(src_buf)) = (resources.buffer(dst), resources.buffer(src)) {
        let len = dst_buf.size.min(src_buf.size);
        if len > 0 {
            let overlaps = src_buf.buffer == dst_buf.buffer
                && src_buf.offset < dst_buf.offset.saturating_add(len)
                && dst_buf.offset < src_buf.offset.saturating_add(len);
            if overlaps {
                let bounce = scratch_batch.alloc(len, 16)?;
                let r1 = [vk::BufferCopy::default()
                    .src_offset(src_buf.offset)
                    .dst_offset(bounce.offset)
                    .size(len)];
                let mid = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                let mid_dep = vk::DependencyInfo::default().memory_barriers(&mid);
                let r2 = [vk::BufferCopy::default()
                    .src_offset(bounce.offset)
                    .dst_offset(dst_buf.offset)
                    .size(len)];
                // SAFETY: `bounce` is disjoint from `src_buf`/`dst_buf`; `cmd` is outside dynamic rendering.
                unsafe {
                    raw.cmd_copy_buffer(cmd, src_buf.buffer, bounce.buffer, &r1);
                    raw.cmd_pipeline_barrier2(cmd, &mid_dep);
                    raw.cmd_copy_buffer(cmd, bounce.buffer, dst_buf.buffer, &r2);
                }
            } else {
                let region = [vk::BufferCopy::default()
                    .src_offset(src_buf.offset)
                    .dst_offset(dst_buf.offset)
                    .size(len)];
                // SAFETY: Non-overlapping buffers/ranges with in-bounds offsets and length.
                unsafe { raw.cmd_copy_buffer(cmd, src_buf.buffer, dst_buf.buffer, &region) };
            }
        }
        return Ok(());
    }
    if let (Some(dst_img), Some(src_img)) = (resources.image(dst), resources.image(src)) {
        let mips = dst_img.mip_levels.min(src_img.mip_levels).max(1);
        let layers = dst_img.array_layers.min(src_img.array_layers).max(1);
        let src_shape = image_binding_shape(src_img);
        let dst_shape = image_binding_shape(dst_img);
        let src_layout = if src_img.simultaneous_access {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let dst_layout = if dst_img.simultaneous_access {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        for layer in 0..layers {
            for mip in 0..mips {
                let src_sub = layer * src_img.mip_levels.max(1) + mip;
                let dst_sub = layer * dst_img.mip_levels.max(1) + mip;
                // Use `build_image_copy_region` so block-compressed <-> uncompressed copies
                // strictly honor `VUID-VkImageCopy-srcImage-01727` (source texel extents).
                let Some(region) = build_image_copy_region(
                    dst_img, dst_shape, dst_sub, [0, 0, 0], src_img, src_shape, src_sub, None, true,
                )?
                else {
                    continue;
                };
                // SAFETY: `cmd` is outside dynamic rendering.
                unsafe {
                    transition_copy_pair(
                        raw,
                        cmd,
                        layouts,
                        scratch,
                        Some((src, src_img, mip, layer, src_layout, false)),
                        Some((dst, dst_img, mip, layer, dst_layout, true)),
                    );
                    raw.cmd_copy_image(
                        cmd,
                        src_img.image,
                        src_layout,
                        dst_img.image,
                        dst_layout,
                        &[region],
                    );
                }
            }
        }
        return Ok(());
    }
    Err(ReplayError::MissingResource(dst))
}

fn image_binding_shape(img: ReplayImageBinding) -> vk_cmd_ir::TextureShape {
    vk_cmd_ir::TextureShape {
        dxgi_format: img.dxgi_format,
        width: u64::from(img.extent.width.max(1)),
        height: img.extent.height.max(1),
        depth_or_array: if img.is_volume {
            img.extent.depth.max(1)
        } else {
            img.array_layers.max(1)
        },
        mip_levels: img.mip_levels.max(1),
        is_volume: img.is_volume,
    }
}

/// Records `ResolveSubresource` (console slot 19) strictly outside dynamic rendering.
///
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance.
pub unsafe fn record_resolve_subresource(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    resources: &ReplayResourceTable,
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    desc: &ResolveSubresourceDesc,
) -> Result<(), ReplayError> {
    let src_img = resources
        .image(desc.src)
        .ok_or(ReplayError::MissingResource(desc.src))?;
    let dst_img = resources
        .image(desc.dst)
        .ok_or(ReplayError::MissingResource(desc.dst))?;
    if src_img.samples == vk::SampleCountFlags::TYPE_1 {
        return Err(ReplayError::InvalidArgument(
            "ResolveSubresource source must be multisampled (samples > 1)".into(),
        ));
    }
    if dst_img.samples != vk::SampleCountFlags::TYPE_1 {
        return Err(ReplayError::InvalidArgument(
            "ResolveSubresource destination must be single-sampled (samples == 1)".into(),
        ));
    }
    let (src_mip, src_layer) = src_img.decompose_subresource(desc.src_subresource);
    let (dst_mip, dst_layer) = dst_img.decompose_subresource(desc.dst_subresource);
    let src_ext = src_img.mip_extent(src_mip);
    let dst_ext = dst_img.mip_extent(dst_mip);
    let extent = vk::Extent3D {
        width: src_ext.width.min(dst_ext.width),
        height: src_ext.height.min(dst_ext.height),
        depth: src_ext.depth.min(dst_ext.depth),
    };
    let src_layout = if src_img.simultaneous_access {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::TRANSFER_SRC_OPTIMAL
    };
    let dst_layout = if dst_img.simultaneous_access {
        vk::ImageLayout::GENERAL
    } else {
        vk::ImageLayout::TRANSFER_DST_OPTIMAL
    };
    let region = vk::ImageResolve::default()
        .src_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(src_img.aspects)
                .mip_level(src_mip)
                .base_array_layer(src_layer)
                .layer_count(1),
        )
        .dst_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(dst_img.aspects)
                .mip_level(dst_mip)
                .base_array_layer(dst_layer)
                .layer_count(1),
        )
        .extent(extent);

    let raw = device.raw();
    // SAFETY: `cmd` is outside dynamic rendering, `src` is MSAA and `dst` is 1x.
    unsafe {
        transition_copy_pair(
            raw,
            cmd,
            layouts,
            scratch,
            Some((desc.src, src_img, src_mip, src_layer, src_layout, false)),
            Some((desc.dst, dst_img, dst_mip, dst_layer, dst_layout, true)),
        );
        raw.cmd_resolve_image(
            cmd,
            src_img.image,
            src_layout,
            dst_img.image,
            dst_layout,
            &[region],
        );
    }
    Ok(())
}

/// Applies `DiscardResource` by resetting discarded subresource layouts to `UNDEFINED` in
/// `layouts` when no partial sub-rects are specified.
pub fn record_discard_resource(
    resources: &ReplayResourceTable,
    layouts: &mut LayoutAccess<'_>,
    desc: &DiscardResourceDesc,
) {
    let Some(img) = resources.image(desc.resource) else {
        return;
    };
    match desc.region {
        None => {
            layouts.mark_discarded(
                desc.resource,
                0,
                img.mip_levels.max(1),
                0,
                img.array_layers.max(1),
                img.aspects,
            );
        }
        Some(region) => {
            // Partial sub-rect discard preserves untouched pixels, so only whole-subresource
            // discards (empty `rects`) may transition the tracked layout to `UNDEFINED`.
            if !region.rects.is_empty() {
                return;
            }
            for i in 0..region.num_subresources {
                let sub = region.first_subresource.saturating_add(i);
                let (mip, layer) = img.decompose_subresource(sub);
                if mip < img.mip_levels.max(1) && layer < img.array_layers.max(1) {
                    layouts.mark_discarded(
                        desc.resource,
                        mip,
                        1,
                        layer,
                        1,
                        img.aspects,
                    );
                }
            }
        }
    }
}


#[allow(clippy::type_complexity)]
pub(crate) unsafe fn transition_copy_pair(
    raw: &ash::Device,
    cmd: vk::CommandBuffer,
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    src: Option<(ResourceId, ReplayImageBinding, u32, u32, vk::ImageLayout, bool)>,
    dst: Option<(ResourceId, ReplayImageBinding, u32, u32, vk::ImageLayout, bool)>,
) {
    scratch.clear_barriers();
    let separate_ds = layouts.separate_depth_stencil();
    for item in [src, dst].into_iter().flatten() {
        let (id, img, mip, layer, new_layout, is_dst) = item;
        let dst_access = if is_dst {
            vk::AccessFlags2::TRANSFER_WRITE
        } else {
            vk::AccessFlags2::TRANSFER_READ
        };
        let split_planes = separate_ds
            && img
                .aspects
                .contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
            && !layouts.depth_stencil_planes_match(id, mip, layer);

        if split_planes {
            for aspect in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
                let old_layout = layouts.get(id, mip, layer, aspect);
                scratch.image_barriers.push(
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                        .dst_access_mask(dst_access)
                        .old_layout(old_layout)
                        .new_layout(new_layout)
                        .image(img.image)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect)
                                .base_mip_level(mip)
                                .level_count(1)
                                .base_array_layer(layer)
                                .layer_count(1),
                        ),
                );
                layouts.set(id, mip, layer, aspect, new_layout);
            }
            continue;
        }

        let old_layout = layouts.get(id, mip, layer, img.aspects);
        if old_layout != new_layout {
            scratch.image_barriers.push(
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(dst_access)
                    .old_layout(old_layout)
                    .new_layout(new_layout)
                    .image(img.image)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(img.aspects)
                            .base_mip_level(mip)
                            .level_count(1)
                            .base_array_layer(layer)
                            .layer_count(1),
                    ),
            );
            layouts.set(id, mip, layer, img.aspects, new_layout);
        } else {
            // Even when layout already matches, ensure prior writes are visible to transfer.
            scratch.memory_barriers.push(
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                    .dst_access_mask(dst_access),
            );
        }
    }
    if !scratch.image_barriers.is_empty() || !scratch.memory_barriers.is_empty() {
        let dep = vk::DependencyInfo::default()
            .memory_barriers(&scratch.memory_barriers)
            .image_memory_barriers(&scratch.image_barriers);
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe { raw.cmd_pipeline_barrier2(cmd, &dep) };
    }
}


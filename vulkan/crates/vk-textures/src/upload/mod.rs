//! GPU linear & tiled texture upload engine, optional `VK_EXT_host_image_copy` fast path
//! (`<= 64 KiB`), readback, and bit-preserving `D16`/`R16` shadow transfers (plan §3.4).

mod resources;

pub use resources::{GpuTexture, GpuTextureCreateInfo, StagingBuffer};

use std::ffi::c_void;
use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_scheduler::SchedulerHandle;

use crate::error::{TextureError, VkResultCtx};
use crate::format::vk_format_element;
use crate::layout::SurfaceLayout;
use crate::shadow::{
    D16R16BitPreservingCopy, D16R16ShadowTracker, ShadowSyncDirection, post_transfer_sync,
    pre_transfer_dst_sync, pre_transfer_src_sync, record_d16_r16_bit_preserving_sync,
};

use resources::OneShotCmd;

/// Maximum linear mip byte size eligible for the `VK_EXT_host_image_copy` fast path (64 KiB).
pub const MAX_HOST_IMAGE_COPY_BYTES: usize = 65_536;

/// Outcome describing which path [`upload_linear_mip`] used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadPath {
    /// Direct host-to-image upload via `VK_EXT_host_image_copy` (`<= 64 KiB`, zero command buffer).
    HostImageCopy,
    /// Staging buffer -> `vkCmdCopyBufferToImage` via `vk-scheduler` + `sync2` barriers.
    StagedQueueCopy,
}

/// Computes the exact tightly-packed byte count required for a single-plane subresource of
/// `(format, extent)` (`VUID-vkCmdCopyBufferToImage-pRegions-00171` & host-copy bounds).
pub fn required_linear_subresource_bytes(
    format: vk::Format,
    extent: vk::Extent3D,
) -> Result<usize, TextureError> {
    let (element_bytes, block_dim) = vk_format_element(format)
        .ok_or(TextureError::UnsupportedFormat(format.as_raw() as u32))?;
    let bw = u64::from(extent.width.div_ceil(block_dim));
    let bh = u64::from(extent.height.div_ceil(block_dim));
    let bd = u64::from(extent.depth);
    let bytes = bw
        .checked_mul(bh)
        .and_then(|v| v.checked_mul(bd))
        .and_then(|v| v.checked_mul(u64::from(element_bytes)))
        .ok_or_else(|| TextureError::InvalidLayout("subresource byte size overflow".into()))?;
    usize::try_from(bytes)
        .map_err(|_| TextureError::InvalidLayout("subresource byte size exceeds usize".into()))
}

fn validate_single_aspect_non_msaa(texture: &GpuTexture) -> Result<vk::ImageAspectFlags, TextureError> {
    if texture.samples() != vk::SampleCountFlags::TYPE_1 {
        return Err(TextureError::InvalidSubresource(format!(
            "buffer-image copy requires sample count 1 (got {:?})",
            texture.samples()
        )));
    }
    let aspect = texture.aspect_mask();
    if aspect.as_raw().count_ones() != 1 {
        return Err(TextureError::InvalidSubresource(format!(
            "buffer-image copy requires exactly one aspect bit (got {aspect:?}, VUID-00212)"
        )));
    }
    Ok(aspect)
}

/// Uploads tightly-packed linear texel/block bytes for `(mip, array_layer)` into `texture`,
/// transitioning the subresource into `target_layout`.
///
/// Validates `linear_data.len() >= required_linear_subresource_bytes(format, extent)`,
/// single-aspect mask, and `samples == TYPE_1`. Uses `VK_EXT_host_image_copy` for small
/// (`<= 64 KiB`) linear mips when both `old_layout` and `target_layout` are supported.
pub fn upload_linear_mip(
    device: &Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
    texture: &mut GpuTexture,
    mip: u32,
    array_layer: u32,
    linear_data: &[u8],
    target_layout: vk::ImageLayout,
) -> Result<UploadPath, TextureError> {
    let aspect = validate_single_aspect_non_msaa(texture)?;
    let old_layout = texture.subresource_layout(mip, array_layer)?;
    let extent = texture.mip_extent(mip);
    let required = required_linear_subresource_bytes(texture.format(), extent)?;
    if linear_data.len() < required {
        return Err(TextureError::BufferTooSmall {
            required,
            actual: linear_data.len(),
        });
    }

    // Fast path: `VK_EXT_host_image_copy` for small <= 64 KiB linear mips.
    if required <= MAX_HOST_IMAGE_COPY_BYTES
        && texture.supports_host_image_copy(old_layout, target_layout)
        && let Some(hic) = device.extensions().host_image_copy.as_ref()
    {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspect)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(array_layer)
            .layer_count(1);
        if old_layout != target_layout {
            let transition = [vk::HostImageLayoutTransitionInfoEXT::default()
                .image(texture.raw())
                .old_layout(old_layout)
                .new_layout(target_layout)
                .subresource_range(range)];
            // SAFETY: `texture` has `HOST_TRANSFER_EXT` usage and `target_layout` was verified
            // in `copy_dst_layouts`.
            unsafe {
                hic.transition_image_layout(&transition)
                    .vk_ctx("vkTransitionImageLayoutEXT")?;
            }
        }
        let region = [vk::MemoryToImageCopyEXT::default()
            .host_pointer(linear_data.as_ptr().cast::<c_void>())
            .memory_row_length(0)
            .memory_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(mip)
                    .base_array_layer(array_layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D::default())
            .image_extent(extent)];
        let copy_info = vk::CopyMemoryToImageInfoEXT::default()
            .dst_image(texture.raw())
            .dst_image_layout(target_layout)
            .regions(&region);
        // SAFETY: `linear_data` covers `extent` tightly packed and `texture` is in `target_layout`.
        unsafe {
            hic.copy_memory_to_image(&copy_info)
                .vk_ctx("vkCopyMemoryToImageEXT")?;
        }
        texture.set_subresource_layout(mip, array_layer, target_layout)?;
        return Ok(UploadPath::HostImageCopy);
    }

    // Standard GPU path: StagingBuffer -> sync2 -> vkCmdCopyBufferToImage -> sync2.
    let mut staging = StagingBuffer::new(
        Arc::clone(device),
        linear_data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
    )?;
    staging.write_bytes(linear_data)?;

    let shot = OneShotCmd::begin(Arc::clone(device))?;
    let raw = device.raw();
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(mip)
        .level_count(1)
        .base_array_layer(array_layer)
        .layer_count(1);

    let (src_stage, src_access) = pre_transfer_dst_sync(old_layout);
    let to_dst = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(old_layout)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(texture.raw())
        .subresource_range(range)];
    let dep1 = vk::DependencyInfo::default().image_memory_barriers(&to_dst);
    // SAFETY: `shot.cmd` is recording and `texture` is live.
    unsafe {
        raw.cmd_pipeline_barrier2(shot.cmd, &dep1);
    }

    let copy_region = [vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .base_array_layer(array_layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(extent)];
    // SAFETY: `staging` holds `linear_data` and `texture` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        raw.cmd_copy_buffer_to_image(
            shot.cmd,
            staging.raw(),
            texture.raw(),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &copy_region,
        );
    }

    let (post_stage, post_access) = post_transfer_sync(target_layout);
    let to_target = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(post_stage)
        .dst_access_mask(post_access)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(target_layout)
        .image(texture.raw())
        .subresource_range(range)];
    let dep2 = vk::DependencyInfo::default().image_memory_barriers(&to_target);
    // SAFETY: `shot.cmd` is recording and `texture` is live.
    unsafe {
        raw.cmd_pipeline_barrier2(shot.cmd, &dep2);
    }

    shot.finish_and_submit(scheduler)?;
    drop(staging);
    texture.set_subresource_layout(mip, array_layer, target_layout)?;
    Ok(UploadPath::StagedQueueCopy)
}

/// Detiles one `(mip, array_layer)` subresource from XG-tiled bytes (`Linear`, `Sw256B*`,
/// `Sw4KbS`, `Sw4KbD`, `Sw64KbS`, `Sw64KbD`) bit-exact against [`SurfaceLayout::element_offset`]
/// and uploads it to `texture`.
///
/// Returns [`TextureError::UnsupportedSwizzle`] for XOR modes.
#[allow(clippy::too_many_arguments)]
pub fn upload_tiled_mip(
    device: &Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
    layout: &SurfaceLayout,
    tiled_surface: &[u8],
    texture: &mut GpuTexture,
    mip: u32,
    array_layer: u32,
    target_layout: vk::ImageLayout,
) -> Result<UploadPath, TextureError> {
    let m = layout
        .mips
        .get(mip as usize)
        .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
    let mut linear = vec![0u8; m.linear_total_bytes(layout.desc.element_bytes)];
    layout.detile_subresource(tiled_surface, mip, array_layer, &mut linear)?;
    upload_linear_mip(device, scheduler, texture, mip, array_layer, &linear, target_layout)
}

/// Reads back `byte_len` tightly-packed texel/block bytes of `(mip, array_layer)` from
/// `texture` via `vkCmdCopyImageToBuffer` + `sync2` barriers, restoring its prior layout.
pub fn readback_mip(
    device: &Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
    texture: &mut GpuTexture,
    mip: u32,
    array_layer: u32,
    byte_len: usize,
) -> Result<Vec<u8>, TextureError> {
    let aspect = validate_single_aspect_non_msaa(texture)?;
    let old_layout = texture.subresource_layout(mip, array_layer)?;
    let restore_layout = if old_layout == vk::ImageLayout::UNDEFINED {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else {
        old_layout
    };
    let extent = texture.mip_extent(mip);
    let required = required_linear_subresource_bytes(texture.format(), extent)?;
    if byte_len < required {
        return Err(TextureError::BufferTooSmall {
            required,
            actual: byte_len,
        });
    }

    let staging = StagingBuffer::new(
        Arc::clone(device),
        byte_len as u64,
        vk::BufferUsageFlags::TRANSFER_DST,
    )?;
    let shot = OneShotCmd::begin(Arc::clone(device))?;
    let raw = device.raw();
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(mip)
        .level_count(1)
        .base_array_layer(array_layer)
        .layer_count(1);

    let (src_stage, src_access) = pre_transfer_src_sync(old_layout);
    let to_src = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .old_layout(old_layout)
        .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .image(texture.raw())
        .subresource_range(range)];
    let dep1 = vk::DependencyInfo::default().image_memory_barriers(&to_src);
    // SAFETY: `shot.cmd` is recording and `texture` is live.
    unsafe {
        raw.cmd_pipeline_barrier2(shot.cmd, &dep1);
    }

    let copy_region = [vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .base_array_layer(array_layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(extent)];
    // SAFETY: `staging` has `byte_len` capacity and `texture` is in `TRANSFER_SRC_OPTIMAL`.
    unsafe {
        raw.cmd_copy_image_to_buffer(
            shot.cmd,
            texture.raw(),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            staging.raw(),
            &copy_region,
        );
    }

    let (post_stage, post_access) = post_transfer_sync(restore_layout);
    let restore = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
        .dst_stage_mask(post_stage)
        .dst_access_mask(post_access)
        .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
        .new_layout(restore_layout)
        .image(texture.raw())
        .subresource_range(range)];
    let buf_host = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)
        .buffer(staging.raw())
        .offset(0)
        .size(byte_len as u64)];
    let dep2 = vk::DependencyInfo::default()
        .image_memory_barriers(&restore)
        .buffer_memory_barriers(&buf_host);
    // SAFETY: `shot.cmd` is recording and handles are live.
    unsafe {
        raw.cmd_pipeline_barrier2(shot.cmd, &dep2);
    }

    shot.finish_and_submit(scheduler)?;
    texture.set_subresource_layout(mip, array_layer, restore_layout)?;
    staging.read_bytes(byte_len)
}

/// Executes a bit-preserving single-sample `D16_UNORM` <-> `R16_UNORM`/`R16_UINT` shadow copy
/// on `(mip, layer)` via `vk-scheduler` and updates `tracker` to `BothSynced` for that subresource.
#[allow(clippy::too_many_arguments)]
pub fn sync_d16_r16_subresource(
    device: &Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
    depth_tex: &mut GpuTexture,
    color_tex: &mut GpuTexture,
    tracker: &mut D16R16ShadowTracker,
    mip: u32,
    layer: u32,
    direction: ShadowSyncDirection,
    depth_final_layout: vk::ImageLayout,
    color_final_layout: vk::ImageLayout,
) -> Result<(), TextureError> {
    // Validate subresource bounds BEFORE computing mip extents!
    let depth_old = depth_tex.subresource_layout(mip, layer)?;
    let color_old = color_tex.subresource_layout(mip, layer)?;
    if depth_tex.format() != vk::Format::D16_UNORM {
        return Err(TextureError::ShadowMismatch(format!(
            "depth_tex must be VK_FORMAT_D16_UNORM (got {:?})",
            depth_tex.format()
        )));
    }
    if !matches!(color_tex.format(), vk::Format::R16_UNORM | vk::Format::R16_UINT) {
        return Err(TextureError::ShadowMismatch(format!(
            "color_tex must be R16_UNORM or R16_UINT (got {:?})",
            color_tex.format()
        )));
    }
    if depth_tex.samples() != vk::SampleCountFlags::TYPE_1
        || color_tex.samples() != vk::SampleCountFlags::TYPE_1
        || depth_tex.samples() != color_tex.samples()
    {
        return Err(TextureError::ShadowMismatch(format!(
            "bit-preserving D16/R16 sync requires matching sample count 1 (depth={:?}, color={:?})",
            depth_tex.samples(),
            color_tex.samples()
        )));
    }
    let extent = depth_tex.mip_extent(mip);
    if extent != color_tex.mip_extent(mip) {
        return Err(TextureError::ShadowMismatch(format!(
            "D16/R16 mip {mip} extent mismatch: depth={extent:?} vs color={:?}",
            color_tex.mip_extent(mip)
        )));
    }
    let byte_len = u64::from(extent.width) * u64::from(extent.height) * 2;
    let staging = StagingBuffer::new(
        Arc::clone(device),
        byte_len,
        vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
    )?;

    let copy_desc = match direction {
        ShadowSyncDirection::DepthToColor => D16R16BitPreservingCopy {
            src_image: depth_tex.raw(),
            src_old_layout: depth_old,
            src_final_layout: depth_final_layout,
            dst_image: color_tex.raw(),
            dst_old_layout: color_old,
            dst_final_layout: color_final_layout,
            staging_buffer: staging.raw(),
            staging_offset: 0,
            mip_extent: extent,
            mip_level: mip,
            array_layer: layer,
            direction,
            sample_count: depth_tex.samples().as_raw(),
        },
        ShadowSyncDirection::ColorToDepth => D16R16BitPreservingCopy {
            src_image: color_tex.raw(),
            src_old_layout: color_old,
            src_final_layout: color_final_layout,
            dst_image: depth_tex.raw(),
            dst_old_layout: depth_old,
            dst_final_layout: depth_final_layout,
            staging_buffer: staging.raw(),
            staging_offset: 0,
            mip_extent: extent,
            mip_level: mip,
            array_layer: layer,
            direction,
            sample_count: depth_tex.samples().as_raw(),
        },
    };

    let shot = OneShotCmd::begin(Arc::clone(device))?;
    // SAFETY: `shot.cmd` is recording and both images + `staging` are live & properly sized.
    unsafe {
        record_d16_r16_bit_preserving_sync(device.raw(), shot.cmd, &copy_desc)?;
    }
    shot.finish_and_submit(scheduler)?;
    drop(staging);

    depth_tex.set_subresource_layout(mip, layer, depth_final_layout)?;
    color_tex.set_subresource_layout(mip, layer, color_final_layout)?;
    tracker.mark_synced(mip, layer)?;
    Ok(())
}

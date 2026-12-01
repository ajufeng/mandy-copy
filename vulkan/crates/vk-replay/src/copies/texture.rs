//! Texture-to-texture and buffer<->texture copies with Round 9 `LEONIDA_COPY_CLIP`
//! (`VUID-VkImageCopy-srcImage-01727`).

use ash::vk;
use vk_backend::VulkanDevice;
use vk_cmd_ir::{
    CopyClipResult, CopyTextureRegionDesc, TextureBox, TextureCopyLocation, TextureShape,
    clip_texture_copy_to_dest, dxgi_format_element,
};

use crate::error::ReplayError;
use crate::resources::{LayoutAccess, ReplayImageBinding, ReplayResourceTable};
use crate::scratch::EmitScratch;

use super::transition_copy_pair;

/// Environment variable opting out of Round 9 `LEONIDA_COPY_CLIP` destination-mip clipping (`=0`).
pub const ENV_COPY_CLIP: &str = "LEONIDA_VK_COPY_CLIP";

/// Returns `true` when `LEONIDA_COPY_CLIP` is enabled (default `true`, disabled only if
/// `LEONIDA_VK_COPY_CLIP=0`).
pub fn copy_clip_enabled() -> bool {
    std::env::var(ENV_COPY_CLIP)
        .ok()
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Computes the exact `VkImageCopy` region for a texture-to-texture copy, applying
/// `LEONIDA_COPY_CLIP` (when `enable_clip == true`) and strictly honoring
/// `VUID-VkImageCopy-srcImage-01727` (extent is expressed in **source image texels**).
///
/// Returns `Ok(None)` when the clipped region is empty and should be dropped cleanly.
#[allow(clippy::too_many_arguments)]
pub fn build_image_copy_region(
    dst_img: ReplayImageBinding,
    dst_shape: TextureShape,
    dst_subresource: u32,
    dst_origin: [u32; 3],
    src_img: ReplayImageBinding,
    src_shape: TextureShape,
    src_subresource: u32,
    src_box: Option<TextureBox>,
    enable_clip: bool,
) -> Result<Option<vk::ImageCopy>, ReplayError> {
    let (dst_mip, dst_layer) = dst_img.decompose_subresource(dst_subresource);
    let (src_mip, src_layer) = src_img.decompose_subresource(src_subresource);

    let src_level = src_shape.level_extents(src_subresource);
    let effective_box = if enable_clip {
        match clip_texture_copy_to_dest(
            dst_shape,
            dst_subresource,
            dst_origin,
            src_shape,
            src_subresource,
            src_box,
        ) {
            CopyClipResult::DroppedEmpty => return Ok(None),
            CopyClipResult::Clipped(clipped) => clipped,
            CopyClipResult::Unchanged => src_box.unwrap_or(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: src_level[0].min(u64::from(u32::MAX)) as u32,
                bottom: src_level[1].min(u64::from(u32::MAX)) as u32,
                back: src_level[2].min(u64::from(u32::MAX)) as u32,
            }),
        }
    } else {
        src_box.unwrap_or(TextureBox {
            left: 0,
            top: 0,
            front: 0,
            right: src_level[0].min(u64::from(u32::MAX)) as u32,
            bottom: src_level[1].min(u64::from(u32::MAX)) as u32,
            back: src_level[2].min(u64::from(u32::MAX)) as u32,
        })
    };

    if effective_box.is_empty() {
        return Ok(None);
    }

    // `effective_box` is already expressed in SOURCE image texel coordinates (clipped in
    // element/block units against destination room and clamped to source mip texel extents by
    // `clip_texture_copy_to_dest`), satisfying `VUID-VkImageCopy-srcImage-01727`:
    // - uncompressed -> BC: `clip_texture_copy_to_dest` yields source texels == clipped block count.
    // - BC -> uncompressed: `clip_texture_copy_to_dest` yields source texels == min(blocks * 4, src_mip_texels).
    // - BC -> BC / uncompressed -> uncompressed: exact source texels.
    let ext = effective_box.extent();
    let src_mip_ext = src_img.mip_extent(src_mip);
    let max_w = src_mip_ext.width.saturating_sub(effective_box.left);
    let max_h = src_mip_ext.height.saturating_sub(effective_box.top);
    let max_d = src_mip_ext.depth.saturating_sub(effective_box.front);
    let w = ext[0].min(max_w);
    let h = ext[1].min(max_h);
    let d = ext[2].min(max_d);
    if w == 0 || h == 0 || d == 0 {
        return Ok(None);
    }

    Ok(Some(
        vk::ImageCopy::default()
            .src_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(src_img.aspects)
                    .mip_level(src_mip)
                    .base_array_layer(src_layer)
                    .layer_count(1),
            )
            .src_offset(vk::Offset3D {
                x: effective_box.left as i32,
                y: effective_box.top as i32,
                z: effective_box.front as i32,
            })
            .dst_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(dst_img.aspects)
                    .mip_level(dst_mip)
                    .base_array_layer(dst_layer)
                    .layer_count(1),
            )
            .dst_offset(vk::Offset3D {
                x: dst_origin[0] as i32,
                y: dst_origin[1] as i32,
                z: dst_origin[2] as i32,
            })
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: d,
            }),
    ))
}


/// Records `CopyTextureRegion` (image-to-image with `LEONIDA_COPY_CLIP`, buffer-to-image, or
/// image-to-buffer) strictly outside dynamic rendering.
///
/// Returns `Ok(true)` if a copy was emitted, or `Ok(false)` if clipped to empty and dropped cleanly.
///
/// # Safety
/// `cmd` must be recording **outside** any dynamic rendering instance.
pub unsafe fn record_copy_texture_region(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    resources: &ReplayResourceTable,
    layouts: &mut LayoutAccess<'_>,
    scratch: &mut EmitScratch,
    desc: &CopyTextureRegionDesc,
    enable_clip: bool,
) -> Result<bool, ReplayError> {
    let raw = device.raw();
    match (desc.dst, desc.src) {
        (
            TextureCopyLocation::Subresource {
                resource: dst_id,
                subresource_index: dst_sub,
                shape: dst_shape,
            },
            TextureCopyLocation::Subresource {
                resource: src_id,
                subresource_index: src_sub,
                shape: src_shape,
            },
        ) => {
            let dst_img = resources
                .image(dst_id)
                .ok_or(ReplayError::MissingResource(dst_id))?;
            let src_img = resources
                .image(src_id)
                .ok_or(ReplayError::MissingResource(src_id))?;
            let Some(region) = build_image_copy_region(
                dst_img,
                dst_shape,
                dst_sub,
                desc.dst_origin,
                src_img,
                src_shape,
                src_sub,
                desc.src_box,
                enable_clip,
            )?
            else {
                return Ok(false);
            };
            let (src_mip, src_layer) = src_img.decompose_subresource(src_sub);
            let (dst_mip, dst_layer) = dst_img.decompose_subresource(dst_sub);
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

            // Transition source and destination to transfer layouts.
            // SAFETY: `cmd` is outside dynamic rendering.
            unsafe {
                transition_copy_pair(
                    raw,
                    cmd,
                    layouts,
                    scratch,
                    Some((src_id, src_img, src_mip, src_layer, src_layout, false)),
                    Some((dst_id, dst_img, dst_mip, dst_layer, dst_layout, true)),
                );
                raw.cmd_copy_image(cmd, src_img.image, src_layout, dst_img.image, dst_layout, &[region]);
            }
            Ok(true)
        }
        (
            TextureCopyLocation::Subresource {
                resource: dst_id,
                subresource_index: dst_sub,
                shape: dst_shape,
            },
            TextureCopyLocation::PlacedFootprint { footprint, .. },
        ) => {
            let dst_img = resources
                .image(dst_id)
                .ok_or(ReplayError::MissingResource(dst_id))?;
            let (src_buf, src_off, _, _) = resources
                .resolve_va_bounded(footprint.buffer_va, 1)
                .ok_or(ReplayError::UnresolvableVa(footprint.buffer_va))?;
            let (dst_mip, dst_layer) = dst_img.decompose_subresource(dst_sub);
            let dst_level = dst_shape.level_extents(dst_sub);
            let src_origin = desc
                .src_box
                .map(|b| [b.left, b.top, b.front])
                .unwrap_or([0, 0, 0]);
            let box_ext = desc
                .src_box
                .map(|b| b.extent())
                .unwrap_or([footprint.width, footprint.height, footprint.depth.max(1)]);
            let (w, h, d) = if enable_clip {
                (
                    box_ext[0]
                        .min(dst_level[0].saturating_sub(u64::from(desc.dst_origin[0])) as u32),
                    box_ext[1]
                        .min(dst_level[1].saturating_sub(u64::from(desc.dst_origin[1])) as u32),
                    box_ext[2]
                        .min(dst_level[2].saturating_sub(u64::from(desc.dst_origin[2])) as u32),
                )
            } else {
                (box_ext[0], box_ext[1], box_ext[2])
            };
            if w == 0 || h == 0 || d == 0 {
                return Ok(false);
            }
            let buf_off = src_off.saturating_add(footprint_origin_byte_offset(
                footprint.dxgi_format,
                footprint.row_pitch,
                footprint.height,
                src_origin,
            ));
            let row_texels = compute_buffer_row_length(footprint.dxgi_format, footprint.row_pitch);
            let img_height = if dst_img.is_volume || d > 1 {
                footprint.height
            } else {
                0
            };
            let dst_layout = if dst_img.simultaneous_access {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            };
            let region = vk::BufferImageCopy::default()
                .buffer_offset(buf_off)
                .buffer_row_length(row_texels)
                .buffer_image_height(img_height)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(dst_img.aspects)
                        .mip_level(dst_mip)
                        .base_array_layer(dst_layer)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D {
                    x: desc.dst_origin[0] as i32,
                    y: desc.dst_origin[1] as i32,
                    z: desc.dst_origin[2] as i32,
                })
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: d,
                });
            // SAFETY: `cmd` is outside dynamic rendering and image/buffer regions are valid.
            unsafe {
                transition_copy_pair(
                    raw,
                    cmd,
                    layouts,
                    scratch,
                    None,
                    Some((dst_id, dst_img, dst_mip, dst_layer, dst_layout, true)),
                );
                raw.cmd_copy_buffer_to_image(cmd, src_buf, dst_img.image, dst_layout, &[region]);
            }
            Ok(true)
        }
        (
            TextureCopyLocation::PlacedFootprint { footprint, .. },
            TextureCopyLocation::Subresource {
                resource: src_id,
                subresource_index: src_sub,
                shape: src_shape,
            },
        ) => {
            let src_img = resources
                .image(src_id)
                .ok_or(ReplayError::MissingResource(src_id))?;
            let (dst_buf, dst_off, _, _) = resources
                .resolve_va_bounded(footprint.buffer_va, 1)
                .ok_or(ReplayError::UnresolvableVa(footprint.buffer_va))?;
            let (src_mip, src_layer) = src_img.decompose_subresource(src_sub);
            let src_level = src_shape.level_extents(src_sub);
            let mut b = desc.src_box.unwrap_or(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: src_level[0].min(u64::from(footprint.width)) as u32,
                bottom: src_level[1].min(u64::from(footprint.height)) as u32,
                back: src_level[2].min(u64::from(footprint.depth.max(1))) as u32,
            });
            if enable_clip {
                b.right = b.right.min(src_level[0].min(u64::from(u32::MAX)) as u32);
                b.bottom = b.bottom.min(src_level[1].min(u64::from(u32::MAX)) as u32);
                b.back = b.back.min(src_level[2].min(u64::from(u32::MAX)) as u32);
                if b.left >= b.right || b.top >= b.bottom || b.front >= b.back {
                    return Ok(false);
                }
            }
            let ext = b.extent();
            if ext[0] == 0 || ext[1] == 0 || ext[2] == 0 {
                return Ok(false);
            }
            let buf_off = dst_off.saturating_add(footprint_origin_byte_offset(
                footprint.dxgi_format,
                footprint.row_pitch,
                footprint.height,
                desc.dst_origin,
            ));
            let row_texels = compute_buffer_row_length(footprint.dxgi_format, footprint.row_pitch);
            let img_height = if src_img.is_volume || ext[2] > 1 {
                footprint.height
            } else {
                0
            };
            let src_layout = if src_img.simultaneous_access {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL
            };
            let region = vk::BufferImageCopy::default()
                .buffer_offset(buf_off)
                .buffer_row_length(row_texels)
                .buffer_image_height(img_height)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(src_img.aspects)
                        .mip_level(src_mip)
                        .base_array_layer(src_layer)
                        .layer_count(1),
                )
                .image_offset(vk::Offset3D {
                    x: b.left as i32,
                    y: b.top as i32,
                    z: b.front as i32,
                })
                .image_extent(vk::Extent3D {
                    width: ext[0],
                    height: ext[1],
                    depth: ext[2],
                });
            // SAFETY: `cmd` is outside dynamic rendering and image/buffer regions are valid.
            unsafe {
                transition_copy_pair(
                    raw,
                    cmd,
                    layouts,
                    scratch,
                    Some((src_id, src_img, src_mip, src_layer, src_layout, false)),
                    None,
                );
                raw.cmd_copy_image_to_buffer(cmd, src_img.image, src_layout, dst_buf, &[region]);
            }
            Ok(true)
        }
        (
            TextureCopyLocation::PlacedFootprint { .. },
            TextureCopyLocation::PlacedFootprint { .. },
        ) => Err(ReplayError::InvalidArgument(
            "CopyTextureRegion footprint-to-footprint is invalid".into(),
        )),
    }
}


fn compute_buffer_row_length(dxgi_format: u32, row_pitch: u32) -> u32 {
    if row_pitch == 0 {
        return 0;
    }
    if let Some((elem_bytes, block_dim)) = dxgi_format_element(dxgi_format)
        && elem_bytes > 0
        && u64::from(row_pitch).is_multiple_of(elem_bytes)
    {
        return ((u64::from(row_pitch) / elem_bytes) * block_dim) as u32;
    }
    0
}

fn footprint_origin_byte_offset(
    dxgi_format: u32,
    row_pitch: u32,
    height: u32,
    origin: [u32; 3],
) -> u64 {
    if origin == [0, 0, 0] {
        return 0;
    }
    let (elem_bytes, block_dim) = dxgi_format_element(dxgi_format).unwrap_or((4, 1));
    let bdim = block_dim.max(1);
    let bx = u64::from(origin[0]) / bdim;
    let by = u64::from(origin[1]) / bdim;
    let bz = u64::from(origin[2]);
    let rows_per_slice = u64::from(height).div_ceil(bdim);
    let slice_pitch = u64::from(row_pitch).saturating_mul(rows_per_slice);
    bz.saturating_mul(slice_pitch)
        .saturating_add(by.saturating_mul(u64::from(row_pitch)))
        .saturating_add(bx.saturating_mul(elem_bytes))
}


#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn copy_clip_honors_vuid_01727_source_texel_extents() {
        // 32x32 uncompressed R32G32B32A32_UINT scratch -> 128x128 BC7 mip 3 (16x16 texels = 4x4 blocks).
        let bc7_shape = TextureShape::flat_2d(98, 128, 128, 8);
        let scratch_shape = TextureShape::flat_2d(3, 32, 32, 1);
        let bc7_img = ReplayImageBinding {
            image: vk::Image::from_raw(1),
            format: vk::Format::BC7_UNORM_BLOCK,
            dxgi_format: 98,
            aspects: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width: 128,
                height: 128,
                depth: 1,
            },
            mip_levels: 8,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            is_volume: false,
            simultaneous_access: false,
            sampled_in_general: false,
            presentable: false,
        };
        let scratch_img = ReplayImageBinding {
            image: vk::Image::from_raw(2),
            format: vk::Format::R32G32B32A32_UINT,
            dxgi_format: 3,
            aspects: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width: 32,
                height: 32,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            is_volume: false,
            simultaneous_access: false,
            sampled_in_general: false,
            presentable: false,
        };

        // Uncompressed -> BC7 mip 3 (4x4 blocks): source extent MUST be 4x4 texels!
        let r1 = build_image_copy_region(
            bc7_img,
            bc7_shape,
            3,
            [0, 0, 0],
            scratch_img,
            scratch_shape,
            0,
            None,
            true,
        )
        .unwrap()
        .expect("should clip to 4x4");
        assert_eq!(r1.extent, vk::Extent3D { width: 4, height: 4, depth: 1 });

        // BC7 mip 1 (64x64 texels = 16x16 blocks) -> 4x4 uncompressed dst:
        // Source extent in BC7 texels MUST be 4 * 4 = 16x16 texels!
        let small_dst_shape = TextureShape::flat_2d(3, 4, 4, 1);
        let small_dst_img = ReplayImageBinding {
            extent: vk::Extent3D {
                width: 4,
                height: 4,
                depth: 1,
            },
            ..scratch_img
        };
        let r2 = build_image_copy_region(
            small_dst_img,
            small_dst_shape,
            0,
            [0, 0, 0],
            bc7_img,
            bc7_shape,
            1,
            None,
            true,
        )
        .unwrap()
        .expect("should clip to 16x16 BC source texels");
        assert_eq!(
            r2.extent,
            vk::Extent3D {
                width: 16,
                height: 16,
                depth: 1
            }
        );

        // Out-of-bounds dst_origin drops cleanly without error.
        let r3 = build_image_copy_region(
            bc7_img,
            bc7_shape,
            3,
            [16, 0, 0],
            scratch_img,
            scratch_shape,
            0,
            None,
            true,
        )
        .unwrap();
        assert!(r3.is_none());
    }
}

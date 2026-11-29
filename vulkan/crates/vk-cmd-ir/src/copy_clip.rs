//! Pure `CopyTextureRegion` destination-mip clipping (`LEONIDA_COPY_CLIP`).
//!
//! When a texture-to-texture copy's source box (or omitted whole-subresource box, such as a
//! `32x32` uncompressed block-sized bake scratch) exceeds the destination mip level's dimensions
//! in element/block units (4x4 blocks for BC formats, 1x1 texels for uncompressed formats),
//! [`clip_texture_copy_to_dest`] clips the source box to the destination level's room or drops
//! the copy cleanly if zero elements fit.

use crate::types::TextureBox;

/// Minimal texture shape required for subresource extent and copy-clipping calculations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TextureShape {
    /// DXGI format number (`DXGI_FORMAT`).
    pub dxgi_format: u32,
    /// Base mip width in texels.
    pub width: u64,
    /// Base mip height in texels.
    pub height: u32,
    /// Base mip depth (for 3D volumes) or array slice count (for 1D/2D arrays).
    pub depth_or_array: u32,
    /// Total number of mip levels (`>= 1`).
    pub mip_levels: u32,
    /// `true` for 3D volume textures (depth halves per mip), `false` for 1D/2D/array textures.
    pub is_volume: bool,
}

impl TextureShape {
    /// Convenience constructor for a flat 2D (non-volume) texture.
    #[inline]
    pub const fn flat_2d(dxgi_format: u32, width: u64, height: u32, mip_levels: u32) -> Self {
        Self {
            dxgi_format,
            width,
            height,
            depth_or_array: 1,
            mip_levels,
            is_volume: false,
        }
    }

    /// Returns `[width, height, depth]` in texels for subresource index `subresource`.
    #[inline]
    pub const fn level_extents(self, subresource: u32) -> [u64; 3] {
        let levels = if self.mip_levels == 0 {
            1
        } else {
            self.mip_levels
        };
        let mip = subresource % levels;
        let w = max_u64(shr_or_zero(self.width, mip), 1);
        let h = max_u64(shr_or_zero(self.height as u64, mip), 1);
        let d = if self.is_volume {
            max_u64(shr_or_zero(self.depth_or_array as u64, mip), 1)
        } else {
            1
        };
        [w, h, d]
    }
}

#[inline]
const fn shr_or_zero(value: u64, shift: u32) -> u64 {
    if shift >= 64 { 0 } else { value >> shift }
}

#[inline]
const fn max_u64(a: u64, b: u64) -> u64 {
    if a > b { a } else { b }
}

/// Returns `(bytes_per_element, block_dimension)` for known DXGI and Xbox console formats.
///
/// Block-compressed formats (`BC1`..`BC7`) return `block_dimension == 4`; uncompressed formats
/// return `block_dimension == 1`. Unknown, 1-bit, or video formats return `None`.
pub const fn dxgi_format_element(dxgi_format: u32) -> Option<(u64, u64)> {
    Some(match dxgi_format {
        // 128-bit uncompressed (R32G32B32A32_*)
        1..=4 => (16, 1),
        // 96-bit uncompressed (R32G32B32_*)
        5..=8 => (12, 1),
        // 64-bit uncompressed (R16G16B16A16_*, R32G32_*, R32G8X24_*)
        9..=22 => (8, 1),
        // 32-bit uncompressed + Xbox console 116/117 (10-bit float), 189 (signed 10-bit), 191 (24/8)
        23..=47 | 67 | 87..=93 | 116 | 117 | 189 | 191 => (4, 1),
        // Xbox console D16_UNORM_S8_UINT (118) and its planes (119/120): 3 bytes/texel
        118..=120 => (3, 1),
        // 16-bit uncompressed
        48..=59 | 68 | 69 | 85 | 86 | 115 => (2, 1),
        // 8-bit uncompressed + Xbox console 190 (two 4-bit channels)
        60..=65 | 190 => (1, 1),
        // BC1 (70..=72) and BC4 (79..=81): 8 bytes per 4x4 block
        70..=72 | 79..=81 => (8, 4),
        // BC2 (73..=75), BC3 (76..=78), BC5 (82..=84), BC6H (94..=96), BC7 (97..=99): 16 bytes / 4x4
        73..=78 | 82..=84 | 94..=99 => (16, 4),
        _ => return None,
    })
}

/// Outcome of [`clip_texture_copy_to_dest`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CopyClipResult {
    /// The source box (or full source subresource) already fits inside the destination mip level,
    /// or one of the formats is unknown and left untouched.
    Unchanged,
    /// The source region exceeded the destination mip level and was clipped to this source box.
    Clipped(TextureBox),
    /// Zero elements fit at `dst_origin` (or the source box was empty); drop the copy cleanly.
    DroppedEmpty,
}

/// Clips a texture-to-texture copy's source box to what fits in `dst_shape`'s `dst_subresource`
/// starting at `dst_origin`, comparing in element/block units (`4x4` blocks for BC formats,
/// `1x1` texels for uncompressed formats, and depth `1` on Z).
///
/// Matches the Round 9 `LEONIDA_COPY_CLIP` contract:
/// - Uncompressed <-> BC block-sized copies compare 1 source texel to 1 destination 4x4 block
///   (and vice versa).
/// - BC <-> BC copies clip in block units, clamped to the source mip's own texel edge.
/// - Unknown formats return [`CopyClipResult::Unchanged`].
pub fn clip_texture_copy_to_dest(
    dst_shape: TextureShape,
    dst_subresource: u32,
    dst_origin: [u32; 3],
    src_shape: TextureShape,
    src_subresource: u32,
    src_box: Option<TextureBox>,
) -> CopyClipResult {
    let (Some((_, dst_block)), Some((_, src_block))) = (
        dxgi_format_element(dst_shape.dxgi_format),
        dxgi_format_element(src_shape.dxgi_format),
    ) else {
        return CopyClipResult::Unchanged;
    };

    let dst_level = dst_shape.level_extents(dst_subresource);
    let src_level = src_shape.level_extents(src_subresource);
    let dst_blocks = [dst_block, dst_block, 1];
    let src_blocks = [src_block, src_block, 1];

    let whole = TextureBox {
        left: 0,
        top: 0,
        front: 0,
        right: src_level[0].min(u64::from(u32::MAX)) as u32,
        bottom: src_level[1].min(u64::from(u32::MAX)) as u32,
        back: src_level[2].min(u64::from(u32::MAX)) as u32,
    };
    let given = src_box.unwrap_or(whole);
    if given.is_empty() {
        return CopyClipResult::DroppedEmpty;
    }

    let given_arr = [
        given.left,
        given.top,
        given.front,
        given.right,
        given.bottom,
        given.back,
    ];
    let mut cut_arr = given_arr;

    for axis in 0..3 {
        let dst_elements = dst_level[axis].div_ceil(dst_blocks[axis]);
        let dst_start_el = u64::from(dst_origin[axis]) / dst_blocks[axis];
        let room = dst_elements.saturating_sub(dst_start_el);
        if room == 0 {
            return CopyClipResult::DroppedEmpty;
        }

        let start = u64::from(given_arr[axis]);
        let end = u64::from(given_arr[axis + 3]);
        if start >= src_level[axis] {
            return CopyClipResult::DroppedEmpty;
        }

        let src_elements = end.saturating_sub(start).div_ceil(src_blocks[axis]);
        if src_elements > room {
            let clipped_end = start
                .saturating_add(room.saturating_mul(src_blocks[axis]))
                .min(src_level[axis]);
            if clipped_end <= start {
                return CopyClipResult::DroppedEmpty;
            }
            cut_arr[axis + 3] = clipped_end as u32;
        }
    }

    if cut_arr == given_arr {
        CopyClipResult::Unchanged
    } else {
        CopyClipResult::Clipped(TextureBox {
            left: cut_arr[0],
            top: cut_arr[1],
            front: cut_arr[2],
            right: cut_arr[3],
            bottom: cut_arr[4],
            back: cut_arr[5],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DXGI_FORMAT_UNKNOWN: u32 = 0;
    const DXGI_FORMAT_R32G32B32A32_UINT: u32 = 3;
    const DXGI_FORMAT_R32G32_UINT: u32 = 17;
    const DXGI_FORMAT_BC1_UNORM: u32 = 71;
    const DXGI_FORMAT_BC7_UNORM: u32 = 98;

    #[test]
    fn scratch_32x32_r32g32b32a32_into_bc7_mips_16x16_down_to_1x1() {
        // 128x128 BC7 (8 mips): mip 0 = 32x32 blocks, mip 1 = 16x16 blocks, ..., mip 5..7 = 1x1 block.
        let bc7 = TextureShape::flat_2d(DXGI_FORMAT_BC7_UNORM, 128, 128, 8);
        let scratch = TextureShape::flat_2d(DXGI_FORMAT_R32G32B32A32_UINT, 32, 32, 1);

        // Mip 0: 32x32 blocks fits 32x32 scratch exactly -> Unchanged fast path.
        assert_eq!(
            clip_texture_copy_to_dest(bc7, 0, [0, 0, 0], scratch, 0, None),
            CopyClipResult::Unchanged
        );

        // Mip 1 (64x64 texels = 16x16 blocks) down to Mip 7 (1x1 texel = 1x1 block).
        let expected_blocks = [
            (1, 16),
            (2, 8),
            (3, 4),
            (4, 2),
            (5, 1),
            (6, 1),
            (7, 1),
        ];
        for (mip, blocks) in expected_blocks {
            assert_eq!(
                clip_texture_copy_to_dest(bc7, mip, [0, 0, 0], scratch, 0, None),
                CopyClipResult::Clipped(TextureBox {
                    left: 0,
                    top: 0,
                    front: 0,
                    right: blocks,
                    bottom: blocks,
                    back: 1,
                }),
                "unexpected clip for BC7 mip {mip}"
            );
        }
    }

    #[test]
    fn offset_boxes_and_dst_origin_clip_accurately() {
        let bc7 = TextureShape::flat_2d(DXGI_FORMAT_BC7_UNORM, 128, 128, 8);
        let scratch = TextureShape::flat_2d(DXGI_FORMAT_R32G32B32A32_UINT, 32, 32, 1);

        // Mip 2 is 32x32 texels (8x8 blocks). dst_origin = [16, 8, 0] -> starts at block (4, 2),
        // leaving room for 4x6 blocks. Source box starts at (5, 3) with extent 10x10 -> clips to (9, 9).
        let src_box = TextureBox {
            left: 5,
            top: 3,
            front: 0,
            right: 15,
            bottom: 13,
            back: 1,
        };
        assert_eq!(
            clip_texture_copy_to_dest(bc7, 2, [16, 8, 0], scratch, 0, Some(src_box)),
            CopyClipResult::Clipped(TextureBox {
                left: 5,
                top: 3,
                front: 0,
                right: 9,
                bottom: 9,
                back: 1,
            })
        );

        // Box that already fits at a non-zero dst_origin stays Unchanged.
        let fitting_box = TextureBox {
            left: 2,
            top: 2,
            front: 0,
            right: 6,
            bottom: 8,
            back: 1,
        };
        assert_eq!(
            clip_texture_copy_to_dest(bc7, 2, [16, 8, 0], scratch, 0, Some(fitting_box)),
            CopyClipResult::Unchanged
        );
    }

    #[test]
    fn empty_fit_drops_cleanly() {
        let bc1 = TextureShape::flat_2d(DXGI_FORMAT_BC1_UNORM, 128, 128, 8);
        let scratch = TextureShape::flat_2d(DXGI_FORMAT_R32G32_UINT, 32, 32, 1);

        // Mip 2 is 32x32 texels (8x8 blocks): dst_x = 32 (block 8) leaves zero room.
        assert_eq!(
            clip_texture_copy_to_dest(bc1, 2, [32, 0, 0], scratch, 0, None),
            CopyClipResult::DroppedEmpty
        );

        // Empty explicit source box also drops cleanly.
        let empty = TextureBox {
            left: 4,
            top: 0,
            front: 0,
            right: 4,
            bottom: 8,
            back: 1,
        };
        assert_eq!(
            clip_texture_copy_to_dest(bc1, 0, [0, 0, 0], scratch, 0, Some(empty)),
            CopyClipResult::DroppedEmpty
        );
    }

    #[test]
    fn bc_to_bc_and_unknown_format_fast_paths() {
        let small_bc1 = TextureShape::flat_2d(DXGI_FORMAT_BC1_UNORM, 8, 8, 2);
        let dst_4x4 = TextureShape::flat_2d(DXGI_FORMAT_BC1_UNORM, 4, 4, 1);

        // Mip 1 (4x4) -> 4x4 fits unchanged.
        assert_eq!(
            clip_texture_copy_to_dest(dst_4x4, 0, [0, 0, 0], small_bc1, 1, None),
            CopyClipResult::Unchanged
        );
        // Mip 0 (8x8) -> 4x4 clips to 4x4 texels (1 block).
        assert_eq!(
            clip_texture_copy_to_dest(dst_4x4, 0, [0, 0, 0], small_bc1, 0, None),
            CopyClipResult::Clipped(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: 4,
                bottom: 4,
                back: 1,
            })
        );
        // Unknown format leaves copy unchanged.
        let unknown = TextureShape::flat_2d(DXGI_FORMAT_UNKNOWN, 4, 4, 1);
        assert_eq!(
            clip_texture_copy_to_dest(unknown, 0, [0, 0, 0], small_bc1, 0, None),
            CopyClipResult::Unchanged
        );
    }

    #[test]
    fn bc_to_uncompressed_including_sub_block_mips() {
        // 16x16 BC7 (5 mips: 16, 8, 4, 2, 1 texels) -> 2x2 R32G32B32A32_UINT (2x2 elements).
        let bc7_16 = TextureShape::flat_2d(DXGI_FORMAT_BC7_UNORM, 16, 16, 5);
        let dst_2x2 = TextureShape::flat_2d(DXGI_FORMAT_R32G32B32A32_UINT, 2, 2, 1);

        // Mip 0 (16x16 texels = 4x4 blocks) -> 2x2 elements clips to 8x8 texels (2x2 blocks).
        assert_eq!(
            clip_texture_copy_to_dest(dst_2x2, 0, [0, 0, 0], bc7_16, 0, None),
            CopyClipResult::Clipped(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: 8,
                bottom: 8,
                back: 1,
            })
        );

        // Mip 3 (2x2 texels = 1x1 partial block) -> 1x1 R32G32B32A32_UINT fits unchanged.
        let dst_1x1 = TextureShape::flat_2d(DXGI_FORMAT_R32G32B32A32_UINT, 1, 1, 1);
        assert_eq!(
            clip_texture_copy_to_dest(dst_1x1, 0, [0, 0, 0], bc7_16, 3, None),
            CopyClipResult::Unchanged
        );

        // Mip 1 (8x8 texels = 2x2 blocks) -> 1x1 R32G32B32A32_UINT clips to 4x4 texels (1x1 block).
        assert_eq!(
            clip_texture_copy_to_dest(dst_1x1, 0, [0, 0, 0], bc7_16, 1, None),
            CopyClipResult::Clipped(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: 4,
                bottom: 4,
                back: 1,
            })
        );
    }

    #[test]
    fn volume_3d_z_clipping_and_2d_array_subresource_indexing() {
        let vol_dst = TextureShape {
            dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
            width: 64,
            height: 64,
            depth_or_array: 16,
            mip_levels: 5,
            is_volume: true,
        };
        let vol_src = TextureShape {
            dxgi_format: DXGI_FORMAT_R32G32B32A32_UINT,
            width: 32,
            height: 32,
            depth_or_array: 12,
            mip_levels: 1,
            is_volume: true,
        };
        // Dst mip 1 is 32x32x8. Starting at dst_origin [0, 0, 2] leaves Z room = 6 (< 12).
        assert_eq!(
            clip_texture_copy_to_dest(vol_dst, 1, [0, 0, 2], vol_src, 0, None),
            CopyClipResult::Clipped(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: 32,
                bottom: 32,
                back: 6,
            })
        );
        // Starting past dst Z depth drops cleanly.
        assert_eq!(
            clip_texture_copy_to_dest(vol_dst, 1, [0, 0, 8], vol_src, 0, None),
            CopyClipResult::DroppedEmpty
        );

        // 2D array texture: 6 slices x 4 mips. Subresource 13 = slice 3, mip 1 (64x64 texels, depth 1).
        let arr_bc7 = TextureShape {
            dxgi_format: DXGI_FORMAT_BC7_UNORM,
            width: 128,
            height: 128,
            depth_or_array: 6,
            mip_levels: 4,
            is_volume: false,
        };
        let scratch = TextureShape::flat_2d(DXGI_FORMAT_R32G32B32A32_UINT, 32, 32, 1);
        assert_eq!(arr_bc7.level_extents(13), [64, 64, 1]);
        assert_eq!(
            clip_texture_copy_to_dest(arr_bc7, 13, [0, 0, 0], scratch, 0, None),
            CopyClipResult::Clipped(TextureBox {
                left: 0,
                top: 0,
                front: 0,
                right: 16,
                bottom: 16,
                back: 1,
            })
        );
    }
}

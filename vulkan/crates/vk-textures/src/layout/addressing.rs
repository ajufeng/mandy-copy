//! Pure-Rust CPU reference addressing, bit-interleave LUTs, and tile/detile helpers for
//! `Linear`, `Sw256BS`, `Sw256BD`, `Sw4KbS`, `Sw4KbD`, `Sw64KbS`, and `Sw64KbD`.

use std::sync::OnceLock;

use crate::error::TextureError;

use super::{SurfaceDimension, SurfaceLayout, SwizzleMode};

pub(super) type SwizzlePattern = [Vec<u32>; 3];
pub(super) static EMPTY_PATTERN: SwizzlePattern = [const { Vec::new() }; 3];

/// 256 B micro-tile bit patterns for thin `_S`, thin `_D`, and thick 3D `_S`/`_D`
/// indexed by `log2(element_bytes)` in `0..=4` (1, 2, 4, 8, 16 B elements).
const MICRO_TILE_PATTERNS: [[&[u8; 16]; 5]; 3] = [
    [
        b"x0x1x2x3y0y1y2y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1y2x2",
        b"------x0y0y1x1x2",
        b"--------y0y1x0x1",
    ],
    [
        b"x0x1x2y1y0y2x3y3",
        b"--x0x1x2y0y1y2x3",
        b"----x0x1y0y1x2y2",
        b"------x0y0x1x2y1",
        b"--------x0y0x1y1",
    ],
    [
        b"x0x1z0y0z1y1x2z2",
        b"--x0z0y0z1y1x1z2",
        b"----x0y0z0y1x1z1",
        b"------x0z0y0x1z1",
        b"--------z0y0x0z1",
    ],
];

fn build_axis_bits(kind: usize, element_log2: u32, block_log2: u32) -> [Vec<u32>; 3] {
    let mut axes: [Vec<u32>; 3] = Default::default();
    let micro = MICRO_TILE_PATTERNS[kind][element_log2 as usize];
    for bit in 0..8u32 {
        let axis_ch = micro[2 * bit as usize];
        let idx_ch = micro[2 * bit as usize + 1];
        let axis = match axis_ch {
            b'x' => 0,
            b'y' => 1,
            b'z' => 2,
            _ => continue,
        };
        let index = usize::from(idx_ch - b'0');
        if axes[axis].len() <= index {
            axes[axis].resize(index + 1, 0);
        }
        axes[axis][index] = bit;
    }
    let order: &[usize] = if kind == 2 { &[1, 0, 2] } else { &[1, 0] };
    for (bit, &axis) in (8..block_log2).zip(order.iter().cycle()) {
        axes[axis].push(bit);
    }
    axes
}

fn spread_lut(bits: &[u32]) -> Vec<u32> {
    (0..(1u32 << bits.len()))
        .map(|coord| {
            bits.iter()
                .enumerate()
                .map(|(i, &dst_bit)| ((coord >> i) & 1) << dst_bit)
                .sum()
        })
        .collect()
}

pub(super) fn shared_pattern(
    kind: usize,
    element_log2: u32,
    block_log2: u32,
) -> &'static SwizzlePattern {
    static PATTERNS: [[[OnceLock<SwizzlePattern>; 5]; 3]; 3] =
        [const { [const { [const { OnceLock::new() }; 5] }; 3] }; 3];
    let block_index = ((block_log2 - 8) / 4) as usize;
    PATTERNS[kind][block_index][element_log2 as usize]
        .get_or_init(|| build_axis_bits(kind, element_log2, block_log2).map(|b| spread_lut(&b)))
}

impl SurfaceLayout {
    /// Returns `true` when [`Self::element_offset`] / [`Self::detile_subresource`] are supported.
    #[inline]
    pub fn is_addressable(&self) -> bool {
        self.desc.swizzle == SwizzleMode::Linear || !self.pattern[0].is_empty()
    }

    #[inline]
    fn split_z(&self, z: u32) -> (u32, u32) {
        if self.thick {
            (z / self.block_extent[2], z % self.block_extent[2])
        } else {
            (z, 0)
        }
    }

    /// Pure-Rust reference byte offset for element `(x, y)` of `mip` in array/depth slice `z`.
    ///
    /// Returns [`TextureError::UnsupportedSwizzle`] for XOR modes (`Sw64KbRX`, `Sw64KbZX`, etc.)
    /// and MSAA surfaces.
    pub fn element_offset(&self, mip: u32, x: u32, y: u32, z: u32) -> Result<u64, TextureError> {
        let m = self
            .mips
            .get(mip as usize)
            .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
        let max_z = if self.desc.dimension == SurfaceDimension::Tex3d {
            m.depth
        } else {
            self.slices
        };
        if x >= m.width || y >= m.height || z >= max_z {
            return Err(TextureError::InvalidSubresource(format!(
                "coord ({x}, {y}, {z}) outside mip {mip} extent ({}, {}, {max_z})",
                m.width, m.height
            )));
        }
        if !self.is_addressable() {
            return Err(TextureError::UnsupportedSwizzle(self.desc.swizzle));
        }

        let (slice, local_z) = self.split_z(z);
        let base = u64::from(slice) * self.slice_bytes + m.slice_offset;
        if self.desc.swizzle == SwizzleMode::Linear {
            let elem_idx = u64::from(y) * u64::from(m.pitch) + u64::from(x);
            return Ok(base + elem_idx * u64::from(self.desc.element_bytes));
        }

        let [bw, bh, _] = self.block_extent;
        let log2 = self.alignment.trailing_zeros();
        let tx = x + m.tail.map_or(0, |t| t.origin_x);
        let ty = y + m.tail.map_or(0, |t| t.origin_y);
        let row_blocks = u64::from(ty / bh) * u64::from(m.pitch / bw);
        let col_blocks = u64::from(tx / bw);
        let intra = u64::from(
            self.pattern[0][(tx % bw) as usize]
                | self.pattern[1][(ty % bh) as usize]
                | self.pattern[2][local_z as usize],
        );
        Ok(base + ((row_blocks + col_blocks) << log2) + intra)
    }

    /// Returns the minimum byte prefix from offset `0` required to cover `first_mip` and all
    /// smaller mips in smallest-first order (matching `leonida-formats::texture::Layout::bytes_from`).
    ///
    /// For partially-streamed single-slice 2D textures whose memory only holds coarse/tail mips
    /// starting at offset `0`, this allows detiling without requiring the full `total_bytes` buffer.
    pub fn bytes_from(&self, first_mip: u32) -> u64 {
        let whole = first_mip == 0
            || self.slices != 1
            || self.thick
            || self.desc.dimension == SurfaceDimension::Tex3d
            || self.desc.samples != 1
            || first_mip >= self.desc.mip_levels;
        if whole {
            return self.total_bytes;
        }
        self.mips[first_mip as usize..]
            .iter()
            .map(|m| match m.tail {
                Some(_) => self.alignment,
                None => {
                    m.slice_offset
                        + u64::from(m.pitch)
                            * u64::from(m.rows)
                            * u64::from(self.desc.element_bytes)
                }
            })
            .max()
            .unwrap_or(self.total_bytes)
            .min(self.total_bytes)
    }

    /// Detiles one `(mip, array_layer)` subresource (or all `m.depth` slices of a 3D mip)
    /// from XG-tiled `tiled_surface` bytes (either the full surface or a smallest-first
    /// partial-stream prefix of at least [`Self::bytes_from`]`(mip)` bytes) into tightly-packed
    /// linear row-major `dst_linear`.
    pub fn detile_subresource(
        &self,
        tiled_surface: &[u8],
        mip: u32,
        array_layer: u32,
        dst_linear: &mut [u8],
    ) -> Result<usize, TextureError> {
        let m = self
            .mips
            .get(mip as usize)
            .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
        if !self.is_addressable() {
            return Err(TextureError::UnsupportedSwizzle(self.desc.swizzle));
        }
        let bpe = self.desc.element_bytes as usize;
        let required_surface = self.bytes_from(mip) as usize;
        if tiled_surface.len() < required_surface {
            return Err(TextureError::BufferTooSmall {
                required: required_surface,
                actual: tiled_surface.len(),
            });
        }
        let z_range = self.subresource_z_range(m.depth, array_layer)?;
        let total_linear = m.linear_total_bytes(self.desc.element_bytes);
        if dst_linear.len() < total_linear {
            return Err(TextureError::BufferTooSmall {
                required: total_linear,
                actual: dst_linear.len(),
            });
        }

        let mut dst_off = 0usize;
        for z in z_range {
            for y in 0..m.height {
                for x in 0..m.width {
                    let src_off = self.element_offset(mip, x, y, z)? as usize;
                    dst_linear[dst_off..dst_off + bpe]
                        .copy_from_slice(&tiled_surface[src_off..src_off + bpe]);
                    dst_off += bpe;
                }
            }
        }
        Ok(total_linear)
    }

    /// Tiles tightly-packed linear row-major bytes of one `(mip, array_layer)` subresource
    /// into `tiled_surface` using exact reference addressing.
    pub fn tile_subresource(
        &self,
        src_linear: &[u8],
        mip: u32,
        array_layer: u32,
        tiled_surface: &mut [u8],
    ) -> Result<(), TextureError> {
        let m = self
            .mips
            .get(mip as usize)
            .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
        if !self.is_addressable() {
            return Err(TextureError::UnsupportedSwizzle(self.desc.swizzle));
        }
        let bpe = self.desc.element_bytes as usize;
        let required_surface = self.total_bytes as usize;
        if tiled_surface.len() < required_surface {
            return Err(TextureError::BufferTooSmall {
                required: required_surface,
                actual: tiled_surface.len(),
            });
        }
        let z_range = self.subresource_z_range(m.depth, array_layer)?;
        let total_linear = m.linear_total_bytes(self.desc.element_bytes);
        if src_linear.len() < total_linear {
            return Err(TextureError::BufferTooSmall {
                required: total_linear,
                actual: src_linear.len(),
            });
        }

        let mut src_off = 0usize;
        for z in z_range {
            for y in 0..m.height {
                for x in 0..m.width {
                    let dst_off = self.element_offset(mip, x, y, z)? as usize;
                    tiled_surface[dst_off..dst_off + bpe]
                        .copy_from_slice(&src_linear[src_off..src_off + bpe]);
                    src_off += bpe;
                }
            }
        }
        Ok(())
    }

    /// Detiles one `(mip, array_layer)` subresource (or all `m.depth` slices of a 3D mip)
    /// into a caller-strided linear buffer (`row_pitch` bytes between element rows and
    /// `slice_pitch` bytes between 3D depth slices).
    pub fn detile_subresource_strided(
        &self,
        tiled_surface: &[u8],
        mip: u32,
        array_layer: u32,
        dst_linear: &mut [u8],
        row_pitch: usize,
        slice_pitch: usize,
    ) -> Result<usize, TextureError> {
        let m = self
            .mips
            .get(mip as usize)
            .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
        if !self.is_addressable() {
            return Err(TextureError::UnsupportedSwizzle(self.desc.swizzle));
        }
        let bpe = self.desc.element_bytes as usize;
        let row_bytes = (m.width as usize).checked_mul(bpe).ok_or_else(|| {
            TextureError::InvalidLayout("subresource row byte count overflow".into())
        })?;
        if row_pitch < row_bytes {
            return Err(TextureError::InvalidSubresource(format!(
                "row_pitch {row_pitch} < row_bytes {row_bytes}"
            )));
        }
        let z_range = self.subresource_z_range(m.depth, array_layer)?;
        let depth_count = z_range.end - z_range.start;
        let one_slice_bytes = row_pitch
            .checked_mul((m.height as usize).saturating_sub(1))
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| TextureError::InvalidLayout("slice byte size overflow".into()))?;
        if depth_count > 1 && slice_pitch < one_slice_bytes {
            return Err(TextureError::InvalidSubresource(format!(
                "slice_pitch {slice_pitch} < one_slice_bytes {one_slice_bytes}"
            )));
        }
        let required_linear = slice_pitch
            .checked_mul((depth_count as usize).saturating_sub(1))
            .and_then(|v| v.checked_add(one_slice_bytes))
            .ok_or_else(|| TextureError::InvalidLayout("linear buffer size overflow".into()))?;
        if dst_linear.len() < required_linear {
            return Err(TextureError::BufferTooSmall {
                required: required_linear,
                actual: dst_linear.len(),
            });
        }
        let required_surface = self.bytes_from(mip) as usize;
        if tiled_surface.len() < required_surface {
            return Err(TextureError::BufferTooSmall {
                required: required_surface,
                actual: tiled_surface.len(),
            });
        }

        for (local_z, z) in z_range.enumerate() {
            let z_base = local_z * slice_pitch;
            for y in 0..m.height {
                let row_base = z_base + (y as usize) * row_pitch;
                if self.desc.swizzle == SwizzleMode::Linear {
                    let src_off = self.element_offset(mip, 0, y, z)? as usize;
                    dst_linear[row_base..row_base + row_bytes]
                        .copy_from_slice(&tiled_surface[src_off..src_off + row_bytes]);
                } else {
                    for x in 0..m.width {
                        let src_off = self.element_offset(mip, x, y, z)? as usize;
                        let dst_off = row_base + (x as usize) * bpe;
                        dst_linear[dst_off..dst_off + bpe]
                            .copy_from_slice(&tiled_surface[src_off..src_off + bpe]);
                    }
                }
            }
        }
        Ok(required_linear)
    }

    /// Tiles a caller-strided linear buffer (`row_pitch` bytes between element rows and
    /// `slice_pitch` bytes between 3D depth slices) into `tiled_surface` for `(mip, array_layer)`.
    pub fn tile_subresource_strided(
        &self,
        src_linear: &[u8],
        mip: u32,
        array_layer: u32,
        tiled_surface: &mut [u8],
        row_pitch: usize,
        slice_pitch: usize,
    ) -> Result<(), TextureError> {
        let m = self
            .mips
            .get(mip as usize)
            .ok_or_else(|| TextureError::InvalidSubresource(format!("mip {mip} out of range")))?;
        if !self.is_addressable() {
            return Err(TextureError::UnsupportedSwizzle(self.desc.swizzle));
        }
        let bpe = self.desc.element_bytes as usize;
        let row_bytes = (m.width as usize).checked_mul(bpe).ok_or_else(|| {
            TextureError::InvalidLayout("subresource row byte count overflow".into())
        })?;
        if row_pitch < row_bytes {
            return Err(TextureError::InvalidSubresource(format!(
                "row_pitch {row_pitch} < row_bytes {row_bytes}"
            )));
        }
        let z_range = self.subresource_z_range(m.depth, array_layer)?;
        let depth_count = z_range.end - z_range.start;
        let one_slice_bytes = row_pitch
            .checked_mul((m.height as usize).saturating_sub(1))
            .and_then(|v| v.checked_add(row_bytes))
            .ok_or_else(|| TextureError::InvalidLayout("slice byte size overflow".into()))?;
        if depth_count > 1 && slice_pitch < one_slice_bytes {
            return Err(TextureError::InvalidSubresource(format!(
                "slice_pitch {slice_pitch} < one_slice_bytes {one_slice_bytes}"
            )));
        }
        let required_linear = slice_pitch
            .checked_mul((depth_count as usize).saturating_sub(1))
            .and_then(|v| v.checked_add(one_slice_bytes))
            .ok_or_else(|| TextureError::InvalidLayout("linear buffer size overflow".into()))?;
        if src_linear.len() < required_linear {
            return Err(TextureError::BufferTooSmall {
                required: required_linear,
                actual: src_linear.len(),
            });
        }
        let required_surface = self.total_bytes as usize;
        if tiled_surface.len() < required_surface {
            return Err(TextureError::BufferTooSmall {
                required: required_surface,
                actual: tiled_surface.len(),
            });
        }

        for (local_z, z) in z_range.enumerate() {
            let z_base = local_z * slice_pitch;
            for y in 0..m.height {
                let row_base = z_base + (y as usize) * row_pitch;
                if self.desc.swizzle == SwizzleMode::Linear {
                    let dst_off = self.element_offset(mip, 0, y, z)? as usize;
                    tiled_surface[dst_off..dst_off + row_bytes]
                        .copy_from_slice(&src_linear[row_base..row_base + row_bytes]);
                } else {
                    for x in 0..m.width {
                        let dst_off = self.element_offset(mip, x, y, z)? as usize;
                        let src_off = row_base + (x as usize) * bpe;
                        tiled_surface[dst_off..dst_off + bpe]
                            .copy_from_slice(&src_linear[src_off..src_off + bpe]);
                    }
                }
            }
        }
        Ok(())
    }

    fn subresource_z_range(
        &self,
        mip_depth: u32,
        array_layer: u32,
    ) -> Result<std::ops::Range<u32>, TextureError> {
        if self.desc.dimension == SurfaceDimension::Tex3d {
            if array_layer != 0 {
                return Err(TextureError::InvalidSubresource(
                    "3D textures only have array_layer == 0".into(),
                ));
            }
            Ok(0..mip_depth)
        } else {
            if array_layer >= self.slices {
                return Err(TextureError::InvalidSubresource(format!(
                    "array_layer {array_layer} >= {}",
                    self.slices
                )));
            }
            Ok(array_layer..(array_layer + 1))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use rustc_hash::FxHashSet;

    #[test]
    fn smallest_first_mip_ordering_and_alignments() {
        for (swizzle, expected_align) in [
            (SwizzleMode::Linear, 256u64),
            (SwizzleMode::Sw4KbS, 4096u64),
            (SwizzleMode::Sw64KbS, 65536u64),
            (SwizzleMode::Sw64KbD, 65536u64),
        ] {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 256,
                height: 256,
                depth_or_layers: 1,
                mip_levels: 9,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle,
            })
            .unwrap();
            assert_eq!(layout.alignment, expected_align);
            assert!(layout.mips[0].slice_offset >= layout.mips[1].slice_offset);
            if swizzle != SwizzleMode::Linear {
                assert!(layout.first_tail_mip < 9);
                for tail_mip in layout.first_tail_mip..9 {
                    assert_eq!(layout.mips[tail_mip as usize].slice_offset, 0);
                    assert!(layout.mips[tail_mip as usize].tail.is_some());
                }
            }
        }
    }

    #[test]
    fn tiled_addressing_is_bijective_and_roundtrips_including_odd_extents_and_bc() {
        let cases = [
            (SwizzleMode::Sw4KbS, 65, 37, 7, 4, 1),
            (SwizzleMode::Sw64KbS, 130, 99, 8, 4, 1),
            (SwizzleMode::Sw64KbD, 128, 128, 8, 2, 1),
            (SwizzleMode::Sw64KbS, 128, 128, 8, 16, 4), // BC7
            (SwizzleMode::Sw4KbS, 64, 64, 7, 8, 4),     // BC1
        ];
        for (swizzle, w, h, mips, bpe, block_dim) in cases {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: w,
                height: h,
                depth_or_layers: 1,
                mip_levels: mips,
                element_bytes: bpe,
                block_dim,
                samples: 1,
                swizzle,
            })
            .unwrap();
            assert!(layout.is_addressable());

            let mut seen = FxHashSet::default();
            let mut tiled = vec![0u8; layout.total_bytes as usize];
            let mut expected_mips = Vec::new();
            for mip in 0..mips {
                let m = layout.mips[mip as usize];
                let mut linear = vec![0u8; m.linear_total_bytes(bpe)];
                for y in 0..m.height {
                    for x in 0..m.width {
                        let off = layout.element_offset(mip, x, y, 0).unwrap();
                        assert!(off + u64::from(bpe) <= layout.total_bytes);
                        assert!(
                            seen.insert(off),
                            "offset collision {off} at swizzle={swizzle:?} mip={mip} ({x},{y})"
                        );
                        let elem_idx = ((y * m.width + x) * bpe) as usize;
                        for b in 0..bpe as usize {
                            linear[elem_idx + b] =
                                ((mip * 31 + x * 7 + y * 13 + b as u32) & 0xFF) as u8;
                        }
                    }
                }
                layout.tile_subresource(&linear, mip, 0, &mut tiled).unwrap();
                expected_mips.push(linear);
            }

            for mip in 0..mips {
                let m = layout.mips[mip as usize];
                let mut out = vec![0u8; m.linear_total_bytes(bpe)];
                layout.detile_subresource(&tiled, mip, 0, &mut out).unwrap();
                assert_eq!(out, expected_mips[mip as usize]);
            }
        }
    }

    #[test]
    fn xor_modes_size_cleanly_but_reject_addressing() {
        for xor_mode in [SwizzleMode::Sw64KbRX, SwizzleMode::Sw64KbZX] {
            let layout = SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 256,
                height: 256,
                depth_or_layers: 1,
                mip_levels: 5,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: xor_mode,
            })
            .unwrap();
            assert!(!layout.is_addressable());
            assert!(layout.total_bytes >= 65536);
            assert!(matches!(
                layout.element_offset(0, 0, 0, 0),
                Err(TextureError::UnsupportedSwizzle(m)) if m == xor_mode
            ));
        }

        // Arbitrary invalid OtherXor(3) must be rejected by SurfaceLayout::compute and is_xor()==true.
        assert!(SwizzleMode::OtherXor(3).is_xor());
        assert!(!SwizzleMode::OtherXor(3).is_valid());
        assert!(matches!(
            SurfaceLayout::compute(SurfaceDesc {
                dimension: SurfaceDimension::Tex2d,
                width: 64,
                height: 64,
                depth_or_layers: 1,
                mip_levels: 1,
                element_bytes: 4,
                block_dim: 1,
                samples: 1,
                swizzle: SwizzleMode::OtherXor(3),
            }),
            Err(TextureError::InvalidLayout(_))
        ));
    }

    #[test]
    fn detile_subresource_supports_partial_smallest_first_prefix_buffers() {
        let layout = SurfaceLayout::compute(SurfaceDesc {
            dimension: SurfaceDimension::Tex2d,
            width: 256,
            height: 256,
            depth_or_layers: 1,
            mip_levels: 9,
            element_bytes: 4,
            block_dim: 1,
            samples: 1,
            swizzle: SwizzleMode::Sw64KbS,
        })
        .unwrap();

        let mut full_tiled = vec![0u8; layout.total_bytes as usize];
        let mut expected_mips = Vec::new();
        for mip in 0..9u32 {
            let m = layout.mips[mip as usize];
            let linear: Vec<u8> = (0..m.linear_total_bytes(4))
                .map(|i| ((i as u32 + mip * 19) & 0xFF) as u8)
                .collect();
            layout.tile_subresource(&linear, mip, 0, &mut full_tiled).unwrap();
            expected_mips.push(linear);
        }

        // Truncate tiled surface to just bytes_from(2) (strictly smaller than total_bytes).
        let partial_len = layout.bytes_from(2) as usize;
        assert!(partial_len < layout.total_bytes as usize);
        let partial_buf = &full_tiled[..partial_len];

        // Mips 2..=8 (including the tail at offset 0) detile bit-exact from the truncated prefix!
        for mip in 2..9u32 {
            let m = layout.mips[mip as usize];
            let mut out = vec![0u8; m.linear_total_bytes(4)];
            layout.detile_subresource(partial_buf, mip, 0, &mut out).unwrap();
            assert_eq!(out, expected_mips[mip as usize]);
        }
        // Mip 0 requires the full buffer and returns BufferTooSmall cleanly.
        let mut mip0_out = vec![0u8; layout.mips[0].linear_total_bytes(4)];
        assert!(matches!(
            layout.detile_subresource(partial_buf, 0, 0, &mut mip0_out),
            Err(TextureError::BufferTooSmall { .. })
        ));
    }
}

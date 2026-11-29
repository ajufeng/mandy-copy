//! Console XG smallest-first mip-chain layout calculation and pure-Rust tiled addressing.
//!
//! Implements GFX10.3 `addrlib` surface sizing (mip tail at offset `0`, mip `0` last,
//! `256 B` / `4 KiB` / `64 KiB` alignments) and bit-exact CPU reference element addressing
//! for `Linear`, `Sw256BS`, `Sw256BD`, `Sw4KbS`, `Sw4KbD`, `Sw64KbS`, and `Sw64KbD`.
//!
//! Pipe/bank XOR modes (`Sw64KbRX`, `Sw64KbZX`, etc.) produce exact surface sizes & mip
//! offsets, while element addressing returns [`TextureError::UnsupportedSwizzle`] until
//! independently verified console XOR vectors exist (plan §3.4).

mod addressing;

use addressing::{EMPTY_PATTERN, SwizzlePattern, shared_pattern};

use crate::error::TextureError;

/// Hardware swizzle mode classification (matching `ADDR_SW_*` numeric codes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwizzleMode {
    /// Linear row-major (`ADDR_SW_LINEAR = 0`, 256 B row alignment).
    Linear,
    /// 256-byte standard micro-tiled (`ADDR_SW_256B_S = 1`).
    Sw256BS,
    /// 256-byte display micro-tiled (`ADDR_SW_256B_D = 2`).
    Sw256BD,
    /// 4 KiB standard macro-tiled (`ADDR_SW_4KB_S = 5`).
    Sw4KbS,
    /// 4 KiB display macro-tiled (`ADDR_SW_4KB_D = 6`).
    Sw4KbD,
    /// 64 KiB standard macro-tiled (`ADDR_SW_64KB_S = 9`).
    Sw64KbS,
    /// 64 KiB display macro-tiled (`ADDR_SW_64KB_D = 10`).
    Sw64KbD,
    /// 64 KiB rotated XOR macro-tiled (`ADDR_SW_64KB_R_X = 27`).
    Sw64KbRX,
    /// 64 KiB Z-order depth XOR macro-tiled (`ADDR_SW_64KB_Z_X = 24`).
    Sw64KbZX,
    /// Any other pipe/bank XOR swizzle mode code (`17, 18, 21, 22, 23, 25, 26`).
    OtherXor(u32),
}

impl SwizzleMode {
    /// Decodes a GFX10 `ADDR_SW_*` hardware swizzle mode code.
    pub const fn from_raw(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Linear,
            1 => Self::Sw256BS,
            2 => Self::Sw256BD,
            5 => Self::Sw4KbS,
            6 => Self::Sw4KbD,
            9 => Self::Sw64KbS,
            10 => Self::Sw64KbD,
            24 => Self::Sw64KbZX,
            27 => Self::Sw64KbRX,
            17 | 18 | 21..=23 | 25 | 26 => Self::OtherXor(code),
            _ => return None,
        })
    }

    /// Returns the numeric GFX10 `ADDR_SW_*` code.
    #[inline]
    pub const fn raw_code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Sw256BS => 1,
            Self::Sw256BD => 2,
            Self::Sw4KbS => 5,
            Self::Sw4KbD => 6,
            Self::Sw64KbS => 9,
            Self::Sw64KbD => 10,
            Self::Sw64KbZX => 24,
            Self::Sw64KbRX => 27,
            Self::OtherXor(c) => c,
        }
    }

    /// Returns `log2(block_bytes)` (`0` for `Linear`, `8` for 256 B, `12` for 4 KiB, `16` for 64 KiB).
    #[inline]
    pub const fn block_log2(self) -> u32 {
        match self.raw_code() {
            0 => 0,
            1 | 2 => 8,
            5 | 6 | 21..=23 => 12,
            _ => 16,
        }
    }

    /// Returns `true` for standard (`_S`) layouts.
    #[inline]
    pub const fn is_standard(self) -> bool {
        matches!(self.raw_code(), 1 | 5 | 9 | 17 | 21 | 25)
    }

    /// Returns `true` for display (`_D`) layouts.
    #[inline]
    pub const fn is_display(self) -> bool {
        matches!(self.raw_code(), 2 | 6 | 10 | 18 | 22 | 26)
    }

    /// Returns `true` for Z-order depth (`_Z_X`) layouts.
    #[inline]
    pub const fn is_z_order(self) -> bool {
        self.raw_code() == 24
    }

    /// Returns `true` for pipe/bank XOR modes (`_T`, `_X`) whose element addressing requires
    /// hardware pipe/bank XOR equations.
    #[inline]
    pub const fn is_xor(self) -> bool {
        matches!(self, Self::Sw64KbRX | Self::Sw64KbZX | Self::OtherXor(_))
    }

    /// Returns `true` if `self` carries a valid GFX10 hardware swizzle mode code.
    #[inline]
    pub const fn is_valid(self) -> bool {
        match self {
            Self::OtherXor(c) => matches!(c, 17 | 18 | 21..=23 | 25 | 26),
            _ => true,
        }
    }

    /// Returns `true` when pure-Rust CPU element addressing is verified and enabled for this mode.
    #[inline]
    pub const fn supports_cpu_addressing(self) -> bool {
        self.is_valid() && !self.is_xor()
    }
}

/// Texture surface dimensionality for XG layout calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SurfaceDimension {
    Tex1d,
    Tex2d,
    Tex3d,
}

/// Input parameters for XG surface layout sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SurfaceDesc {
    /// Dimensionality (`Tex1d`, `Tex2d`, `Tex3d`).
    pub dimension: SurfaceDimension,
    /// Base mip width in texels (`1..=16384`).
    pub width: u32,
    /// Base mip height in texels (`1..=16384`).
    pub height: u32,
    /// Depth (for `Tex3d`) or array slice count (`1..=16384`).
    pub depth_or_layers: u32,
    /// Mip level count (`1..=16`).
    pub mip_levels: u32,
    /// Bytes per element (`1`, `2`, `4`, `8`, or `16`).
    pub element_bytes: u32,
    /// Texels per element side (`1` uncompressed, `4` for BC1..BC7).
    pub block_dim: u32,
    /// Sample count (`1`, `2`, `4`, `8`).
    pub samples: u32,
    /// Swizzle mode.
    pub swizzle: SwizzleMode,
}

/// Placement of a mip level inside a shared mip-tail tile block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MipTailPlacement {
    /// Byte offset inside the tail block.
    pub byte_offset: u32,
    /// Element X origin inside the tail block.
    pub origin_x: u32,
    /// Element Y origin inside the tail block.
    pub origin_y: u32,
}

/// Computed layout for one mip level inside an array slice (or thick 3D depth slab).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MipLayout {
    /// Active extent in elements (width).
    pub width: u32,
    /// Active extent in elements (height).
    pub height: u32,
    /// Active extent in depth slices (`1` unless `Tex3d`).
    pub depth: u32,
    /// Padded pitch in elements.
    pub pitch: u32,
    /// Padded rows in elements.
    pub rows: u32,
    /// Padded depth pitch (`1` unless `Tex3d`).
    pub depth_pitch: u32,
    /// Byte offset of this mip's first block inside its slice (`0` for tail mips).
    pub slice_offset: u64,
    /// Populated when this mip resides inside the smallest-first tail block at offset `0`.
    pub tail: Option<MipTailPlacement>,
}

impl MipLayout {
    /// Packed tightly-linear byte size of one depth/array slice of this mip (`width * height * element_bytes`).
    #[inline]
    pub const fn linear_slice_bytes(self, element_bytes: u32) -> usize {
        (self.width as usize) * (self.height as usize) * (element_bytes as usize)
    }

    /// Packed tightly-linear byte size of the entire mip across its `depth` slices.
    #[inline]
    pub const fn linear_total_bytes(self, element_bytes: u32) -> usize {
        self.linear_slice_bytes(element_bytes) * (self.depth as usize)
    }
}

/// Complete GFX10.3 smallest-first XG surface layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SurfaceLayout {
    /// Validated input description.
    pub desc: SurfaceDesc,
    /// Block extent in elements (`[pitch_align, 1, 1]` for linear).
    pub block_extent: [u32; 3],
    /// `true` when 3D blocks span `block_extent[2]` depth slices.
    pub thick: bool,
    /// Number of independent chains (array slices, thick depth slabs, or thin 3D slices).
    pub slices: u32,
    /// Byte stride of one slice's full mip chain.
    pub slice_bytes: u64,
    /// Total byte size of the surface (`slice_bytes * slices`).
    pub total_bytes: u64,
    /// Required base address alignment in bytes (`256`, `4096`, or `65536`).
    pub alignment: u64,
    /// First mip stored in the tail block at offset `0` (`desc.mip_levels` if no tail).
    pub first_tail_mip: u32,
    /// Per-mip layout records indexed `0..desc.mip_levels`.
    pub mips: Vec<MipLayout>,
    pub(super) pattern: &'static SwizzlePattern,
}

const MAX_MIPS: u32 = 16;
const MAX_EXTENT: u32 = 1 << 14;
const BLOCK_256_2D: [[u32; 2]; 5] = [[16, 16], [16, 8], [8, 8], [8, 4], [4, 4]];
const BLOCK_256_3D: [[u32; 3]; 5] = [[8, 4, 8], [4, 4, 8], [4, 4, 4], [4, 2, 4], [2, 2, 4]];
const BLOCK_1K_3D: [[u32; 3]; 5] = [[16, 8, 8], [8, 8, 8], [8, 8, 4], [8, 4, 4], [4, 4, 4]];

#[inline]
fn mip_dim(texels: u32, mip: u32, block: u32) -> u32 {
    (texels >> mip).max(1).div_ceil(block)
}

#[inline]
fn padded_mip_dim(texels: u32, mip: u32, block: u32) -> u32 {
    texels.max(1).div_ceil(block).div_ceil(1u32 << mip)
}

impl SurfaceLayout {
    /// Computes the exact GFX10.3 smallest-first XG layout for `desc`.
    pub fn compute(desc: SurfaceDesc) -> Result<Self, TextureError> {
        let valid = desc.swizzle.is_valid()
            && (1..=MAX_EXTENT).contains(&desc.width)
            && (1..=MAX_EXTENT).contains(&desc.height)
            && (1..=MAX_EXTENT).contains(&desc.depth_or_layers)
            && (1..=MAX_MIPS).contains(&desc.mip_levels)
            && desc.element_bytes.is_power_of_two()
            && desc.element_bytes <= 16
            && matches!(desc.block_dim, 1 | 4)
            && desc.samples.is_power_of_two()
            && desc.samples <= 8
            && (desc.samples == 1
                || (desc.dimension == SurfaceDimension::Tex2d
                    && desc.mip_levels == 1
                    && desc.swizzle != SwizzleMode::Linear))
            && (desc.dimension != SurfaceDimension::Tex1d || desc.height == 1)
            && (desc.dimension != SurfaceDimension::Tex3d
                || matches!(desc.swizzle.raw_code(), 0 | 5 | 9 | 17 | 21 | 24..=27));
        if !valid {
            return Err(TextureError::InvalidLayout(format!(
                "invalid surface desc: {desc:?}"
            )));
        }

        let block_log2 = desc.swizzle.block_log2();
        if block_log2 == 0 {
            Ok(Self::compute_linear(desc))
        } else {
            Ok(Self::compute_tiled(desc, block_log2))
        }
    }

    fn compute_linear(d: SurfaceDesc) -> Self {
        let bpe = u64::from(d.element_bytes);
        let pitch_align = 256 / d.element_bytes;
        let is_3d = d.dimension == SurfaceDimension::Tex3d;
        let mut mips = Vec::with_capacity(d.mip_levels as usize);
        let mut offset = 0u64;
        for i in (0..d.mip_levels).rev() {
            let rows = padded_mip_dim(d.height, i, d.block_dim);
            let pitch = padded_mip_dim(d.width, i, d.block_dim).next_multiple_of(pitch_align);
            mips.push(MipLayout {
                width: mip_dim(d.width, i, d.block_dim),
                height: mip_dim(d.height, i, d.block_dim),
                depth: if is_3d { mip_dim(d.depth_or_layers, i, 1) } else { 1 },
                pitch,
                rows,
                depth_pitch: if is_3d { d.depth_or_layers } else { 1 },
                slice_offset: offset,
                tail: None,
            });
            offset += u64::from(pitch) * u64::from(rows) * bpe;
        }
        mips.reverse();
        Self {
            desc: d,
            block_extent: [pitch_align, 1, 1],
            thick: false,
            slices: d.depth_or_layers,
            slice_bytes: offset,
            total_bytes: offset * u64::from(d.depth_or_layers),
            alignment: 256,
            first_tail_mip: d.mip_levels,
            mips,
            pattern: &EMPTY_PATTERN,
        }
    }

    fn compute_tiled(d: SurfaceDesc, block_log2: u32) -> Self {
        let element_log2 = d.element_bytes.trailing_zeros();
        let bpe = u64::from(d.element_bytes);
        let block_bytes = 1u64 << block_log2;
        let is_3d = d.dimension == SurfaceDimension::Tex3d;
        let thick = is_3d && (d.swizzle.is_standard() || d.swizzle.is_display());

        let block_extent = if thick {
            let amp = (block_log2 - 10) / 3;
            let rest = (block_log2 - 10) % 3;
            let b = BLOCK_1K_3D[element_log2 as usize];
            [
                b[0] << amp,
                b[1] << (amp + rest / 2),
                b[2] << (amp + u32::from(rest != 0)),
            ]
        } else {
            let samples_log2 = d.samples.trailing_zeros();
            let elements_log2 = block_log2 - element_log2 - samples_log2;
            let wide = (samples_log2 & 1) == 0 || (block_log2 & 1) != 0;
            let w = (elements_log2 + u32::from(wide)) / 2;
            [1 << w, 1 << (elements_log2 - w), 1]
        };

        let aligned_depth = d.depth_or_layers.next_multiple_of(block_extent[2]);
        let mip_depth = |i: u32| if thick { padded_mip_dim(d.depth_or_layers, i, 1) } else { 1 };
        let depth_of = |i: u32| if is_3d { mip_dim(d.depth_or_layers, i, 1) } else { 1 };

        let mut mips = Vec::with_capacity(d.mip_levels as usize);
        let mut first_tail_mip = d.mip_levels;
        let mut slice_bytes = 0u64;

        if d.mip_levels == 1 {
            let w = mip_dim(d.width, 0, d.block_dim);
            let h = mip_dim(d.height, 0, d.block_dim);
            let pitch = w.next_multiple_of(block_extent[0]);
            let rows = h.next_multiple_of(block_extent[1]);
            mips.push(MipLayout {
                width: w,
                height: h,
                depth: depth_of(0),
                pitch,
                rows,
                depth_pitch: if is_3d { aligned_depth } else { 1 },
                slice_offset: 0,
                tail: None,
            });
            slice_bytes = u64::from(pitch) * u64::from(rows) * bpe * u64::from(d.samples);
        } else {
            let mut tail_max = block_extent;
            if thick {
                match block_log2 % 3 {
                    0 => tail_max[1] >>= 1,
                    1 => tail_max[0] >>= 1,
                    _ => tail_max[2] >>= 1,
                }
            } else {
                tail_max[0] >>= 1;
            }
            let effective = if thick {
                block_log2 - (block_log2 - 8) / 3
            } else {
                block_log2
            };
            let max_in_tail = match effective {
                8 => 0,
                9..=11 => 1 + (1 << (effective - 9)),
                _ => effective - 4,
            };
            let mut fixed = tail_max;
            if d.swizzle.is_z_order() && element_log2 <= 1 {
                let b = BLOCK_256_2D[element_log2 as usize];
                fixed[0] /= b[0] / BLOCK_256_2D[2][0];
                fixed[1] /= b[1] / BLOCK_256_2D[2][1];
            }

            let mut mip_block_sizes = Vec::with_capacity(d.mip_levels as usize);
            for i in 0..d.mip_levels {
                let pw = padded_mip_dim(d.width, i, d.block_dim);
                let ph = padded_mip_dim(d.height, i, d.block_dim);
                if pw <= fixed[0] && ph <= fixed[1] && d.mip_levels - i <= max_in_tail {
                    first_tail_mip = i;
                    slice_bytes += block_bytes / u64::from(block_extent[2]);
                    break;
                }
                let pitch = pw.next_multiple_of(block_extent[0]);
                let rows = ph.next_multiple_of(block_extent[1]);
                let dp = mip_depth(i).next_multiple_of(block_extent[2]);
                let one = u64::from(pitch) * u64::from(rows) * bpe;
                slice_bytes += one;
                mip_block_sizes.push(one * u64::from(block_extent[2]));
                mips.push(MipLayout {
                    width: mip_dim(d.width, i, d.block_dim),
                    height: mip_dim(d.height, i, d.block_dim),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if is_3d { dp } else { 1 },
                    slice_offset: 0,
                    tail: None,
                });
            }

            let mut offset = if first_tail_mip < d.mip_levels {
                block_bytes
            } else {
                0
            };
            for i in (0..first_tail_mip as usize).rev() {
                mips[i].slice_offset = offset;
                offset += mip_block_sizes[i];
            }

            let micro = if thick {
                let b = BLOCK_256_3D[element_log2 as usize];
                [b[0], b[1]]
            } else {
                BLOCK_256_2D[element_log2 as usize]
            };
            let (mut pitch, mut rows) = (tail_max[0], tail_max[1]);
            for i in first_tail_mip..d.mip_levels {
                let m = max_in_tail - 1 - (i - first_tail_mip);
                let byte_offset = if m > 6 { 16 << m } else { m << 8 };
                let extract = |from: u32| -> u32 {
                    (0..6).map(|b| ((byte_offset >> (from + 2 * b)) & 1) << b).sum()
                };
                let (mut x, mut y) = (extract(9), extract(8));
                if (block_log2 & 1) != 0 {
                    std::mem::swap(&mut x, &mut y);
                    if (element_log2 & 1) != 0 {
                        y = (y << 1) | (x & 1);
                        x >>= 1;
                    }
                }
                mips.push(MipLayout {
                    width: mip_dim(d.width, i, d.block_dim),
                    height: mip_dim(d.height, i, d.block_dim),
                    depth: depth_of(i),
                    pitch,
                    rows,
                    depth_pitch: if thick {
                        mip_depth(i).next_multiple_of(BLOCK_256_3D[element_log2 as usize][2])
                    } else {
                        1
                    },
                    slice_offset: 0,
                    tail: Some(MipTailPlacement {
                        byte_offset,
                        origin_x: x * micro[0],
                        origin_y: y * micro[1],
                    }),
                });
                pitch = (pitch >> 1).max(micro[0]);
                rows = (rows >> 1).max(micro[1]);
            }
        }

        let slab = if thick { u64::from(block_extent[2]) } else { 1 };
        let slice_bytes = slice_bytes * slab;
        let slices = aligned_depth / block_extent[2];
        let addressable = d.swizzle.supports_cpu_addressing() && d.samples == 1;
        let pattern = if addressable {
            let kind = if thick {
                2
            } else {
                usize::from(d.swizzle.is_display())
            };
            shared_pattern(kind, element_log2, block_log2)
        } else {
            &EMPTY_PATTERN
        };

        Self {
            desc: d,
            block_extent,
            thick,
            slices,
            slice_bytes,
            total_bytes: slice_bytes * u64::from(slices),
            alignment: block_bytes,
            first_tail_mip,
            mips,
            pattern,
        }
    }
}

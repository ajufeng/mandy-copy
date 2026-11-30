//! ABI structures, format plane classification, swizzle selection, and `vk-textures` layout
//! mapping for `xg_xs.dll` (`IXGTextureAddressComputer`).

use std::mem::{offset_of, size_of};

use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

/// Xbox layout bit marking an explicit GFX10 swizzle mode (`0x100 | mode`).
pub const XG_LAYOUT_SWIZZLED_FLAG: u32 = 0x100;
/// Row-major (`D3D12_TEXTURE_LAYOUT_ROW_MAJOR = 1`).
pub const XG_LAYOUT_ROW_MAJOR: u32 = 1;
/// Resource dimension constants (`D3D12_RESOURCE_DIMENSION`).
pub const XG_DIMENSION_TEXTURE1D: u32 = 2;
pub const XG_DIMENSION_TEXTURE2D: u32 = 3;
pub const XG_DIMENSION_TEXTURE3D: u32 = 4;
/// Resource flag bits (`D3D12_RESOURCE_FLAGS` + console display flag).
pub const XG_FLAG_ALLOW_RENDER_TARGET: u32 = 0x01;
pub const XG_FLAG_ALLOW_DEPTH_STENCIL: u32 = 0x02;
pub const XG_FLAG_TEXTURE_DISPLAY: u32 = 0x0800_0000;

pub(crate) const XG_MAX_MIPS: usize = 15;
pub(crate) const XG_TILE_BYTES: u64 = 65_536;

/// Win64 ABI layout of `D3D12_RESOURCE_DESC` passed to `xg_xs.dll` (56 bytes, `layout` at `+0x2C`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XgResourceDesc {
    pub dimension: u32,
    pub _pad0: u32,
    pub alignment: u64,
    pub width: u64,
    pub height: u32,
    pub depth_or_array: u16,
    pub mip_levels: u16,
    pub format: u32,
    pub sample_count: u32,
    pub sample_quality: u32,
    pub layout: u32,
    pub flags: u32,
    pub _pad1: u32,
}

/// Per-mip layout entry inside [`XgPlaneLayout`] (112 bytes / `0x70`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XgMipLayout {
    pub size: u64,
    pub offset: u64,
    pub slice_bytes: u64,
    pub pitch_texels: u32,
    pub pitch_bytes: u32,
    pub alignment: u32,
    pub padded_width: u32,
    pub padded_height: u32,
    pub padded_depth: u32,
    pub width_elements: u32,
    pub height_elements: u32,
    pub width_texels: u32,
    pub height_texels: u32,
    pub depth: u32,
    pub samples: u32,
    pub swizzle: u32,
    pub reserved0: u32,
    pub bank_rotation: [u64; 2],
    pub tile_depth: u32,
    pub in_tail: u32,
    pub tail_position: u32,
    pub reserved1: u32,
}

/// Per-plane layout entry inside [`XgResourceLayout`] (1736 bytes / `0x6C8`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XgPlaneLayout {
    pub usage: u32,
    pub reserved0: u32,
    pub size: u64,
    pub slice_bytes: u64,
    pub offset: u64,
    pub alignment: u64,
    pub element_bytes: u32,
    pub standard_mips: u32,
    pub tail_mips: u32,
    pub reserved1: u32,
    pub mips: [XgMipLayout; XG_MAX_MIPS],
}

impl Default for XgPlaneLayout {
    fn default() -> Self {
        Self {
            usage: 0,
            reserved0: 0,
            size: 0,
            slice_bytes: 0,
            offset: 0,
            alignment: 0,
            element_bytes: 0,
            standard_mips: 0,
            tail_mips: 0,
            reserved1: 0,
            mips: [XgMipLayout::default(); XG_MAX_MIPS],
        }
    }
}

/// Slot 2 (`GetResourceLayout`) output ABI structure (6976 bytes / `0x1B40`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XgResourceLayout {
    pub size: u64,
    pub alignment: u64,
    pub mips: u32,
    pub planes: u32,
    pub plane: [XgPlaneLayout; 4],
    pub dimension: u32,
    pub reserved: u32,
}

/// Slot 10 (`GetResourceTiling`) packed mip descriptor (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XgPackedMipDesc {
    pub num_standard_mips: u8,
    pub num_packed_mips: u8,
    pub reserved: u16,
    pub num_tiles_for_packed_mips: u32,
    pub start_tile_index_in_overall_resource: u32,
}

/// Slot 10 (`GetResourceTiling`) tile shape in texels (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XgTileShape {
    pub width_in_texels: u32,
    pub height_in_texels: u32,
    pub depth_in_texels: u32,
}

/// Slot 10 (`GetResourceTiling`) per-subresource tiling entry (12 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XgSubresourceTiling {
    pub width_in_tiles: u32,
    pub height_in_tiles: u16,
    pub depth_in_tiles: u16,
    pub start_tile_index_in_overall_resource: u32,
}

const _: () = {
    assert!(size_of::<XgResourceDesc>() == 0x38);
    assert!(offset_of!(XgResourceDesc, layout) == 0x2C);
    assert!(size_of::<XgMipLayout>() == 0x70);
    assert!(offset_of!(XgMipLayout, bank_rotation) == 0x50);
    assert!(size_of::<XgPlaneLayout>() == 0x6C8);
    assert!(offset_of!(XgPlaneLayout, mips) == 0x38);
    assert!(size_of::<XgResourceLayout>() == 0x1B40);
    assert!(offset_of!(XgResourceLayout, dimension) == 0x1B38);
    assert!(size_of::<XgPackedMipDesc>() == 12);
    assert!(size_of::<XgTileShape>() == 12);
    assert!(size_of::<XgSubresourceTiling>() == 12);
};

#[derive(Clone, Copy)]
struct FormatPlanes {
    plane0_bytes: u32,
    block_dim: u32,
    has_stencil_plane: bool,
}

fn dxgi_format_planes(format: u32) -> Option<FormatPlanes> {
    let fp = match format {
        1..=4 => FormatPlanes { plane0_bytes: 16, block_dim: 1, has_stencil_plane: false },
        9..=18 => FormatPlanes { plane0_bytes: 8, block_dim: 1, has_stencil_plane: false },
        19..=22 => FormatPlanes { plane0_bytes: 4, block_dim: 1, has_stencil_plane: true },
        23..=43 => FormatPlanes { plane0_bytes: 4, block_dim: 1, has_stencil_plane: false },
        44..=47 => FormatPlanes { plane0_bytes: 4, block_dim: 1, has_stencil_plane: true },
        48..=59 => FormatPlanes { plane0_bytes: 2, block_dim: 1, has_stencil_plane: false },
        60..=65 => FormatPlanes { plane0_bytes: 1, block_dim: 1, has_stencil_plane: false },
        67 => FormatPlanes { plane0_bytes: 4, block_dim: 1, has_stencil_plane: false },
        70..=72 => FormatPlanes { plane0_bytes: 8, block_dim: 4, has_stencil_plane: false },
        73..=78 => FormatPlanes { plane0_bytes: 16, block_dim: 4, has_stencil_plane: false },
        79..=81 => FormatPlanes { plane0_bytes: 8, block_dim: 4, has_stencil_plane: false },
        82..=84 => FormatPlanes { plane0_bytes: 16, block_dim: 4, has_stencil_plane: false },
        85 | 86 => FormatPlanes { plane0_bytes: 2, block_dim: 1, has_stencil_plane: false },
        87..=93 => FormatPlanes { plane0_bytes: 4, block_dim: 1, has_stencil_plane: false },
        94..=99 => FormatPlanes { plane0_bytes: 16, block_dim: 4, has_stencil_plane: false },
        115 => FormatPlanes { plane0_bytes: 2, block_dim: 1, has_stencil_plane: false },
        116 | 117 => FormatPlanes { plane0_bytes: 4, block_dim: 1, has_stencil_plane: false },
        118..=120 => FormatPlanes { plane0_bytes: 2, block_dim: 1, has_stencil_plane: true },
        _ => return None,
    };
    Some(fp)
}

/// Selects the GFX10 hardware swizzle mode code for `desc`.
pub fn select_swizzle_mode_code(desc: &XgResourceDesc) -> u32 {
    if desc.layout == XG_LAYOUT_ROW_MAJOR {
        return SwizzleMode::Linear.raw_code();
    }
    if (desc.layout & !0x1Fu32) == XG_LAYOUT_SWIZZLED_FLAG {
        return desc.layout & 0x1Fu32;
    }
    if (desc.flags & XG_FLAG_ALLOW_DEPTH_STENCIL) != 0 {
        return SwizzleMode::Sw64KbZX.raw_code();
    }
    if (desc.flags & XG_FLAG_TEXTURE_DISPLAY) != 0 {
        return SwizzleMode::Sw64KbD.raw_code();
    }
    if (desc.flags & XG_FLAG_ALLOW_RENDER_TARGET) != 0 {
        return SwizzleMode::Sw64KbRX.raw_code();
    }
    if desc.dimension >= XG_DIMENSION_TEXTURE2D {
        SwizzleMode::Sw4KbS.raw_code()
    } else {
        SwizzleMode::Linear.raw_code()
    }
}

fn tail_swizzle_code(swizzle: u32) -> u32 {
    match swizzle {
        2 | 6 | 10 | 18 | 22 | 26 => SwizzleMode::Sw256BD.raw_code(),
        23 | 27 => 3,
        24 => 24,
        _ => SwizzleMode::Sw256BS.raw_code(),
    }
}

pub(crate) struct XgPlane {
    pub(crate) layout: SurfaceLayout,
    pub(crate) offset: u64,
    pub(crate) usage: u32,
}

pub(crate) fn build_planes(desc: &XgResourceDesc) -> Option<(Vec<XgPlane>, u64, u64)> {
    let dimension = match desc.dimension {
        XG_DIMENSION_TEXTURE1D => SurfaceDimension::Tex1d,
        XG_DIMENSION_TEXTURE2D => SurfaceDimension::Tex2d,
        XG_DIMENSION_TEXTURE3D => SurfaceDimension::Tex3d,
        _ => return None,
    };
    if desc.width == 0 || desc.width > 16_384 || desc.height == 0 || desc.height > 16_384 {
        return None;
    }
    if desc.layout > XG_LAYOUT_ROW_MAJOR && (desc.layout & !0x1Fu32) != XG_LAYOUT_SWIZZLED_FLAG {
        return None;
    }
    let fp = dxgi_format_planes(desc.format)?;
    if dimension == SurfaceDimension::Tex1d && (desc.height != 1 || fp.block_dim != 1) {
        return None;
    }
    let width = desc.width as u32;
    let height = desc.height;
    let depth_or_layers = if desc.depth_or_array == 0 {
        1u32
    } else {
        u32::from(desc.depth_or_array)
    };
    let max_dim = width
        .max(height)
        .max(if dimension == SurfaceDimension::Tex3d {
            depth_or_layers
        } else {
            1
        });
    let full_mips = 32 - max_dim.leading_zeros();
    let mip_levels = if desc.mip_levels == 0 {
        full_mips
    } else {
        u32::from(desc.mip_levels)
    };
    if mip_levels == 0 || mip_levels > full_mips || (mip_levels as usize) > XG_MAX_MIPS {
        return None;
    }
    let samples = if desc.sample_count == 0 {
        1u32
    } else {
        desc.sample_count
    };
    let swizzle_code = select_swizzle_mode_code(desc);
    let swizzle = SwizzleMode::from_raw(swizzle_code)?;

    let layout0 = SurfaceLayout::compute(SurfaceDesc {
        dimension,
        width,
        height,
        depth_or_layers,
        mip_levels,
        element_bytes: fp.plane0_bytes,
        block_dim: fp.block_dim,
        samples,
        swizzle,
    })
    .ok()?;

    let is_depth = (desc.flags & XG_FLAG_ALLOW_DEPTH_STENCIL) != 0
        && (fp.has_stencil_plane || mip_levels == 1);
    let mut planes = Vec::with_capacity(if fp.has_stencil_plane { 2 } else { 1 });
    let mut total_size = layout0.total_bytes;
    let mut max_align = layout0.alignment;
    planes.push(XgPlane {
        layout: layout0,
        offset: 0,
        usage: if is_depth { 7 } else { 1 },
    });

    if fp.has_stencil_plane {
        let layout1 = SurfaceLayout::compute(SurfaceDesc {
            dimension,
            width,
            height,
            depth_or_layers,
            mip_levels,
            element_bytes: 1,
            block_dim: 1,
            samples,
            swizzle,
        })
        .ok()?;
        let align1 = layout1.alignment;
        let offset1 = total_size.next_multiple_of(align1);
        total_size = offset1.checked_add(layout1.total_bytes)?;
        max_align = max_align.max(align1);
        planes.push(XgPlane {
            layout: layout1,
            offset: offset1,
            usage: 8,
        });
    }

    Some((planes, total_size, max_align))
}

pub(crate) fn fill_mip_out(
    desc: &XgResourceDesc,
    layout: &SurfaceLayout,
    mip_idx: usize,
) -> XgMipLayout {
    let m = layout.mips[mip_idx];
    let bpe = u64::from(layout.desc.element_bytes);
    let block = layout.desc.block_dim;
    let is_3d = layout.desc.dimension == SurfaceDimension::Tex3d;
    let array = if desc.depth_or_array == 0 {
        1u32
    } else {
        u32::from(desc.depth_or_array)
    };
    let w_texels = ((desc.width >> mip_idx) as u32).max(1);
    let h_texels = (desc.height >> mip_idx).max(1);
    let slice_plain = u64::from(m.pitch) * u64::from(m.rows) * bpe;
    let depth_mult = if is_3d { u64::from(m.depth_pitch) } else { 1 };

    let mut out = XgMipLayout {
        pitch_texels: m.pitch.saturating_mul(block),
        pitch_bytes: m.pitch.saturating_mul(layout.desc.element_bytes),
        padded_width: m.pitch,
        padded_height: m.rows,
        padded_depth: if is_3d { m.depth_pitch } else { array },
        width_elements: m.width,
        height_elements: m.height,
        width_texels: w_texels,
        height_texels: h_texels,
        depth: if is_3d { m.depth } else { array },
        samples: layout.desc.samples,
        tile_depth: layout.block_extent[2],
        ..Default::default()
    };

    if let Some(tail) = m.tail {
        out.in_tail = 1;
        out.alignment = 256;
        out.swizzle = tail_swizzle_code(layout.desc.swizzle.raw_code());
        if layout.thick {
            out.slice_bytes = layout.alignment / u64::from(layout.block_extent[2]);
            out.tail_position = tail.origin_x | (tail.origin_y << 11);
        } else {
            out.offset = u64::from(tail.byte_offset);
            out.slice_bytes = slice_plain;
        }
        out.size = out.slice_bytes.saturating_mul(depth_mult);
    } else {
        out.offset = m.slice_offset;
        out.slice_bytes = slice_plain.saturating_mul(u64::from(layout.desc.samples));
        out.size = out.slice_bytes.saturating_mul(depth_mult);
        out.alignment = layout.alignment as u32;
        out.swizzle = layout.desc.swizzle.raw_code();
    }
    out
}

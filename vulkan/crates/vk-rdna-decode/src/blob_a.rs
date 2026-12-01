//! Xbox pipeline state Blob A register decoder (`CB_TARGET_MASK`, blend, depth, and raster state).
//!
//! Layout measured across vertex-shader pipelines (`380 + 8k` bytes, `k = 0..=5`) and mesh-shader
//! pipelines (`464 + 8k` bytes, `k = 0..=7`, shifted by `+84` bytes after `+0x28`), matching
//! `runtime/src/native_pso.h`.

/// Header tag in word 0 of state blob A (bits 3 and 4 may vary).
pub const STATE_A_TAG: u32 = 0x4005_D800;
const STATE_A_TAG_MASK: u32 = !0x18;

const OFF_SPI_PS_INPUT_ADDR: usize = 0x58;
const OFF_SHADER_MASK: usize = 0x78;
const OFF_COLOR_CONTROL: usize = 0x7C;
const OFF_CLIP_CNTL: usize = 0x9C;
const OFF_MODE_CNTL: usize = 0xA0;
const OFF_POLY_OFFSET_CLAMP: usize = 0xAC;
const OFF_POLY_OFFSET_SCALE: usize = 0xB0;
const OFF_POLY_OFFSET_OFFSET: usize = 0xB4;
const OFF_DEPTH_CONTROL: usize = 0xB8;
const OFF_STENCIL_CONTROL: usize = 0xBC;
const OFF_STENCIL_REF_MASK: usize = 0xC0;
const OFF_STENCIL_REF_MASK_BF: usize = 0xC4;
const OFF_TARGET_MASK: usize = 0xCC;
const OFF_BLEND_BASE: usize = 0xD0;
const MESH_SHIFT: usize = 84;

/// Colour-target registers from state blob A (`CB_SHADER_MASK`, `CB_COLOR_CONTROL`,
/// `CB_TARGET_MASK`, and `CB_BLEND0..7_CONTROL`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlendRegisters {
    /// Effective per-target 4-bit write mask: `0` when `CB_COLOR_CONTROL.MODE [6:4] == 0`
    /// (`CB_DISABLE`), otherwise `shader_mask & cb_target_mask`.
    pub target_mask: u32,
    /// `CB_SHADER_MASK` (`+0x78`): pixel-shader export mask.
    pub shader_mask: u32,
    /// `CB_COLOR_CONTROL` (`+0x7C`): `MODE [6:4]`, `ROP3 [23:16]`.
    pub color_control: u32,
    /// `CB_TARGET_MASK` (`+0xCC`): D3D12 `RenderTargetWriteMask` per target (4 bits/MRT).
    pub cb_target_mask: u32,
    /// `CB_BLEND0..7_CONTROL` (`+0xD0..+0xEC`).
    pub blend: [u32; 8],
}

impl BlendRegisters {
    /// Returns the effective 4-bit RGBA write mask for render target `mrt` (`0..8`).
    #[inline]
    pub const fn mrt_write_mask(&self, mrt: u8) -> u8 {
        mrt_nibble(self.target_mask, mrt)
    }

    /// True if colour buffer writes are disabled (`CB_COLOR_CONTROL.MODE [6:4] == 0`).
    #[inline]
    pub const fn is_cb_disabled(&self) -> bool {
        (self.color_control & 0x70) == 0
    }
}

/// Depth, stencil, and rasterizer registers from state blob A.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthRasterRegisters {
    pub clip_cntl: u32,
    pub mode_cntl: u32,
    pub poly_offset_clamp: u32,
    pub poly_offset_scale: u32,
    pub poly_offset_offset: u32,
    pub depth_control: u32,
    pub stencil_control: u32,
    pub stencil_ref_mask: u32,
    pub stencil_ref_mask_bf: u32,
}

/// Compute the effective 32-bit `CB_TARGET_MASK` from RDNA2 register words.
///
/// Returns `0` when `CB_COLOR_CONTROL.MODE` (bits `[6:4]`) is `0` (`CB_DISABLE`);
/// otherwise returns `cb_shader_mask & cb_target_mask`.
#[inline]
pub const fn effective_cb_target_mask(
    cb_shader_mask: u32,
    cb_color_control: u32,
    cb_target_mask: u32,
) -> u32 {
    if (cb_color_control & 0x70) == 0 {
        0
    } else {
        cb_shader_mask & cb_target_mask
    }
}

/// Extract the 4-bit RGBA write mask for render target `mrt` (`0..8`) from a 32-bit `CB_TARGET_MASK`.
#[inline]
pub const fn mrt_nibble(mask: u32, mrt: u8) -> u8 {
    if mrt >= 8 {
        0
    } else {
        ((mask >> ((mrt as u32) * 4)) & 0xF) as u8
    }
}

fn read_u32(data: &[u8], off: usize) -> Option<u32> {
    let slice = data.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Determine the measured blob A layout shift (`0` for VS pipelines, `84` for MS pipelines).
pub fn state_a_shift(blob: &[u8]) -> Option<usize> {
    let n = blob.len();
    let shift = if (380..=420).contains(&n) && (n - 380).is_multiple_of(8) {
        0
    } else if (464..=520).contains(&n) && (n - 464).is_multiple_of(8) {
        MESH_SHIFT
    } else {
        return None;
    };
    let tag = read_u32(blob, 0)?;
    if (tag & STATE_A_TAG_MASK) != STATE_A_TAG {
        return None;
    }
    Some(shift)
}

/// Decode blend and `CB_TARGET_MASK` registers from state blob A.
pub fn decode_blob_a_blend(blob: &[u8]) -> Option<BlendRegisters> {
    let shift = state_a_shift(blob)?;
    let shader_mask = read_u32(blob, OFF_SHADER_MASK + shift)?;
    let color_control = read_u32(blob, OFF_COLOR_CONTROL + shift)?;
    let cb_target_mask = read_u32(blob, OFF_TARGET_MASK + shift)?;
    let mut blend = [0u32; 8];
    for (i, slot) in blend.iter_mut().enumerate() {
        *slot = read_u32(blob, OFF_BLEND_BASE + shift + 4 * i)?;
    }
    Some(BlendRegisters {
        target_mask: effective_cb_target_mask(shader_mask, color_control, cb_target_mask),
        shader_mask,
        color_control,
        cb_target_mask,
        blend,
    })
}

/// Decode depth, stencil, and rasterizer registers from state blob A.
pub fn decode_blob_a_depth_raster(blob: &[u8]) -> Option<DepthRasterRegisters> {
    let shift = state_a_shift(blob)?;
    Some(DepthRasterRegisters {
        clip_cntl: read_u32(blob, OFF_CLIP_CNTL + shift)?,
        mode_cntl: read_u32(blob, OFF_MODE_CNTL + shift)?,
        poly_offset_clamp: read_u32(blob, OFF_POLY_OFFSET_CLAMP + shift)?,
        poly_offset_scale: read_u32(blob, OFF_POLY_OFFSET_SCALE + shift)?,
        poly_offset_offset: read_u32(blob, OFF_POLY_OFFSET_OFFSET + shift)?,
        depth_control: read_u32(blob, OFF_DEPTH_CONTROL + shift)?,
        stencil_control: read_u32(blob, OFF_STENCIL_CONTROL + shift)?,
        stencil_ref_mask: read_u32(blob, OFF_STENCIL_REF_MASK + shift)?,
        stencil_ref_mask_bf: read_u32(blob, OFF_STENCIL_REF_MASK_BF + shift)?,
    })
}

/// Decode `SPI_PS_INPUT_ADDR` (`+0x58` for VS pipelines, `+0x58 + 84` for MS pipelines) from
/// state blob A.
///
/// Returns `None` when the blob shape is unrecognized, reserved upper bits `[31:16]` are non-zero,
/// or the word is zero (allowing minimal zero-filled synthetic blobs to fall back cleanly).
pub fn decode_blob_a_ps_input_addr(blob: &[u8]) -> Option<u32> {
    let shift = state_a_shift(blob)?;
    let raw = read_u32(blob, OFF_SPI_PS_INPUT_ADDR + shift)?;
    if raw == 0 || (raw & 0xFFFF_0000) != 0 {
        return None;
    }
    Some(raw)
}

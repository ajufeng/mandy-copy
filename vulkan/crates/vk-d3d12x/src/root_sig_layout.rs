//! Clean-room DXBC `RTS0` root-signature parser and Xbox Series console user-SGPR layout packer.
//!
//! Matches the documented Xbox Series console ABI (`docs/d3d12_vulkan.md` §3.5 / D3D-448):
//! - Descriptor table parameters occupy **1 dword** (`ptr32_lo`, high dword forced 0 by console
//!   shaders).
//! - Root CBV/SRV/UAV parameters occupy **2 dwords** (64-bit GPU VA).
//! - Root 32-bit constant parameters occupy `num_32bit_values` dwords.
//! - Graphics root parameters pack sequentially starting at user SGPR **`s8`** (falling back to
//!   `s0` if the packed signature would exceed 32 user SGPRs).
//! - Compute root parameters pack sequentially starting at user SGPR **`s4`** (falling back to
//!   `s0` if the packed signature would exceed 32 user SGPRs).

/// Base user SGPR for Xbox Series console graphics root arguments (`s8`).
pub const CONSOLE_GRAPHICS_ROOT_BASE_SGPR: u32 = 8;
/// Base user SGPR for Xbox Series console compute root arguments (`s4`).
pub const CONSOLE_COMPUTE_ROOT_BASE_SGPR: u32 = 4;
/// Maximum user SGPR window mapped to push constants (`s0..s31`).
const MAX_USER_SGPRS: u32 = 32;

/// Parsed per-parameter SGPR offsets for a root signature on both graphics and compute bind points.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RootSigLayout {
    /// Dword offset (`0..32`) for each parameter when bound to Graphics (`s8` base on console).
    pub gfx_offsets: Vec<u32>,
    /// Dword offset (`0..32`) for each parameter when bound to Compute (`s4` base on console).
    pub cmp_offsets: Vec<u32>,
    /// Number of dwords occupied by each parameter (`1` table, `N` constants, `2` root view).
    pub param_dwords: Vec<u32>,
}

impl RootSigLayout {
    /// Parses a DXBC-wrapped (or raw) `RTS0` root signature blob into console SGPR layouts.
    pub fn parse(blob: &[u8]) -> Option<Self> {
        let rts0 = extract_rts0_payload(blob)?;
        if rts0.len() < 24 {
            return None;
        }
        let version = read_u32_le(rts0, 0)?;
        if version != 1 && version != 2 {
            return None;
        }
        let num_params = read_u32_le(rts0, 4)? as usize;
        let params_off = read_u32_le(rts0, 8)? as usize;
        if num_params > 64 {
            return None;
        }
        let mut param_dwords = Vec::with_capacity(num_params);
        let mut total_dwords = 0u32;
        for i in 0..num_params {
            let entry_off = params_off.checked_add(i.checked_mul(12)?)?;
            let param_type = read_u32_le(rts0, entry_off)?;
            let data_off = read_u32_le(rts0, entry_off + 8)? as usize;
            let dwords = match param_type {
                // D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE (console: 1 dword 32-bit ptr)
                0 => 1,
                // D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS: (shader_reg, reg_space, num_32bit_values)
                1 => read_u32_le(rts0, data_off.checked_add(8)?)?.clamp(1, MAX_USER_SGPRS),
                // D3D12_ROOT_PARAMETER_TYPE_CBV / SRV / UAV (64-bit GPU VA = 2 dwords)
                2..=4 => 2,
                _ => return None,
            };
            param_dwords.push(dwords);
            total_dwords = total_dwords.saturating_add(dwords);
        }

        let gfx_base = if CONSOLE_GRAPHICS_ROOT_BASE_SGPR.saturating_add(total_dwords) <= MAX_USER_SGPRS {
            CONSOLE_GRAPHICS_ROOT_BASE_SGPR
        } else {
            0
        };
        let cmp_base = if CONSOLE_COMPUTE_ROOT_BASE_SGPR.saturating_add(total_dwords) <= MAX_USER_SGPRS {
            CONSOLE_COMPUTE_ROOT_BASE_SGPR
        } else {
            0
        };

        let mut gfx_offsets = Vec::with_capacity(num_params);
        let mut cmp_offsets = Vec::with_capacity(num_params);
        let mut cur = 0u32;
        for &dw in &param_dwords {
            gfx_offsets.push(gfx_base.saturating_add(cur));
            cmp_offsets.push(cmp_base.saturating_add(cur));
            cur = cur.saturating_add(dw);
        }

        Some(Self {
            gfx_offsets,
            cmp_offsets,
            param_dwords,
        })
    }

    /// Returns the packed user-SGPR dword offset for `param_index` on the given bind point.
    #[inline]
    pub fn param_offset(&self, is_compute: bool, param_index: u32) -> Option<u32> {
        let table = if is_compute {
            &self.cmp_offsets
        } else {
            &self.gfx_offsets
        };
        table.get(param_index as usize).copied()
    }
}

/// Resolves the push-constant user-SGPR dword offset for `root_parameter_index`.
///
/// In Xbox console-extended mode (`console_mode == true`), uses the parsed `RTS0` packed console
/// layout (`s8` base for Graphics, `s4` base for Compute); in PC/unit-test mode keeps the fixed
/// `root_parameter_index * fallback_stride` layout from `s0`.
pub fn resolve_param_sgpr_offset(
    console_mode: bool,
    is_compute: bool,
    layout: Option<&RootSigLayout>,
    root_parameter_index: u32,
    fallback_stride: u32,
) -> u32 {
    if !console_mode {
        return root_parameter_index.saturating_mul(fallback_stride);
    }
    if let Some(off) = layout.and_then(|l| l.param_offset(is_compute, root_parameter_index)) {
        return off;
    }
    let base = if is_compute {
        CONSOLE_COMPUTE_ROOT_BASE_SGPR
    } else {
        CONSOLE_GRAPHICS_ROOT_BASE_SGPR
    };
    base.saturating_add(root_parameter_index.saturating_mul(fallback_stride))
}

fn extract_rts0_payload(blob: &[u8]) -> Option<&[u8]> {
    if blob.len() >= 32 && &blob[0..4] == b"DXBC" {
        let chunk_count = read_u32_le(blob, 28)? as usize;
        if chunk_count > 64 {
            return None;
        }
        for i in 0..chunk_count {
            let off_pos = 32usize.checked_add(i.checked_mul(4)?)?;
            let chunk_off = read_u32_le(blob, off_pos)? as usize;
            if chunk_off.checked_add(8)? > blob.len() {
                continue;
            }
            if &blob[chunk_off..chunk_off + 4] == b"RTS0" {
                let chunk_len = read_u32_le(blob, chunk_off + 4)? as usize;
                let data_start = chunk_off + 8;
                let data_end = data_start.checked_add(chunk_len)?;
                if data_end <= blob.len() {
                    return Some(&blob[data_start..data_end]);
                }
            }
        }
        None
    } else if blob.len() >= 24 {
        let ver = read_u32_le(blob, 0)?;
        if ver == 1 || ver == 2 {
            Some(blob)
        } else {
            None
        }
    } else {
        None
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

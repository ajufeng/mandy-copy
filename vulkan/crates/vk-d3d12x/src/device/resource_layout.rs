//! `DeviceX` resource allocation sizing and copyable subresource footprints (slots 25 & 38).

use std::ffi::c_void;
use std::mem::size_of;

use vk_cmd_ir::dxgi_format_element;
use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

use crate::device::{DeviceXObject, is_live_device_ptr};
use crate::ffi::{checked_ref, checked_slice, checked_write, ffi_guard};
use crate::types::{
    D3d12PlacedSubresourceFootprint, D3d12ResourceAllocationInfo, D3d12ResourceDesc,
    D3d12SubresourceFootprint,
};

/// Returns `true` for DXGI depth/stencil formats requiring 512-byte row pitch alignment on Xbox.
#[inline]
pub(crate) const fn is_depth_stencil_format(dxgi_format: u32) -> bool {
    matches!(dxgi_format, 20 | 40 | 45 | 55 | 118..=120)
}

/// Slot 25: `GetResourceAllocationInfo` supporting BOTH:
/// - **Retail Xbox C-ABI `sret`**: `RCX = out`, `RDX = this`.
/// - **MSVC C++ COM `sret`**: `RCX = this`, `RDX = out`.
///
/// Disambiguates via the live `DeviceXObject` address table without ever reading the caller's
/// potentially uninitialized `out` stack buffer (`MaybeUninit::uninit()` sound).
pub(crate) unsafe extern "win64" fn dev_get_resource_allocation_info(
    a0: *mut c_void,
    a1: *mut c_void,
    _visible_mask: u32,
    num_descs: u32,
    p_descs: *const D3d12ResourceDesc,
) -> *mut D3d12ResourceAllocationInfo {
    ffi_guard(std::ptr::null_mut(), || {
        let out = if is_live_device_ptr(a0 as usize) {
            a1.cast::<D3d12ResourceAllocationInfo>()
        } else if is_live_device_ptr(a1 as usize) {
            a0.cast::<D3d12ResourceAllocationInfo>()
        } else {
            return std::ptr::null_mut();
        };
        let invalid = D3d12ResourceAllocationInfo {
            size_in_bytes: u64::MAX,
            alignment: 0,
        };
        let info = if num_descs == 0 {
            invalid
        } else {
            // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
            match unsafe { checked_slice(p_descs, num_descs as usize) } {
                Some(descs) => compute_resource_allocation_info(descs),
                None => invalid,
            }
        };
        // SAFETY: `checked_write` validates non-null and alignment before writing.
        unsafe { checked_write(out, info) };
        out
    })
}

/// Slot 38: `GetCopyableFootprints` (supports `D16S8` DXGI 118–120, 512 B row pitch alignment
/// for depth/stencil formats, 256 B for color textures, upfront subresource bounds checks, and
/// checked arithmetic throughout).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_get_copyable_footprints(
    _this: *mut DeviceXObject,
    p_desc: *const D3d12ResourceDesc,
    first_subresource: u32,
    num_subresources: u32,
    base_offset: u64,
    p_layouts: *mut D3d12PlacedSubresourceFootprint,
    p_num_rows: *mut u32,
    p_row_size_in_bytes: *mut u64,
    p_total_bytes: *mut u64,
) {
    ffi_guard((), || {
        // SAFETY: Validated for non-null and alignment.
        let Some(&desc) = (unsafe { checked_ref(p_desc) }) else {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(p_total_bytes, u64::MAX) };
            return;
        };

        let mips = if desc.mip_levels > 0 {
            u32::from(desc.mip_levels)
        } else {
            effective_mip_levels(&desc)
        };
        let total_subresources: u64 = if desc.dimension == 1 {
            1
        } else {
            let array_slices = if desc.dimension == 4 {
                1u64
            } else {
                u64::from(desc.depth_or_array_size).max(1)
            };
            let planes = if is_depth_stencil_format(desc.format) {
                2u64
            } else {
                1u64
            };
            u64::from(mips)
                .saturating_mul(array_slices)
                .saturating_mul(planes)
        };
        let sub_range_valid = u64::from(first_subresource)
            .checked_add(u64::from(num_subresources))
            .is_some_and(|end| end <= total_subresources);
        let slice_bytes_valid = (num_subresources as usize)
            .checked_mul(size_of::<D3d12PlacedSubresourceFootprint>())
            .is_some_and(|b| b <= isize::MAX as usize);
        if !sub_range_valid || !slice_bytes_valid {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(p_total_bytes, u64::MAX) };
            return;
        }

        let mut offset = base_offset;
        let mut ok = true;
        let mut written_count = 0u32;

        for i in 0..num_subresources {
            let sub = first_subresource.saturating_add(i);
            let mip = (sub % mips).min(63);
            let (elem_bytes, block_dim) = if desc.dimension == 1 {
                (1u64, 1u64)
            } else if let Some(pair) = dxgi_format_element(desc.format) {
                pair
            } else {
                ok = false;
                break;
            };
            let w = (desc.width >> mip).max(1);
            let h = if desc.dimension == 1 {
                1
            } else {
                (u64::from(desc.height) >> mip).max(1)
            };
            let d = if desc.dimension == 4 {
                (u64::from(desc.depth_or_array_size) >> mip).max(1)
            } else {
                1
            };
            let blocks_x = w.div_ceil(block_dim);
            let blocks_y = h.div_ceil(block_dim);
            let Some(row_bytes) = blocks_x.checked_mul(elem_bytes) else {
                ok = false;
                break;
            };
            let row_align = if is_depth_stencil_format(desc.format) {
                512u64
            } else {
                256u64
            };
            let Some(row_pitch) = (if desc.dimension == 1 {
                Some(row_bytes)
            } else {
                row_bytes.checked_next_multiple_of(row_align)
            }) else {
                ok = false;
                break;
            };
            let Some(sub_offset) = (if i == 0 {
                Some(offset)
            } else {
                offset.checked_next_multiple_of(512)
            }) else {
                ok = false;
                break;
            };
            let Some(slice_bytes) = row_pitch.checked_mul(blocks_y) else {
                ok = false;
                break;
            };
            let sub_bytes = if blocks_y == 0 || d == 0 {
                Some(0u64)
            } else {
                slice_bytes
                    .checked_mul(d - 1)
                    .and_then(|a| {
                        row_pitch
                            .checked_mul(blocks_y - 1)
                            .and_then(|b| a.checked_add(b))
                    })
                    .and_then(|c| c.checked_add(row_bytes))
            };
            let (Some(sub_bytes), Ok(w32), Ok(h32), Ok(d32), Ok(pitch32), Ok(rows32)) = (
                sub_bytes,
                u32::try_from(w),
                u32::try_from(h),
                u32::try_from(d),
                u32::try_from(row_pitch),
                u32::try_from(blocks_y),
            ) else {
                ok = false;
                break;
            };
            let Some(next_offset) = sub_offset.checked_add(sub_bytes) else {
                ok = false;
                break;
            };

            if !p_layouts.is_null() && p_layouts.is_aligned() {
                // SAFETY: Caller supplied space for `num_subresources` aligned footprints.
                unsafe {
                    p_layouts
                        .add(i as usize)
                        .write(D3d12PlacedSubresourceFootprint {
                            offset: sub_offset,
                            footprint: D3d12SubresourceFootprint {
                                format: desc.format,
                                width: w32,
                                height: h32,
                                depth: d32,
                                row_pitch: pitch32,
                            },
                        });
                }
            }
            if !p_num_rows.is_null() && p_num_rows.is_aligned() {
                // SAFETY: Caller supplied space for `num_subresources` aligned row counts.
                unsafe { p_num_rows.add(i as usize).write(rows32) };
            }
            if !p_row_size_in_bytes.is_null() && p_row_size_in_bytes.is_aligned() {
                // SAFETY: Caller supplied space for `num_subresources` aligned row sizes.
                unsafe { p_row_size_in_bytes.add(i as usize).write(row_bytes) };
            }
            offset = next_offset;
            written_count = i + 1;
        }

        if !ok {
            // D3D12 spec: zero only the validated entries written before failure and report `u64::MAX`.
            for i in 0..written_count {
                if !p_layouts.is_null() && p_layouts.is_aligned() {
                    // SAFETY: `i < written_count <= num_subresources` validated upfront.
                    unsafe {
                        p_layouts
                            .add(i as usize)
                            .write(D3d12PlacedSubresourceFootprint::default());
                    }
                }
                if !p_num_rows.is_null() && p_num_rows.is_aligned() {
                    // SAFETY: `i < written_count <= num_subresources` validated upfront.
                    unsafe { p_num_rows.add(i as usize).write(0) };
                }
                if !p_row_size_in_bytes.is_null() && p_row_size_in_bytes.is_aligned() {
                    // SAFETY: `i < written_count <= num_subresources` validated upfront.
                    unsafe { p_row_size_in_bytes.add(i as usize).write(0) };
                }
            }
        }
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe {
            checked_write(
                p_total_bytes,
                if ok {
                    offset.saturating_sub(base_offset)
                } else {
                    u64::MAX
                },
            );
        }
    });
}

/// Computes the effective mip level count, expanding `mip_levels == 0` to the full D3D12 mip
/// chain (`floor(log2(max(w, h, d))) + 1`) clamped to `1..=16`.
#[inline]
pub(crate) fn effective_mip_levels(desc: &D3d12ResourceDesc) -> u32 {
    if desc.mip_levels > 0 {
        return u32::from(desc.mip_levels).min(16);
    }
    let w = desc.width.clamp(1, u64::from(u32::MAX)) as u32;
    let h = if desc.dimension >= 3 {
        desc.height.max(1)
    } else {
        1
    };
    let d = if desc.dimension == 4 {
        u32::from(desc.depth_or_array_size).max(1)
    } else {
        1
    };
    let max_dim = w.max(h).max(d).max(1);
    (32 - max_dim.leading_zeros()).clamp(1, 16)
}

/// Resolves the GFX10 [`SwizzleMode`] for a texture [`D3d12ResourceDesc`], matching
/// [`compute_single_allocation`] so resource sizing and CPU subresource copy/swizzle agree.
#[inline]
pub(crate) fn resolve_swizzle_mode(desc: &D3d12ResourceDesc, dim: SurfaceDimension) -> Option<SwizzleMode> {
    match desc.layout {
        0 if dim == SurfaceDimension::Tex1d => Some(SwizzleMode::Linear),
        0 if (desc.flags & 2) != 0 => Some(SwizzleMode::Sw64KbZX),
        0 if (desc.flags & 1) != 0 => Some(SwizzleMode::Sw64KbRX),
        0 => Some(SwizzleMode::Sw4KbS),
        1 => Some(SwizzleMode::Linear),
        l if (l & !0xFF) == 0x100 => SwizzleMode::from_raw(l & 0xFF),
        _ => None,
    }
}

pub(crate) fn compute_single_allocation(desc: &D3d12ResourceDesc) -> Option<D3d12ResourceAllocationInfo> {
    const KIB_64: u64 = 64 * 1024;
    const MIB_4: u64 = 4 * 1024 * 1024;

    if desc.dimension == 1 {
        let align = desc.alignment.max(KIB_64);
        if !align.is_power_of_two() || desc.width == 0 {
            return None;
        }
        return Some(D3d12ResourceAllocationInfo {
            size_in_bytes: desc.width.checked_next_multiple_of(KIB_64)?,
            alignment: align,
        });
    }

    if desc.width == 0 {
        return None;
    }
    let (elem_bytes, block_dim) = dxgi_format_element(desc.format)?;
    let dim = match desc.dimension {
        2 => SurfaceDimension::Tex1d,
        3 => SurfaceDimension::Tex2d,
        4 => SurfaceDimension::Tex3d,
        _ => return None,
    };
    let eff_mips = effective_mip_levels(desc);
    let swizzle_opt = resolve_swizzle_mode(desc, dim);

    if let Some(swizzle) = swizzle_opt
        && (elem_bytes as u32).is_power_of_two()
        && elem_bytes <= 16
    {
        let sdesc = SurfaceDesc {
            dimension: dim,
            width: u32::try_from(desc.width).ok()?,
            height: desc.height.max(1),
            depth_or_layers: u32::from(desc.depth_or_array_size).max(1),
            mip_levels: eff_mips,
            element_bytes: elem_bytes as u32,
            block_dim: block_dim as u32,
            samples: desc.sample_desc.count.max(1),
            swizzle,
        };
        if let Ok(layout) = SurfaceLayout::compute(sdesc) {
            let align = desc.alignment.max(layout.alignment);
            if !align.is_power_of_two() {
                return None;
            }
            return Some(D3d12ResourceAllocationInfo {
                size_in_bytes: layout.total_bytes.checked_next_multiple_of(align)?,
                alignment: align,
            });
        }
    }

    // Fallback for D16S8 (DXGI 118..=120, 3 B/texel), 96-bit RGB, and unmapped console layouts.
    let mips = eff_mips;
    let (depth, slices) = if desc.dimension == 4 {
        (u64::from(desc.depth_or_array_size).max(1), 1u64)
    } else {
        (1u64, u64::from(desc.depth_or_array_size).max(1))
    };
    let mut chain = 0u64;
    for mip in 0..mips {
        let shift = mip.min(63);
        let w = (desc.width >> shift).max(1).div_ceil(block_dim);
        let h = (u64::from(desc.height.max(1)) >> shift)
            .max(1)
            .div_ceil(block_dim);
        let d = (depth >> shift).max(1);
        chain = chain.checked_add(w.checked_mul(h)?.checked_mul(d)?.checked_mul(elem_bytes)?)?;
    }
    let total = chain
        .checked_mul(slices)?
        .checked_mul(u64::from(desc.sample_desc.count.max(1)))?;
    let min_align = if desc.sample_desc.count > 1 {
        MIB_4
    } else {
        KIB_64
    };
    let align = desc.alignment.max(min_align);
    if !align.is_power_of_two() || total == 0 {
        return None;
    }
    Some(D3d12ResourceAllocationInfo {
        size_in_bytes: total.checked_next_multiple_of(align)?,
        alignment: align,
    })
}

pub(crate) fn compute_resource_allocation_info(
    descs: &[D3d12ResourceDesc],
) -> D3d12ResourceAllocationInfo {
    let mut total = 0u64;
    let mut max_align = 0u64;
    for d in descs {
        let Some(info) = compute_single_allocation(d) else {
            return D3d12ResourceAllocationInfo {
                size_in_bytes: u64::MAX,
                alignment: 0,
            };
        };
        max_align = max_align.max(info.alignment);
        let Some(aligned) = total.checked_next_multiple_of(info.alignment) else {
            return D3d12ResourceAllocationInfo {
                size_in_bytes: u64::MAX,
                alignment: 0,
            };
        };
        let Some(end) = aligned.checked_add(info.size_in_bytes) else {
            return D3d12ResourceAllocationInfo {
                size_in_bytes: u64::MAX,
                alignment: 0,
            };
        };
        total = end;
    }
    D3d12ResourceAllocationInfo {
        size_in_bytes: total,
        alignment: max_align,
    }
}

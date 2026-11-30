//! Real CPU <-> subresource copy & swizzle implementation for `ID3D12Resource::WriteToSubresource`
//! (slot 12) and `ID3D12Resource::ReadFromSubresource` (slot 13).
//!
//! Handles:
//! - Buffers (`dimension == 1`) with optional byte-range `D3D12_BOX`.
//! - Linear 1D/2D/3D textures (`SwizzleMode::Linear`, row-wise copy using `SurfaceLayout`).
//! - CPU-addressable GFX10 tiled/swizzled textures (`Sw256BS/D`, `Sw4KbS/D`, `Sw64KbS/D`,
//!   element/block-wise swizzle/deswizzle via `vk_textures::SurfaceLayout::element_offset`).
//! - Non-addressable plane-0 layouts (XOR modes, 96-bit RGB, `D16S8`) using bounds-checked
//!   tightly-packed linear subresource fallback.
//! - Rejects MSAA textures (`sample_desc.count > 1`) and stencil plane (`plane != 0`) with
//!   `E_INVALIDARG`.

use std::ffi::c_void;

use vk_cmd_ir::dxgi_format_element;
use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

use crate::device::resource_layout::{effective_mip_levels, resolve_swizzle_mode};
use crate::ffi::checked_ref;
use crate::objects::{ResourceXInner, ResourceXObject};
use crate::types::{D3d12Box, D3d12ResourceDesc, E_FAIL, E_INVALIDARG, HResult, S_OK};

/// Returns `true` for two-plane DXGI depth+stencil formats (`D32_FLOAT_S8X24_UINT`,
/// `D24_UNORM_S8_UINT`, and Xbox `D16_UNORM_S8_UINT` typeless/dsv/srv).
///
/// Depth-only formats (`D32_FLOAT = 40`, `D16_UNORM = 55`) have only 1 plane in D3D12.
#[inline]
const fn has_stencil_plane(dxgi_format: u32) -> bool {
    matches!(dxgi_format, 20 | 45 | 118..=120)
}

#[derive(Clone, Copy)]
enum TransferDir {
    WriteToResource,
    ReadFromResource,
}

/// Copies `len` bytes between a backing resource pointer and a guest CPU pointer using
/// overlap-safe `std::ptr::copy` (`memmove` semantics) to stay sound even on unified memory.
///
/// # Safety
/// Both `[res_base + res_off, res_base + res_off + len)` and `[cpu_base + cpu_off, cpu_base + cpu_off + len)`
/// must lie within valid readable/writable allocations and `res_off`, `cpu_off` must fit `isize`.
#[inline]
unsafe fn copy_chunk(
    dir: TransferDir,
    res_base: *mut u8,
    res_off: usize,
    cpu_base: *mut u8,
    cpu_off: usize,
    len: usize,
) {
    // SAFETY: Offsets and `len` are bounds-validated against backing & `isize::MAX` by callers.
    unsafe {
        let res_ptr = res_base.add(res_off);
        let cpu_ptr = cpu_base.add(cpu_off);
        match dir {
            TransferDir::WriteToResource => std::ptr::copy(cpu_ptr, res_ptr, len),
            TransferDir::ReadFromResource => std::ptr::copy(res_ptr, cpu_ptr, len),
        }
    }
}

/// Validates and copies a host buffer into `dst_subresource` of `this` (`slot 12`).
///
/// # Safety
/// `this`, `dst_box`, and `src_data` may be null (validated safely); when non-null, `this` must
/// point to a live [`ResourceXObject`], `dst_box` must point to a readable [`D3d12Box`], and
/// `src_data` must be readable across the full transferred region described by `dst_box`,
/// `src_row_pitch`, and `src_depth_pitch`.
pub(crate) unsafe fn write_to_subresource_impl(
    this: *mut ResourceXObject,
    dst_subresource: u32,
    dst_box: *const c_void,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> HResult {
    // SAFETY: Caller upholds pointer validity for `this`, `dst_box`, and `src_data`.
    unsafe {
        transfer_subresource(
            TransferDir::WriteToResource,
            this,
            dst_subresource,
            dst_box,
            src_data.cast_mut(),
            src_row_pitch,
            src_depth_pitch,
        )
    }
}

/// Validates and copies `src_subresource` of `this` into a host buffer (`slot 13`).
///
/// # Safety
/// `this`, `src_box`, and `dst_data` may be null (validated safely); when non-null, `this` must
/// point to a live [`ResourceXObject`], `src_box` must point to a readable [`D3d12Box`], and
/// `dst_data` must be writable across the full transferred region described by `src_box`,
/// `dst_row_pitch`, and `dst_depth_pitch`.
pub(crate) unsafe fn read_from_subresource_impl(
    this: *mut ResourceXObject,
    dst_data: *mut c_void,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
    src_subresource: u32,
    src_box: *const c_void,
) -> HResult {
    // SAFETY: Caller upholds pointer validity for `this`, `src_box`, and `dst_data`.
    unsafe {
        transfer_subresource(
            TransferDir::ReadFromResource,
            this,
            src_subresource,
            src_box,
            dst_data,
            dst_row_pitch,
            dst_depth_pitch,
        )
    }
}

/// Core validated subresource transfer dispatcher.
///
/// # Safety
/// Non-null `this`, `box_ptr`, and `cpu_data` must satisfy the same lifetime and bounds
/// requirements as [`write_to_subresource_impl`] / [`read_from_subresource_impl`].
unsafe fn transfer_subresource(
    dir: TransferDir,
    this: *mut ResourceXObject,
    subresource: u32,
    box_ptr: *const c_void,
    cpu_data: *mut c_void,
    cpu_row_pitch: u32,
    cpu_depth_pitch: u32,
) -> HResult {
    // SAFETY: Validated for non-null and alignment.
    let Some(obj) = (unsafe { checked_ref(this) }) else {
        return E_INVALIDARG;
    };
    if cpu_data.is_null() {
        return E_INVALIDARG;
    }
    let region: Option<D3d12Box> = if box_ptr.is_null() {
        None
    } else {
        // SAFETY: Validated for non-null and alignment.
        let Some(&b) = (unsafe { checked_ref(box_ptr.cast::<D3d12Box>()) }) else {
            return E_INVALIDARG;
        };
        Some(b)
    };

    let res = &obj.inner;
    let Some(res_ptr_void) = res.cpu_map_ptr() else {
        return E_FAIL;
    };
    let Ok(res_size) = usize::try_from(res.size_bytes) else {
        return E_FAIL;
    };
    let backing_len = match res.backing {
        Some(ref buf) => res_size.min(buf.len()),
        None => res_size,
    };
    if backing_len > isize::MAX as usize {
        return E_FAIL;
    }

    let res_base = res_ptr_void.cast::<u8>();
    let cpu_base = cpu_data.cast::<u8>();

    if res.is_buffer() {
        // SAFETY: `res_base` covers `backing_len <= isize::MAX`; `cpu_base` is valid for caller's range.
        unsafe { transfer_buffer(dir, res, subresource, region, res_base, backing_len, cpu_base) }
    } else {
        // SAFETY: `res_base` covers `backing_len <= isize::MAX`; `cpu_base` is valid for caller's range.
        unsafe {
            transfer_texture(
                dir,
                res,
                subresource,
                region,
                res_base,
                backing_len,
                cpu_base,
                cpu_row_pitch,
                cpu_depth_pitch,
            )
        }
    }
}

/// Performs a bounds-checked buffer (`dimension == 1`) subresource transfer.
///
/// # Safety
/// `res_base` must be valid for `backing_len` bytes (`<= isize::MAX`) and `cpu_base` must be
/// readable/writable for the resolved byte range of `region` (or full buffer width when `None`).
unsafe fn transfer_buffer(
    dir: TransferDir,
    res: &ResourceXInner,
    subresource: u32,
    region: Option<D3d12Box>,
    res_base: *mut u8,
    backing_len: usize,
    cpu_base: *mut u8,
) -> HResult {
    if subresource != 0 {
        return E_INVALIDARG;
    }
    let width = res.desc.width;
    let (left, right) = match region {
        None => (0u64, width),
        Some(b) => {
            if b.left > b.right || b.top > b.bottom || b.front > b.back {
                return E_INVALIDARG;
            }
            if u64::from(b.right) > width || b.bottom > 1 || b.back > 1 {
                return E_INVALIDARG;
            }
            if b.left == b.right || b.top == b.bottom || b.front == b.back {
                return S_OK;
            }
            (u64::from(b.left), u64::from(b.right))
        }
    };
    let len_u64 = right - left;
    if len_u64 == 0 {
        return S_OK;
    }
    let (Ok(res_off), Ok(len)) = (usize::try_from(left), usize::try_from(len_u64)) else {
        return E_FAIL;
    };
    if len > isize::MAX as usize || res_off.checked_add(len).is_none_or(|end| end > backing_len) {
        return E_FAIL;
    }
    // SAFETY: `[res_off..res_off+len]` fits `backing_len <= isize::MAX`; guest supplied `cpu_base`
    // for the requested copy range.
    unsafe { copy_chunk(dir, res_base, res_off, cpu_base, 0, len) };
    S_OK
}

/// Validates texture subresource geometry/pitches and dispatches to tiled or linear copy.
///
/// # Safety
/// `res_base` must be valid for `backing_len` bytes (`<= isize::MAX`) and `cpu_base` must be
/// readable/writable for the validated CPU span implied by `region`, `cpu_row_pitch`, and
/// `cpu_depth_pitch`.
#[allow(clippy::too_many_arguments)]
unsafe fn transfer_texture(
    dir: TransferDir,
    res: &ResourceXInner,
    subresource: u32,
    region: Option<D3d12Box>,
    res_base: *mut u8,
    backing_len: usize,
    cpu_base: *mut u8,
    cpu_row_pitch: u32,
    cpu_depth_pitch: u32,
) -> HResult {
    let desc = &res.desc;
    // D3D12 disallows CPU WriteToSubresource/ReadFromSubresource on multisampled textures.
    if desc.sample_desc.count > 1 {
        return E_INVALIDARG;
    }
    let dim = match desc.dimension {
        2 => SurfaceDimension::Tex1d,
        3 => SurfaceDimension::Tex2d,
        4 => SurfaceDimension::Tex3d,
        _ => return E_INVALIDARG,
    };
    let mips = effective_mip_levels(desc);
    let array_slices = if desc.dimension == 4 {
        1u32
    } else {
        u32::from(desc.depth_or_array_size).max(1)
    };
    let planes = if has_stencil_plane(desc.format) {
        2u32
    } else {
        1u32
    };
    let Some(total_subs) = mips
        .checked_mul(array_slices)
        .and_then(|v| v.checked_mul(planes))
    else {
        return E_INVALIDARG;
    };
    if subresource >= total_subs {
        return E_INVALIDARG;
    }
    let mip = subresource % mips;
    let rem = subresource / mips;
    let array_slice = rem % array_slices;
    let plane = rem / array_slices;
    // Only plane 0 is backed by `compute_single_allocation`; reject stencil plane 1 cleanly.
    if plane != 0 {
        return E_INVALIDARG;
    }

    let Some((elem_bytes, block_dim)) = dxgi_format_element(desc.format) else {
        return E_INVALIDARG;
    };

    let shift = mip.min(63);
    let mip_w = (desc.width >> shift).max(1);
    let mip_h = if desc.dimension >= 3 {
        (u64::from(desc.height.max(1)) >> shift).max(1)
    } else {
        1
    };
    let mip_d = if desc.dimension == 4 {
        (u64::from(desc.depth_or_array_size.max(1)) >> shift).max(1)
    } else {
        1
    };

    let (left, right, top, bottom, front, back) = match region {
        None => (0u64, mip_w, 0u64, mip_h, 0u64, mip_d),
        Some(b) => {
            if b.left > b.right || b.top > b.bottom || b.front > b.back {
                return E_INVALIDARG;
            }
            if u64::from(b.right) > mip_w
                || u64::from(b.bottom) > mip_h
                || u64::from(b.back) > mip_d
            {
                return E_INVALIDARG;
            }
            if b.left == b.right || b.top == b.bottom || b.front == b.back {
                return S_OK;
            }
            if block_dim > 1 {
                let left_ok = u64::from(b.left).is_multiple_of(block_dim);
                let top_ok = u64::from(b.top).is_multiple_of(block_dim);
                let right_ok =
                    u64::from(b.right) == mip_w || u64::from(b.right).is_multiple_of(block_dim);
                let bottom_ok =
                    u64::from(b.bottom) == mip_h || u64::from(b.bottom).is_multiple_of(block_dim);
                if !left_ok || !top_ok || !right_ok || !bottom_ok {
                    return E_INVALIDARG;
                }
            }
            (
                u64::from(b.left),
                u64::from(b.right),
                u64::from(b.top),
                u64::from(b.bottom),
                u64::from(b.front),
                u64::from(b.back),
            )
        }
    };

    let (Ok(x0), Ok(y0), Ok(z0)) = (
        u32::try_from(left / block_dim),
        u32::try_from(top / block_dim),
        u32::try_from(front),
    ) else {
        return E_INVALIDARG;
    };
    let bx_count = (right - left).div_ceil(block_dim);
    let by_count = (bottom - top).div_ceil(block_dim);
    let z_count = back - front;

    let Some(copy_row_bytes) = bx_count.checked_mul(elem_bytes) else {
        return E_INVALIDARG;
    };
    if by_count > 1 && cpu_row_pitch != 0 && u64::from(cpu_row_pitch) < copy_row_bytes {
        return E_INVALIDARG;
    }
    let eff_row_pitch = if cpu_row_pitch == 0 {
        copy_row_bytes
    } else {
        u64::from(cpu_row_pitch)
    };
    // When `by_count == 1`, `eff_row_pitch` is unused for row stepping, so each Z slice still
    // occupies at least `copy_row_bytes` (preventing consecutive Z-slice overlap).
    let Some(min_slice_bytes) = (if by_count == 1 {
        Some(copy_row_bytes)
    } else {
        eff_row_pitch.checked_mul(by_count)
    }) else {
        return E_INVALIDARG;
    };
    if z_count > 1 && cpu_depth_pitch != 0 && u64::from(cpu_depth_pitch) < min_slice_bytes {
        return E_INVALIDARG;
    }
    let eff_depth_pitch = if cpu_depth_pitch == 0 {
        min_slice_bytes
    } else {
        u64::from(cpu_depth_pitch)
    };

    // Validate the entire CPU transfer span fits inside `isize::MAX` before any pointer arithmetic.
    let cpu_span = z_count
        .checked_sub(1)
        .and_then(|z_last| z_last.checked_mul(eff_depth_pitch))
        .and_then(|z_off| {
            by_count
                .checked_sub(1)
                .and_then(|y_last| y_last.checked_mul(eff_row_pitch))
                .and_then(|y_off| z_off.checked_add(y_off))
        })
        .and_then(|base| base.checked_add(copy_row_bytes));
    if cpu_span.is_none_or(|span| usize::try_from(span).is_err() || span > isize::MAX as u64) {
        return E_INVALIDARG;
    }

    // Attempt exact GFX10 SurfaceLayout addressing (linear or CPU-addressable tiled).
    if (elem_bytes as u32).is_power_of_two()
        && elem_bytes <= 16
        && let Some(swizzle) = resolve_swizzle_mode(desc, dim)
        && let Ok(width32) = u32::try_from(desc.width)
    {
        let sdesc = SurfaceDesc {
            dimension: dim,
            width: width32,
            height: desc.height.max(1),
            depth_or_layers: u32::from(desc.depth_or_array_size).max(1),
            mip_levels: mips,
            element_bytes: elem_bytes as u32,
            block_dim: block_dim as u32,
            samples: desc.sample_desc.count.max(1),
            swizzle,
        };
        if let Ok(layout) = SurfaceLayout::compute(sdesc)
            && layout.is_addressable()
        {
            // SAFETY: `cpu_span <= isize::MAX` and `backing_len <= isize::MAX` validated above;
            // caller guarantees `res_base` and `cpu_base` cover those spans.
            return unsafe {
                transfer_with_surface_layout(
                    dir,
                    &layout,
                    desc.dimension == 4,
                    mip,
                    array_slice,
                    x0,
                    y0,
                    z0,
                    bx_count as u32,
                    by_count as u32,
                    z_count as u32,
                    elem_bytes as usize,
                    copy_row_bytes as usize,
                    eff_row_pitch as usize,
                    eff_depth_pitch as usize,
                    res_base,
                    backing_len,
                    cpu_base,
                )
            };
        }
    }

    // Fallback tightly-packed linear subresource addressing for XOR modes, 96-bit RGB, D16S8, etc.
    // SAFETY: `cpu_span <= isize::MAX` and `backing_len <= isize::MAX` validated above;
    // caller guarantees `res_base` and `cpu_base` cover those spans.
    unsafe {
        transfer_fallback_linear(
            dir,
            desc,
            mips,
            mip,
            array_slice,
            elem_bytes,
            block_dim,
            u64::from(x0),
            u64::from(y0),
            u64::from(z0),
            by_count,
            z_count,
            copy_row_bytes as usize,
            eff_row_pitch as usize,
            eff_depth_pitch as usize,
            res_base,
            backing_len,
            cpu_base,
        )
    }
}

/// Transfers a validated box using exact GFX10 [`SurfaceLayout::element_offset`] addressing.
///
/// # Safety
/// `res_base` must be valid for `backing_len` bytes (`<= isize::MAX`) and `cpu_base` must be
/// valid for `(z_count - 1) * eff_depth_pitch + (by_count - 1) * eff_row_pitch + copy_row_bytes`
/// bytes (`<= isize::MAX`).
#[allow(clippy::too_many_arguments)]
unsafe fn transfer_with_surface_layout(
    dir: TransferDir,
    layout: &SurfaceLayout,
    is_3d: bool,
    mip: u32,
    array_slice: u32,
    x0: u32,
    y0: u32,
    z0: u32,
    bx_count: u32,
    by_count: u32,
    z_count: u32,
    elem_bytes: usize,
    copy_row_bytes: usize,
    eff_row_pitch: usize,
    eff_depth_pitch: usize,
    res_base: *mut u8,
    backing_len: usize,
    cpu_base: *mut u8,
) -> HResult {
    let is_linear = layout.desc.swizzle == SwizzleMode::Linear;
    for dz in 0..z_count {
        let slice_z = if is_3d { z0 + dz } else { array_slice };
        let cpu_z_off = (dz as usize) * eff_depth_pitch;
        for dy in 0..by_count {
            let cpu_row_off = cpu_z_off + (dy as usize) * eff_row_pitch;
            if is_linear {
                let Ok(gpu_off_u64) = layout.element_offset(mip, x0, y0 + dy, slice_z) else {
                    return E_FAIL;
                };
                let Ok(gpu_off) = usize::try_from(gpu_off_u64) else {
                    return E_FAIL;
                };
                if gpu_off
                    .checked_add(copy_row_bytes)
                    .is_none_or(|end| end > backing_len)
                {
                    return E_FAIL;
                }
                // SAFETY: `gpu_off + copy_row_bytes <= backing_len` and `cpu_span <= isize::MAX`.
                unsafe { copy_chunk(dir, res_base, gpu_off, cpu_base, cpu_row_off, copy_row_bytes) };
            } else {
                for dx in 0..bx_count {
                    let Ok(gpu_off_u64) = layout.element_offset(mip, x0 + dx, y0 + dy, slice_z)
                    else {
                        return E_FAIL;
                    };
                    let Ok(gpu_off) = usize::try_from(gpu_off_u64) else {
                        return E_FAIL;
                    };
                    if gpu_off
                        .checked_add(elem_bytes)
                        .is_none_or(|end| end > backing_len)
                    {
                        return E_FAIL;
                    }
                    let cpu_off = cpu_row_off + (dx as usize) * elem_bytes;
                    // SAFETY: `gpu_off + elem_bytes <= backing_len` and `cpu_span <= isize::MAX`.
                    unsafe { copy_chunk(dir, res_base, gpu_off, cpu_base, cpu_off, elem_bytes) };
                }
            }
        }
    }
    S_OK
}

/// Transfers a validated box using tightly-packed linear subresource fallback layout.
///
/// # Safety
/// `res_base` must be valid for `backing_len` bytes (`<= isize::MAX`) and `cpu_base` must be
/// valid for `(z_count - 1) * eff_depth_pitch + (by_count - 1) * eff_row_pitch + copy_row_bytes`
/// bytes (`<= isize::MAX`).
#[allow(clippy::too_many_arguments)]
unsafe fn transfer_fallback_linear(
    dir: TransferDir,
    desc: &D3d12ResourceDesc,
    mips: u32,
    target_mip: u32,
    array_slice: u32,
    elem_bytes: u64,
    block_dim: u64,
    x0: u64,
    y0: u64,
    z0: u64,
    by_count: u64,
    z_count: u64,
    copy_row_bytes: usize,
    eff_row_pitch: usize,
    eff_depth_pitch: usize,
    res_base: *mut u8,
    backing_len: usize,
    cpu_base: *mut u8,
) -> HResult {
    let depth_base = if desc.dimension == 4 {
        u64::from(desc.depth_or_array_size).max(1)
    } else {
        1u64
    };
    let mut chain_bytes = 0u64;
    let mut mip_offset = 0u64;
    let mut mip_row_stride = 0u64;
    let mut mip_slice_stride = 0u64;
    for m in 0..mips {
        let s = m.min(63);
        let bw = (desc.width >> s).max(1).div_ceil(block_dim);
        let bh = if desc.dimension >= 3 {
            (u64::from(desc.height.max(1)) >> s)
                .max(1)
                .div_ceil(block_dim)
        } else {
            1
        };
        let bd = (depth_base >> s).max(1);
        let Some(row_stride) = bw.checked_mul(elem_bytes) else {
            return E_FAIL;
        };
        let Some(slice_stride) = row_stride.checked_mul(bh) else {
            return E_FAIL;
        };
        let Some(mip_bytes) = slice_stride.checked_mul(bd) else {
            return E_FAIL;
        };
        if m == target_mip {
            mip_offset = chain_bytes;
            mip_row_stride = row_stride;
            mip_slice_stride = slice_stride;
        }
        let Some(next) = chain_bytes.checked_add(mip_bytes) else {
            return E_FAIL;
        };
        chain_bytes = next;
    }

    let Some(sub_base) = u64::from(array_slice)
        .checked_mul(chain_bytes)
        .and_then(|s| s.checked_add(mip_offset))
    else {
        return E_FAIL;
    };
    let Some(x_byte_off) = x0.checked_mul(elem_bytes) else {
        return E_FAIL;
    };

    for dz in 0..z_count {
        let Some(z_off) = z0
            .checked_add(dz)
            .and_then(|z| z.checked_mul(mip_slice_stride))
        else {
            return E_FAIL;
        };
        let cpu_z_off = (dz as usize) * eff_depth_pitch;
        for dy in 0..by_count {
            let Some(gpu_off_u64) = y0
                .checked_add(dy)
                .and_then(|y| y.checked_mul(mip_row_stride))
                .and_then(|y_off| {
                    sub_base
                        .checked_add(z_off)?
                        .checked_add(y_off)?
                        .checked_add(x_byte_off)
                })
            else {
                return E_FAIL;
            };
            let Ok(gpu_off) = usize::try_from(gpu_off_u64) else {
                return E_FAIL;
            };
            if gpu_off
                .checked_add(copy_row_bytes)
                .is_none_or(|end| end > backing_len)
            {
                return E_FAIL;
            }
            let cpu_off = cpu_z_off + (dy as usize) * eff_row_pitch;
            // SAFETY: `gpu_off + copy_row_bytes <= backing_len` and `cpu_span <= isize::MAX`.
            unsafe { copy_chunk(dir, res_base, gpu_off, cpu_base, cpu_off, copy_row_bytes) };
        }
    }
    S_OK
}

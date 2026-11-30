//! Native Linux x86-64 **`extern "win64"`** `xg_xs.dll` shim (`XGCreateTextureComputer`,
//! `XGSuggestSwizzleMode`, and `IXGTextureAddressComputer` COM vtable) backed directly by
//! `vk_textures::layout::SurfaceLayout`.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};

use vk_d3d12x::{
    E_FAIL, E_INVALIDARG, E_NOTIMPL, E_POINTER, HResult, RawVtable, S_OK, VtableSlot,
};
use vk_textures::SurfaceDimension;

use crate::abi::{checked_mut, checked_ref, checked_write, hle_ffi_guard};
use crate::xbox_shims_dispatch::xg_xs_abi::{
    XG_DIMENSION_TEXTURE1D, XG_DIMENSION_TEXTURE3D, XG_LAYOUT_SWIZZLED_FLAG, XG_MAX_MIPS,
    XG_TILE_BYTES, XgPackedMipDesc, XgPlane, XgResourceDesc, XgResourceLayout,
    XgSubresourceTiling, XgTileShape, build_planes, fill_mip_out, select_swizzle_mode_code,
};

fn ranges_overlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) -> Option<bool> {
    let a_end = a_start.checked_add(a_len)?;
    let b_end = b_start.checked_add(b_len)?;
    if a_len == 0 || b_len == 0 {
        return Some(false);
    }
    Some(a_start < b_end && b_start < a_end)
}

/// Vtable type for `IXGTextureAddressComputer` (32 slots, no `QueryInterface` at slot 0).
pub type XgComputerVtable = RawVtable<32>;

/// COM-layout object for `IXGTextureAddressComputer`.
#[repr(C)]
pub struct XgTextureComputerObject {
    pub vtable: *const XgComputerVtable,
    refs: AtomicU32,
    available: bool,
    desc: XgResourceDesc,
    planes: Vec<XgPlane>,
    total_size: u64,
    alignment: u64,
}

// SAFETY: `UNAVAILABLE_COMPUTER` is immutable after construction (`available == false`, empty
// `planes`, refcount never decremented to zero).
unsafe impl Sync for XgTextureComputerObject {}

static UNAVAILABLE_COMPUTER: XgTextureComputerObject = XgTextureComputerObject {
    vtable: &XG_COMPUTER_VTABLE,
    refs: AtomicU32::new(1),
    available: false,
    desc: XgResourceDesc {
        dimension: 0,
        _pad0: 0,
        alignment: 0,
        width: 0,
        height: 0,
        depth_or_array: 0,
        mip_levels: 0,
        format: 0,
        sample_count: 0,
        sample_quality: 0,
        layout: 0,
        flags: 0,
        _pad1: 0,
    },
    planes: Vec::new(),
    total_size: 0,
    alignment: 0,
};

unsafe extern "win64" fn xg_add_ref(this: *mut XgTextureComputerObject) -> u32 {
    hle_ffi_guard(1, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        if !obj.available {
            return 1;
        }
        obj.refs.fetch_add(1, Ordering::Relaxed).saturating_add(1)
    })
}

unsafe extern "win64" fn xg_release(this: *mut XgTextureComputerObject) -> u32 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        if !obj.available {
            return 1;
        }
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            // SAFETY: Allocated by `Box::into_raw` in `XGCreateTextureComputer` and refcount hit 0.
            unsafe {
                drop(Box::from_raw(this));
            }
            0
        } else {
            prev.saturating_sub(1)
        }
    })
}

unsafe extern "win64" fn xg_get_resource_layout(
    this: *mut XgTextureComputerObject,
    out: *mut XgResourceLayout,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !obj.available {
            return E_NOTIMPL;
        }
        // SAFETY: Validated non-null and aligned.
        let Some(out_ref) = (unsafe { checked_mut(out) }) else {
            return E_POINTER;
        };
        let mut res = XgResourceLayout {
            size: obj.total_size,
            alignment: obj.alignment,
            mips: obj.planes[0].layout.desc.mip_levels,
            planes: obj.planes.len() as u32,
            dimension: obj.desc.dimension,
            ..Default::default()
        };
        for (p_idx, p) in obj.planes.iter().enumerate().take(4) {
            let l = &p.layout;
            let dst_p = &mut res.plane[p_idx];
            dst_p.usage = p.usage;
            dst_p.size = l.total_bytes;
            dst_p.slice_bytes = l.slice_bytes;
            dst_p.offset = p.offset;
            dst_p.alignment = l.alignment;
            dst_p.element_bytes = l.desc.element_bytes;
            dst_p.standard_mips = l.first_tail_mip;
            dst_p.tail_mips = l.desc.mip_levels.saturating_sub(l.first_tail_mip);
            for (m_idx, slot) in dst_p
                .mips
                .iter_mut()
                .enumerate()
                .take(l.mips.len().min(XG_MAX_MIPS))
            {
                *slot = fill_mip_out(&obj.desc, l, m_idx);
            }
        }
        *out_ref = res;
        S_OK
    })
}

unsafe extern "win64" fn xg_get_resource_size_bytes(this: *mut XgTextureComputerObject) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        unsafe { checked_ref(this) }.map_or(0, |o| o.total_size)
    })
}

unsafe extern "win64" fn xg_get_resource_base_alignment_bytes(
    this: *mut XgTextureComputerObject,
) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        unsafe { checked_ref(this) }.map_or(0, |o| o.alignment)
    })
}

unsafe extern "win64" fn xg_get_mip_level_offset_bytes(
    this: *mut XgTextureComputerObject,
    plane: u32,
    mip_level: u32,
) -> u64 {
    hle_ffi_guard(0, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        let Some(p) = obj.planes.get(plane as usize) else {
            return 0;
        };
        if (mip_level as usize) >= p.layout.mips.len() {
            return 0;
        }
        fill_mip_out(&obj.desc, &p.layout, mip_level as usize).offset
    })
}

unsafe extern "win64" fn xg_get_texel_element_offset_bytes(
    this: *mut XgTextureComputerObject,
    plane: u32,
    mip_level: u32,
    x: u64,
    y: u32,
    z_or_slice: u32,
    sample: u32,
    p_bit_offset: *mut u32,
) -> u64 {
    hle_ffi_guard(0, || {
        if !p_bit_offset.is_null() && p_bit_offset.is_aligned() {
            // SAFETY: Verified non-null and aligned.
            unsafe { p_bit_offset.write(0) };
        }
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        if !obj.available || sample != 0 {
            return 0;
        }
        let Some(p) = obj.planes.get(plane as usize) else {
            return 0;
        };
        let Ok(x32) = u32::try_from(x) else {
            return 0;
        };
        match p.layout.element_offset(mip_level, x32, y, z_or_slice) {
            Ok(off) => p.offset.saturating_add(off),
            Err(_) => 0,
        }
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn copy_subresource_impl(
    obj: &XgTextureComputerObject,
    into: bool,
    plane_idx: u32,
    subresource: u32,
    sample: u32,
    tiled_ptr: *mut u8,
    linear_ptr: *mut u8,
    row_pitch: u32,
    slice_pitch: u32,
) -> HResult {
    if !obj.available {
        return E_NOTIMPL;
    }
    if tiled_ptr.is_null() || linear_ptr.is_null() {
        return E_POINTER;
    }
    if sample != 0 {
        return E_INVALIDARG;
    }
    let Some(plane) = obj.planes.get(plane_idx as usize) else {
        return E_INVALIDARG;
    };
    let layout = &plane.layout;
    let mips = layout.desc.mip_levels;
    if mips == 0 {
        return E_INVALIDARG;
    }
    let mip = subresource % mips;
    let array_layer = subresource / mips;
    let Some(m) = layout.mips.get(mip as usize) else {
        return E_INVALIDARG;
    };
    if layout.desc.dimension == SurfaceDimension::Tex3d {
        if array_layer != 0 {
            return E_INVALIDARG;
        }
    } else if array_layer >= layout.slices {
        return E_INVALIDARG;
    }
    if !layout.is_addressable() {
        return E_NOTIMPL;
    }

    let bpe = layout.desc.element_bytes as usize;
    let row_bytes = (m.width as usize).saturating_mul(bpe);
    let row_pitch_usize = row_pitch as usize;
    let slice_pitch_usize = slice_pitch as usize;
    if row_pitch_usize < row_bytes {
        return E_INVALIDARG;
    }
    let depth_count = if layout.desc.dimension == SurfaceDimension::Tex3d {
        m.depth as usize
    } else {
        1usize
    };
    let Some(one_slice) = row_pitch_usize
        .checked_mul((m.height as usize).saturating_sub(1))
        .and_then(|v| v.checked_add(row_bytes))
    else {
        return E_INVALIDARG;
    };
    if depth_count > 1 && slice_pitch_usize < one_slice {
        return E_INVALIDARG;
    }
    let Some(linear_bytes) = slice_pitch_usize
        .checked_mul(depth_count.saturating_sub(1))
        .and_then(|v| v.checked_add(one_slice))
    else {
        return E_INVALIDARG;
    };
    let Ok(plane_off) = usize::try_from(plane.offset) else {
        return E_INVALIDARG;
    };
    let Ok(plane_len) = usize::try_from(layout.total_bytes) else {
        return E_INVALIDARG;
    };
    if linear_bytes > isize::MAX as usize || plane_len > isize::MAX as usize {
        return E_INVALIDARG;
    }
    let Some(tiled_plane_addr) = (tiled_ptr as usize).checked_add(plane_off) else {
        return E_INVALIDARG;
    };
    if ranges_overlap(tiled_plane_addr, plane_len, linear_ptr as usize, linear_bytes) != Some(false)
    {
        return E_INVALIDARG;
    }

    if into {
        // SAFETY: Buffers validated non-null, non-overlapping, and sized per `layout`.
        let src = unsafe { std::slice::from_raw_parts(linear_ptr.cast_const(), linear_bytes) };
        // SAFETY: Buffers validated non-null, non-overlapping, and sized per `layout`.
        let dst = unsafe { std::slice::from_raw_parts_mut(tiled_ptr.add(plane_off), plane_len) };
        match layout.tile_subresource_strided(
            src,
            mip,
            array_layer,
            dst,
            row_pitch_usize,
            slice_pitch_usize,
        ) {
            Ok(()) => S_OK,
            Err(_) => E_INVALIDARG,
        }
    } else {
        // SAFETY: Buffers validated non-null, non-overlapping, and sized per `layout`.
        let src =
            unsafe { std::slice::from_raw_parts(tiled_ptr.add(plane_off).cast_const(), plane_len) };
        // SAFETY: Buffers validated non-null, non-overlapping, and sized per `layout`.
        let dst = unsafe { std::slice::from_raw_parts_mut(linear_ptr, linear_bytes) };
        match layout.detile_subresource_strided(
            src,
            mip,
            array_layer,
            dst,
            row_pitch_usize,
            slice_pitch_usize,
        ) {
            Ok(_) => S_OK,
            Err(_) => E_INVALIDARG,
        }
    }
}

unsafe extern "win64" fn xg_copy_into_subresource(
    this: *mut XgTextureComputerObject,
    p_dst_tiled: *mut c_void,
    plane: u32,
    subresource: u32,
    p_src_linear: *const c_void,
    row_pitch: u32,
    slice_pitch: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Caller supplies readable `p_src_linear` and writable `p_dst_tiled` buffers.
        unsafe {
            copy_subresource_impl(
                obj,
                true,
                plane,
                subresource,
                0,
                p_dst_tiled.cast::<u8>(),
                p_src_linear as *mut u8,
                row_pitch,
                slice_pitch,
            )
        }
    })
}

unsafe extern "win64" fn xg_copy_from_subresource(
    this: *mut XgTextureComputerObject,
    p_dst_linear: *mut c_void,
    plane: u32,
    subresource: u32,
    sample: u32,
    p_src_tiled: *const c_void,
    row_pitch: u32,
    slice_pitch: u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        // SAFETY: Caller supplies readable `p_src_tiled` and writable `p_dst_linear` buffers.
        unsafe {
            copy_subresource_impl(
                obj,
                false,
                plane,
                subresource,
                sample,
                p_src_tiled as *mut u8,
                p_dst_linear.cast::<u8>(),
                row_pitch,
                slice_pitch,
            )
        }
    })
}

unsafe extern "win64" fn xg_get_resource_tiling(
    this: *mut XgTextureComputerObject,
    p_num_tiles: *mut u32,
    p_packed_mip_desc: *mut XgPackedMipDesc,
    p_tile_shape: *mut XgTileShape,
    p_num_subresource_tilings: *mut u32,
    first_subresource: u32,
    p_subresource_tilings: *mut XgSubresourceTiling,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !obj.available {
            return E_NOTIMPL;
        }
        let l = &obj.planes[0].layout;
        if l.alignment != XG_TILE_BYTES {
            return E_FAIL;
        }
        if l.thick {
            return E_NOTIMPL;
        }
        let standard = l.first_tail_mip;
        let has_tail = standard < l.desc.mip_levels;
        let tail_tiles = if standard == 0 {
            l.slice_bytes / XG_TILE_BYTES
        } else if has_tail {
            l.mips[(standard - 1) as usize].slice_offset / XG_TILE_BYTES
        } else {
            0
        };
        let total_tiles = (l.total_bytes / XG_TILE_BYTES) as u32;
        if !p_num_tiles.is_null() && p_num_tiles.is_aligned() {
            // SAFETY: Verified non-null and aligned.
            unsafe { p_num_tiles.write(total_tiles) };
        }
        if !p_packed_mip_desc.is_null() && p_packed_mip_desc.is_aligned() {
            let desc = XgPackedMipDesc {
                num_standard_mips: standard as u8,
                num_packed_mips: (l.desc.mip_levels - standard) as u8,
                reserved: 0,
                num_tiles_for_packed_mips: tail_tiles as u32,
                start_tile_index_in_overall_resource: 0,
            };
            // SAFETY: Verified non-null and aligned.
            unsafe { p_packed_mip_desc.write(desc) };
        }
        if !p_tile_shape.is_null() && p_tile_shape.is_aligned() {
            let shape = XgTileShape {
                width_in_texels: l.block_extent[0] * l.desc.block_dim,
                height_in_texels: l.block_extent[1] * l.desc.block_dim,
                depth_in_texels: l.block_extent[2],
            };
            // SAFETY: Verified non-null and aligned.
            unsafe { p_tile_shape.write(shape) };
        }
        if !p_num_subresource_tilings.is_null() && p_num_subresource_tilings.is_aligned() {
            // SAFETY: Verified non-null and aligned.
            let requested = unsafe { *p_num_subresource_tilings };
            let slices = if has_tail { l.slices.min(2) } else { l.slices };
            let total_entries = u64::from(standard) * u64::from(slices);
            let avail = total_entries.saturating_sub(u64::from(first_subresource));
            let written = avail.min(u64::from(requested)) as u32;
            if !p_subresource_tilings.is_null() && p_subresource_tilings.is_aligned() {
                for i in 0..written {
                    let idx = first_subresource + i;
                    let slice = idx / standard;
                    let mip = idx % standard;
                    let entry = if has_tail && slice > 0 {
                        XgSubresourceTiling::default()
                    } else {
                        let m = l.mips[mip as usize];
                        let start_bytes = u64::from(slice) * l.slice_bytes + m.slice_offset;
                        XgSubresourceTiling {
                            width_in_tiles: m.pitch / l.block_extent[0],
                            height_in_tiles: (m.rows / l.block_extent[1]) as u16,
                            depth_in_tiles: 1,
                            start_tile_index_in_overall_resource: (start_bytes / XG_TILE_BYTES)
                                as u32,
                        }
                    };
                    // SAFETY: Caller supplied space for at least `written` entries.
                    unsafe { p_subresource_tilings.add(i as usize).write(entry) };
                }
                // SAFETY: Verified non-null and aligned.
                unsafe { p_num_subresource_tilings.write(written) };
            } else {
                // SAFETY: Verified non-null and aligned.
                unsafe { p_num_subresource_tilings.write(0) };
            }
        }
        S_OK
    })
}

unsafe extern "win64" fn xg_unimplemented(_this: *mut XgTextureComputerObject) -> HResult {
    E_NOTIMPL
}

/// Static 32-slot Xbox `IXGTextureAddressComputer` vtable.
pub static XG_COMPUTER_VTABLE: XgComputerVtable = RawVtable([
    xg_add_ref as VtableSlot,
    xg_release as VtableSlot,
    xg_get_resource_layout as VtableSlot,
    xg_get_resource_size_bytes as VtableSlot,
    xg_get_resource_base_alignment_bytes as VtableSlot,
    xg_get_mip_level_offset_bytes as VtableSlot,
    xg_get_texel_element_offset_bytes as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_copy_into_subresource as VtableSlot,
    xg_copy_from_subresource as VtableSlot,
    xg_get_resource_tiling as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
    xg_unimplemented as VtableSlot,
]);

/// `xg_xs!XGSuggestSwizzleMode` (`extern "win64"`).
///
/// # Safety
/// `p_desc` and `p_out_mode` must point to readable/writable memory when non-null.
pub unsafe extern "win64" fn XGSuggestSwizzleMode(
    p_desc: *const XgResourceDesc,
    options: u32,
    p_out_mode: *mut u32,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        // SAFETY: Validated non-null and aligned.
        let Some(desc) = (unsafe { checked_ref(p_desc) }) else {
            return E_INVALIDARG;
        };
        if p_out_mode.is_null() || !p_out_mode.is_aligned() {
            return E_INVALIDARG;
        }
        if !(XG_DIMENSION_TEXTURE1D..=XG_DIMENSION_TEXTURE3D).contains(&desc.dimension)
            || desc.width == 0
        {
            return E_INVALIDARG;
        }
        if options != 0 {
            return E_NOTIMPL;
        }
        let mode = XG_LAYOUT_SWIZZLED_FLAG | select_swizzle_mode_code(desc);
        // SAFETY: Verified non-null and aligned.
        unsafe { checked_write(p_out_mode, mode) };
        S_OK
    })
}

/// `xg_xs!XGCreateTextureComputer` (`extern "win64"`).
///
/// # Safety
/// `p_desc` and `pp_out` must point to valid readable/writable memory when non-null.
pub unsafe extern "win64" fn XGCreateTextureComputer(
    p_desc: *const XgResourceDesc,
    pp_out: *mut *mut c_void,
) -> HResult {
    hle_ffi_guard(E_FAIL, || {
        if pp_out.is_null() {
            return E_POINTER;
        }
        if !pp_out.is_aligned() {
            return E_INVALIDARG;
        }
        let fallback = std::ptr::from_ref(&UNAVAILABLE_COMPUTER) as *mut c_void;
        // SAFETY: `pp_out` verified non-null and aligned.
        unsafe { pp_out.write(fallback) };

        // SAFETY: Validated non-null and aligned.
        let Some(&desc) = (unsafe { checked_ref(p_desc) }) else {
            return E_INVALIDARG;
        };
        let Some((planes, total_size, alignment)) = build_planes(&desc) else {
            return E_NOTIMPL;
        };
        let obj = Box::new(XgTextureComputerObject {
            vtable: &XG_COMPUTER_VTABLE,
            refs: AtomicU32::new(1),
            available: true,
            desc,
            planes,
            total_size,
            alignment,
        });
        // SAFETY: `pp_out` verified non-null and aligned.
        unsafe { pp_out.write(Box::into_raw(obj).cast::<c_void>()) };
        S_OK
    })
}

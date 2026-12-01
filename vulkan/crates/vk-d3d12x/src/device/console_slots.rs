//! Console-specific `DeviceX` vtable slots whose ABI or semantics diverge from desktop PC D3D12:
//! - Slot 26: `GetCustomHeapProperties` (C-ABI `sret` vs MSVC COM `sret`)
//! - Slot 70: `CreatePlacedShaderResourceViewX` (placed memory SRV without an `ID3D12Resource`)
//! - Slot 71: `CreatePlacedUnorderedAccessViewX` (placed memory UAV without an `ID3D12Resource`)
//! - Slot 101: `CreateStateObject` (`ID3D12StateObject` + `ID3D12StateObjectProperties`)
//! - Slot 108: `GetResourceAllocationInfo2` (C-ABI `sret` vs MSVC COM `sret`, 56-byte Xbox
//!   `D3D12_RESOURCE_DESC` input stride, optional per-resource `D3D12_RESOURCE_ALLOCATION_INFO1`)
//! - Slot 132: single-argument console device query

use std::ffi::c_void;
use std::sync::Arc;

use vk_textures::Gfx10ImageType;

use crate::com::{ComObject, hand_out_com};
use crate::d3d12_trace;
use crate::device::descriptor_enc::{encode_tsharp, encode_vsharp};
use crate::device::descriptors::commit_descriptor_write;
use crate::device::resource_layout::compute_single_allocation;
use crate::device::{DeviceXObject, is_live_device_ptr};
use crate::ffi::{checked_ref, checked_slice, checked_write, ffi_guard};
use crate::hooks::DescriptorUpdate;
use crate::objects::state_object::{STATE_OBJECT_VTABLE, StateObjectShared, StateObjectXInner};
use crate::types::{
    D3d12CpuDescriptorHandle, D3d12HeapProperties, D3d12ResourceAllocationInfo, D3d12ResourceDesc,
    D3d12ShaderResourceViewDesc, D3d12StateObjectDesc, D3d12UnorderedAccessViewDesc, E_FAIL,
    E_INVALIDARG, Guid, HResult, S_OK,
};

/// `D3D12_RESOURCE_ALLOCATION_INFO1` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct D3d12ResourceAllocationInfo1 {
    pub offset: u64,
    pub alignment: u64,
    pub size_in_bytes: u64,
}

/// Slot 26: `GetCustomHeapProperties` supporting BOTH:
/// - **Retail Xbox C-ABI `sret`**: `RCX = out`, `RDX = this`, `R8 = node_mask`, `R9 = heap_type`.
/// - **MSVC C++ COM `sret`**: `RCX = this`, `RDX = out`, `R8 = node_mask`, `R9 = heap_type`.
///
/// Disambiguates via the live `DeviceXObject` address table without ever reading uninitialized
/// caller output stack memory.
pub(crate) unsafe extern "win64" fn dev_get_custom_heap_properties(
    a0: *mut c_void,
    a1: *mut c_void,
    node_mask: u32,
    heap_type: u32,
) -> *mut D3d12HeapProperties {
    ffi_guard(std::ptr::null_mut(), || {
        let out = if is_live_device_ptr(a0 as usize) {
            a1.cast::<D3d12HeapProperties>()
        } else if is_live_device_ptr(a1 as usize) {
            a0.cast::<D3d12HeapProperties>()
        } else {
            return std::ptr::null_mut();
        };

        // Xbox Series is cache-coherent UMA (L0):
        // - DEFAULT  (1) -> NOT_AVAILABLE (1)
        // - UPLOAD   (2) -> WRITE_BACK    (3)
        // - READBACK (3) -> WRITE_BACK    (3)
        let cpu_page_property = match heap_type {
            2 | 3 => 3,
            _ => 1,
        };
        let mask = if node_mask == 0 { 1 } else { node_mask };
        let props = D3d12HeapProperties {
            heap_type: 4, // D3D12_HEAP_TYPE_CUSTOM
            cpu_page_property,
            memory_pool_preference: 1, // D3D12_MEMORY_POOL_L0
            creation_node_mask: mask,
            visible_node_mask: mask,
        };
        d3d12_trace!(
            "GetCustomHeapProperties(node_mask={node_mask:#x}, heap_type={heap_type}) -> cpu_prop={cpu_page_property} pool=L0"
        );
        // SAFETY: `checked_write` validates non-null and alignment before writing.
        unsafe { checked_write(out, props) };
        out
    })
}

fn infer_placed_image_type(res: &D3d12ResourceDesc, view_dim: u32) -> Gfx10ImageType {
    match view_dim {
        2 => Gfx10ImageType::Image1d,
        3 => Gfx10ImageType::Image1dArray,
        4 => Gfx10ImageType::Image2d,
        5 => Gfx10ImageType::Image2dArray,
        6 => Gfx10ImageType::Image2dMsaa,
        7 => Gfx10ImageType::Image2dMsaaArray,
        8 => Gfx10ImageType::Image3d,
        9 | 10 => Gfx10ImageType::Cube,
        _ => match res.dimension {
            2 => Gfx10ImageType::Image1d,
            4 => Gfx10ImageType::Image3d,
            _ if res.sample_desc.count > 1 => Gfx10ImageType::Image2dMsaa,
            _ if res.depth_or_array_size > 1 => Gfx10ImageType::Image2dArray,
            _ => Gfx10ImageType::Image2d,
        },
    }
}

/// Slot 70: `CreatePlacedShaderResourceViewX(p_resource_desc, p_view_words, dest)`.
///
/// Writes a GFX10 `V#` (buffer) or `T#` (texture) descriptor directly from title-placed memory
/// without a COM `ID3D12Resource`: `p_view_words[0..10]` holds `D3D12_SHADER_RESOURCE_VIEW_DESC`
/// and `p_view_words[10..12]` holds the 64-bit unified GPU/CPU virtual address.
pub(crate) unsafe extern "win64" fn dev_create_placed_srv_x(
    this: *mut DeviceXObject,
    p_resource_desc: *const D3d12ResourceDesc,
    p_view_words: *const u32,
    dest: D3d12CpuDescriptorHandle,
) {
    ffi_guard((), || {
        if dest.ptr == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(res_desc), Some(view_words)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(p_resource_desc) },
            unsafe { checked_slice(p_view_words, 12) },
        ) else {
            return;
        };

        let placed_va = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
        // SAFETY: `view_words` has at least 12 valid `u32`s (48 bytes) >= 40-byte SRV desc;
        // `read_unaligned` avoids alignment assumptions on the 4-byte-aligned word pointer.
        let srv = unsafe { p_view_words.cast::<D3d12ShaderResourceViewDesc>().read_unaligned() };
        let dxgi_format = if srv.format == 0 {
            res_desc.format
        } else {
            srv.format
        };
        let is_buffer = srv.view_dimension == 1 || res_desc.dimension == 1;

        let words = if placed_va == 0 {
            [0u32; 8]
        } else if is_buffer {
            let default_size = res_desc.width.min(u64::from(u32::MAX)) as u32;
            let first_elem = u64::from(srv.param0) | (u64::from(srv.param1) << 32);
            let num_elems = srv.param2;
            let elem_stride = srv.param3.max(4);
            let off = first_elem.saturating_mul(u64::from(elem_stride));
            let bytes = if num_elems > 0 {
                num_elems.saturating_mul(elem_stride)
            } else {
                default_size
            };
            encode_vsharp(placed_va.saturating_add(off), bytes, srv.param3)
        } else {
            let img_type = infer_placed_image_type(res_desc, srv.view_dimension);
            let res_mips = super::resource_layout::effective_mip_levels(res_desc);
            let res_layers = u32::from(res_desc.depth_or_array_size).max(1);
            let rem_mips = |first_mip: u32, requested: u32| {
                if requested == 0 || requested == u32::MAX {
                    res_mips.saturating_sub(first_mip).max(1)
                } else {
                    requested
                }
            };
            let (first_mip, mip_count, first_layer, layer_count) = match srv.view_dimension {
                2 | 4 => (srv.param0, rem_mips(srv.param0, srv.param1), 0, 1),
                3 | 5 => {
                    let l = if srv.param3 == 0 || srv.param3 == u32::MAX {
                        res_layers.saturating_sub(srv.param2).max(1)
                    } else {
                        srv.param3
                    };
                    (srv.param0, rem_mips(srv.param0, srv.param1), srv.param2, l)
                }
                6 => (0, 1, 0, 1),
                7 => {
                    let l = if srv.param1 == 0 || srv.param1 == u32::MAX {
                        res_layers.saturating_sub(srv.param0).max(1)
                    } else {
                        srv.param1
                    };
                    (0, 1, srv.param0, l)
                }
                8 => (srv.param0, rem_mips(srv.param0, srv.param1), 0, res_layers),
                9 => (srv.param0, rem_mips(srv.param0, srv.param1), 0, 6),
                10 => {
                    let c = if srv.param3 == 0 || srv.param3 == u32::MAX {
                        (res_layers.saturating_sub(srv.param2) / 6).max(1)
                    } else {
                        srv.param3
                    };
                    (
                        srv.param0,
                        rem_mips(srv.param0, srv.param1),
                        srv.param2,
                        c.saturating_mul(6),
                    )
                }
                _ => (0, res_mips, 0, res_layers),
            };
            encode_tsharp(
                placed_va,
                dxgi_format,
                img_type,
                res_desc.width.min(u64::from(u32::MAX)) as u32,
                res_desc.height,
                res_layers,
                first_mip,
                mip_count,
                res_mips,
                first_layer,
                layer_count,
                res_desc.sample_desc.count.max(1),
                srv.shader_4_component_mapping,
            )
        };

        d3d12_trace!(
            "CreatePlacedSRV(slot 70) dim={} w={} h={} fmt={} vdim={} va={:#x} dest={:#x}",
            res_desc.dimension,
            res_desc.width,
            res_desc.height,
            dxgi_format,
            srv.view_dimension,
            placed_va,
            dest.ptr
        );
        commit_descriptor_write(
            &dev.inner.state,
            dest.ptr,
            words,
            DescriptorUpdate::Srv {
                dest_va: dest.ptr,
                resource_id: None,
                dxgi_format,
                view_dimension: srv.view_dimension,
                is_buffer,
                words,
                placed_desc: (!is_buffer && placed_va != 0).then_some(*res_desc),
            },
            6,
        );
    });
}

/// Slot 71: `CreatePlacedUnorderedAccessViewX(p_resource_desc, p_view_words, dest)`.
///
/// Writes a GFX10 `V#` (buffer) or `T#` (texture) UAV descriptor directly from title-placed memory
/// without a COM `ID3D12Resource`: `p_view_words[0..10]` holds `D3D12_UNORDERED_ACCESS_VIEW_DESC`
/// and `p_view_words[10..12]` holds the 64-bit unified GPU/CPU virtual address.
pub(crate) unsafe extern "win64" fn dev_create_placed_uav_x(
    this: *mut DeviceXObject,
    p_resource_desc: *const D3d12ResourceDesc,
    p_view_words: *const u32,
    dest: D3d12CpuDescriptorHandle,
) {
    ffi_guard((), || {
        if dest.ptr == 0 {
            return;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(res_desc), Some(view_words)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(p_resource_desc) },
            unsafe { checked_slice(p_view_words, 12) },
        ) else {
            return;
        };

        let placed_va = u64::from(view_words[10]) | (u64::from(view_words[11]) << 32);
        // SAFETY: `view_words` has at least 12 valid `u32`s (48 bytes) >= 40-byte UAV desc.
        let uav = unsafe {
            p_view_words
                .cast::<D3d12UnorderedAccessViewDesc>()
                .read_unaligned()
        };
        let dxgi_format = if uav.format == 0 {
            res_desc.format
        } else {
            uav.format
        };
        let is_buffer = uav.view_dimension == 1 || res_desc.dimension == 1;

        let words = if placed_va == 0 {
            [0u32; 8]
        } else if is_buffer {
            let default_size = res_desc.width.min(u64::from(u32::MAX)) as u32;
            let first_elem = u64::from(uav.param0) | (u64::from(uav.param1) << 32);
            let num_elems = uav.param2;
            let elem_stride = uav.param3.max(4);
            let off = first_elem.saturating_mul(u64::from(elem_stride));
            let bytes = if num_elems > 0 {
                num_elems.saturating_mul(elem_stride)
            } else {
                default_size
            };
            encode_vsharp(placed_va.saturating_add(off), bytes, uav.param3)
        } else {
            let img_type = infer_placed_image_type(res_desc, uav.view_dimension);
            let res_mips = super::resource_layout::effective_mip_levels(res_desc);
            let res_layers = u32::from(res_desc.depth_or_array_size).max(1);
            let (mip_slice, first_layer, layer_count) = match uav.view_dimension {
                2 | 4 => (uav.param0, 0, 1),
                3 | 5 | 8 => (uav.param0, uav.param1, uav.param2.max(1)),
                _ => (0, 0, res_layers),
            };
            encode_tsharp(
                placed_va,
                dxgi_format,
                img_type,
                res_desc.width.min(u64::from(u32::MAX)) as u32,
                res_desc.height,
                res_layers,
                mip_slice,
                1,
                res_mips,
                first_layer,
                layer_count,
                1,
                0,
            )
        };

        d3d12_trace!(
            "CreatePlacedUAV(slot 71) dim={} w={} h={} fmt={} vdim={} va={:#x} dest={:#x}",
            res_desc.dimension,
            res_desc.width,
            res_desc.height,
            dxgi_format,
            uav.view_dimension,
            placed_va,
            dest.ptr
        );
        commit_descriptor_write(
            &dev.inner.state,
            dest.ptr,
            words,
            DescriptorUpdate::Uav {
                dest_va: dest.ptr,
                resource_id: None,
                dxgi_format,
                view_dimension: uav.view_dimension,
                is_buffer,
                words,
            },
            6,
        );
    });
}

/// Slot 108: `GetResourceAllocationInfo2` supporting BOTH:
/// - **Retail Xbox C-ABI `sret`**: `RCX = out`, `RDX = this`, `R8 = visible_mask`,
///   `R9 = num_descs`, `[RSP+0x28] = p_descs` (56-byte Xbox `D3D12_RESOURCE_DESC` stride),
///   `[RSP+0x30] = p_info1` (optional per-resource `D3D12_RESOURCE_ALLOCATION_INFO1` output array).
/// - **MSVC C++ COM `sret`**: `RCX = this`, `RDX = out`, ...
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_get_resource_allocation_info_2(
    a0: *mut c_void,
    a1: *mut c_void,
    _visible_mask: u32,
    num_descs: u32,
    p_descs: *const D3d12ResourceDesc,
    p_info1: *mut D3d12ResourceAllocationInfo1,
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
        let Some(descs) = (if num_descs == 0 {
            None
        } else {
            // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
            unsafe { checked_slice(p_descs, num_descs as usize) }
        }) else {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(out, invalid) };
            return out;
        };

        let mut total = 0u64;
        let mut max_align = 0u64;
        let mut per_entry = Vec::with_capacity(descs.len());
        let mut ok = true;
        for d in descs {
            let Some(info) = compute_single_allocation(d) else {
                ok = false;
                break;
            };
            max_align = max_align.max(info.alignment);
            let Some(offset) = total.checked_next_multiple_of(info.alignment) else {
                ok = false;
                break;
            };
            let Some(end) = offset.checked_add(info.size_in_bytes) else {
                ok = false;
                break;
            };
            per_entry.push(D3d12ResourceAllocationInfo1 {
                offset,
                alignment: info.alignment,
                size_in_bytes: info.size_in_bytes,
            });
            total = end;
        }

        let summary = if ok {
            if !p_info1.is_null() && p_info1.is_aligned() {
                for (i, entry) in per_entry.iter().copied().enumerate() {
                    // SAFETY: Caller supplied writable `num_descs` aligned entries at `p_info1`.
                    unsafe { p_info1.add(i).write(entry) };
                }
            }
            D3d12ResourceAllocationInfo {
                size_in_bytes: total,
                alignment: max_align,
            }
        } else {
            invalid
        };
        d3d12_trace!(
            "GetResourceAllocationInfo2(slot 108, count={num_descs}) -> size={:#x} align={:#x}",
            summary.size_in_bytes,
            summary.alignment
        );
        // SAFETY: `checked_write` validates non-null and alignment.
        unsafe { checked_write(out, summary) };
        out
    })
}

/// Slot 101: `CreateStateObject(p_desc, riid, ppv_out)` (`docs/d3d12_xs_surface.md:474,493-499`).
///
/// Validates `D3D12_STATE_OBJECT_DESC` (`state_object_type` in `{0=Collection,
/// 3=RaytracingPipeline, 4=Executable}` and readable `p_subobjects` when `num_subobjects > 0`) and
/// returns a clean-room `ID3D12StateObject` COM object supporting `ID3D12StateObjectProperties`.
pub(crate) unsafe extern "win64" fn dev_create_state_object(
    this: *mut DeviceXObject,
    p_desc: *const D3d12StateObjectDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(&desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            // SAFETY: Defensively zero `*ppv_out` on error when valid.
            unsafe { checked_write(ppv_out, std::ptr::null_mut()) };
            return E_INVALIDARG;
        };
        if !matches!(desc.state_object_type, 0 | 3 | 4) {
            // SAFETY: Defensively zero `*ppv_out` on error when valid.
            unsafe { checked_write(ppv_out, std::ptr::null_mut()) };
            return E_INVALIDARG;
        }
        if desc.num_subobjects > 0
            // SAFETY: Validated for non-null, alignment, and `isize::MAX` bounds.
            && unsafe { checked_slice(desc.p_subobjects, desc.num_subobjects as usize) }.is_none()
        {
            // SAFETY: Defensively zero `*ppv_out` on error when valid.
            unsafe { checked_write(ppv_out, std::ptr::null_mut()) };
            return E_INVALIDARG;
        }
        d3d12_trace!(
            "CreateStateObject(slot 101) type={} num_subobjects={}",
            desc.state_object_type,
            desc.num_subobjects
        );
        let shared = Arc::new(StateObjectShared::new(
            Arc::clone(&dev.inner.state),
            desc.state_object_type,
            desc.num_subobjects,
        ));
        let inner = StateObjectXInner { shared };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe {
            hand_out_com(
                ComObject::new_boxed(&STATE_OBJECT_VTABLE, inner),
                riid,
                ppv_out,
            )
        }
    })
}

/// Slot 132: Single-argument console device query (`docs/d3d12_xs_surface.md:477,535-538`).
pub(crate) unsafe extern "win64" fn dev_query_x(
    this: *mut DeviceXObject,
    query_arg: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(_dev) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        d3d12_trace!("DeviceX::QueryX(slot 132) arg={query_arg} -> S_OK");
        S_OK
    })
}

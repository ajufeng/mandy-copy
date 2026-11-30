//! `DeviceX` resource allocation sizing, copyable footprints, and heap / committed / placed
//! resource creation (slots 25, 27–29, 38, 44, 76, 127, 133).

use std::ffi::c_void;
use std::mem::size_of;
use std::sync::Arc;

use vk_cmd_ir::{GpuVa, TextureShape, dxgi_format_element};
use vk_textures::{SurfaceDesc, SurfaceDimension, SurfaceLayout, SwizzleMode};

use crate::com::{ComObject, ComPtr, hand_out_com};
use crate::device::{DeviceXObject, is_live_device_ptr};
use crate::ffi::{checked_ref, checked_slice, checked_write, ffi_guard};
use crate::objects::{
    HEAP_MEM_VTABLE, HeapMemVtable, HeapMemXInner, HeapMemXObject, MAX_OWNED_ALIGN,
    OwnedAlignedBuffer, RESOURCE_VTABLE, ResourceXInner,
};
use crate::state::DeviceState;
use crate::types::{
    D3d12HeapDesc, D3d12HeapProperties, D3d12PlacedSubresourceFootprint,
    D3d12ResourceAllocationInfo, D3d12ResourceDesc, D3d12SubresourceFootprint, E_FAIL,
    E_INVALIDARG, E_OUTOFMEMORY, Guid, HResult,
};

/// Returns `true` for DXGI depth/stencil formats requiring 512-byte row pitch alignment on Xbox.
#[inline]
const fn is_depth_stencil_format(dxgi_format: u32) -> bool {
    matches!(dxgi_format, 20 | 40 | 45 | 55 | 118..=120)
}

/// Slot 25: `GetResourceAllocationInfo` supporting BOTH:
/// - **Retail Xbox C-ABI `sret`**: `RCX = out`, `RDX = this` (`d3d12_xs_device.cpp:6873-6907`).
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

        let mips = u32::from(desc.mip_levels).max(1);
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

/// Slot 28: `CreateHeap` (creates an `ID3D12Heap` owning a base unified VA for `CreatePlacedResource`).
pub(crate) unsafe extern "win64" fn dev_create_heap(
    this: *mut DeviceXObject,
    p_desc: *const D3d12HeapDesc,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(&desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        if desc.size_in_bytes == 0 {
            return E_INVALIDARG;
        }
        let state = Arc::clone(&dev.inner.state);
        let align = if desc.alignment == 0 {
            64 * 1024
        } else if !desc.alignment.is_power_of_two() {
            return E_INVALIDARG;
        } else {
            desc.alignment
        };
        let Ok(al_usize) = usize::try_from(align) else {
            return E_INVALIDARG;
        };
        if al_usize > MAX_OWNED_ALIGN {
            return E_INVALIDARG;
        }
        let (mut base_va, mut host_mappable, backing) = if desc.size_in_bytes <= 64 * 1024 * 1024 {
            let Ok(sz) = usize::try_from(desc.size_in_bytes) else {
                return E_OUTOFMEMORY;
            };
            let Some(buf) = OwnedAlignedBuffer::alloc_zeroed(sz, al_usize) else {
                return E_OUTOFMEMORY;
            };
            (buf.va(), true, Some(buf))
        } else {
            let Some(va) = state.alloc_synthetic_va() else {
                return E_OUTOFMEMORY;
            };
            (va, false, None)
        };
        if let Some(ref hook) = state.resource_hook
            && let Some(live) = hook.on_create_heap(base_va, desc.size_in_bytes, &desc)
        {
            if backing.is_none()
                && let Some(bda) = live.device_address
                && bda != 0
            {
                base_va = bda;
            }
            if live.mapped_ptr.is_some() {
                host_mappable = true;
            }
        }
        let inner = HeapMemXInner {
            device: state,
            desc,
            base_va,
            host_mappable,
            _backing: backing,
        };
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { hand_out_com(ComObject::new_boxed(&HEAP_MEM_VTABLE, inner), riid, ppv_out) }
    })
}

/// Slots 27 & 76: `CreateCommittedResource` / `CreateCommittedResourceX`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_create_committed_resource(
    this: *mut DeviceXObject,
    p_heap_props: *const D3d12HeapProperties,
    heap_flags: u32,
    p_desc: *const D3d12ResourceDesc,
    _initial_state: u32,
    _optimized_clear: *const c_void,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(&heap_props), Some(&desc)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(p_heap_props) },
            unsafe { checked_ref(p_desc) },
        ) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        create_resource_object(state, desc, heap_props, heap_flags, None, None, riid, ppv_out)
    })
}

/// Slot 127: `CreateCommittedResource3` (exact 11-arg D3D12Device10+ / Xbox ABI).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_create_committed_resource_3(
    this: *mut DeviceXObject,
    p_heap_props: *const D3d12HeapProperties,
    heap_flags: u32,
    p_desc: *const D3d12ResourceDesc,
    _initial_layout: u32,
    _optimized_clear: *const c_void,
    _protected_session: *mut c_void,
    castable_count: u32,
    p_castable_formats: *const u32,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if castable_count > 0
            // SAFETY: Validated for non-null, alignment, and bounds.
            && unsafe { checked_slice(p_castable_formats, castable_count as usize) }.is_none()
        {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(&heap_props), Some(&desc)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(p_heap_props) },
            unsafe { checked_ref(p_desc) },
        ) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        create_resource_object(state, desc, heap_props, heap_flags, None, None, riid, ppv_out)
    })
}

/// Slots 29 & 44: `CreatePlacedResource` / `CreatePlacedResourceX`.
///
/// Validates `heap != null` (`ID3D12Heap`), checks resource alignment and heap bounds
/// `[heap_offset, heap_offset + alloc.size_in_bytes] <= heap.desc.size_in_bytes`, and retains a
/// `ComPtr` reference to the backing `HeapMemX` so releasing the heap before the resource never
/// causes a use-after-free.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe extern "win64" fn dev_create_placed_resource(
    this: *mut DeviceXObject,
    heap: *mut c_void,
    heap_offset: u64,
    p_desc: *const D3d12ResourceDesc,
    _initial_state: u32,
    _optimized_clear: *const c_void,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(heap_obj), Some(&desc)) = (
            unsafe { checked_ref(this) },
            unsafe { checked_ref(heap.cast::<HeapMemXObject>()) },
            unsafe { checked_ref(p_desc) },
        ) else {
            return E_INVALIDARG;
        };
        let Some(alloc) = compute_single_allocation(&desc) else {
            return E_INVALIDARG;
        };
        if !heap_offset.is_multiple_of(alloc.alignment) {
            return E_INVALIDARG;
        }
        let Some(end_offset) = heap_offset.checked_add(alloc.size_in_bytes) else {
            return E_INVALIDARG;
        };
        if end_offset > heap_obj.inner.desc.size_in_bytes {
            return E_INVALIDARG;
        }
        let Some(placed_va) = heap_obj.inner.base_va.checked_add(heap_offset) else {
            return E_INVALIDARG;
        };
        // SAFETY: `heap_obj` was validated live above; retain a COM ref on `ResourceXInner`.
        let Some(retained_heap) = (unsafe { ComPtr::from_raw_addref(heap.cast::<HeapMemXObject>()) })
        else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        create_resource_object(
            state,
            desc,
            heap_obj.inner.desc.properties,
            heap_obj.inner.desc.flags,
            Some((placed_va, heap_obj.inner.host_mappable)),
            Some(retained_heap),
            riid,
            ppv_out,
        )
    })
}

/// Slot 133: `CreatePlacedResourceAtAddressX(gpu_va, p_desc, initial_state, clear, riid, ppv_out)`.
pub(crate) unsafe extern "win64" fn dev_create_placed_resource_at_address_x(
    this: *mut DeviceXObject,
    gpu_va: u64,
    p_desc: *const D3d12ResourceDesc,
    _initial_state: u32,
    _optimized_clear: *const c_void,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        if gpu_va == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Validated for non-null and alignment.
        let (Some(dev), Some(&desc)) =
            (unsafe { checked_ref(this) }, unsafe { checked_ref(p_desc) })
        else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&dev.inner.state);
        create_resource_object(
            state,
            desc,
            D3d12HeapProperties::default(),
            0,
            Some((gpu_va, true)),
            None,
            riid,
            ppv_out,
        )
    })
}

fn compute_single_allocation(desc: &D3d12ResourceDesc) -> Option<D3d12ResourceAllocationInfo> {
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

    let (elem_bytes, block_dim) = dxgi_format_element(desc.format)?;
    let dim = match desc.dimension {
        2 => SurfaceDimension::Tex1d,
        3 => SurfaceDimension::Tex2d,
        4 => SurfaceDimension::Tex3d,
        _ => return None,
    };
    let swizzle = match desc.layout {
        0 if dim == SurfaceDimension::Tex1d => SwizzleMode::Linear,
        0 if (desc.flags & 2) != 0 => SwizzleMode::Sw64KbZX,
        0 if (desc.flags & 1) != 0 => SwizzleMode::Sw64KbRX,
        0 => SwizzleMode::Sw4KbS,
        1 => SwizzleMode::Linear,
        l if (l & !0xFF) == 0x100 => SwizzleMode::from_raw(l & 0xFF)?,
        _ => return None,
    };

    if (elem_bytes as u32).is_power_of_two() && elem_bytes <= 16 {
        let sdesc = SurfaceDesc {
            dimension: dim,
            width: u32::try_from(desc.width).ok()?,
            height: desc.height.max(1),
            depth_or_layers: u32::from(desc.depth_or_array_size).max(1),
            mip_levels: u32::from(desc.mip_levels).max(1),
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

    // Fallback for D16S8 (DXGI 118..=120, 3 B/texel) and 96-bit RGB formats.
    let mips = u32::from(desc.mip_levels).clamp(1, 16);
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
        size_in_bytes: total.checked_next_multiple_of(KIB_64)?,
        alignment: align,
    })
}

fn compute_resource_allocation_info(descs: &[D3d12ResourceDesc]) -> D3d12ResourceAllocationInfo {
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

#[allow(clippy::too_many_arguments)]
fn create_resource_object(
    state: Arc<DeviceState>,
    desc: D3d12ResourceDesc,
    heap_properties: D3d12HeapProperties,
    heap_flags: u32,
    explicit_va: Option<(u64, bool)>,
    placed_heap: Option<ComPtr<HeapMemVtable, HeapMemXInner>>,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    let Some(alloc) = compute_single_allocation(&desc) else {
        return E_INVALIDARG;
    };
    let size_bytes = alloc.size_in_bytes;
    let id = state.alloc_resource_id();
    let texture_shape = if desc.dimension != 1 {
        Some(TextureShape {
            dxgi_format: desc.format,
            width: desc.width.max(1),
            height: desc.height.max(1),
            depth_or_array: u32::from(desc.depth_or_array_size).max(1),
            mip_levels: u32::from(desc.mip_levels).max(1),
            is_volume: desc.dimension == 4,
        })
    } else {
        None
    };

    let (mut gpu_va, mut host_mappable) = if let Some((va, mappable)) = explicit_va {
        (GpuVa(va), mappable)
    } else {
        let Some(va) = state.alloc_synthetic_va() else {
            return E_OUTOFMEMORY;
        };
        (GpuVa(va), false)
    };

    let mut live_mapped_ptr: Option<usize> = None;
    let mut backing: Option<OwnedAlignedBuffer> = None;
    if let Some(ref hook) = state.resource_hook
        && let Some(live) = hook.on_create_resource(
            id,
            &desc,
            &heap_properties,
            heap_flags,
            gpu_va,
            size_bytes,
            placed_heap.is_some() || explicit_va.is_some(),
        )
    {
        if desc.dimension == 1
            && explicit_va.is_none()
            && let Some(bda) = live.device_address
            && bda != 0
        {
            gpu_va = GpuVa(bda);
        }
        if let Some(ptr) = live.mapped_ptr
            && ptr != 0
        {
            live_mapped_ptr = Some(ptr);
            host_mappable = true;
            if let Ok(sz) = usize::try_from(size_bytes) {
                // SAFETY: `ptr` is live host-mapped Vulkan memory owned by `resource_hook` and
                // retained until `on_destroy_resource(id)` retires GPU work cleanly.
                backing = unsafe { OwnedAlignedBuffer::from_external_mapped(ptr as *mut u8, sz) };
            }
        }
    }

    // Only allocate a fallback host buffer when no explicit VA AND no live Vulkan host map exists.
    if explicit_va.is_none()
        && live_mapped_ptr.is_none()
        && desc.dimension == 1
        && size_bytes <= 16 * 1024 * 1024
    {
        let Ok(sz) = usize::try_from(size_bytes) else {
            return E_OUTOFMEMORY;
        };
        match OwnedAlignedBuffer::alloc_zeroed(sz, 256) {
            Some(buf) => {
                gpu_va = GpuVa(buf.va());
                host_mappable = true;
                backing = Some(buf);
            }
            None => return E_OUTOFMEMORY,
        }
    }

    let texture_id = if let Some(shape) = texture_shape {
        let reg = vk_textures::TextureRegistration {
            resource_id: id,
            guest_va: gpu_va.0,
            other_view_va: None,
            active_span: (gpu_va.0, gpu_va.0.saturating_add(size_bytes)),
            gpu_owned_span: None,
            in_known_heap: explicit_va.is_some(),
            dxgi_format: desc.format,
            shape: vk_memory::TextureShape {
                width: shape.width.min(u64::from(u32::MAX)) as u32,
                height: shape.height,
                samples: desc.sample_desc.count.clamp(1, 16) as u8,
                mip_levels: shape.mip_levels.min(16) as u8,
                array_layers: shape.depth_or_array.min(u32::from(u16::MAX)) as u16,
            },
            total_mips: shape.mip_levels,
            initial_uploaded_mip_mask: 0,
            pending_stream: false,
            ownership: if (desc.flags & 0x7) != 0 {
                vk_textures::TextureOwnership::GpuOwned
            } else {
                vk_textures::TextureOwnership::TitleCpu
            },
            allow_render_target: (desc.flags & 1) != 0,
            allow_depth_stencil: (desc.flags & 2) != 0,
            allow_uav: (desc.flags & 4) != 0,
            is_live_gpu_target: (desc.flags & 3) != 0,
        };
        let (tid, _changes) = state.texture_registry.lock().register(reg);
        Some(tid)
    } else {
        None
    };

    let inner = ResourceXInner {
        device: state,
        id,
        desc,
        heap_properties,
        heap_flags,
        gpu_va,
        size_bytes,
        texture_shape,
        texture_id,
        host_mappable,
        live_mapped_ptr,
        backing,
        placed_heap,
    };
    // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
    unsafe { hand_out_com(ComObject::new_boxed(&RESOURCE_VTABLE, inner), riid, ppv_out) }
}

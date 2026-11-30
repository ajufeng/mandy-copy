//! `DeviceX` heap, committed, and placed resource creation (slots 27–29, 44, 76, 127, 133).

use std::ffi::c_void;
use std::sync::Arc;

use vk_cmd_ir::{GpuVa, TextureShape};

use crate::com::{ComObject, ComPtr, hand_out_com};
use crate::device::DeviceXObject;
use crate::device::resource_layout::compute_single_allocation;
use crate::ffi::{checked_ref, checked_slice, ffi_guard};
use crate::objects::{
    HEAP_MEM_VTABLE, HeapMemVtable, HeapMemXInner, HeapMemXObject, MAX_OWNED_ALIGN,
    OwnedAlignedBuffer, RESOURCE_VTABLE, ResourceXInner,
};
use crate::state::DeviceState;
use crate::types::{
    D3d12HeapDesc, D3d12HeapProperties, D3d12ResourceDesc, E_FAIL, E_INVALIDARG, E_OUTOFMEMORY,
    Guid, HResult,
};

/// Xbox GDK `XMemAlloc` attributes passed by `D3D12` when allocating committed resource backing
/// memory through `__XMemAllocationHooks__` (`allocator_id = 0x80` in bits `16..23`, 64 KiB page
/// size code `2` in bits `14..15`, `object_type = 0`).
pub const XMEM_COMMITTED_RESOURCE_ATTRIBUTES: u64 = (0x80u64 << 16) | (2u64 << 14);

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
            D3d12HeapProperties {
                heap_type: 1, // D3D12_HEAP_TYPE_DEFAULT
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            },
            0,
            Some((gpu_va, true)),
            None,
            riid,
            ppv_out,
        )
    })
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
        crate::d3d12_trace!(
            "create_resource_object FAILED E_INVALIDARG dim={} w={} h={} d={} mips={} fmt={} layout={:#x} flags={:#x} explicit_va={:?}",
            desc.dimension,
            desc.width,
            desc.height,
            desc.depth_or_array_size,
            desc.mip_levels,
            desc.format,
            desc.layout,
            desc.flags,
            explicit_va
        );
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
            mip_levels: super::resource_layout::effective_mip_levels(&desc),
            is_volume: desc.dimension == 4,
        })
    } else {
        None
    };

    let mut xmem_lease_va: Option<u64> = None;
    let (mut gpu_va, mut host_mappable) = if let Some((va, mappable)) = explicit_va {
        (GpuVa(va), mappable)
    } else if placed_heap.is_none()
        && let Ok(req_sz) = usize::try_from(size_bytes)
        && req_sz > 0
        && let Some(lease_va) =
            state.alloc_via_xmem_hooks(req_sz, XMEM_COMMITTED_RESOURCE_ATTRIBUTES)
    {
        xmem_lease_va = Some(lease_va);
        // Title-leased XMem backing is host-mapped unified memory so `ResourceX::Map()` succeeds
        // unless overridden by a non-host-visible live Vulkan buffer backing below.
        (GpuVa(lease_va), true)
    } else {
        let Some(va) = state.alloc_synthetic_va() else {
            return E_OUTOFMEMORY;
        };
        (GpuVa(va), false)
    };

    let mut live_bda = false;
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
            live_bda = true;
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

    // If `resource_hook` replaced the GPU VA with a live Vulkan BDA, release the unused title
    // XMem lease immediately so committed buffers do not double-consume title memory.
    if let Some(lease_va) = xmem_lease_va
        && gpu_va.0 != lease_va
    {
        state.free_via_xmem_hooks(lease_va, XMEM_COMMITTED_RESOURCE_ATTRIBUTES);
        xmem_lease_va = None;
        if live_mapped_ptr.is_none() {
            host_mappable = false;
        }
    }

    // Only allocate a fallback host buffer when no explicit VA, no XMem lease, AND no live Vulkan
    // BDA or host map exists (for buffers and CPU-accessible UPLOAD/READBACK/CUSTOM textures).
    let cpu_accessible_heap = matches!(heap_properties.heap_type, 2 | 3)
        || (heap_properties.heap_type == 4 && matches!(heap_properties.cpu_page_property, 2 | 3));
    if explicit_va.is_none()
        && xmem_lease_va.is_none()
        && !live_bda
        && live_mapped_ptr.is_none()
        && (desc.dimension == 1 || cpu_accessible_heap)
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
        xmem_lease_va,
        placed_heap,
    };
    // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
    let hr = unsafe { hand_out_com(ComObject::new_boxed(&RESOURCE_VTABLE, inner), riid, ppv_out) };
    crate::d3d12_trace!(
        "create_resource_object id={:?} dim={} w={} h={} fmt={} layout={:#x} flags={:#x} va={:#x} size={} -> hr={:#010x}",
        id,
        desc.dimension,
        desc.width,
        desc.height,
        desc.format,
        desc.layout,
        desc.flags,
        gpu_va.0,
        size_bytes,
        hr as u32
    );
    hr
}

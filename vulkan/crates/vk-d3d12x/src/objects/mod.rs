//! Child D3D12-X COM objects: `HeapX`, `HeapMemX`, `ResourceX`, `AllocatorX`, `PsoX`, `CmdSigX`,
//! `QueryHeapX`, and `RootSigX`.
//!
//! Critical Xbox console ABI guarantees implemented here:
//! - **`HeapX` slots 9 & 10** (`GetCPUDescriptorHandleForHeapStart` /
//!   `GetGPUDescriptorHandleForHeapStart`): return the 8-byte unified VA directly in **`RAX`**
//!   (console scalar ABI, NOT hidden `sret` pointer).
//! - **`HeapMemX`** (`ID3D12Heap`): owns a base unified VA for `CreatePlacedResource`.
//! - **`ResourceX`**: binds guest unified VA, `vk_cmd_ir::TextureShape` / buffer metadata,
//!   `host_mappable` guard for `Map`, and optional `vk_textures::TextureId` registration.

pub mod execution;
pub mod state_object;
pub(crate) mod subresource_io;

pub use execution::{
    ALLOCATOR_VTABLE, AllocatorVtable, AllocatorXInner, AllocatorXObject, CMD_SIG_VTABLE,
    CmdSigVtable, CmdSigXInner, CmdSigXObject, DEFAULT_UPLOAD_SLAB_BYTES, PSO_VTABLE, PsoVtable,
    PsoXInner, PsoXObject, QUERY_HEAP_VTABLE, QueryHeapVtable, QueryHeapXInner, QueryHeapXObject,
    ROOT_SIG_VTABLE, RootSigVtable, RootSigXInner, RootSigXObject, UploadSlabPool,
};
pub use state_object::{
    BLOB_VTABLE, BlobVtable, D3dBlobXInner, D3dBlobXObject, STATE_OBJECT_PROPS_VTABLE,
    STATE_OBJECT_VTABLE, StateObjectPropertiesXInner, StateObjectPropertiesXObject,
    StateObjectPropsVtable, StateObjectShared, StateObjectVtable, StateObjectXInner,
    StateObjectXObject, create_d3d_blob,
};

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

use vk_cmd_ir::{DescriptorHeapId, DescriptorHeapKind, GpuVa, ResourceId, TextureShape};
use vk_memory::TextureId;

use crate::abi::{VtableBuilder, heap_mem_slots, heap_slots, resource_slots};
use crate::com::{ComClass, ComObject, ComPtr, RawVtable, VtableSlot};
use crate::ffi::{checked_ref, checked_write, ffi_guard};
use crate::state::DeviceState;
use crate::types::{
    D3d12DescriptorHeapDesc, D3d12GpuVirtualAddress, D3d12HeapDesc, D3d12HeapProperties,
    D3d12Range, D3d12ResourceDesc, E_FAIL, E_INVALIDARG, Guid, HResult,
    IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_DEVICE_CHILD, IID_ID3D12_HEAP, IID_ID3D12_HEAP1,
    IID_ID3D12_OBJECT, IID_ID3D12_PAGEABLE, IID_ID3D12_RESOURCE, S_OK,
    XBOX_CBV_SRV_UAV_DESCRIPTOR_SIZE, XBOX_DSV_DESCRIPTOR_SIZE, XBOX_RTV_DESCRIPTOR_SIZE,
    XBOX_SAMPLER_DESCRIPTOR_SIZE,
};

/// Maximum alignment accepted for host-owned buffers and upload slabs (1 GiB).
pub(crate) const MAX_OWNED_ALIGN: usize = 1usize << 30;

/// Owned aligned host memory block (or non-owning view over live host-mapped GPU memory) backing
/// descriptors, resources, or upload slabs when no explicit unified placement address was supplied.
pub struct OwnedAlignedBuffer {
    ptr: NonNull<u8>,
    layout: Layout,
    owned: bool,
}

// SAFETY: `OwnedAlignedBuffer` exclusively owns its heap allocation (or aliases host-mapped Vulkan
// memory kept alive until deferred GPU retirement) and can move across threads.
unsafe impl Send for OwnedAlignedBuffer {}
// SAFETY: Shared references only expose immutable pointers/slices unless externally synchronized.
unsafe impl Sync for OwnedAlignedBuffer {}

impl OwnedAlignedBuffer {
    /// Allocates `size` zeroed bytes aligned to `align` (0 defaults to 16; non-zero must be a
    /// power of two `<= 1 GiB`). Never panics on invalid or overflowing inputs.
    pub fn alloc_zeroed(size: usize, align: usize) -> Option<Self> {
        let eff_align = if align == 0 {
            16
        } else if !align.is_power_of_two() || align > MAX_OWNED_ALIGN {
            return None;
        } else {
            align.max(16)
        };
        let eff_size = size.max(16);
        let layout = Layout::from_size_align(eff_size, eff_align).ok()?;
        // SAFETY: `layout.size() > 0` and alignment is a valid power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)?;
        Some(Self {
            ptr,
            layout,
            owned: true,
        })
    }

    /// Wraps an externally owned host-mapped GPU buffer pointer without allocating or freeing it.
    ///
    /// # Safety
    /// `ptr` must remain valid for reads/writes of `size` bytes for as long as the owning
    /// `ResourceXInner` is alive (guaranteed by deferred Vulkan resource retirement on drop).
    pub(crate) unsafe fn from_external_mapped(ptr: *mut u8, size: usize) -> Option<Self> {
        let nn = NonNull::new(ptr)?;
        let layout = Layout::from_size_align(size.max(16), 16).ok()?;
        Some(Self {
            ptr: nn,
            layout,
            owned: false,
        })
    }

    /// Returns the base address as a `u64` unified VA.
    #[inline]
    pub fn va(&self) -> u64 {
        self.ptr.as_ptr() as u64
    }

    /// Returns the raw mutable base pointer.
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Returns the allocated byte length.
    #[inline]
    pub fn len(&self) -> usize {
        self.layout.size()
    }

    /// Returns `true` if `len() == 0` (always `false` for constructed buffers).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for OwnedAlignedBuffer {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: `self.ptr` was allocated with `alloc_zeroed(self.layout)`.
            unsafe {
                dealloc(self.ptr.as_ptr(), self.layout);
            }
        }
    }
}

/// Returns the Xbox console descriptor handle increment size in bytes for `heap_type`:
/// - `0` (CBV/SRV/UAV): **32 bytes**
/// - `1` (Sampler): **16 bytes**
/// - `2` (RTV): **32 bytes**
/// - `3` (DSV): **32 bytes**
#[inline]
pub const fn descriptor_increment_size(heap_type: u32) -> u32 {
    match heap_type {
        0 => XBOX_CBV_SRV_UAV_DESCRIPTOR_SIZE,
        1 => XBOX_SAMPLER_DESCRIPTOR_SIZE,
        2 => XBOX_RTV_DESCRIPTOR_SIZE,
        3 => XBOX_DSV_DESCRIPTOR_SIZE,
        _ => 0,
    }
}

// ============================================================================
// HeapX (ID3D12DescriptorHeap)
// ============================================================================

pub type HeapVtable = RawVtable<{ heap_slots::TABLE_LEN }>;
pub type HeapXObject = ComObject<HeapVtable, HeapXInner>;

/// Payload of an Xbox `ID3D12DescriptorHeap`.
pub struct HeapXInner {
    pub device: Arc<DeviceState>,
    pub id: DescriptorHeapId,
    pub desc: D3d12DescriptorHeapDesc,
    pub stride_bytes: u32,
    /// Unified CPU/GPU VA of descriptor slot 0 (returned directly in `RAX` by slots 9 and 10).
    pub start_va: u64,
    /// `true` when `start_va` was allocated via `__XMemAllocationHooks__` and must be freed via
    /// the hook table on drop.
    pub from_xmem_hooks: bool,
    pub _backing: Option<OwnedAlignedBuffer>,
}

impl HeapXInner {
    /// Returns the [`DescriptorHeapKind`] if this heap is shader-bindable (CBV/SRV/UAV or Sampler).
    pub const fn shader_kind(&self) -> Option<DescriptorHeapKind> {
        match self.desc.heap_type {
            0 => Some(DescriptorHeapKind::CbvSrvUav),
            1 => Some(DescriptorHeapKind::Sampler),
            _ => None,
        }
    }
}

impl ComClass for HeapXInner {
    const NAME: &'static str = "HeapX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_DESCRIPTOR_HEAP,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

impl Drop for HeapXInner {
    fn drop(&mut self) {
        self.device.unregister_descriptor_heap_range(self.start_va);
        if self.from_xmem_hooks {
            self.device.free_via_xmem_hooks(
                self.start_va,
                crate::device::descriptor_heap::XMEM_DESCRIPTOR_HEAP_ATTRIBUTES,
            );
        }
    }
}

unsafe extern "win64" fn heap_get_device(
    this: *mut HeapXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

unsafe extern "win64" fn heap_get_desc(
    this: *mut HeapXObject,
    out: *mut D3d12DescriptorHeapDesc,
) -> *mut D3d12DescriptorHeapDesc {
    ffi_guard(out, || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(out, obj.inner.desc) };
        }
        out
    })
}

/// Console `ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart` (slot 9) AND
/// `GetGPUDescriptorHandleForHeapStart` (slot 10): returns 8-byte unified VA directly in `RAX`.
unsafe extern "win64" fn heap_get_start_va_rax(this: *mut HeapXObject) -> u64 {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        crate::d3d12_trace!(
            "HeapX({:?})::GetDescriptorHandleForHeapStart -> {:#x}",
            obj.inner.id,
            obj.inner.start_va
        );
        obj.inner.start_va
    })
}

/// Static vtable for [`HeapXObject`].
pub static HEAP_VTABLE: HeapVtable = VtableBuilder::<{ heap_slots::TABLE_LEN }>::new_d3d12_object::<
    HeapXInner,
>()
.with_slot(heap_slots::GET_DEVICE, heap_get_device as VtableSlot)
.with_slot(heap_slots::GET_DESC, heap_get_desc as VtableSlot)
.with_slot(
    heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
    heap_get_start_va_rax as VtableSlot,
)
.with_slot(
    heap_slots::GET_GPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
    heap_get_start_va_rax as VtableSlot,
)
.build();

// ============================================================================
// HeapMemX (ID3D12Heap)
// ============================================================================

pub type HeapMemVtable = RawVtable<{ heap_mem_slots::TABLE_LEN }>;
pub type HeapMemXObject = ComObject<HeapMemVtable, HeapMemXInner>;

/// Payload of an Xbox `ID3D12Heap` memory heap for `CreatePlacedResource`.
pub struct HeapMemXInner {
    pub device: Arc<DeviceState>,
    pub desc: D3d12HeapDesc,
    pub base_va: u64,
    pub host_mappable: bool,
    pub _backing: Option<OwnedAlignedBuffer>,
}

impl ComClass for HeapMemXInner {
    const NAME: &'static str = "HeapMemX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_HEAP,
        IID_ID3D12_HEAP1,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn heap_mem_get_device(
    this: *mut HeapMemXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out`.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

unsafe extern "win64" fn heap_mem_get_desc(
    this: *mut HeapMemXObject,
    out: *mut D3d12HeapDesc,
) -> *mut D3d12HeapDesc {
    ffi_guard(out, || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(out, obj.inner.desc) };
        }
        out
    })
}

/// Static vtable for [`HeapMemXObject`] (`ID3D12Heap`).
pub static HEAP_MEM_VTABLE: HeapMemVtable =
    VtableBuilder::<{ heap_mem_slots::TABLE_LEN }>::new_d3d12_object::<HeapMemXInner>()
        .with_slot(heap_mem_slots::GET_DEVICE, heap_mem_get_device as VtableSlot)
        .with_slot(heap_mem_slots::GET_DESC, heap_mem_get_desc as VtableSlot)
        .build();

// ============================================================================
// ResourceX (ID3D12Resource)
// ============================================================================

pub type ResourceVtable = RawVtable<{ resource_slots::TABLE_LEN }>;
pub type ResourceXObject = ComObject<ResourceVtable, ResourceXInner>;

/// Payload of an Xbox `ID3D12Resource` binding guest VA + texture/buffer metadata.
pub struct ResourceXInner {
    pub device: Arc<DeviceState>,
    pub id: ResourceId,
    pub desc: D3d12ResourceDesc,
    pub heap_properties: D3d12HeapProperties,
    pub heap_flags: u32,
    pub gpu_va: GpuVa,
    pub size_bytes: u64,
    pub texture_shape: Option<TextureShape>,
    pub texture_id: Option<TextureId>,
    /// `true` when `Map()` can return a real host-accessible address (`backing.is_some()` or
    /// explicitly placed on host/unified guest memory); `false` for synthetic-VA committed textures.
    pub host_mappable: bool,
    /// Optional persistently host-mapped pointer returned by [`crate::ResourceCreationHook`] for
    /// live Vulkan host-visible BDA buffers (preferred by `Map()` so guest CPU writes land directly
    /// in GPU-visible memory).
    pub live_mapped_ptr: Option<usize>,
    pub backing: Option<OwnedAlignedBuffer>,
    /// Optional title-memory lease VA allocated via `__XMemAllocationHooks__` for committed
    /// resources (`XMEM_COMMITTED_RESOURCE_ATTRIBUTES`), freed on drop.
    pub xmem_lease_va: Option<u64>,
    /// Retained COM reference to the backing `ID3D12Heap` for `CreatePlacedResource`, preventing
    /// use-after-free if the guest releases the heap before releasing placed resources.
    pub placed_heap: Option<ComPtr<HeapMemVtable, HeapMemXInner>>,
}

impl ResourceXInner {
    /// Returns `true` if this resource is a `D3D12_RESOURCE_DIMENSION_BUFFER` (dimension == 1).
    #[inline]
    pub const fn is_buffer(&self) -> bool {
        self.desc.dimension == 1
    }

    /// Returns the CPU-mapped pointer if this resource is host-accessible, or `None` if it only
    /// has an unmapped synthetic VA.
    pub fn cpu_map_ptr(&self) -> Option<*mut c_void> {
        if let Some(ptr) = self.live_mapped_ptr
            && ptr != 0
        {
            Some(ptr as *mut c_void)
        } else if let Some(ref buf) = self.backing {
            Some(buf.as_mut_ptr().cast())
        } else if self.host_mappable && self.gpu_va.0 != 0 {
            Some(self.gpu_va.0 as *mut c_void)
        } else {
            None
        }
    }
}

impl Drop for ResourceXInner {
    fn drop(&mut self) {
        if let Some(ref hook) = self.device.descriptor_hook {
            hook.on_destroy_resource(self.id);
        }
        if let Some(ref hook) = self.device.resource_hook {
            hook.on_destroy_resource(self.id);
        }
        if let Some(lease_va) = self.xmem_lease_va {
            self.device.free_via_xmem_hooks(
                lease_va,
                crate::device::resources::XMEM_COMMITTED_RESOURCE_ATTRIBUTES,
            );
        }
    }
}

impl ComClass for ResourceXInner {
    const NAME: &'static str = "ResourceX";
    const IIDS: &'static [Guid] = &[
        IID_ID3D12_RESOURCE,
        IID_ID3D12_PAGEABLE,
        IID_ID3D12_DEVICE_CHILD,
        IID_ID3D12_OBJECT,
    ];
}

unsafe extern "win64" fn resource_get_device(
    this: *mut ResourceXObject,
    riid: *const Guid,
    ppv_out: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let state = Arc::clone(&obj.inner.device);
        // SAFETY: Guest supplies valid `riid` and `ppv_out` COM out-parameters.
        unsafe { crate::device::hand_out_device_from_state(state, riid, ppv_out) }
    })
}

unsafe extern "win64" fn resource_map(
    this: *mut ResourceXObject,
    _subresource: u32,
    _read_range: *const D3d12Range,
    pp_data: *mut *mut c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        let Some(ptr) = obj.inner.cpu_map_ptr() else {
            return E_FAIL;
        };
        if !pp_data.is_null() {
            // SAFETY: `checked_write` validates non-null and alignment.
            if !unsafe { checked_write(pp_data, ptr) } {
                return E_INVALIDARG;
            }
        }
        S_OK
    })
}

unsafe extern "win64" fn resource_unmap(
    this: *mut ResourceXObject,
    _subresource: u32,
    _written_range: *const D3d12Range,
) {
    ffi_guard((), || {
        let _ = this;
    });
}

unsafe extern "win64" fn resource_get_desc(
    this: *mut ResourceXObject,
    out: *mut D3d12ResourceDesc,
) -> *mut D3d12ResourceDesc {
    ffi_guard(out, || {
        // SAFETY: Validated for non-null and alignment.
        if let Some(obj) = unsafe { checked_ref(this) } {
            // SAFETY: `checked_write` validates non-null and alignment.
            unsafe { checked_write(out, obj.inner.desc) };
        }
        out
    })
}

unsafe extern "win64" fn resource_get_gpu_va(this: *mut ResourceXObject) -> D3d12GpuVirtualAddress {
    ffi_guard(0, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return 0;
        };
        obj.inner.gpu_va.0
    })
}

unsafe extern "win64" fn resource_write_to_subresource(
    this: *mut ResourceXObject,
    dst_subresource: u32,
    dst_box: *const c_void,
    src_data: *const c_void,
    src_row_pitch: u32,
    src_depth_pitch: u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: All guest pointers are validated for null, alignment, and bounds inside `subresource_io`.
        unsafe {
            subresource_io::write_to_subresource_impl(
                this,
                dst_subresource,
                dst_box,
                src_data,
                src_row_pitch,
                src_depth_pitch,
            )
        }
    })
}

unsafe extern "win64" fn resource_read_from_subresource(
    this: *mut ResourceXObject,
    dst_data: *mut c_void,
    dst_row_pitch: u32,
    dst_depth_pitch: u32,
    src_subresource: u32,
    src_box: *const c_void,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: All guest pointers are validated for null, alignment, and bounds inside `subresource_io`.
        unsafe {
            subresource_io::read_from_subresource_impl(
                this,
                dst_data,
                dst_row_pitch,
                dst_depth_pitch,
                src_subresource,
                src_box,
            )
        }
    })
}

unsafe extern "win64" fn resource_get_heap_properties(
    this: *mut ResourceXObject,
    p_heap_properties: *mut D3d12HeapProperties,
    p_heap_flags: *mut u32,
) -> HResult {
    ffi_guard(E_FAIL, || {
        // SAFETY: Validated for non-null and alignment.
        let Some(obj) = (unsafe { checked_ref(this) }) else {
            return E_INVALIDARG;
        };
        if !p_heap_properties.is_null() {
            // SAFETY: `checked_write` validates non-null and alignment.
            if !unsafe { checked_write(p_heap_properties, obj.inner.heap_properties) } {
                return E_INVALIDARG;
            }
        }
        if !p_heap_flags.is_null() {
            // SAFETY: `checked_write` validates non-null and alignment.
            if !unsafe { checked_write(p_heap_flags, obj.inner.heap_flags) } {
                return E_INVALIDARG;
            }
        }
        S_OK
    })
}

/// Static vtable for [`ResourceXObject`].
pub static RESOURCE_VTABLE: ResourceVtable =
    VtableBuilder::<{ resource_slots::TABLE_LEN }>::new_d3d12_object::<ResourceXInner>()
        .with_slot(resource_slots::GET_DEVICE, resource_get_device as VtableSlot)
        .with_slot(resource_slots::MAP, resource_map as VtableSlot)
        .with_slot(resource_slots::UNMAP, resource_unmap as VtableSlot)
        .with_slot(resource_slots::GET_DESC, resource_get_desc as VtableSlot)
        .with_slot(
            resource_slots::GET_GPU_VIRTUAL_ADDRESS,
            resource_get_gpu_va as VtableSlot,
        )
        .with_slot(
            resource_slots::WRITE_TO_SUBRESOURCE,
            resource_write_to_subresource as VtableSlot,
        )
        .with_slot(
            resource_slots::READ_FROM_SUBRESOURCE,
            resource_read_from_subresource as VtableSlot,
        )
        .with_slot(
            resource_slots::GET_HEAP_PROPERTIES,
            resource_get_heap_properties as VtableSlot,
        )
        .build();

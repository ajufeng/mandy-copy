//! Clean-room regression tests for Boot-Driven Bring-Up Pass 1 (`vk-d3d12x`):
//! - `__XMemAllocationHooks__` backing & drop-free for `CreateDescriptorHeap` and committed resources
//! - DeviceX slot 26 (`GetCustomHeapProperties`), slot 55 (`CreateDerivedPipelineState`),
//!   slot 69 (`SetDebugErrorFilterX`), slots 70/71 (`CreatePlacedSRV/UAV_X`),
//!   slot 108 (`GetResourceAllocationInfo2`)
//! - `AllocatorX` slot 9 (`SetAllocatorCallbackX`)
//! - `ListX` Xbox slot table (`31`, `49`, `59/57`, `60/58`, `75/73`, `101/99`, `126/124`)
//! - `mip_levels == 0` full mip-chain sizing & unrecognized layout fallback
//! - `QueueX` console no-op slots (`14`, `15`, `23/21`, `24/22`) & monotonic `GetClockCalibration`
//! - Full DXGI COM chain (`DeviceX` -> `IDXGIDevice` -> `IDXGIAdapter` -> `IDXGIFactory` &
//!   `IDXGIOutput::GetDisplayModeListX` slot 21)

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use vk_cmd_ir::{GpuVa, PipelineBindPoint, PipelineId, ResourceId};
use vk_d3d12x::abi::{
    ConsoleAbiEra, allocator_slots, device_slots, heap_slots, list_slots, queue_slots,
    resource_slots, vtable_fn,
};
use vk_d3d12x::com::ComPtr;
use vk_d3d12x::device::{DeviceXObject, create_device_x};
use vk_d3d12x::dxgi::{
    DxgiAdapterDesc, DxgiAdapterXObject, DxgiDeviceXObject, DxgiFactoryXObject, DxgiModeDesc1,
    DxgiOutputDesc, DxgiOutputXObject, IID_IDXGI_ADAPTER, IID_IDXGI_DEVICE, IID_IDXGI_FACTORY,
};
use vk_d3d12x::hooks::{
    GuestComputePsoRequest, GuestGraphicsPsoRequest, LiveResourceResult, PipelineCreationHook,
    ResourceCreationHook,
};
use vk_d3d12x::list::ListXObject;
use vk_d3d12x::objects::{AllocatorXObject, HeapXObject, PsoXObject, ResourceXObject};
use vk_d3d12x::queue::QueueXObject;
use vk_d3d12x::state::{DeviceRuntimeConfig, XMemAllocationHooksTable};
use vk_d3d12x::types::{
    D3d12CommandQueueDesc, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc, D3d12HeapProperties,
    D3d12PlacedSubresourceFootprint, D3d12ResourceAllocationInfo, D3d12ResourceDesc,
    DXGI_ERROR_MORE_DATA, DxgiSampleDesc, E_INVALIDARG, Guid, HResult,
    IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP,
    IID_ID3D12_DEVICE, IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_PIPELINE_STATE,
    IID_ID3D12_RESOURCE, S_OK, XboxNativeGraphicsPipelineStateDesc,
};
use vk_d3d12x::{
    D3d12ResourceAllocationInfo1, XMEM_COMMITTED_RESOURCE_ATTRIBUTES, XMEM_DESCRIPTOR_HEAP_ATTRIBUTES,
};

// Serialize tests that touch the static hook tracking counters.
static HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());
static HOOK_ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static HOOK_FREE_COUNT: AtomicUsize = AtomicUsize::new(0);
static HOOK_LAST_ATTR: AtomicU64 = AtomicU64::new(0);
static HOOK_LAST_FREE_ATTR: AtomicU64 = AtomicU64::new(0);

static HOOK_ALLOCS: Mutex<Vec<(usize, Layout)>> = Mutex::new(Vec::new());

unsafe extern "win64" fn test_xmem_alloc(size: usize, attr: u64) -> *mut c_void {
    let eff_size = size.max(64);
    let layout = Layout::from_size_align(eff_size, 64).expect("valid layout");
    // SAFETY: Non-zero power-of-two aligned layout.
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    HOOK_ALLOC_COUNT.fetch_add(1, Ordering::AcqRel);
    HOOK_LAST_ATTR.store(attr, Ordering::Release);
    HOOK_ALLOCS.lock().unwrap().push((ptr as usize, layout));
    ptr.cast()
}

unsafe extern "win64" fn test_xmem_free(ptr: *mut c_void, attr: u64) {
    let addr = ptr as usize;
    let entry = {
        let mut list = HOOK_ALLOCS.lock().unwrap();
        list.iter()
            .position(|(a, _)| *a == addr)
            .map(|i| list.swap_remove(i))
    };
    if let Some((a, layout)) = entry {
        HOOK_FREE_COUNT.fetch_add(1, Ordering::AcqRel);
        HOOK_LAST_FREE_ATTR.store(attr, Ordering::Release);
        // SAFETY: `a` was allocated with `layout` in `test_xmem_alloc`.
        unsafe { dealloc(a as *mut u8, layout) };
    }
}

#[test]
fn xmem_hooks_back_descriptor_heap_and_committed_resource_and_free_on_drop() {
    let _guard = HOOK_TEST_LOCK.lock().unwrap();
    HOOK_ALLOC_COUNT.store(0, Ordering::SeqCst);
    HOOK_FREE_COUNT.store(0, Ordering::SeqCst);
    HOOK_LAST_ATTR.store(0, Ordering::SeqCst);
    HOOK_LAST_FREE_ATTR.store(0, Ordering::SeqCst);

    let dev = create_device_x(DeviceRuntimeConfig::default());
    let hooks = XMemAllocationHooksTable {
        alloc: Some(test_xmem_alloc),
        free: Some(test_xmem_free),
    };
    // SAFETY: `hooks` stays alive on the stack until `clear_xmem_allocation_hooks` below.
    unsafe { dev.inner.state.set_xmem_allocation_hooks(&hooks) };

    // 1. Descriptor heap uses hooks with XMEM_DESCRIPTOR_HEAP_ATTRIBUTES and returns hook VA in RAX.
    type CreateHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type GetStartVaFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;

    let heap_desc = D3d12DescriptorHeapDesc {
        heap_type: 0,
        num_descriptors: 64,
        flags: 1,
        node_mask: 0,
    };
    let mut raw_heap: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid COM vtable slot 14 (`CreateDescriptorHeap`).
    let hr = unsafe {
        let f: CreateHeapFn = vtable_fn(dev.as_raw(), device_slots::CREATE_DESCRIPTOR_HEAP);
        f(dev.as_raw(), &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_heap)
    };
    assert_eq!(hr, S_OK);
    assert_eq!(HOOK_ALLOC_COUNT.load(Ordering::Acquire), 1);
    assert_eq!(HOOK_LAST_ATTR.load(Ordering::Acquire), XMEM_DESCRIPTOR_HEAP_ATTRIBUTES);

    // SAFETY: `raw_heap` is a newly created `HeapXObject`.
    let heap = unsafe { ComPtr::from_raw_owned(raw_heap.cast::<HeapXObject>()) }.unwrap();
    // SAFETY: Slots 9 & 10 return scalar u64 VA directly in RAX.
    let (cpu_va, gpu_va) = unsafe {
        let f9: GetStartVaFn =
            vtable_fn(heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        let f10: GetStartVaFn =
            vtable_fn(heap.as_raw(), heap_slots::GET_GPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        (f9(heap.as_raw()), f10(heap.as_raw()))
    };
    assert_ne!(cpu_va, 0);
    assert_eq!(cpu_va, gpu_va);
    drop(heap);
    assert_eq!(HOOK_FREE_COUNT.load(Ordering::Acquire), 1);
    assert_eq!(HOOK_LAST_FREE_ATTR.load(Ordering::Acquire), XMEM_DESCRIPTOR_HEAP_ATTRIBUTES);

    // 2. Committed resource leases via hooks with XMEM_COMMITTED_RESOURCE_ATTRIBUTES and frees on drop.
    type CreateCommittedFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    let hp = D3d12HeapProperties {
        heap_type: 1,
        creation_node_mask: 1,
        visible_node_mask: 1,
        ..D3d12HeapProperties::default()
    };
    let rdesc = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 256,
        height: 256,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 1,
    };
    let mut raw_res: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid COM vtable slot 27 (`CreateCommittedResource`).
    let hr = unsafe {
        let f: CreateCommittedFn = vtable_fn(dev.as_raw(), device_slots::CREATE_COMMITTED_RESOURCE);
        f(dev.as_raw(), &hp, 0, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_res)
    };
    assert_eq!(hr, S_OK);
    assert_eq!(HOOK_ALLOC_COUNT.load(Ordering::Acquire), 2);
    assert_eq!(HOOK_LAST_ATTR.load(Ordering::Acquire), XMEM_COMMITTED_RESOURCE_ATTRIBUTES);
    // SAFETY: `raw_res` is a newly created `ResourceXObject`.
    let res = unsafe { ComPtr::from_raw_owned(raw_res.cast::<ResourceXObject>()) }.unwrap();
    // `ResourceX::Map()` MUST succeed on XMem-hook-leased committed resources (UMA CPU access).
    type MapFn =
        unsafe extern "win64" fn(*mut ResourceXObject, u32, *const c_void, *mut *mut c_void) -> HResult;
    let mut mapped: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid COM vtable slot 8 (`Map`) on live `ResourceXObject`.
    let map_hr = unsafe {
        let f: MapFn = vtable_fn(res.as_raw(), resource_slots::MAP);
        f(res.as_raw(), 0, std::ptr::null(), &mut mapped)
    };
    assert_eq!(map_hr, S_OK);
    assert!(!mapped.is_null());
    assert_eq!(mapped as u64, res.inner.gpu_va.0);
    // SAFETY: Mapped hook buffer is live and zeroed (`256*256*4` bytes).
    unsafe {
        *(mapped.cast::<u32>()) = 0xA5A5_5A5A;
        assert_eq!(*(mapped.cast::<u32>()), 0xA5A5_5A5A);
    }
    drop(res);
    assert_eq!(HOOK_FREE_COUNT.load(Ordering::Acquire), 2);
    assert_eq!(HOOK_LAST_FREE_ATTR.load(Ordering::Acquire), XMEM_COMMITTED_RESOURCE_ATTRIBUTES);

    dev.inner.state.clear_xmem_allocation_hooks();

    // 3. When `resource_hook` replaces a committed buffer's GPU VA with a live BDA, the unused
    //    XMem lease is immediately freed (zero double-consumption of title memory).
    struct BdaOverrideHook;
    impl ResourceCreationHook for BdaOverrideHook {
        fn on_create_resource(
            &self,
            _id: ResourceId,
            desc: &D3d12ResourceDesc,
            _heap_properties: &D3d12HeapProperties,
            _heap_flags: u32,
            _gpu_va: GpuVa,
            _size_bytes: u64,
            _placed_on_heap: bool,
        ) -> Option<LiveResourceResult> {
            (desc.dimension == 1).then_some(LiveResourceResult {
                device_address: Some(0x0000_DEAD_BEEF_0000),
                mapped_ptr: None,
            })
        }
    }
    let dev2 = create_device_x(DeviceRuntimeConfig {
        resource_hook: Some(Arc::new(BdaOverrideHook)),
        ..DeviceRuntimeConfig::default()
    });
    // SAFETY: `hooks` stays alive on stack until cleared below.
    unsafe { dev2.inner.state.set_xmem_allocation_hooks(&hooks) };
    let bdesc = D3d12ResourceDesc {
        dimension: 1,
        alignment: 0,
        width: 4096,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0,
    };
    let mut raw_buf: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 27 call on `dev2`.
    let hr = unsafe {
        let f: CreateCommittedFn = vtable_fn(dev2.as_raw(), device_slots::CREATE_COMMITTED_RESOURCE);
        f(dev2.as_raw(), &hp, 0, &bdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_buf)
    };
    assert_eq!(hr, S_OK);
    assert_eq!(HOOK_ALLOC_COUNT.load(Ordering::Acquire), 3);
    // Lease freed immediately on BDA override (even BEFORE dropping `buf`!).
    assert_eq!(HOOK_FREE_COUNT.load(Ordering::Acquire), 3);
    // SAFETY: Newly created `ResourceXObject`.
    let buf = unsafe { ComPtr::from_raw_owned(raw_buf.cast::<ResourceXObject>()) }.unwrap();
    assert_eq!(buf.inner.gpu_va.0, 0x0000_DEAD_BEEF_0000);
    assert!(buf.inner.xmem_lease_va.is_none());
    assert!(buf.inner.cpu_map_ptr().is_none());
    drop(buf);
    dev2.inner.state.clear_xmem_allocation_hooks();
}

#[test]
fn device_slot_26_and_108_dual_sret_and_mip0_sizing() {
    let dev = create_device_x(DeviceRuntimeConfig::default());

    // Slot 26: GetCustomHeapProperties supports BOTH (out, this) and (this, out) sret.
    type GetCustomHeapFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
    ) -> *mut D3d12HeapProperties;
    let mut out_c = D3d12HeapProperties::default();
    let mut out_pc = D3d12HeapProperties::default();
    // SAFETY: Valid slot 26 calls in both argument orders.
    unsafe {
        let f: GetCustomHeapFn = vtable_fn(dev.as_raw(), device_slots::GET_CUSTOM_HEAP_PROPERTIES);
        let r1 = f(std::ptr::from_mut(&mut out_c).cast(), dev.as_raw().cast(), 1, 2);
        assert_eq!(r1, std::ptr::from_mut(&mut out_c));
        let r2 = f(dev.as_raw().cast(), std::ptr::from_mut(&mut out_pc).cast(), 1, 1);
        assert_eq!(r2, std::ptr::from_mut(&mut out_pc));
    }
    assert_eq!(out_c.heap_type, 4);
    assert_eq!(out_c.cpu_page_property, 3); // Console UMA UPLOAD -> WRITE_BACK (3)
    assert_eq!(out_c.memory_pool_preference, 1); // L0
    assert_eq!(out_pc.cpu_page_property, 1); // DEFAULT -> NOT_AVAILABLE (1)

    // Slot 108: GetResourceAllocationInfo2 with mip_levels=0 expansion + p_info1 array.
    type GetAllocInfo2Fn = unsafe extern "win64" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        *const D3d12ResourceDesc,
        *mut D3d12ResourceAllocationInfo1,
    ) -> *mut D3d12ResourceAllocationInfo;

    let tex_mip1 = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 512,
        height: 512,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0,
    };
    let tex_mip0 = D3d12ResourceDesc {
        mip_levels: 0,
        ..tex_mip1
    };
    let tex_unmapped_layout = D3d12ResourceDesc {
        layout: 0x1FE,
        ..tex_mip1
    };
    let descs = [tex_mip1, tex_mip0, tex_unmapped_layout];
    let mut info1 = [D3d12ResourceAllocationInfo1::default(); 3];
    let mut summary_c = D3d12ResourceAllocationInfo::default();
    let mut summary_pc = D3d12ResourceAllocationInfo::default();
    // SAFETY: Valid slot 108 calls in both (out, this) and (this, out) orders.
    unsafe {
        let f: GetAllocInfo2Fn =
            vtable_fn(dev.as_raw(), device_slots::GET_RESOURCE_ALLOCATION_INFO_2);
        let r1 = f(
            std::ptr::from_mut(&mut summary_c).cast(),
            dev.as_raw().cast(),
            0,
            3,
            descs.as_ptr(),
            info1.as_mut_ptr(),
        );
        assert_eq!(r1, std::ptr::from_mut(&mut summary_c));
        let r2 = f(
            dev.as_raw().cast(),
            std::ptr::from_mut(&mut summary_pc).cast(),
            0,
            3,
            descs.as_ptr(),
            std::ptr::null_mut(),
        );
        assert_eq!(r2, std::ptr::from_mut(&mut summary_pc));
    }
    assert_ne!(summary_c.size_in_bytes, u64::MAX);
    assert_eq!(summary_c, summary_pc);
    assert!(info1[1].size_in_bytes > info1[0].size_in_bytes, "mip_levels=0 must expand full mip chain");
    assert!(info1[2].size_in_bytes >= 512 * 512 * 4, "unmapped console layout must fall back cleanly");

    // Zero-width texture must be rejected (`size_in_bytes == u64::MAX`).
    let tex_zero_w = D3d12ResourceDesc {
        width: 0,
        ..tex_mip1
    };
    let mut bad_info = D3d12ResourceAllocationInfo::default();
    // SAFETY: Valid slot 108 call with zero-width descriptor.
    unsafe {
        let f: GetAllocInfo2Fn =
            vtable_fn(dev.as_raw(), device_slots::GET_RESOURCE_ALLOCATION_INFO_2);
        f(
            dev.as_raw().cast(),
            std::ptr::from_mut(&mut bad_info).cast(),
            0,
            1,
            &tex_zero_w,
            std::ptr::null_mut(),
        );
    }
    assert_eq!(bad_info.size_in_bytes, u64::MAX);

    // GetCopyableFootprints (slot 38) expands `mip_levels == 0` full mip chain (512x512 -> 10 mips).
    type GetFootprintsFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12ResourceDesc,
        u32,
        u32,
        u64,
        *mut D3d12PlacedSubresourceFootprint,
        *mut u32,
        *mut u64,
        *mut u64,
    );
    let mut layouts = [D3d12PlacedSubresourceFootprint::default(); 10];
    let mut total_bytes = 0u64;
    // SAFETY: Valid slot 38 call with 10 footprints for a 512x512 mip_levels=0 texture.
    unsafe {
        let f: GetFootprintsFn = vtable_fn(dev.as_raw(), device_slots::GET_COPYABLE_FOOTPRINTS);
        f(
            dev.as_raw(),
            &tex_mip0,
            0,
            10,
            0,
            layouts.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total_bytes,
        );
    }
    assert_ne!(total_bytes, u64::MAX);
    assert_eq!(layouts[0].footprint.width, 512);
    assert_eq!(layouts[9].footprint.width, 1);
}

#[test]
fn device_slots_55_69_70_71_and_allocator_slot_9() {
    struct DerivedTracker {
        pairs: Mutex<Vec<(PipelineId, PipelineId)>>,
    }
    impl PipelineCreationHook for DerivedTracker {
        fn on_create_graphics_pso(&self, _req: GuestGraphicsPsoRequest) {}
        fn on_create_compute_pso(&self, _req: GuestComputePsoRequest) {}
        fn on_create_derived_pso(
            &self,
            base_id: PipelineId,
            derived_id: PipelineId,
            _overrides: &[vk_pipelines::DerivedPsoOverride],
        ) {
            self.pairs.lock().unwrap().push((base_id, derived_id));
        }
    }
    let tracker = Arc::new(DerivedTracker {
        pairs: Mutex::new(Vec::new()),
    });
    let dev = create_device_x(DeviceRuntimeConfig {
        pipeline_hook: Some(Arc::clone(&tracker) as Arc<dyn PipelineCreationHook>),
        ..DeviceRuntimeConfig::default()
    });

    // Slot 69: SetDebugErrorFilterX -> S_OK.
    type FilterFn = unsafe extern "win64" fn(*mut DeviceXObject, usize, usize) -> HResult;
    // SAFETY: Valid slot 69 call.
    let hr = unsafe {
        let f: FilterFn = vtable_fn(dev.as_raw(), device_slots::SET_DEBUG_ERROR_FILTER_X);
        f(dev.as_raw(), 0, 0)
    };
    assert_eq!(hr, S_OK);

    // Create a base graphics PSO via slot 57, then derive via slot 55.
    type DeserGfxFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const XboxNativeGraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type DerivedPsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut PsoXObject,
        u32,
        *const u8,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;

    let dummy_state = [0u8; 64];
    let gdesc = XboxNativeGraphicsPipelineStateDesc {
        p_state_blob: dummy_state.as_ptr(),
        state_blob_size: dummy_state.len() as u64,
        ..XboxNativeGraphicsPipelineStateDesc::default()
    };
    let mut raw_base: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 57 call.
    let hr = unsafe {
        let f: DeserGfxFn =
            vtable_fn(dev.as_raw(), device_slots::DESERIALIZE_GRAPHICS_PIPELINE_STATE_X);
        f(dev.as_raw(), &gdesc, &IID_ID3D12_PIPELINE_STATE, &mut raw_base)
    };
    assert_eq!(hr, S_OK);
    // SAFETY: Newly created `PsoXObject`.
    let base_pso = unsafe { ComPtr::from_raw_owned(raw_base.cast::<PsoXObject>()) }.unwrap();

    let mut rec_valid = vec![0u8; 0x14c * 2];
    rec_valid[0..4].copy_from_slice(&2u32.to_le_bytes()); // Blend tag
    rec_valid[0x14c..0x150].copy_from_slice(&5u32.to_le_bytes()); // StencilReadWriteMask tag
    let mut raw_derived: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 55 call.
    let hr = unsafe {
        let f: DerivedPsoFn =
            vtable_fn(dev.as_raw(), device_slots::CREATE_DERIVED_PIPELINE_STATE);
        f(
            dev.as_raw(),
            base_pso.as_raw(),
            2,
            rec_valid.as_ptr(),
            &IID_ID3D12_PIPELINE_STATE,
            &mut raw_derived,
        )
    };
    assert_eq!(hr, S_OK);
    // SAFETY: Newly created derived `PsoXObject`.
    let derived_pso = unsafe { ComPtr::from_raw_owned(raw_derived.cast::<PsoXObject>()) }.unwrap();
    assert_ne!(derived_pso.inner.id, base_pso.inner.id);
    assert_eq!(derived_pso.inner.bind_point, PipelineBindPoint::Graphics);
    assert_eq!(
        *tracker.pairs.lock().unwrap(),
        vec![(base_pso.inner.id, derived_pso.inner.id)]
    );

    // Reject unknown tag (99) and invalid count (0 / 5).
    let mut rec_bad = vec![0u8; 0x14c];
    rec_bad[0..4].copy_from_slice(&99u32.to_le_bytes());
    let mut raw_err: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 55 rejection checks.
    unsafe {
        let f: DerivedPsoFn =
            vtable_fn(dev.as_raw(), device_slots::CREATE_DERIVED_PIPELINE_STATE);
        assert_eq!(
            f(dev.as_raw(), base_pso.as_raw(), 1, rec_bad.as_ptr(), &IID_ID3D12_PIPELINE_STATE, &mut raw_err),
            E_INVALIDARG
        );
        assert_eq!(
            f(dev.as_raw(), base_pso.as_raw(), 0, rec_valid.as_ptr(), &IID_ID3D12_PIPELINE_STATE, &mut raw_err),
            E_INVALIDARG
        );
        assert_eq!(
            f(dev.as_raw(), base_pso.as_raw(), 5, rec_valid.as_ptr(), &IID_ID3D12_PIPELINE_STATE, &mut raw_err),
            E_INVALIDARG
        );
    }

    // Slots 70 & 71: CreatePlacedSRV/UAV_X write non-zero GFX10 descriptors into a live heap.
    type CreateHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type PlacedViewFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12ResourceDesc,
        *const u32,
        D3d12CpuDescriptorHandle,
    );
    let hdesc = D3d12DescriptorHeapDesc {
        heap_type: 0,
        num_descriptors: 8,
        flags: 1,
        node_mask: 0,
    };
    let mut raw_heap: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 14 call.
    let hr = unsafe {
        let f: CreateHeapFn = vtable_fn(dev.as_raw(), device_slots::CREATE_DESCRIPTOR_HEAP);
        f(dev.as_raw(), &hdesc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_heap)
    };
    assert_eq!(hr, S_OK);
    // SAFETY: Newly created `HeapXObject`.
    let heap = unsafe { ComPtr::from_raw_owned(raw_heap.cast::<HeapXObject>()) }.unwrap();
    let start_va = heap.inner.start_va;
    let buf_desc = D3d12ResourceDesc {
        dimension: 1,
        width: 4096,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 4,
        alignment: 0,
    };
    let mut view_words = [0u32; 16];
    view_words[0] = 0; // format
    view_words[1] = 1; // BUFFER
    view_words[5] = 256; // num_elems
    view_words[6] = 16; // stride
    view_words[10] = 0x1234_0000;
    view_words[11] = 0x0000_000E;
    // SAFETY: Slots 70 & 71 write into valid slots 0 and 1 of `heap`.
    unsafe {
        let srv_f: PlacedViewFn =
            vtable_fn(dev.as_raw(), device_slots::CREATE_PLACED_SHADER_RESOURCE_VIEW_X);
        let uav_f: PlacedViewFn =
            vtable_fn(dev.as_raw(), device_slots::CREATE_PLACED_UNORDERED_ACCESS_VIEW_X);
        srv_f(dev.as_raw(), &buf_desc, view_words.as_ptr(), D3d12CpuDescriptorHandle { ptr: start_va });
        uav_f(
            dev.as_raw(),
            &buf_desc,
            view_words.as_ptr(),
            D3d12CpuDescriptorHandle { ptr: start_va + 32 },
        );
        let w0_srv = *(start_va as *const u32);
        let w0_uav = *((start_va + 32) as *const u32);
        assert_eq!(w0_srv, 0x1234_0000);
        assert_eq!(w0_uav, 0x1234_0000);
    }

    // AllocatorX slot 9: SetAllocatorCallbackX -> S_OK.
    type CreateAllocFn =
        unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type SetCbFn = unsafe extern "win64" fn(*mut AllocatorXObject, usize, usize) -> HResult;
    let mut raw_alloc: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 9 device & allocator calls.
    unsafe {
        let cf: CreateAllocFn = vtable_fn(dev.as_raw(), device_slots::CREATE_COMMAND_ALLOCATOR);
        assert_eq!(cf(dev.as_raw(), 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_alloc), S_OK);
        let alloc = ComPtr::from_raw_owned(raw_alloc.cast::<AllocatorXObject>()).unwrap();
        let sf: SetCbFn = vtable_fn(alloc.as_raw(), allocator_slots::SET_ALLOCATOR_CALLBACK_X);
        assert_eq!(sf(alloc.as_raw(), 0x1234_5678, 0x9ABC_DEF0), S_OK);
    }
}

#[test]
fn list_queue_console_slots_and_dxgi_com_chain() {
    let dev = create_device_x(DeviceRuntimeConfig::default());

    // QueueX console no-op slots (14, 15, 23, 24) and monotonic GetClockCalibration.
    type CreateQueueFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12CommandQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type QueueNoopFn = unsafe extern "win64" fn(*mut QueueXObject, usize, usize) -> HResult;
    type GetCalFn = unsafe extern "win64" fn(*mut QueueXObject, *mut u64, *mut u64) -> HResult;

    let qdesc = D3d12CommandQueueDesc::default();
    let mut raw_q: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid QueueX creation and slot calls.
    unsafe {
        let cf: CreateQueueFn = vtable_fn(dev.as_raw(), device_slots::CREATE_COMMAND_QUEUE);
        assert_eq!(cf(dev.as_raw(), &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let q = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();
        let era = ConsoleAbiEra::Newer;
        for slot in [
            queue_slots::NEWER_CONSOLE_NOOP_14,
            queue_slots::NEWER_CONSOLE_NOOP_15,
            era.queue_slot(queue_slots::OLDER_SUSPEND_X),
            era.queue_slot(queue_slots::OLDER_RESUME_X),
        ] {
            let nf: QueueNoopFn = vtable_fn(q.as_raw(), slot);
            assert_eq!(nf(q.as_raw(), 0, 0), S_OK);
        }
        let cal_f: GetCalFn =
            vtable_fn(q.as_raw(), era.queue_slot(queue_slots::OLDER_GET_CLOCK_CALIBRATION));
        let (mut gpu1, mut cpu1) = (0u64, 0u64);
        assert_eq!(cal_f(q.as_raw(), &mut gpu1, &mut cpu1), S_OK);
        assert!(gpu1 > 0 && cpu1 > 0);
        let (mut gpu2, mut cpu2) = (0u64, 0u64);
        assert_eq!(cal_f(q.as_raw(), &mut gpu2, &mut cpu2), S_OK);
        assert!(gpu2 >= gpu1 && cpu2 >= cpu1);
    }

    // ListX Xbox slots: ExecuteBundle(31), SOSetTargets(49), SetPredication(59), EndEvent(60),
    // PsDepthOrder(75), DriverHintX(101), RSSetShadingRate(126).
    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut c_void,
        *mut PsoXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type NoopListFn = unsafe extern "win64" fn(*mut ListXObject, usize, usize, usize);
    type SetPredFn = unsafe extern "win64" fn(*mut ListXObject, *mut ResourceXObject, u64, u32);
    let mut raw_list: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid ListX creation and Xbox console slot calls.
    unsafe {
        let cf: CreateListFn = vtable_fn(dev.as_raw(), device_slots::CREATE_COMMAND_LIST);
        assert_eq!(
            cf(
                dev.as_raw(),
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut raw_list
            ),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap();
        let era = ConsoleAbiEra::Newer;
        let pred_f: SetPredFn =
            vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_SET_PREDICATION));
        pred_f(list.as_raw(), std::ptr::null_mut(), 0, 0);
        for slot in [
            list_slots::SO_SET_TARGETS,
            era.list_slot(list_slots::OLDER_END_EVENT),
            era.list_slot(list_slots::OLDER_PS_DEPTH_ORDER),
            era.list_slot(list_slots::OLDER_DRIVER_HINT_X),
            era.list_slot(list_slots::OLDER_RS_SET_SHADING_RATE),
        ] {
            let f: NoopListFn = vtable_fn(list.as_raw(), slot);
            f(list.as_raw(), 0, 0, 0);
        }
    }

    // Slot 133: CreatePlacedResourceAtAddressX stores DEFAULT heap_properties (heap_type=1).
    type PlacedAtAddrFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type GetHeapPropsFn =
        unsafe extern "win64" fn(*mut ResourceXObject, *mut D3d12HeapProperties, *mut u32) -> HResult;
    let bdesc = D3d12ResourceDesc {
        dimension: 1,
        width: 65536,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0,
        alignment: 0,
    };
    let mut raw_placed: *mut c_void = std::ptr::null_mut();
    // SAFETY: Valid slot 133 and ResourceX::GetHeapProperties calls.
    unsafe {
        let f: PlacedAtAddrFn =
            vtable_fn(dev.as_raw(), device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);
        assert_eq!(
            f(dev.as_raw(), 0x1_0000_0000, &bdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_placed),
            S_OK
        );
        let res = ComPtr::from_raw_owned(raw_placed.cast::<ResourceXObject>()).unwrap();
        let gf: GetHeapPropsFn = vtable_fn(res.as_raw(), resource_slots::GET_HEAP_PROPERTIES);
        let mut hp = D3d12HeapProperties::default();
        let mut hf = 0u32;
        assert_eq!(gf(res.as_raw(), &mut hp, &mut hf), S_OK);
        assert_eq!(hp.heap_type, 1);
        assert_eq!(hp.creation_node_mask, 1);
    }

    // DXGI COM chain: DeviceX -> IDXGIDevice -> IDXGIAdapter -> IDXGIFactory & IDXGIOutput::slot 21.
    type QiFn =
        unsafe extern "win64" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult;
    type GetAdapterFn =
        unsafe extern "win64" fn(*mut DxgiDeviceXObject, *mut *mut c_void) -> HResult;
    type AdapterGetDescFn =
        unsafe extern "win64" fn(*mut DxgiAdapterXObject, *mut DxgiAdapterDesc) -> HResult;
    type AdapterEnumOutFn =
        unsafe extern "win64" fn(*mut DxgiAdapterXObject, u32, *mut *mut c_void) -> HResult;
    type AdapterGetParentFn =
        unsafe extern "win64" fn(*mut DxgiAdapterXObject, *const Guid, *mut *mut c_void) -> HResult;
    type OutputGetDescFn =
        unsafe extern "win64" fn(*mut DxgiOutputXObject, *mut DxgiOutputDesc) -> HResult;
    type OutputGetModes1Fn = unsafe extern "win64" fn(
        *mut DxgiOutputXObject,
        u32,
        u32,
        *mut u32,
        *mut DxgiModeDesc1,
    ) -> HResult;

    // SAFETY: Valid COM QueryInterface & DXGI chain traversal.
    unsafe {
        let dev_qi: QiFn = vtable_fn(dev.as_raw(), 0);
        let mut raw_dxgi_dev: *mut c_void = std::ptr::null_mut();
        assert_eq!(dev_qi(dev.as_raw().cast(), &IID_IDXGI_DEVICE, &mut raw_dxgi_dev), S_OK);
        let dxgi_dev = ComPtr::from_raw_owned(raw_dxgi_dev.cast::<DxgiDeviceXObject>()).unwrap();

        // Round-trip QI from IDXGIDevice back to ID3D12Device preserves identity.
        let dxgi_qi: QiFn = vtable_fn(dxgi_dev.as_raw(), 0);
        let mut raw_back: *mut c_void = std::ptr::null_mut();
        assert_eq!(dxgi_qi(dxgi_dev.as_raw().cast(), &IID_ID3D12_DEVICE, &mut raw_back), S_OK);
        assert_eq!(raw_back, dev.as_raw().cast());
        let _back = ComPtr::from_raw_owned(raw_back.cast::<DeviceXObject>()).unwrap();

        let get_adapter: GetAdapterFn = vtable_fn(dxgi_dev.as_raw(), 7);
        let mut raw_adapter: *mut c_void = std::ptr::null_mut();
        assert_eq!(get_adapter(dxgi_dev.as_raw(), &mut raw_adapter), S_OK);
        let adapter = ComPtr::from_raw_owned(raw_adapter.cast::<DxgiAdapterXObject>()).unwrap();

        let get_desc: AdapterGetDescFn = vtable_fn(adapter.as_raw(), 8);
        let mut adesc = std::mem::zeroed::<DxgiAdapterDesc>();
        assert_eq!(get_desc(adapter.as_raw(), &mut adesc), S_OK);
        assert_eq!(adesc.vendor_id, 0); // Strictly vendor-neutral
        assert!(adesc.dedicated_video_memory >= 1024 * 1024 * 1024);

        let get_parent: AdapterGetParentFn = vtable_fn(adapter.as_raw(), 6);
        let mut raw_factory: *mut c_void = std::ptr::null_mut();
        assert_eq!(get_parent(adapter.as_raw(), &IID_IDXGI_FACTORY, &mut raw_factory), S_OK);
        let _factory = ComPtr::from_raw_owned(raw_factory.cast::<DxgiFactoryXObject>()).unwrap();

        let enum_out: AdapterEnumOutFn = vtable_fn(adapter.as_raw(), 7);
        let mut raw_output: *mut c_void = std::ptr::null_mut();
        assert_eq!(enum_out(adapter.as_raw(), 0, &mut raw_output), S_OK);
        let output = ComPtr::from_raw_owned(raw_output.cast::<DxgiOutputXObject>()).unwrap();

        let out_desc_f: OutputGetDescFn = vtable_fn(output.as_raw(), 7);
        let mut odesc = std::mem::zeroed::<DxgiOutputDesc>();
        assert_eq!(out_desc_f(output.as_raw(), &mut odesc), S_OK);
        assert_eq!(odesc.desktop_right, 3840);
        assert_eq!(odesc.desktop_bottom, 2160);

        let modes_x: OutputGetModes1Fn = vtable_fn(output.as_raw(), 21);
        let mut count = 0u32;
        let mut mode = DxgiModeDesc1::default();
        // Non-null `p_desc` with `*p_num_modes == 0` MUST return `DXGI_ERROR_MORE_DATA`.
        assert_eq!(modes_x(output.as_raw(), 28, 0, &mut count, &mut mode), DXGI_ERROR_MORE_DATA);
        assert_eq!(modes_x(output.as_raw(), 28, 0, &mut count, std::ptr::null_mut()), S_OK);
        assert_eq!(count, 1);
        assert_eq!(modes_x(output.as_raw(), 28, 0, &mut count, &mut mode), S_OK);
        assert_eq!(mode.width, 3840);
        assert_eq!(mode.height, 2160);
        assert_eq!(mode.format, 28);
        assert_eq!(mode.scaling, 0); // DXGI_MODE_SCALING_UNSPECIFIED

        let get_adapter_parent: QiFn = vtable_fn(dxgi_dev.as_raw(), 6);
        let mut raw_ad2: *mut c_void = std::ptr::null_mut();
        assert_eq!(get_adapter_parent(dxgi_dev.as_raw().cast(), &IID_IDXGI_ADAPTER, &mut raw_ad2), S_OK);
        let _ad2 = ComPtr::from_raw_owned(raw_ad2.cast::<DxgiAdapterXObject>()).unwrap();
    }
}

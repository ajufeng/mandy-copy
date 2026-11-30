//! Comprehensive `extern "win64"` ABI, dual-era vtable, Fence slot 12, inline header,
//! `XboxBvhBuilder.dll`, and mock `vk-scheduler` + `vk-memory` integration tests for `vk-d3d12x`.

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use vk_cmd_ir::{Command, CompareOp, PipelineSyncFlags, PrimitiveTopology, ValueSize, WriteValueFlags};
use vk_memory::{AddressSpace, AddressSpaceConfig, VirtualPageProtectOps};
use vk_present::{FramePacer, FrameStatMask, FrameWaitFlags, ManualClock};
use vk_rdna_decode::blob_a::STATE_A_TAG;
use vk_scheduler::{
    AtomicValueMemory, FENCE_DEVICE_LOST_VALUE, FenceRegistry, QueueScheduler, SchedulerConfig,
};

use vk_d3d12x::*;

/// Helper constructing a minimal valid 380-byte VS State Blob A for `DeserializeGraphicsPipelineStateX`.
fn make_valid_blob_a(shader_mask: u32, color_control: u32, cb_target_mask: u32) -> Vec<u8> {
    let mut blob = vec![0u8; 380];
    blob[0..4].copy_from_slice(&STATE_A_TAG.to_le_bytes());
    blob[0x78..0x7C].copy_from_slice(&shader_mask.to_le_bytes());
    blob[0x7C..0x80].copy_from_slice(&color_control.to_le_bytes());
    blob[0xCC..0xD0].copy_from_slice(&cb_target_mask.to_le_bytes());
    blob
}

/// 1. Exact vtable slot-index assertions for BOTH `ConsoleAbiEra::Newer` and `ConsoleAbiEra::Older`.
#[test]
fn dual_era_vtable_slot_indices_exact() {
    // Use an unused tail slot from each static vtable as its canonical unimplemented sentinel
    // (avoids cross-CGU function-pointer address divergence in optimized release builds).
    let queue_unimpl = QUEUE_VTABLE_NEWER.slot(queue_slots::TABLE_LEN - 1);
    let list_unimpl = LIST_VTABLE_OLDER.slot(list_slots::TABLE_LEN - 1);
    let dev_unimpl = DEVICE_VTABLE.slot(device_slots::TABLE_LEN - 1);
    let fence_unimpl = FENCE_VTABLE.slot(fence_slots::TABLE_LEN - 1);
    let heap_unimpl = HEAP_VTABLE.slot(heap_slots::TABLE_LEN - 1);

    // Verify the sentinel slot actually returns E_NOTIMPL under extern "win64".
    type UnimplFn = unsafe extern "win64" fn() -> HResult;
    // SAFETY: `list_unimpl` is `unimplemented_slot` (`extern "win64" fn() -> HResult`).
    let unimpl_fn: UnimplFn = unsafe { std::mem::transmute(list_unimpl) };
    // SAFETY: `unimplemented_slot` takes no arguments and returns `E_NOTIMPL`.
    assert_eq!(unsafe { unimpl_fn() }, E_NOTIMPL);

    // --- QueueX: slot 10 unshifted; slots 14+ shift +2 in Newer (-2 in Older) ---
    assert_eq!(QUEUE_VTABLE_NEWER.slot(10), QUEUE_VTABLE_OLDER.slot(10));
    assert_ne!(QUEUE_VTABLE_NEWER.slot(10), queue_unimpl);

    let queue_shifted_pairs = [
        (16, 14, "Signal"),
        (17, 15, "Wait"),
        (18, 16, "GetTimestampFrequency"),
        (19, 17, "GetClockCalibration"),
        (20, 18, "GetDesc"),
        (25, 23, "SignalX"),
        (31, 29, "CopyPageMappingsBatchX"),
        (32, 30, "PresentX"),
        (34, 32, "Signal2X"),
        (35, 33, "ExecuteCommandListsX"),
    ];
    for (newer, older, name) in queue_shifted_pairs {
        assert_eq!(
            QUEUE_VTABLE_NEWER.slot(newer),
            QUEUE_VTABLE_OLDER.slot(older),
            "QueueX {name}: newer slot {newer} must equal older slot {older}"
        );
        assert_ne!(
            QUEUE_VTABLE_NEWER.slot(newer),
            queue_unimpl,
            "QueueX {name} at newer slot {newer} must be implemented"
        );
    }

    // --- ListX: slots < 57 identical (incl. 31 ExecuteBundle, 49..=55); slots 57+ shift +2 in Newer ---
    let list_unshifted = [
        9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29, 30, 31, 32,
        33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    ];
    for slot in list_unshifted {
        assert_eq!(
            LIST_VTABLE_NEWER.slot(slot),
            LIST_VTABLE_OLDER.slot(slot),
            "ListX unshifted slot {slot} must match in both eras"
        );
        assert_ne!(
            LIST_VTABLE_NEWER.slot(slot),
            list_unimpl,
            "ListX unshifted slot {slot} must be implemented"
        );
    }
    // Verify distinct handlers for 50 (OMSetRenderTargets), 51 (ClearDSV), 52 (ClearRTV), 53 (ClearUAVUint), 54 (ClearUAVFloat)
    assert_ne!(LIST_VTABLE_NEWER.slot(50), LIST_VTABLE_NEWER.slot(51));
    assert_ne!(LIST_VTABLE_NEWER.slot(51), LIST_VTABLE_NEWER.slot(52));
    assert_ne!(LIST_VTABLE_NEWER.slot(52), LIST_VTABLE_NEWER.slot(53));
    assert_ne!(LIST_VTABLE_NEWER.slot(53), LIST_VTABLE_NEWER.slot(54));

    let list_shifted_pairs = [
        (59, 57, "SetPredication"),
        (60, 58, "EndEvent"),
        (61, 59, "ExecuteIndirect"),
        (62, 60, "CopyMemoryToMemoryX"),
        (70, 68, "OMSetDepthBounds"),
        (71, 69, "WriteValue32"),
        (72, 70, "WriteValue64"),
        (73, 71, "WaitValue32"),
        (74, 72, "WaitValue64"),
        (75, 73, "PsDepthOrder"),
        (80, 78, "DispatchX"),
        (85, 83, "CopyTextureRegionX"),
        (86, 84, "CopyResourceX"),
        (100, 98, "DispatchMeshX"),
        (101, 99, "DriverHintX"),
        (126, 124, "RSSetShadingRate"),
        (129, 127, "DispatchMesh"),
        (131, 129, "FullPipelineSync0"),
        (132, 130, "FullPipelineSync1"),
        (139, 137, "ResetX"),
    ];
    for (newer, older, name) in list_shifted_pairs {
        assert_eq!(
            LIST_VTABLE_NEWER.slot(newer),
            LIST_VTABLE_OLDER.slot(older),
            "ListX {name}: newer slot {newer} must equal older slot {older}"
        );
        assert_ne!(
            LIST_VTABLE_NEWER.slot(newer),
            list_unimpl,
            "ListX {name} at newer slot {newer} must be implemented"
        );
    }

    // Newer-only console slots: 142 (OMSetSampleMaskX), 146 (Barrier), 148 (AllocateUploadMemory)
    for newer_only in [142, 146, 148] {
        assert_ne!(LIST_VTABLE_NEWER.slot(newer_only), list_unimpl);
        assert_ne!(LIST_VTABLE_OLDER.slot(newer_only), LIST_VTABLE_NEWER.slot(newer_only));
        // SAFETY: Unimplemented diagnostic vtable thunks safely accept 4 zero integer args and return `E_NOTIMPL`.
        let older_fn: unsafe extern "win64" fn(usize, usize, usize, usize) -> HResult =
            unsafe { std::mem::transmute(LIST_VTABLE_OLDER.slot(newer_only)) };
        // SAFETY: Invoking diagnostic `E_NOTIMPL` thunk without dereferencing arguments.
        assert_eq!(unsafe { older_fn(0, 0, 0, 0) }, vk_d3d12x::types::E_NOTIMPL);
    }

    // --- DeviceX critical console slots ---
    let device_required = [
        7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 29, 36, 37,
        38, 39, 41, 44, 48, 56, 57, 60, 61, 62, 66, 67, 73, 74, 75, 76, 78, 79, 80, 81, 86, 127,
        133,
    ];
    for slot in device_required {
        assert_ne!(
            DEVICE_VTABLE.slot(slot),
            dev_unimpl,
            "DeviceX slot {slot} must be implemented"
        );
    }

    // --- FenceX slots 8..=12 (including Console Fence Slot 12) ---
    for slot in [8, 9, 10, 11, 12] {
        assert_ne!(FENCE_VTABLE.slot(slot), fence_unimpl, "FenceX slot {slot} missing");
    }

    // --- HeapX slots 9 & 10 (scalar RAX handle start) ---
    assert_eq!(HEAP_VTABLE.slot(9), HEAP_VTABLE.slot(10));
    assert_ne!(HEAP_VTABLE.slot(9), heap_unimpl);
}

/// 2. `D3D12XboxCreateDevice` (`extern "win64"`), COM refcounting, private data, and null safety.
#[test]
fn d3d12_xbox_create_device_and_com_lifecycle() {
    let params = D3d12XboxCreateDeviceParameters {
        version: D3D12XBOX_CHECKED_VERSION,
        ..Default::default()
    };
    let mut raw_dev: *mut c_void = std::ptr::null_mut();

    // Null validation
    // SAFETY: Testing explicit null argument handling.
    let hr = unsafe {
        D3D12XboxCreateDevice(
            std::ptr::null(),
            std::ptr::null(),
            &IID_ID3D12_DEVICE_X,
            &mut raw_dev,
        )
    };
    assert_eq!(hr, E_INVALIDARG);
    // Unknown IID -> E_NOINTERFACE
    let bad_iid = Guid::default();
    // SAFETY: Valid pointers with unrecognized GUID.
    let hr = unsafe { D3D12XboxCreateDevice(std::ptr::null(), &params, &bad_iid, &mut raw_dev) };
    assert_eq!(hr, E_NOINTERFACE);
    // Null out pointer probe -> S_FALSE
    // SAFETY: Valid params and IID with null out pointer.
    let hr = unsafe {
        D3D12XboxCreateDevice(
            std::ptr::null(),
            &params,
            &IID_ID3D12_DEVICE_X,
            std::ptr::null_mut(),
        )
    };
    assert_eq!(hr, S_FALSE);
    // Real creation -> S_OK
    // SAFETY: Valid params, IID, and output slot.
    let hr = unsafe {
        D3D12XboxCreateDevice(
            std::ptr::null(),
            &params,
            &IID_ID3D12_DEVICE_X,
            &mut raw_dev,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!raw_dev.is_null());
    let dev = raw_dev.cast::<DeviceXObject>();

    // Console device out-of-line flag byte at +0x18 must be non-zero.
    // SAFETY: Live `DeviceXObject` is > 0x18 bytes.
    assert_ne!(unsafe { raw_dev.cast::<u8>().add(0x18).read() }, 0);

    // Invoke IUnknown::QueryInterface, AddRef, Release via `extern "win64"` vtable slots 0, 1, 2.
    type QiFn = unsafe extern "win64" fn(*mut DeviceXObject, *const Guid, *mut *mut c_void) -> HResult;
    type RefFn = unsafe extern "win64" fn(*mut DeviceXObject) -> u32;
    type SetPrivFn = unsafe extern "win64" fn(*mut c_void, *const Guid, u32, *const u8) -> HResult;
    type GetPrivFn = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut u32, *mut u8) -> HResult;

    // SAFETY: Reading typed `extern "win64"` vtable entries from live `DeviceXObject`.
    unsafe {
        let qi: QiFn = vtable_fn(dev, 0);
        let add_ref: RefFn = vtable_fn(dev, 1);
        let release: RefFn = vtable_fn(dev, 2);
        let get_priv: GetPrivFn = vtable_fn(dev, 3);
        let set_priv: SetPrivFn = vtable_fn(dev, 4);

        let mut alias: *mut c_void = std::ptr::null_mut();
        assert_eq!(qi(dev, &IID_ID3D12_DEVICE, &mut alias), S_OK);
        assert_eq!(alias, raw_dev);
        assert_eq!(qi(dev, &IID_ID3D12_DEVICE, std::ptr::null_mut()), E_POINTER);

        assert_eq!(add_ref(dev), 3);
        let key = Guid::new(0x11223344, 0x5566, 0x7788, [1, 2, 3, 4, 5, 6, 7, 8]);
        let payload = [0xDEu8, 0xAD, 0xBE, 0xEF];
        assert_eq!(set_priv(raw_dev, &key, 4, payload.as_ptr()), S_OK);
        let mut out_sz = 4u32;
        let mut out_buf = [0u8; 4];
        assert_eq!(get_priv(raw_dev, &key, &mut out_sz, out_buf.as_mut_ptr()), S_OK);
        assert_eq!(out_buf, payload);

        assert_eq!(release(dev), 2);
        assert_eq!(release(dev), 1);
        assert_eq!(release(dev), 0);
    }
}

/// Test `DeviceX` -> `HeapX` scalar `RAX` handle return, increment sizes (32 B / 16 B),
/// Blob A PSO serialize/deserialize, D16S8 resource allocation/footprints, page pools, and FramePacer.
#[test]
fn device_heap_rax_handles_blob_a_resources_and_frame_pacer() {
    let clock = Arc::new(ManualClock::new());
    let pacer = Arc::new(FramePacer::new(Arc::clone(&clock), None, false));
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        frame_pacer: Some(pacer),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type IncFn = unsafe extern "win64" fn(*mut DeviceXObject, u32) -> u32;
    type CreateHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type StartVaFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
    type AllocInfoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut D3d12ResourceAllocationInfo,
        u32,
        u32,
        *const D3d12ResourceDesc,
    ) -> *mut D3d12ResourceAllocationInfo;
    type DeserGfxPsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const XboxNativeGraphicsPipelineStateDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type SerPsoFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut PsoXObject,
        *mut usize,
        *mut u8,
    ) -> HResult;
    type RegPoolFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *mut usize) -> HResult;
    type UnregPoolFn = unsafe extern "win64" fn(*mut DeviceXObject, usize) -> HResult;
    type SetIntFn = unsafe extern "win64" fn(*mut DeviceXObject, *const c_void, u32, u32, u32) -> HResult;
    type SchedEvFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *const c_void, u32) -> HResult;
    type WaitEvFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *const c_void, u32, *mut u64) -> HResult;
    type GetStatsFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *mut u32, *mut D3d12FrameStatisticsX) -> HResult;
    type CreateAtAddrFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type GetGpuVaFn = unsafe extern "win64" fn(*mut ResourceXObject) -> u64;

    // SAFETY: Exercising live `extern "win64"` DeviceX / HeapX / ResourceX / PsoX vtable slots.
    unsafe {
        // Descriptor increment sizes: 32 B CBV/SRV/UAV, 16 B Sampler
        let inc: IncFn = vtable_fn(dev, device_slots::GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE);
        assert_eq!(inc(dev, 0), 32);
        assert_eq!(inc(dev, 1), 16);

        // Create CBV/SRV/UAV HeapX and verify scalar RAX return at slots 9 and 10
        let create_heap: CreateHeapFn = vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP);
        let hdesc = D3d12DescriptorHeapDesc {
            heap_type: 0,
            num_descriptors: 256,
            flags: 1,
            node_mask: 0,
        };
        let mut raw_heap: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_heap(dev, &hdesc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_heap),
            S_OK
        );
        let heap = ComPtr::from_raw_owned(raw_heap.cast::<HeapXObject>()).unwrap();
        let cpu_start: StartVaFn = vtable_fn(heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        let gpu_start: StartVaFn = vtable_fn(heap.as_raw(), heap_slots::GET_GPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        let va_cpu = cpu_start(heap.as_raw());
        let va_gpu = gpu_start(heap.as_raw());
        assert_ne!(va_cpu, 0);
        assert_eq!(va_cpu, va_gpu, "console CPU & GPU descriptor heap handles must be unified VA in RAX");
        assert_eq!(va_cpu, heap.inner.start_va);

        // Slot 25 GetResourceAllocationInfo (including Xbox D16S8 DXGI 118!)
        let alloc_info: AllocInfoFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);
        let d16s8_desc = D3d12ResourceDesc {
            dimension: 3, // Texture2D
            alignment: 0,
            width: 256,
            height: 256,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 118, // D16_UNORM_S8_UINT (3 B/texel)
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 2, // DepthStencil
        };
        let mut out_ai = D3d12ResourceAllocationInfo::default();
        let ret_ptr = alloc_info(dev, &mut out_ai, 0, 1, &d16s8_desc);
        assert_eq!(ret_ptr, &mut out_ai as *mut _);
        assert_ne!(out_ai.size_in_bytes, u64::MAX);
        assert!(out_ai.size_in_bytes >= 256 * 256 * 3);
        assert!(out_ai.alignment >= 65536);

        // Slot 133 CreatePlacedResourceAtAddressX at title-chosen VA
        let create_at_va: CreateAtAddrFn = vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);
        let chosen_va = 0x2_4000_0000u64;
        let mut raw_res: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_at_va(dev, chosen_va, &d16s8_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_res),
            S_OK
        );
        let res = ComPtr::from_raw_owned(raw_res.cast::<ResourceXObject>()).unwrap();
        let get_va: GetGpuVaFn = vtable_fn(res.as_raw(), resource_slots::GET_GPU_VIRTUAL_ADDRESS);
        assert_eq!(get_va(res.as_raw()), chosen_va);

        // Slots 56/57 DeserializeGraphicsPipelineStateX (4-arg retail desc) + SerializeGraphicsPipelineStateX with Blob A
        let blob_a = make_valid_blob_a(0x0000_00FF, 0x00CC_0010, 0x0000_00F3);
        let deser_gfx: DeserGfxPsoFn = vtable_fn(dev, device_slots::DESERIALIZE_GRAPHICS_PIPELINE_STATE_X);
        let ser_gfx: SerPsoFn = vtable_fn(dev, device_slots::SERIALIZE_GRAPHICS_PIPELINE_STATE_X);
        let native_gfx_desc = XboxNativeGraphicsPipelineStateDesc {
            p_state_blob: blob_a.as_ptr(),
            state_blob_size: blob_a.len() as u64,
            ..Default::default()
        };
        let mut raw_pso: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            deser_gfx(dev, &native_gfx_desc, &IID_ID3D12_PIPELINE_STATE, &mut raw_pso),
            S_OK
        );
        let pso = ComPtr::from_raw_owned(raw_pso.cast::<PsoXObject>()).unwrap();
        let blend = pso.inner.blend_regs.expect("Blob A blend registers must decode");
        assert_eq!(blend.target_mask, 0x0000_00F3); // shader_mask (0xFF) & cb_target_mask (0xF3)
        assert!(pso.inner.blob_a_state.is_some());

        let mut ser_size = 0usize;
        assert_eq!(ser_gfx(dev, pso.as_raw(), &mut ser_size, std::ptr::null_mut()), S_OK);
        assert_eq!(ser_size, blob_a.len());
        let mut ser_out = vec![0u8; ser_size];
        assert_eq!(ser_gfx(dev, pso.as_raw(), &mut ser_size, ser_out.as_mut_ptr()), S_OK);
        assert_eq!(ser_out, blob_a);

        // Slots 74–75 Page pool register (handle-out) / unregister (by handle)
        let reg_pool: RegPoolFn = vtable_fn(dev, device_slots::REGISTER_PAGE_POOL_X);
        let unreg_pool: UnregPoolFn = vtable_fn(dev, device_slots::UNREGISTER_PAGE_POOL_X);
        let mut pool_handle = 0usize;
        assert_eq!(reg_pool(dev, 0x3_0000_0000, 128, &mut pool_handle), S_OK);
        assert_ne!(pool_handle, 0);
        assert!(dev_ptr.inner.state.page_pools.lock().contains_key(&pool_handle));
        assert_eq!(unreg_pool(dev, pool_handle), S_OK);
        assert!(!dev_ptr.inner.state.page_pools.lock().contains_key(&pool_handle));

        // Slots 78–81 Frame pacing forwarding to ManualClock FramePacer
        let set_interval: SetIntFn = vtable_fn(dev, device_slots::SET_FRAME_INTERVAL_X);
        let schedule_ev: SchedEvFn = vtable_fn(dev, device_slots::SCHEDULE_FRAME_EVENT_X);
        let wait_ev: WaitEvFn = vtable_fn(dev, device_slots::WAIT_FRAME_EVENT_X);
        let get_stats: GetStatsFn = vtable_fn(dev, device_slots::GET_FRAME_STATISTICS_X);
        assert_eq!(set_interval(dev, std::ptr::null(), 16_667, 2, 0), S_OK);
        assert_eq!(schedule_ev(dev, 0, 0, std::ptr::null(), 0), S_OK);
        clock.advance_us(16_667);
        let mut token = 0u64;
        assert_eq!(
            wait_ev(dev, 0, 0, std::ptr::null(), FrameWaitFlags::NONE.0, &mut token),
            S_OK
        );
        assert_eq!(token, 1);
        let mut count = 4u32;
        let mut stats = [D3d12FrameStatisticsX::default(); 4];
        assert_eq!(
            get_stats(dev, token, FrameStatMask::FRAME_EVENT.0, &mut count, stats.as_mut_ptr()),
            S_OK
        );
        assert_eq!(count, 1);
        assert_eq!(stats[0].frame_token, 1);
    }
}

/// Test Console Fence Slot 12 addressable `*const AtomicU64`, CPU signal rewind, GPU signal via
/// mock `vk-scheduler`, and `u64::MAX` device-lost poison.
#[test]
fn fence_slot_12_cpu_rewind_gpu_signal_and_device_lost_poison() {
    let sched_cfg = SchedulerConfig {
        mock_auto_retire: true,
        ..Default::default()
    };
    let scheduler = QueueScheduler::spawn_mock(sched_cfg).expect("spawn_mock");
    let handle = scheduler.handle();
    let fences = Arc::new(FenceRegistry::new());

    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        scheduler: Some(handle.clone()),
        fences: Some(Arc::clone(&fences)),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateFenceFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type GetCompletedFn = unsafe extern "win64" fn(*mut FenceXObject) -> u64;
    type CpuSignalFn = unsafe extern "win64" fn(*mut FenceXObject, u64) -> HResult;
    type Slot12Fn = unsafe extern "win64" fn(*mut FenceXObject, u64, *const c_void, u32) -> *const AtomicU64;
    type QueueSignalFn = unsafe extern "win64" fn(*mut QueueXObject, *mut FenceXObject, u64) -> HResult;
    type RemovedFn = unsafe extern "win64" fn(*mut DeviceXObject) -> HResult;

    // SAFETY: Exercising live `extern "win64"` FenceX and QueueX vtable entries.
    unsafe {
        let create_fence: CreateFenceFn = vtable_fn(dev, device_slots::CREATE_FENCE);
        let create_queue: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let removed_reason: RemovedFn = vtable_fn(dev, device_slots::GET_DEVICE_REMOVED_REASON);

        let mut raw_fence: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 5, 0, &IID_ID3D12_FENCE1, &mut raw_fence), S_OK);
        let fence = ComPtr::from_raw_owned(raw_fence.cast::<FenceXObject>()).unwrap();

        let get_completed: GetCompletedFn = vtable_fn(fence.as_raw(), fence_slots::GET_COMPLETED_VALUE);
        let cpu_signal: CpuSignalFn = vtable_fn(fence.as_raw(), fence_slots::SIGNAL);
        let slot12: Slot12Fn = vtable_fn(fence.as_raw(), fence_slots::GET_COMPLETED_VALUE_ADDRESS);

        let word_ptr = slot12(fence.as_raw(), 0, std::ptr::null(), 0);
        assert!(!word_ptr.is_null());
        assert_eq!((*word_ptr).load(Ordering::Acquire), 5);
        assert_eq!(get_completed(fence.as_raw()), 5);

        // Synchronous CPU signal forward -> 10
        assert_eq!(cpu_signal(fence.as_raw(), 10), S_OK);
        assert_eq!((*word_ptr).load(Ordering::Acquire), 10);

        // Synchronous CPU signal REWIND -> 3 (must NOT clamp with .max()!)
        assert_eq!(cpu_signal(fence.as_raw(), 3), S_OK);
        assert_eq!((*word_ptr).load(Ordering::Acquire), 3);
        assert_eq!(get_completed(fence.as_raw()), 3);

        // GPU queue Signal -> 42 via QueueX slot 16 (Newer)
        let qdesc = D3d12CommandQueueDesc {
            queue_type: 0,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        let mut raw_queue: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_queue(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_queue), S_OK);
        let queue = ComPtr::from_raw_owned(raw_queue.cast::<QueueXObject>()).unwrap();
        let q_signal: QueueSignalFn = vtable_fn(queue.as_raw(), ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_SIGNAL));
        assert_eq!(q_signal(queue.as_raw(), fence.as_raw(), 42), S_OK);

        // Wait for mock scheduler to retire GPU signal and update the shared FenceRegistry word
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while (*word_ptr).load(Ordering::Acquire) != 42 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!((*word_ptr).load(Ordering::Acquire), 42);
        assert_eq!(removed_reason(dev), S_OK);

        // Simulate DeviceLost -> Fence Slot 12 word poisoned to u64::MAX!
        handle.inject_device_lost("synthetic fault");
        dev_ptr.inner.state.mark_device_lost();
        assert_eq!((*word_ptr).load(Ordering::Acquire), FENCE_DEVICE_LOST_VALUE);
        assert_eq!(get_completed(fence.as_raw()), u64::MAX);
        assert_eq!(removed_reason(dev), DXGI_ERROR_DEVICE_REMOVED);
    }
}

/// Test full `ListX` inline header sentinel (`+0x18 == +0x30`), recording Draw/DispatchMesh/
/// CopyMemory/ResolveSubresource/DiscardResource/FullPipelineSync/OMSetSampleMaskX/WriteValue/
/// WaitValue/XboxBvhBuilder -> `QueueX::ExecuteCommandLists` into `AddressSpace` + mock `vk-scheduler`.
#[test]
fn list_inline_header_full_recording_bvh_and_queue_execute() {
    let value_mem = Arc::new(AtomicValueMemory::new());
    let wait_va = 0x1000_0000u64;
    value_mem.store_u64(vk_cmd_ir::GpuVa(wait_va), 99);

    let addr_space = Arc::new(
        AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 256,
                ..Default::default()
            },
            Arc::new(VirtualPageProtectOps::new()),
        )
        .expect("AddressSpace creation"),
    );

    let scheduler = QueueScheduler::spawn_mock(SchedulerConfig {
        mock_auto_retire: true,
        value_memory: value_mem,
        submit_credits: Some(addr_space.submit_credits().clone()),
        ..Default::default()
    })
    .expect("spawn_mock");
    let sched_handle = scheduler.handle();

    let presents = Arc::new(AtomicU64::new(0));
    let presents_cb = Arc::clone(&presents);
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Newer,
        scheduler: Some(sched_handle.clone()),
        address_space: Some(addr_space),
        on_present: Some(Arc::new(move |_ev| {
            presents_cb.fetch_add(1, Ordering::Relaxed);
        })),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreateAllocFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type CreateResFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, *const D3d12ResourceDesc, u32, *const c_void, *const Guid, *mut *mut c_void) -> HResult;
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
    type DrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type DispatchMeshFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32);
    type CopyMemFn = unsafe extern "win64" fn(*mut ListXObject, u64, u64, u64, u32);
    type ResolveFn = unsafe extern "win64" fn(*mut ListXObject, *mut ResourceXObject, u32, *mut ResourceXObject, u32, u32);
    type DiscardFn = unsafe extern "win64" fn(*mut ListXObject, *mut ResourceXObject, *const D3d12DiscardRegion);
    type SyncFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u64, u64);
    type SampleMaskFn = unsafe extern "win64" fn(*mut ListXObject, u64);
    type Write64Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u64, u32, u32);
    type Wait64Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u64, u64);
    type AllocUploadFn = unsafe extern "win64" fn(*mut ListXObject, usize, usize) -> *mut u8;
    type TopoFn = unsafe extern "win64" fn(*mut ListXObject, u32);
    type ExecListsFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);
    type PresentXFn = unsafe extern "win64" fn(
        *mut QueueXObject,
        u32,
        *const D3d12XboxPresentPlaneParameters,
        *const D3d12XboxPresentParameters,
    ) -> HResult;

    // SAFETY: Full end-to-end `extern "win64"` invocation against live COM objects.
    unsafe {
        let create_queue: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_alloc: CreateAllocFn = vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR);
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let create_at_va: CreateResFn = vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);

        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_queue(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let mut raw_alloc = std::ptr::null_mut();
        assert_eq!(create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_alloc), S_OK);
        let alloc = ComPtr::from_raw_owned(raw_alloc.cast::<AllocatorXObject>()).unwrap();

        let mut raw_list = std::ptr::null_mut();
        assert_eq!(
            create_list(dev, 0, 0, alloc.as_void_ptr(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST6_X, &mut raw_list),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap();

        // Verify live inline console header sentinel (+0x18 write_ptr == +0x30 buffer_end == 0)
        let base = list.as_raw().cast::<u8>();
        let write_ptr = base.add(0x18).cast::<u64>().read();
        let buffer_end = base.add(0x30).cast::<u64>().read();
        assert_eq!(write_ptr, buffer_end);
        assert_eq!(write_ptr, 0);

        // Create two resources for ResolveSubresource & DiscardResource
        let rdesc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 128,
            height: 128,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1,
        };
        let (mut raw_src, mut raw_dst) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(create_at_va(dev, 0x2_0000_0000, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_src), S_OK);
        assert_eq!(create_at_va(dev, 0x2_0010_0000, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_dst), S_OK);
        let src_res = ComPtr::from_raw_owned(raw_src.cast::<ResourceXObject>()).unwrap();
        let dst_res = ComPtr::from_raw_owned(raw_dst.cast::<ResourceXObject>()).unwrap();

        // Record commands through `extern "win64"` Newer-era vtable slots
        let era = ConsoleAbiEra::Newer;
        let set_topo: TopoFn = vtable_fn(list.as_raw(), list_slots::IA_SET_PRIMITIVE_TOPOLOGY);
        let draw: DrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let dispatch_mesh: DispatchMeshFn = vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_DISPATCH_MESH));
        let copy_mem: CopyMemFn = vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_COPY_MEMORY_TO_MEMORY_X));
        let resolve: ResolveFn = vtable_fn(list.as_raw(), list_slots::RESOLVE_SUBRESOURCE);
        let discard: DiscardFn = vtable_fn(list.as_raw(), list_slots::DISCARD_RESOURCE);
        let sync0: SyncFn = vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_FULL_PIPELINE_SYNC_0));
        let sample_mask: SampleMaskFn = vtable_fn(list.as_raw(), list_slots::NEWER_OM_SET_SAMPLE_MASK_X);
        let write64: Write64Fn = vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_WRITE_VALUE_64));
        let wait64: Wait64Fn = vtable_fn(list.as_raw(), era.list_slot(list_slots::OLDER_WAIT_VALUE_64));
        let alloc_upload: AllocUploadFn = vtable_fn(list.as_raw(), list_slots::NEWER_ALLOCATE_UPLOAD_MEMORY);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        set_topo(list.as_raw(), 17); // Xbox RectList
        sample_mask(list.as_raw(), (1u64 << 0) | (1u64 << 48)); // quad_pixels -> 0b1001
        draw(list.as_raw(), 6, 1, 0, 0);
        dispatch_mesh(list.as_raw(), 4, 2, 1);
        copy_mem(list.as_raw(), 0x2_0020_0000, 0x2_0030_0000, 4096, 0);
        resolve(list.as_raw(), dst_res.as_raw(), 0, src_res.as_raw(), 0, 28);
        discard(list.as_raw(), dst_res.as_raw(), std::ptr::null());
        sync0(list.as_raw(), 0, 0, 0, 0);
        write64(list.as_raw(), wait_va, 99, 0, 0);
        wait64(list.as_raw(), wait_va, 7, 99, 1); // D3D12_COMPARISON_FUNC_GREATER_EQUAL

        let upload_ptr = alloc_upload(list.as_raw(), 512, 256);
        assert!(!upload_ptr.is_null());
        assert_eq!((upload_ptr as usize) & 255, 0);

        // Call standalone XboxBvhBuilder.dll exports (`extern "win64"`)
        let tlas_inputs = D3d12BuildRaytracingAsInputs {
            as_type: XDXR_AS_TYPE_TOP_LEVEL,
            flags: XDXR_BUILD_FLAG_MINIMIZE_MEMORY,
            num_descs: 16,
            descs_layout: 0,
            descs: 0x2_0040_0000,
        };
        let mut prebuild = D3d12RaytracingAsPrebuildInfo::default();
        assert_eq!(
            GetRaytracingAccelerationStructurePrebuildInfo(&tlas_inputs, std::ptr::null(), &mut prebuild),
            S_OK
        );
        assert_eq!(prebuild.result_data_max_size_in_bytes % XDXR_AS_ALIGNMENT, 0);
        assert!(prebuild.result_data_max_size_in_bytes >= 256);

        // Unaligned dest & offline-statistics (0x10) must be rejected with E_INVALIDARG
        let bad_bvh = D3d12BuildRaytracingAsDesc {
            dest_acceleration_structure_data: 0x2_0050_0004,
            inputs: tlas_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: 0x2_0060_0000,
        };
        assert_eq!(
            BuildRaytracingAccelerationStructure(list.as_raw(), &bad_bvh, 0, std::ptr::null()),
            E_INVALIDARG
        );
        let offline_pb = D3d12RaytracingAsPostbuildInfoDesc {
            dest_buffer: 0x2_0070_0000,
            info_type: XDXR_POSTBUILD_OFFLINE_STATISTICS,
            _pad: 0,
        };
        let good_bvh = D3d12BuildRaytracingAsDesc {
            dest_acceleration_structure_data: 0x2_0050_0000,
            inputs: tlas_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: 0x2_0060_0000,
        };
        assert_eq!(
            BuildRaytracingAccelerationStructure(list.as_raw(), &good_bvh, 1, &offline_pb),
            E_INVALIDARG
        );
        assert_eq!(
            BuildRaytracingAccelerationStructure(list.as_raw(), &good_bvh, 0, std::ptr::null()),
            S_OK
        );

        assert_eq!(close(list.as_raw()), S_OK);

        // Verify recorded vk-cmd-ir Command stream & WaitValue segment split!
        let snap = list.inner.closed_snapshot().expect("closed snapshot");
        let cmds = snap.commands();
        assert!(cmds.iter().any(|c| matches!(c, Command::SetPrimitiveTopology { topology: PrimitiveTopology::RectList })));
        assert!(cmds.iter().any(|c| matches!(c, Command::SetSampleMask { quad_mask: 0b1001 })));
        assert!(cmds.iter().any(|c| matches!(c, Command::Draw { vertex_count: 6, .. })));
        assert!(cmds.iter().any(|c| matches!(c, Command::DispatchMesh { x: 4, y: 2, z: 1 })));
        assert!(cmds.iter().any(|c| matches!(c, Command::CopyMemory { size_bytes: 4096, .. })));
        assert!(cmds.iter().any(|c| matches!(c, Command::ResolveSubresource(_))));
        assert!(cmds.iter().any(|c| matches!(c, Command::DiscardResource(_))));
        assert!(cmds.iter().any(|c| matches!(c, Command::GlobalPipelineSync { flags: PipelineSyncFlags { sync_indirect_args: true, .. } })));
        assert!(cmds.iter().any(|c| matches!(c, Command::WriteValue { value: 99, size: ValueSize::U64, flags: WriteValueFlags::Immediate, .. })));
        assert!(cmds.iter().any(|c| matches!(c, Command::WaitValue { value: 99, op: CompareOp::Ge, size: ValueSize::U64, .. })));
        assert!(cmds.iter().any(|c| matches!(c, Command::BuildRaytracingAs(_))));
        assert!(snap.has_wait_splits(), "WaitValue after GPU work must split list into segments");

        // Submit through QueueX::ExecuteCommandLists -> AddressSpace snapshot -> mock vk-scheduler!
        let exec_lists: ExecListsFn = vtable_fn(queue.as_raw(), queue_slots::EXECUTE_COMMAND_LISTS);
        let raw_ptrs = [list.as_raw()];
        exec_lists(queue.as_raw(), 1, raw_ptrs.as_ptr());

        // Wait for the scheduler actor to pump and dispatch both WaitValue-split segments.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        let mut stats = sched_handle.stats().expect("scheduler stats");
        while stats.total_work_submits < 2 && std::time::Instant::now() < deadline {
            let _ = sched_handle.wake_pump();
            std::thread::sleep(Duration::from_millis(2));
            stats = sched_handle.stats().expect("scheduler stats");
        }
        assert!(sched_handle.wait_idle(Duration::from_secs(2)).expect("wait_idle"));
        assert!(stats.total_work_submits >= 2, "expected multi-segment submission, got {}", stats.total_work_submits);

        // Call PresentX on QueueX slot 32 (Newer) using exact 72-byte retail plane layout
        let present_x: PresentXFn = vtable_fn(queue.as_raw(), era.queue_slot(queue_slots::OLDER_PRESENT_X));
        let res_ptrs = [dst_res.as_void_ptr()];
        let plane = D3d12XboxPresentPlaneParameters {
            token: 0,
            resource_count: 1,
            pp_resources: res_ptrs.as_ptr(),
            ..Default::default()
        };
        assert_eq!(present_x(queue.as_raw(), 1, &plane, std::ptr::null()), S_OK);
        assert_eq!(presents.load(Ordering::Relaxed), 1);
    }
}

/// 6. Older-era (`-2` shift) `ListX` and `QueueX` live invocation verification.
#[test]
fn older_era_queue_and_list_live_invocation() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Older,
        timestamp_frequency_hz: 125_000_000,
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type GetFreqFn = unsafe extern "win64" fn(*mut QueueXObject, *mut u64) -> HResult;
    type DispatchMeshFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32);
    type SyncFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u64, u64);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;

    // SAFETY: Exercising Older-era (-2 shifted) slots directly through `extern "win64"`.
    unsafe {
        let create_queue: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);

        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_queue(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();
        // Older slot 16 = GetTimestampFrequency (Newer is 18)
        let get_freq: GetFreqFn = vtable_fn(queue.as_raw(), 16);
        let mut freq = 0u64;
        assert_eq!(get_freq(queue.as_raw(), &mut freq), S_OK);
        assert_eq!(freq, 125_000_000);

        let mut raw_l = std::ptr::null_mut();
        assert_eq!(
            create_list(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();
        // Older slot 127 = DispatchMesh (Newer is 129), Older slot 129 = FullPipelineSync0 (Newer is 131)
        let dm: DispatchMeshFn = vtable_fn(list.as_raw(), 127);
        let sync: SyncFn = vtable_fn(list.as_raw(), 129);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        dm(list.as_raw(), 3, 2, 1);
        sync(list.as_raw(), 0, 0, 0, 0);
        assert_eq!(close(list.as_raw()), S_OK);

        let snap = list.inner.closed_snapshot().unwrap();
        assert!(snap.commands().iter().any(|c| matches!(c, Command::DispatchMesh { x: 3, y: 2, z: 1 })));
        assert!(snap.commands().iter().any(|c| matches!(c, Command::GlobalPipelineSync { .. })));
    }
}

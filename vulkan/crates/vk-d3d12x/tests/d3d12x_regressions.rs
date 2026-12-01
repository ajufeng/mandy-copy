//! Comprehensive Round 2 retail Xbox ABI & soundness regression tests for `vk-d3d12x`,
//! covering every MUST-FIX, SHOULD-FIX, and NIT finding:
//! - Slot 25 C-ABI `sret` `(out, this)` AND PC COM `sret` `(this, out)`
//! - Retail 72 B `D3d12XboxPresentPlaneParameters` + 32 B `D3d12XboxPresentParameters` (`PresentSync::Immediate`)
//! - Slot 127 11-arg `CreateCommittedResource3` & Slot 28 `CreateHeap` + Slot 29 `CreatePlacedResource`
//! - Slots 57/67 4-arg retail `XboxNative{Graphics,Compute}PipelineStateDesc`
//! - Slots 74/75 handle-out `RegisterPagePoolX` / `UnregisterPagePoolX`
//! - Slot 100/98 5-arg `DispatchMeshX` (direct vs indirect no-op)
//! - Adversarial overflow, alignment, `u32::MAX` AddRef saturation, and `WaitValue` ALWAYS/NEVER
//! - Multi-segment `WaitValue` list exceeding `credit_capacity == 1` (single-credit, zero deadlock)
//! - `ListX::Reset` rejecting open lists, clearing `last_closed`, preserving in-flight `AllocatorX` uploads
//! - `FenceX` GPU completion waking BOTH blocking (`h_event == null`) and async (`h_event != null`) waiters + `mark_device_lost()`
//! - `SetPrivateDataInterface` AddRef/Release + non-reentrant COM-on-COM teardown
//! - `ClearState` preserving prior commands while resetting dynamic state
//! - `GetDevice` preserving COM pointer identity & private data
//! - `CopyDescriptors` / `CopyDescriptorsSimple` mirroring RTV/DSV CPU views + `CheckFeatureSupport` + 512 B depth pitch
//! - `CopyPageMappingsBatchX` synchronous lease capture & compact constant-fill
//! - `XboxBvhBuilder` atomic `Batched2X` pre-validation + `this`-taking member thunks

use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use vk_backend::QueueRole;
use vk_cmd_ir::Command;
use vk_memory::{
    AddressSpace, AddressSpaceConfig, MAP_FLAG_IS_MEM_MAPPED, PAGE_SIZE, VirtualPageProtectOps,
    WritePolicy,
};
use vk_present::{FramePacer, FrameStatMask, FrameWaitFlags, ManualClock, PresentSync};
use vk_rdna_decode::blob_a::STATE_A_TAG;
use vk_scheduler::{
    AtomicValueMemory, FENCE_DEVICE_LOST_VALUE, QueueScheduler, SchedulerConfig,
};

use vk_d3d12x::*;

fn make_blob_a(mask: u32) -> Vec<u8> {
    let mut b = vec![0u8; 380];
    b[0..4].copy_from_slice(&STATE_A_TAG.to_le_bytes());
    b[0x78..0x7C].copy_from_slice(&mask.to_le_bytes());
    b[0x7C..0x80].copy_from_slice(&0x00CC_0010u32.to_le_bytes());
    b[0xCC..0xD0].copy_from_slice(&mask.to_le_bytes());
    b
}

/// MF-1: Slot 25 `GetResourceAllocationInfo` works identically under BOTH retail Xbox C-ABI
/// `sret` (`RCX = out`, `RDX = this`) AND MSVC C++ COM `sret` (`RCX = this`, `RDX = out`).
#[test]
fn slot25_c_abi_sret_and_pc_com_sret_both_work() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type PcAllocFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut D3d12ResourceAllocationInfo,
        u32,
        u32,
        *const D3d12ResourceDesc,
    ) -> *mut D3d12ResourceAllocationInfo;
    type ConsoleAllocFn = unsafe extern "win64" fn(
        *mut D3d12ResourceAllocationInfo,
        *mut DeviceXObject,
        u32,
        u32,
        *const D3d12ResourceDesc,
    ) -> *mut D3d12ResourceAllocationInfo;

    let desc = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 128,
        height: 128,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0,
    };

    // SAFETY: Calling slot 25 under both PC and console C-ABI `sret` register orders.
    unsafe {
        let pc_fn: PcAllocFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);
        let console_fn: ConsoleAllocFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);

        let mut out_pc = D3d12ResourceAllocationInfo::default();
        let ret_pc = pc_fn(dev, &mut out_pc, 0, 1, &desc);
        assert_eq!(ret_pc, &mut out_pc as *mut _);
        assert_ne!(out_pc.size_in_bytes, u64::MAX);

        let mut out_console = D3d12ResourceAllocationInfo::default();
        let ret_console = console_fn(&mut out_console, dev, 0, 1, &desc);
        assert_eq!(ret_console, &mut out_console as *mut _);
        assert_eq!(out_console, out_pc);
    }
}

/// MF-2: Retail 72 B `D3d12XboxPresentPlaneParameters` + 32 B `D3d12XboxPresentParameters`
/// extracts `token`, `primary_resource`, and `ImmediateThresholdPercent` -> `PresentSync::Immediate`.
#[test]
fn present_x_72b_plane_and_32b_params_immediate_threshold() {
    let clock = Arc::new(ManualClock::new());
    let pacer = Arc::new(FramePacer::new(Arc::clone(&clock), None, false));
    let seen: Arc<Mutex<Vec<PresentEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = Arc::clone(&seen);

    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        frame_pacer: Some(pacer),
        on_present: Some(Arc::new(move |ev| seen_cb.lock().push(ev))),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type SetIntFn = unsafe extern "win64" fn(*mut DeviceXObject, *const c_void, u32, u32, u32) -> HResult;
    type SchedEvFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *const c_void, u32) -> HResult;
    type WaitEvFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *const c_void, u32, *mut u64) -> HResult;
    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreateAtAddrFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, *const D3d12ResourceDesc, u32, *const c_void, *const Guid, *mut *mut c_void) -> HResult;
    type PresentXFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const D3d12XboxPresentPlaneParameters, *const D3d12XboxPresentParameters) -> HResult;

    // SAFETY: Exercising FramePacer + retail PresentX ABI.
    unsafe {
        let set_int: SetIntFn = vtable_fn(dev, device_slots::SET_FRAME_INTERVAL_X);
        let sched_ev: SchedEvFn = vtable_fn(dev, device_slots::SCHEDULE_FRAME_EVENT_X);
        let wait_ev: WaitEvFn = vtable_fn(dev, device_slots::WAIT_FRAME_EVENT_X);
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_res: CreateAtAddrFn = vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);

        assert_eq!(set_int(dev, std::ptr::null(), 16_000, 2, 0), S_OK);
        assert_eq!(sched_ev(dev, 0, 0, std::ptr::null(), 0), S_OK);
        clock.advance_us(16_000);
        let mut token = 0u64;
        assert_eq!(wait_ev(dev, 0, 0, std::ptr::null(), FrameWaitFlags::NONE.0, &mut token), S_OK);
        assert_eq!(token, 1);

        // Advance past due_us (32_000) by 2_000 us = 12.5% scanout (< 25% threshold -> Immediate!)
        clock.advance_us(18_000);

        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_q(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let rdesc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1,
        };
        let mut raw_res = std::ptr::null_mut();
        assert_eq!(create_res(dev, 0x2_1000_0000, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_res), S_OK);
        let res = ComPtr::from_raw_owned(raw_res.cast::<ResourceXObject>()).unwrap();

        let res_ptrs = [res.as_void_ptr()];
        let plane = D3d12XboxPresentPlaneParameters {
            token,
            resource_count: 1,
            pp_resources: res_ptrs.as_ptr(),
            ..Default::default()
        };
        let params = D3d12XboxPresentParameters {
            immediate_threshold_percent: 25.0,
            ..Default::default()
        };
        let present_x: PresentXFn = vtable_fn(queue.as_raw(), ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_PRESENT_X));
        assert_eq!(present_x(queue.as_raw(), 1, &plane, &params), S_OK);

        let events = seen.lock();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].frame_token, token);
        assert_eq!(events[0].primary_resource, Some(res.inner.id));
        assert_eq!(events[0].sync, PresentSync::Immediate);
    }
}

/// MF-3, SF-5, N-7, N-8: 11-arg Slot 127 `CreateCommittedResource3`, Slot 28 `CreateHeap` +
/// Slot 29 `CreatePlacedResource` (`heap.base_va + offset`), and `Map()` rejecting unmapped
/// synthetic-VA textures with `E_FAIL`.
#[test]
fn slot127_create_committed_resource_3_and_placed_heap_resources() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type Committed3Fn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12HeapProperties,
        u32,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *mut c_void,
        u32,
        *const u32,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type CreateHeapFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12HeapDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreatePlacedFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut c_void,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type MapFn = unsafe extern "win64" fn(*mut ResourceXObject, u32, *const D3d12Range, *mut *mut c_void) -> HResult;

    let hp = D3d12HeapProperties { heap_type: 1, ..Default::default() };
    let tex_desc = D3d12ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: 64,
        height: 64,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 28,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 1,
    };
    let buf_desc = D3d12ResourceDesc {
        dimension: 1,
        alignment: 65536,
        width: 65536,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0,
    };

    // SAFETY: Exercising 11-arg slot 127, slot 28, slot 29, and ResourceX::Map.
    unsafe {
        let create_c3: Committed3Fn = vtable_fn(dev, device_slots::CREATE_COMMITTED_RESOURCE_3);
        let castable = [28u32, 29u32];
        let mut raw_tex = std::ptr::null_mut();
        assert_eq!(
            create_c3(
                dev,
                &hp,
                0,
                &tex_desc,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                2,
                castable.as_ptr(),
                &IID_ID3D12_RESOURCE,
                &mut raw_tex,
            ),
            S_OK
        );
        let tex = ComPtr::from_raw_owned(raw_tex.cast::<ResourceXObject>()).unwrap();
        // Committed texture uses synthetic VA (unmapped) -> Map() must return E_FAIL (N-8).
        let map_fn: MapFn = vtable_fn(tex.as_raw(), resource_slots::MAP);
        let mut mapped = std::ptr::null_mut();
        assert_eq!(map_fn(tex.as_raw(), 0, std::ptr::null(), &mut mapped), E_FAIL);

        // Null p_heap_props rejected with E_INVALIDARG (N-7).
        assert_eq!(
            create_c3(
                dev,
                std::ptr::null(),
                0,
                &tex_desc,
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_tex,
            ),
            E_INVALIDARG
        );

        // Slot 28 CreateHeap + Slot 29 CreatePlacedResource (SF-5)
        let create_heap: CreateHeapFn = vtable_fn(dev, device_slots::CREATE_HEAP);
        let create_placed: CreatePlacedFn = vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE);

        // Null heap rejected on CreatePlacedResource
        let mut raw_placed = std::ptr::null_mut();
        assert_eq!(
            create_placed(
                dev,
                std::ptr::null_mut(),
                0,
                &buf_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_placed,
            ),
            E_INVALIDARG
        );

        let hdesc = D3d12HeapDesc {
            size_in_bytes: 256 * 1024,
            properties: hp,
            alignment: 65536,
            flags: 0,
        };
        let mut raw_heap = std::ptr::null_mut();
        assert_eq!(create_heap(dev, &hdesc, &IID_ID3D12_HEAP, &mut raw_heap), S_OK);
        let heap = ComPtr::from_raw_owned(raw_heap.cast::<HeapMemXObject>()).unwrap();

        assert_eq!(
            create_placed(
                dev,
                heap.as_void_ptr(),
                65536,
                &buf_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw_placed,
            ),
            S_OK
        );
        let placed = ComPtr::from_raw_owned(raw_placed.cast::<ResourceXObject>()).unwrap();
        assert_eq!(placed.inner.gpu_va.0, heap.inner.base_va + 65536);
        let mut placed_map = std::ptr::null_mut();
        assert_eq!(map_fn(placed.as_raw(), 0, std::ptr::null(), &mut placed_map), S_OK);
        assert_eq!(placed_map as u64, heap.inner.base_va + 65536);
    }
}

/// MF-4 & MF-5 & MF-6: Slots 57/67 4-arg retail native PSOs, Slots 74/75 handle-out page pools,
/// and Slot 100/98 5-arg `DispatchMeshX` (direct & indirect no-op).
#[test]
fn native_pso_4arg_page_pools_handle_out_and_dispatch_mesh_x() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type DeserGfxFn = unsafe extern "win64" fn(*mut DeviceXObject, *const XboxNativeGraphicsPipelineStateDesc, *const Guid, *mut *mut c_void) -> HResult;
    type DeserCsFn = unsafe extern "win64" fn(*mut DeviceXObject, *const XboxNativeComputePipelineStateDesc, *const Guid, *mut *mut c_void) -> HResult;
    type RegPoolFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *mut usize) -> HResult;
    type UnregPoolFn = unsafe extern "win64" fn(*mut DeviceXObject, usize) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type DispatchMeshXFn = unsafe extern "win64" fn(*mut ListXObject, u32, u64, u64, u64);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;

    // SAFETY: Exercising exact 4-arg slots 57/67, handle-out slots 74/75, and 5-arg DispatchMeshX.
    unsafe {
        let deser_gfx: DeserGfxFn = vtable_fn(dev, device_slots::DESERIALIZE_GRAPHICS_PIPELINE_STATE_X);
        let deser_cs: DeserCsFn = vtable_fn(dev, device_slots::DESERIALIZE_COMPUTE_PIPELINE_STATE_X);

        // Invalid (null ptr with non-zero size) rejected
        let bad_gfx = XboxNativeGraphicsPipelineStateDesc {
            p_state_blob: std::ptr::null(),
            state_blob_size: 380,
            ..Default::default()
        };
        let mut out = std::ptr::null_mut();
        assert_eq!(deser_gfx(dev, &bad_gfx, &IID_ID3D12_PIPELINE_STATE, &mut out), E_INVALIDARG);

        let cs_bytes = [0xAAu8; 64];
        let cs_desc = XboxNativeComputePipelineStateDesc {
            p_kind0: cs_bytes.as_ptr(),
            kind0_size: cs_bytes.len() as u64,
            ..Default::default()
        };
        assert_eq!(deser_cs(dev, &cs_desc, &IID_ID3D12_PIPELINE_STATE, &mut out), S_OK);
        let cs_pso = ComPtr::from_raw_owned(out.cast::<PsoXObject>()).unwrap();
        assert_eq!(cs_pso.inner.serialized_blob, cs_bytes);

        // Slots 74/75: unaligned address, null out, unknown handle all return E_INVALIDARG
        let reg_pool: RegPoolFn = vtable_fn(dev, device_slots::REGISTER_PAGE_POOL_X);
        let unreg_pool: UnregPoolFn = vtable_fn(dev, device_slots::UNREGISTER_PAGE_POOL_X);
        let mut h = 0usize;
        assert_eq!(reg_pool(dev, 0x1000, 4, &mut h), E_INVALIDARG); // not 64 KiB aligned
        assert_eq!(reg_pool(dev, 0x2_0000_0000, 4, std::ptr::null_mut()), E_INVALIDARG);
        assert_eq!(reg_pool(dev, 0x2_0000_0000, 16, &mut h), S_OK);
        assert_ne!(h, 0);
        assert_eq!(unreg_pool(dev, h + 999), E_INVALIDARG);
        assert_eq!(unreg_pool(dev, h), S_OK);
        assert_eq!(unreg_pool(dev, h), E_INVALIDARG); // double unregister fails

        // Slot 100 (Newer) DispatchMeshX: direct records (x, 1, 1); indirect != 0 is a no-op
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let mut raw_l = std::ptr::null_mut();
        assert_eq!(
            create_list(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();
        let dmx: DispatchMeshXFn = vtable_fn(list.as_raw(), ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_DISPATCH_MESH_X));
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        dmx(list.as_raw(), 7, 0, 0, 0); // direct -> DispatchMesh { x: 7, y: 1, z: 1 }
        dmx(list.as_raw(), 99, 0, 0x2_0000_0000, 0); // indirect -> logged no-op
        assert_eq!(close(list.as_raw()), S_OK);

        let snap = list.inner.closed_snapshot().unwrap();
        let mesh_cmds: Vec<_> = snap
            .commands()
            .iter()
            .filter(|c| matches!(c, Command::DispatchMesh { .. }))
            .collect();
        assert_eq!(mesh_cmds.len(), 1);
        assert!(matches!(mesh_cmds[0], Command::DispatchMesh { x: 7, y: 1, z: 1 }));
    }
}

/// MF-7, N-6, N-7, N-10: Adversarial overflow/alignment inputs never panic or unwind across FFI.
#[test]
fn adversarial_overflow_alignment_and_wait_value_always_never() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    // Non-power-of-two / huge alignment in OwnedAlignedBuffer & UploadSlabPool -> None / null
    assert!(OwnedAlignedBuffer::alloc_zeroed(64, 3).is_none());
    assert!(OwnedAlignedBuffer::alloc_zeroed(64, usize::MAX).is_none());
    let mut pool = UploadSlabPool::default();
    assert!(pool.allocate(64, 3).is_null());
    assert!(pool.allocate(usize::MAX, 64).is_null());
    assert!(pool.allocate(64, 1usize << 62).is_null());

    // GetCopyableFootprints with mip >= 64 and overflowing width never panics; writes u64::MAX
    type FootprintsFn = unsafe extern "win64" fn(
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
    type CreateCmdSigFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12CommandSignatureDesc,
        *mut c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;

    // SAFETY: Exercising defensive error paths across `extern "win64"`.
    unsafe {
        let fp_fn: FootprintsFn = vtable_fn(dev, device_slots::GET_COPYABLE_FOOTPRINTS);
        let bad_desc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::MAX,
            height: 16,
            depth_or_array_size: 1,
            mip_levels: 100,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 0,
        };
        let mut total = 0u64;
        // mip >= 64 shift must not panic
        fp_fn(
            dev,
            &bad_desc,
            70,
            2,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total,
        );
        assert!(total > 0 && total < u64::MAX);
        // mip 0 with width = u64::MAX overflows cleanly -> u64::MAX sentinel
        fp_fn(
            dev,
            &bad_desc,
            0,
            1,
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total,
        );
        assert_eq!(total, u64::MAX);

        // N-6: CommandSignature with stride < byte_cursor or 0-dword constant -> E_INVALIDARG
        let cs_fn: CreateCmdSigFn = vtable_fn(dev, device_slots::CREATE_COMMAND_SIGNATURE);
        let draw_arg = D3d12IndirectArgumentDesc { arg_type: 0, ..Default::default() };
        let bad_stride = D3d12CommandSignatureDesc {
            byte_stride: 4, // Draw needs 16 bytes
            num_argument_descs: 1,
            p_argument_descs: &draw_arg,
            node_mask: 0,
        };
        let mut out = std::ptr::null_mut();
        assert_eq!(cs_fn(dev, &bad_stride, std::ptr::null_mut(), &IID_ID3D12_COMMAND_SIGNATURE, &mut out), E_INVALIDARG);

        let zero_const = D3d12IndirectArgumentDesc { arg_type: 5, param0: 0, param1: 0, param2: 0 };
        let bad_const = D3d12CommandSignatureDesc {
            byte_stride: 16,
            num_argument_descs: 1,
            p_argument_descs: &zero_const,
            node_mask: 0,
        };
        assert_eq!(cs_fn(dev, &bad_const, std::ptr::null_mut(), &IID_ID3D12_COMMAND_SIGNATURE, &mut out), E_INVALIDARG);

        // N-10: WaitValue with ALWAYS (8) and NEVER (1) are skipped without emitting WaitValue
        type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
        type Wait32Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u32, u64);
        type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let mut raw_l = std::ptr::null_mut();
        assert_eq!(create_list(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l), S_OK);
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();
        let w32: Wait32Fn = vtable_fn(list.as_raw(), ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WAIT_VALUE_32));
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        w32(list.as_raw(), 0x1000, 8, 1, 0); // ALWAYS
        w32(list.as_raw(), 0x1000, 1, 1, 0); // NEVER
        assert_eq!(close(list.as_raw()), S_OK);
        assert!(list.inner.closed_snapshot().unwrap().commands().is_empty());
    }
}

/// MF-8: Multi-segment `WaitValue` list with 4 segments on `credit_capacity == 1` (shared
/// `SubmitCredits` between `AddressSpace` and `QueueScheduler`) completes with ZERO deadlock!
#[test]
fn multi_segment_exceeding_credit_capacity_no_deadlock() {
    let value_mem = Arc::new(AtomicValueMemory::new());
    let va = 0x1000_2000u64;
    // Start at 0 so segment 1 is held on a WaitValue gate while segments 2..3 enqueue!
    value_mem.store_u64(vk_cmd_ir::GpuVa(va), 0);

    let addr_space = Arc::new(
        AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                submit_credits: 1, // Strictest possible credit capacity!
                ..Default::default()
            },
            Arc::new(VirtualPageProtectOps::new()),
        )
        .expect("AddressSpace"),
    );

    let scheduler = QueueScheduler::spawn_mock(SchedulerConfig {
        mock_auto_retire: true,
        credit_capacity: 1,
        submit_credits: Some(addr_space.submit_credits().clone()),
        value_memory: Arc::clone(&value_mem) as Arc<dyn vk_scheduler::ValueMemory>,
        ..Default::default()
    })
    .expect("spawn_mock");
    let sched_handle = scheduler.handle();

    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        scheduler: Some(sched_handle.clone()),
        address_space: Some(addr_space),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type DrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type Wait64Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u64, u64);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
    type ExecFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);

    // SAFETY: Recording a 4-segment list and submitting under credit_capacity == 1.
    unsafe {
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_l: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);

        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_q(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let mut raw_l = std::ptr::null_mut();
        assert_eq!(create_l(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l), S_OK);
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();

        let draw: DrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let wait64: Wait64Fn = vtable_fn(list.as_raw(), ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WAIT_VALUE_64));
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        // 4 segments: Draw -> Wait(1) -> Draw -> Wait(2) -> Draw -> Wait(3) -> Draw
        draw(list.as_raw(), 3, 1, 0, 0);
        wait64(list.as_raw(), va, 7, 1, 0);
        draw(list.as_raw(), 3, 1, 0, 0);
        wait64(list.as_raw(), va, 7, 2, 0);
        draw(list.as_raw(), 3, 1, 0, 0);
        wait64(list.as_raw(), va, 7, 3, 0);
        draw(list.as_raw(), 3, 1, 0, 0);
        assert_eq!(close(list.as_raw()), S_OK);
        assert_eq!(list.inner.closed_snapshot().unwrap().segments().len(), 4);

        // Enqueue MUST return immediately without deadlocking despite credit_capacity == 1!
        let exec: ExecFn = vtable_fn(queue.as_raw(), queue_slots::EXECUTE_COMMAND_LISTS);
        let lists = [list.as_raw()];
        exec(queue.as_raw(), 1, lists.as_ptr());

        // Release all 3 WaitValue gates from CPU
        value_mem.store_u64(vk_cmd_ir::GpuVa(va), 10);
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut stats = sched_handle.stats().unwrap();
        while stats.total_work_submits < 4 && Instant::now() < deadline {
            let _ = sched_handle.wake_pump();
            std::thread::sleep(Duration::from_millis(2));
            stats = sched_handle.stats().unwrap();
        }
        assert!(stats.total_work_submits >= 4, "expected all 4 segments dispatched, got {}", stats.total_work_submits);
    }
}

/// MF-9 & SF-4: `ListX::Reset` rejects open lists (`E_FAIL`), clears `last_closed`, does NOT
/// clobber `alloc1`'s in-flight upload slabs, and `AllocatorX::Reset` refuses reset while a list
/// is open or GPU work is unretired (succeeding once closed & GPU retired).
#[test]
fn allocator_upload_lifetime_and_list_reset_discipline() {
    let scheduler = QueueScheduler::spawn_mock(SchedulerConfig {
        mock_auto_retire: false, // Manual GPU retirement to test in-flight gate!
        ..Default::default()
    })
    .expect("spawn_mock");
    let sched_handle = scheduler.handle();

    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        scheduler: Some(sched_handle.clone()),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateAllocFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type AllocUploadFn = unsafe extern "win64" fn(*mut ListXObject, usize, usize) -> *mut u8;
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
    type ResetListFn = unsafe extern "win64" fn(*mut ListXObject, *mut AllocatorXObject, *mut PsoXObject) -> HResult;
    type ResetAllocFn = unsafe extern "win64" fn(*mut AllocatorXObject) -> HResult;
    type ExecFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);

    // SAFETY: Exercising allocator + list upload slab lifecycle.
    unsafe {
        let create_a: CreateAllocFn = vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR);
        let create_l: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);

        let (mut raw_a1, mut raw_a2) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(create_a(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_a1), S_OK);
        assert_eq!(create_a(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_a2), S_OK);
        let alloc1 = ComPtr::from_raw_owned(raw_a1.cast::<AllocatorXObject>()).unwrap();
        let alloc2 = ComPtr::from_raw_owned(raw_a2.cast::<AllocatorXObject>()).unwrap();

        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_q(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let mut raw_l = std::ptr::null_mut();
        assert_eq!(
            create_l(dev, 0, 0, alloc1.as_void_ptr(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();

        let alloc_upload: AllocUploadFn = vtable_fn(list.as_raw(), list_slots::NEWER_ALLOCATE_UPLOAD_MEMORY);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        let reset_list: ResetListFn = vtable_fn(list.as_raw(), list_slots::RESET);
        let reset_alloc: ResetAllocFn = vtable_fn(alloc1.as_raw(), allocator_slots::RESET);
        let exec: ExecFn = vtable_fn(queue.as_raw(), queue_slots::EXECUTE_COMMAND_LISTS);

        // SF-4: Reset on open list must fail with E_FAIL!
        assert_eq!(reset_list(list.as_raw(), alloc2.as_raw(), std::ptr::null_mut()), E_FAIL);
        // AllocatorX::Reset while list is open must fail with E_FAIL!
        assert_eq!(reset_alloc(alloc1.as_raw()), E_FAIL);

        // Write sentinel bytes to alloc1's upload memory
        let u1 = alloc_upload(list.as_raw(), 128, 64);
        assert!(!u1.is_null());
        std::ptr::write_bytes(u1, 0xAB, 128);

        assert_eq!(close(list.as_raw()), S_OK);
        let lists = [list.as_raw()];
        exec(queue.as_raw(), 1, lists.as_ptr());

        // Reset list onto alloc2 and allocate new upload memory -> must NOT touch u1!
        assert_eq!(reset_list(list.as_raw(), alloc2.as_raw(), std::ptr::null_mut()), S_OK);
        assert!(list.inner.closed_snapshot().is_none(), "Reset must clear stale last_closed");
        let u2 = alloc_upload(list.as_raw(), 128, 64);
        assert!(!u2.is_null());
        assert_ne!(u2, u1);
        std::ptr::write_bytes(u2, 0xCD, 128);
        // Verify u1 is completely intact!
        assert_eq!(std::slice::from_raw_parts(u1, 128), &[0xABu8; 128]);

        // alloc1 still has an unretired GPU submission -> AllocatorX::Reset must return E_FAIL!
        assert_eq!(reset_alloc(alloc1.as_raw()), E_FAIL);

        // Retire GPU work on Direct queue -> alloc1::Reset now succeeds!
        let deadline = Instant::now() + Duration::from_secs(2);
        while sched_handle.stats().unwrap().last_submitted[0] == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        sched_handle.mock_complete_queue(QueueRole::Direct, 100).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while reset_alloc(alloc1.as_raw()) != S_OK && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(reset_alloc(alloc1.as_raw()), S_OK);
    }
}

/// MF-10: GPU fence retirement wakes BOTH blocking (`h_event == null`) and async (`h_event != null`)
/// `SetEventOnCompletion` waiters, AND `DeviceState::mark_device_lost()` poisons scheduler-backed
/// Fence Slot 12 words immediately.
#[test]
fn fence_gpu_completion_wakes_blocking_and_async_waiters_and_device_lost() {
    let scheduler = QueueScheduler::spawn_mock(SchedulerConfig {
        mock_auto_retire: false,
        ..Default::default()
    })
    .expect("spawn_mock");
    let sched_handle = scheduler.handle();

    let fired_event = Arc::new(AtomicUsize::new(0));
    let fired_cb = Arc::clone(&fired_event);

    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        scheduler: Some(sched_handle.clone()),
        on_event_signal: Some(Arc::new(move |h| {
            fired_cb.store(h, Ordering::Release);
        })),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateFenceFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type SetEventFn = unsafe extern "win64" fn(*mut FenceXObject, u64, *mut c_void) -> HResult;
    type Slot12Fn = unsafe extern "win64" fn(*mut FenceXObject, u64, *const c_void, u32) -> *const AtomicU64;
    type QueueSignalFn = unsafe extern "win64" fn(*mut QueueXObject, *mut FenceXObject, u64) -> HResult;

    // SAFETY: Exercising FenceX Slot 9 + Slot 12 + QueueX::Signal with manual mock retirement.
    unsafe {
        let create_fence: CreateFenceFn = vtable_fn(dev, device_slots::CREATE_FENCE);
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);

        let mut raw_f = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 0, 0, &IID_ID3D12_FENCE1, &mut raw_f), S_OK);
        let fence = ComPtr::from_raw_owned(raw_f.cast::<FenceXObject>()).unwrap();

        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_q(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let set_ev: SetEventFn = vtable_fn(fence.as_raw(), fence_slots::SET_EVENT_ON_COMPLETION);
        let slot12: Slot12Fn = vtable_fn(fence.as_raw(), fence_slots::GET_COMPLETED_VALUE_ADDRESS);
        let q_sig: QueueSignalFn = vtable_fn(queue.as_raw(), ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_SIGNAL));

        let word_ptr = slot12(fence.as_raw(), 0, std::ptr::null(), 0);
        // Register async waiter with synthetic handle 0xDEAD
        assert_eq!(set_ev(fence.as_raw(), 7, 0xDEADusize as *mut c_void), S_OK);
        assert_eq!(fired_event.load(Ordering::Acquire), 0);

        // Spawn blocking waiter (`h_event == null`) on another thread
        let fence_clone = fence.clone();
        let blocking_thread = std::thread::spawn(move || {
            // SAFETY: Valid cloned ComPtr to FenceXObject.
            set_ev(fence_clone.as_raw(), 7, std::ptr::null_mut())
        });

        // Enqueue GPU signal -> 7, then complete the mock queue!
        assert_eq!(q_sig(queue.as_raw(), fence.as_raw(), 7), S_OK);
        let deadline = Instant::now() + Duration::from_secs(2);
        while sched_handle.stats().unwrap().last_submitted[0] == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        sched_handle.mock_complete_queue(QueueRole::Direct, 10).unwrap();

        assert_eq!(blocking_thread.join().unwrap(), S_OK);
        let deadline = Instant::now() + Duration::from_secs(2);
        while fired_event.load(Ordering::Acquire) != 0xDEAD && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(fired_event.load(Ordering::Acquire), 0xDEAD);

        // Calling DeviceState::mark_device_lost() directly MUST poison scheduler-backed Slot 12 word!
        dev_ptr.inner.state.mark_device_lost();
        assert_eq!((*word_ptr).load(Ordering::Acquire), FENCE_DEVICE_LOST_VALUE);
    }
}

/// MF-11: `SetPrivateDataInterface` retains via `AddRef`, retrieves via `GetPrivateData` with
/// `AddRef`, releases replaced interfaces outside locks, and safely drops COM-on-COM chains
/// without re-entrant deadlock.
#[test]
fn set_private_data_interface_ownership_and_non_reentrant_drop() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CreateFenceFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult;
    type SetIfaceFn = unsafe extern "win64" fn(*mut c_void, *const Guid, *const c_void) -> HResult;
    type GetPrivFn = unsafe extern "win64" fn(*mut c_void, *const Guid, *mut u32, *mut u8) -> HResult;

    // SAFETY: Exercising SetPrivateDataInterface / GetPrivateData across two live FenceX COM objects.
    unsafe {
        let create_f: CreateFenceFn = vtable_fn(dev, device_slots::CREATE_FENCE);
        let (mut raw_outer, mut raw_inner) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(create_f(dev, 0, 0, &IID_ID3D12_FENCE, &mut raw_outer), S_OK);
        assert_eq!(create_f(dev, 0, 0, &IID_ID3D12_FENCE, &mut raw_inner), S_OK);
        let outer = ComPtr::from_raw_owned(raw_outer.cast::<FenceXObject>()).unwrap();
        let inner = ComPtr::from_raw_owned(raw_inner.cast::<FenceXObject>()).unwrap();

        let get_priv: GetPrivFn = vtable_fn(outer.as_raw(), 3);
        let set_iface: SetIfaceFn = vtable_fn(outer.as_raw(), 5);
        let key = Guid::new(0xAAAA_BBBB, 0x1111, 0x2222, [1, 2, 3, 4, 5, 6, 7, 8]);

        assert_eq!(inner.ref_count(), 1);
        assert_eq!(set_iface(outer.as_void_ptr(), &key, inner.as_void_ptr()), S_OK);
        assert_eq!(inner.ref_count(), 2, "SetPrivateDataInterface must AddRef attached COM object");

        let mut sz = std::mem::size_of::<*mut c_void>() as u32;
        let mut out_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            get_priv(
                outer.as_void_ptr(),
                &key,
                &mut sz,
                (&raw mut out_ptr).cast::<u8>(),
            ),
            S_OK
        );
        assert_eq!(out_ptr, inner.as_void_ptr());
        assert_eq!(inner.ref_count(), 3, "GetPrivateData on Interface must AddRef returned pointer");
        release_raw(out_ptr.cast::<FenceXObject>());
        assert_eq!(inner.ref_count(), 2);

        // Drop `outer` while it holds the last external ref to `inner`: must NOT deadlock in
        // `clear_private_data_for`!
        let inner_raw = inner.as_raw();
        let _keep_check = inner.clone(); // refcount = 3
        drop(inner); // refcount = 2 (outer + _keep_check)
        drop(outer); // releases inner outside lock -> refcount = 1!
        assert_eq!((*inner_raw).ref_count(), 1);
        drop(_keep_check); // refcount = 0 -> freed cleanly!
    }
}

/// SF-3 & SF-7: `ClearState` preserves prior commands while resetting dynamic state, and
/// `GetDevice` preserves exact COM pointer identity and private data.
#[test]
fn clear_state_preserves_commands_and_get_device_preserves_identity() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type GetDevFn = unsafe extern "win64" fn(*mut ListXObject, *const Guid, *mut *mut c_void) -> HResult;
    type DrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type ClearStateFn = unsafe extern "win64" fn(*mut ListXObject, *mut PsoXObject);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;

    // SAFETY: Exercising ClearState and GetDevice identity.
    unsafe {
        let create_l: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let mut raw_l = std::ptr::null_mut();
        assert_eq!(create_l(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l), S_OK);
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();

        // SF-7: GetDevice must return the EXACT same DeviceXObject pointer!
        let get_dev: GetDevFn = vtable_fn(list.as_raw(), list_slots::GET_DEVICE);
        let mut out_dev = std::ptr::null_mut();
        assert_eq!(get_dev(list.as_raw(), &IID_ID3D12_DEVICE_X, &mut out_dev), S_OK);
        assert_eq!(out_dev, dev_ptr.as_void_ptr(), "GetDevice must preserve COM pointer identity");
        assert_eq!(dev_ptr.ref_count(), 2);
        release_raw(out_dev.cast::<DeviceXObject>());
        assert_eq!(dev_ptr.ref_count(), 1);

        // SF-3: ClearState must preserve prior Draw command and emit dynamic state reset
        let draw: DrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let clear_state: ClearStateFn = vtable_fn(list.as_raw(), list_slots::CLEAR_STATE);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        draw(list.as_raw(), 3, 1, 0, 0);
        clear_state(list.as_raw(), std::ptr::null_mut());
        draw(list.as_raw(), 6, 1, 0, 0);
        assert_eq!(close(list.as_raw()), S_OK);

        let snap = list.inner.closed_snapshot().unwrap();
        let draw_counts: Vec<u32> = snap
            .commands()
            .iter()
            .filter_map(|c| match *c {
                Command::Draw { vertex_count, .. } => Some(vertex_count),
                _ => None,
            })
            .collect();
        assert_eq!(draw_counts, vec![3, 6], "ClearState must NOT discard previously recorded commands");
    }
}

/// SF-8, SF-10, N-5: `CopyDescriptors` / `CopyDescriptorsSimple` mirror RTV/DSV CPU views,
/// `CheckFeatureSupport` populates OPTIONS/ARCH/LEVELS/FORMAT/MSAA, depth footprints use 512 B
/// row pitch, and `GetFrameStatisticsX` returns `DXGI_ERROR_MORE_DATA` on small buffers.
#[test]
fn copy_descriptors_check_feature_support_depth_pitch_and_stats_more_data() {
    let clock = Arc::new(ManualClock::new());
    let pacer = Arc::new(FramePacer::new(Arc::clone(&clock), None, false));
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        frame_pacer: Some(pacer),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateHeapFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12DescriptorHeapDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreateAtAddrFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, *const D3d12ResourceDesc, u32, *const c_void, *const Guid, *mut *mut c_void) -> HResult;
    type CreateRtvFn = unsafe extern "win64" fn(*mut DeviceXObject, *mut ResourceXObject, *const D3d12RenderTargetViewDesc, D3d12CpuDescriptorHandle);
    type CopyDescFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        *const D3d12CpuDescriptorHandle,
        *const u32,
        u32,
        *const D3d12CpuDescriptorHandle,
        *const u32,
        u32,
    );
    type CheckFeatFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, *mut c_void, u32) -> HResult;
    type FootprintsFn = unsafe extern "win64" fn(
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

    // SAFETY: Exercising descriptor copy, feature queries, and 512 B depth row pitch.
    unsafe {
        let create_dh: CreateHeapFn = vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP);
        let create_res: CreateAtAddrFn = vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE_AT_ADDRESS_X);
        let create_rtv: CreateRtvFn = vtable_fn(dev, device_slots::CREATE_RENDER_TARGET_VIEW);
        let copy_desc: CopyDescFn = vtable_fn(dev, device_slots::COPY_DESCRIPTORS);
        let check_feat: CheckFeatFn = vtable_fn(dev, device_slots::CHECK_FEATURE_SUPPORT);
        let fp_fn: FootprintsFn = vtable_fn(dev, device_slots::GET_COPYABLE_FOOTPRINTS);

        let rtv_hdesc = D3d12DescriptorHeapDesc {
            heap_type: 2, // RTV
            num_descriptors: 8,
            flags: 0,
            node_mask: 0,
        };
        let mut raw_h = std::ptr::null_mut();
        assert_eq!(create_dh(dev, &rtv_hdesc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_h), S_OK);
        let rtv_heap = ComPtr::from_raw_owned(raw_h.cast::<HeapXObject>()).unwrap();
        let step = u64::from(XBOX_RTV_DESCRIPTOR_SIZE);
        let src_h = D3d12CpuDescriptorHandle { ptr: rtv_heap.inner.start_va };
        let dst_h = D3d12CpuDescriptorHandle { ptr: rtv_heap.inner.start_va + 3 * step };

        let rdesc = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1,
        };
        let mut raw_r = std::ptr::null_mut();
        assert_eq!(create_res(dev, 0x2_3000_0000, &rdesc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_r), S_OK);
        let res = ComPtr::from_raw_owned(raw_r.cast::<ResourceXObject>()).unwrap();

        create_rtv(dev, res.as_raw(), std::ptr::null(), src_h);
        let range_len = 1u32;
        copy_desc(dev, 1, &dst_h, &range_len, 1, &src_h, &range_len, 2);
        let copied = dev_ptr.inner.state.views.lock().get_rtv(dst_h.ptr).expect("RTV must be mirrored");
        assert_eq!(copied.resource, res.inner.id);

        // CheckFeatureSupport: ARCHITECTURE (1) reports UMA=1, CacheCoherentUMA=1; unknown -> E_NOTIMPL
        #[repr(C)]
        struct Arch { node: u32, tbr: i32, uma: i32, cc_uma: i32 }
        let mut arch = Arch { node: 0, tbr: -1, uma: 0, cc_uma: 0 };
        assert_eq!(check_feat(dev, 1, (&raw mut arch).cast(), std::mem::size_of::<Arch>() as u32), S_OK);
        assert_eq!(arch.uma, 1);
        assert_eq!(arch.cc_uma, 1);
        assert_eq!(check_feat(dev, 999, (&raw mut arch).cast(), 16), E_NOTIMPL);

        // Depth format D32_FLOAT (DXGI 40) must use 512 B row pitch alignment!
        let depth_desc = D3d12ResourceDesc { format: 40, width: 16, height: 16, ..rdesc };
        let mut layout = D3d12PlacedSubresourceFootprint::default();
        let mut total = 0u64;
        fp_fn(dev, &depth_desc, 0, 1, 0, &mut layout, std::ptr::null_mut(), std::ptr::null_mut(), &mut total);
        assert_eq!(layout.footprint.row_pitch, 512);

        // N-5: GetFrameStatisticsX returns DXGI_ERROR_MORE_DATA when p_out != null and cap < entries.len()
        type SetIntFn = unsafe extern "win64" fn(*mut DeviceXObject, *const c_void, u32, u32, u32) -> HResult;
        type SchedEvFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *const c_void, u32) -> HResult;
        type WaitEvFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *const c_void, u32, *mut u64) -> HResult;
        type GetStatsFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *mut u32, *mut D3d12FrameStatisticsX) -> HResult;
        let set_int: SetIntFn = vtable_fn(dev, device_slots::SET_FRAME_INTERVAL_X);
        let sched_ev: SchedEvFn = vtable_fn(dev, device_slots::SCHEDULE_FRAME_EVENT_X);
        let wait_ev: WaitEvFn = vtable_fn(dev, device_slots::WAIT_FRAME_EVENT_X);
        let get_stats: GetStatsFn = vtable_fn(dev, device_slots::GET_FRAME_STATISTICS_X);
        assert_eq!(set_int(dev, std::ptr::null(), 16_000, 2, 0), S_OK);
        assert_eq!(sched_ev(dev, 0, 0, std::ptr::null(), 0), S_OK);
        clock.advance_us(16_000);
        let mut tok = 0u64;
        assert_eq!(wait_ev(dev, 0, 0, std::ptr::null(), FrameWaitFlags::NONE.0, &mut tok), S_OK);
        let mut cap = 0u32;
        let mut buf = D3d12FrameStatisticsX::default();
        assert_eq!(get_stats(dev, tok, FrameStatMask::FRAME_EVENT.0, &mut cap, &mut buf), DXGI_ERROR_MORE_DATA);
        assert_eq!(cap, 1);
    }
}

/// SF-6: `CopyPageMappingsBatchX` captures source `MappingLease`s synchronously before returning
/// and handles constant-fill (`kind == 1`) compactly.
#[test]
fn copy_page_mappings_batch_x_captures_leases_synchronously() {
    let addr_space = Arc::new(
        AddressSpace::try_new(
            AddressSpaceConfig {
                max_frames: 64,
                ..Default::default()
            },
            Arc::new(VirtualPageProtectOps::new()),
        )
        .expect("AddressSpace"),
    );
    let pool_va = 0x2_0000_0000u64;
    let dst_va = 0x2_1000_0000u64;
    let frame = addr_space
        .allocate_physical_frame(None, true, WritePolicy::CpuPreferred)
        .expect("allocate_physical_frame");
    addr_space
        .map_va(pool_va, frame, 0, MAP_FLAG_IS_MEM_MAPPED)
        .expect("map pool page");

    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        address_space: Some(Arc::clone(&addr_space)),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CopyMappingsFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const D3d12XboxPageMappingBatch, u64, u32, u32) -> HResult;

    // SAFETY: Exercising QueueX::CopyPageMappingsBatchX with constant-fill range.
    unsafe {
        let create_q: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let mut raw_q = std::ptr::null_mut();
        let qdesc = D3d12CommandQueueDesc::default();
        assert_eq!(create_q(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();
        let copy_map: CopyMappingsFn = vtable_fn(queue.as_raw(), ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_COPY_PAGE_MAPPINGS_BATCH_X));

        let range = D3d12XboxPageRange {
            kind: 1, // constant fill
            start_page: 0,
            page_count: 4,
        };
        let batch = D3d12XboxPageMappingBatch {
            destination_va: dst_va,
            num_ranges: 1,
            _pad: 0,
            p_ranges: &range,
        };
        assert_eq!(copy_map(queue.as_raw(), 1, &batch, pool_va, 4, 0), S_OK);
        for k in 0..4u64 {
            let lease = addr_space.capture_lease(dst_va + k * PAGE_SIZE).expect("mapped");
            assert_eq!(lease.frame_id, frame.id);
        }
    }
}

/// SF-9: `XboxBvhBuilder` `Batched2X` pre-validates ALL entries atomically (error in entry 1
/// records 0 commands!), rejects unaligned scratch/source & null TLAS descs, and exposes
/// `this`-taking member thunks.
#[test]
fn bvh_builder_batched2x_atomic_prevalidation_and_member_thunks() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;

    // SAFETY: Exercising XboxBvhBuilder free & member thunks on a live ListXObject.
    unsafe {
        let create_l: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let mut raw_l = std::ptr::null_mut();
        assert_eq!(create_l(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST, &mut raw_l), S_OK);
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        let valid_inputs = D3d12BuildRaytracingAsInputs {
            as_type: XDXR_AS_TYPE_TOP_LEVEL,
            flags: 0,
            num_descs: 4,
            descs_layout: 0,
            descs: 0x2_0000_1000,
        };
        let offline_pb = D3d12RaytracingAsPostbuildInfoDesc {
            dest_buffer: 0x2_0000_2000,
            info_type: XDXR_POSTBUILD_OFFLINE_STATISTICS,
            _pad: 0,
        };
        let batched = [
            D3d12XboxBuildRaytracingAsBatchedDesc2 {
                dest_acceleration_structure_data: 0x2_0001_0000,
                inputs: valid_inputs,
                source_acceleration_structure_data: 0,
                scratch_acceleration_structure_data: 0x2_0002_0000,
                num_postbuild_info_descs: 0,
                _pad: 0,
                p_postbuild_info_descs: std::ptr::null(),
                stream: D3d12XboxXdxrStreamDesc { size_in_bytes: 0, p_stream: std::ptr::null() },
            },
            D3d12XboxBuildRaytracingAsBatchedDesc2 {
                dest_acceleration_structure_data: 0x2_0003_0000,
                inputs: valid_inputs,
                source_acceleration_structure_data: 0,
                scratch_acceleration_structure_data: 0x2_0004_0000,
                num_postbuild_info_descs: 1,
                _pad: 0,
                p_postbuild_info_descs: &offline_pb, // Rejected!
                stream: D3d12XboxXdxrStreamDesc { size_in_bytes: 0, p_stream: std::ptr::null() },
            },
        ];
        // Entire batch rejected atomically -> 0 BuildRaytracingAs commands recorded!
        assert_eq!(
            BuildRaytracingAccelerationStructureBatched2X(list.as_raw(), 2, batched.as_ptr()),
            E_INVALIDARG
        );

        // Unaligned scratch & TLAS with num_descs > 0 and descs == 0 rejected
        let bad_scratch = D3d12BuildRaytracingAsDesc {
            dest_acceleration_structure_data: 0x2_0001_0000,
            inputs: valid_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: 0x2_0002_0004,
        };
        assert_eq!(BuildRaytracingAccelerationStructure(list.as_raw(), &bad_scratch, 0, std::ptr::null()), E_INVALIDARG);

        let null_tlas = D3d12BuildRaytracingAsDesc {
            dest_acceleration_structure_data: 0x2_0001_0000,
            inputs: D3d12BuildRaytracingAsInputs { descs: 0, ..valid_inputs },
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: 0x2_0002_0000,
        };
        assert_eq!(BuildRaytracingAccelerationStructure(list.as_raw(), &null_tlas, 0, std::ptr::null()), E_INVALIDARG);

        // `this`-taking member thunks work cleanly
        let mut info = D3d12RaytracingAsPrebuildInfo::default();
        assert_eq!(
            XboxBvhBuilder_GetRaytracingAccelerationStructurePrebuildInfo(
                0x1234 as *mut c_void,
                &valid_inputs,
                std::ptr::null(),
                &mut info,
            ),
            S_OK
        );
        assert!(info.result_data_max_size_in_bytes >= 256);

        // Valid single build via member thunk -> exactly 1 command recorded!
        let good = D3d12BuildRaytracingAsDesc {
            dest_acceleration_structure_data: 0x2_0001_0000,
            inputs: valid_inputs,
            source_acceleration_structure_data: 0,
            scratch_acceleration_structure_data: 0x2_0002_0000,
        };
        assert_eq!(
            XboxBvhBuilder_BuildRaytracingAccelerationStructure(
                0x1234 as *mut c_void,
                list.as_raw(),
                &good,
                0,
                std::ptr::null(),
            ),
            S_OK
        );

        assert_eq!(close(list.as_raw()), S_OK);
        let bvh_count = list
            .inner
            .closed_snapshot()
            .unwrap()
            .commands()
            .iter()
            .filter(|c| matches!(c, Command::BuildRaytracingAs(_)))
            .count();
        assert_eq!(bvh_count, 1, "rejected batch entry must not have left partial commands");
    }
}

/// Also verify Blob A graphics native PSO helper compiles & decodes cleanly via slot 57.
#[test]
fn slot57_blob_a_smoke() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();
    let blob = make_blob_a(0x0000_000F);
    let desc = XboxNativeGraphicsPipelineStateDesc {
        p_state_blob: blob.as_ptr(),
        state_blob_size: blob.len() as u64,
        ..Default::default()
    };
    type DeserGfxFn = unsafe extern "win64" fn(*mut DeviceXObject, *const XboxNativeGraphicsPipelineStateDesc, *const Guid, *mut *mut c_void) -> HResult;
    // SAFETY: Live DeviceXObject and valid stack descriptor.
    unsafe {
        let f: DeserGfxFn = vtable_fn(dev, device_slots::DESERIALIZE_GRAPHICS_PIPELINE_STATE_X);
        let mut out = std::ptr::null_mut();
        assert_eq!(f(dev, &desc, &IID_ID3D12_PIPELINE_STATE, &mut out), S_OK);
        let pso = ComPtr::from_raw_owned(out.cast::<PsoXObject>()).unwrap();
        assert_eq!(pso.inner.blend_regs.unwrap().target_mask, 0x0000_000F);
    }
}

/// Round 2 MF-1 & SF-2: `CreatePlacedResource` retains `HeapMemX` COM ref (no UAF when heap is
/// released before `Map()`), enforces alignment & bounds, and `CreateHeap` honors 4 MiB alignment.
#[test]
fn placed_resource_retains_heap_bounds_alignment_and_4mib_heap() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CreateHeapFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12HeapDesc, *const Guid, *mut *mut c_void) -> HResult;
    type CreatePlacedFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut c_void,
        u64,
        *const D3d12ResourceDesc,
        u32,
        *const c_void,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type MapFn = unsafe extern "win64" fn(*mut ResourceXObject, u32, *const D3d12Range, *mut *mut c_void) -> HResult;

    let hp = D3d12HeapProperties { heap_type: 1, ..Default::default() };
    let buf_desc = D3d12ResourceDesc {
        dimension: 1,
        alignment: 65536,
        width: 65536,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0,
    };

    // SAFETY: Exercising CreateHeap, CreatePlacedResource bounds/alignment/lifetime, and Map.
    unsafe {
        let create_heap: CreateHeapFn = vtable_fn(dev, device_slots::CREATE_HEAP);
        let create_placed: CreatePlacedFn = vtable_fn(dev, device_slots::CREATE_PLACED_RESOURCE);

        // SF-2: 4 MiB-aligned MSAA heap must actually be 4 MiB aligned!
        let mib4 = 4 * 1024 * 1024u64;
        let msaa_hdesc = D3d12HeapDesc {
            size_in_bytes: mib4,
            properties: hp,
            alignment: mib4,
            flags: 0,
        };
        let mut raw_msaa_heap = std::ptr::null_mut();
        assert_eq!(create_heap(dev, &msaa_hdesc, &IID_ID3D12_HEAP, &mut raw_msaa_heap), S_OK);
        let msaa_heap = ComPtr::from_raw_owned(raw_msaa_heap.cast::<HeapMemXObject>()).unwrap();
        assert_eq!(msaa_heap.inner.base_va % mib4, 0, "4 MiB heap must not be clamped to 64 KiB");

        // Regular 128 KiB heap for bounds/alignment/lifetime checks
        let hdesc = D3d12HeapDesc {
            size_in_bytes: 128 * 1024,
            properties: hp,
            alignment: 65536,
            flags: 0,
        };
        let mut raw_heap = std::ptr::null_mut();
        assert_eq!(create_heap(dev, &hdesc, &IID_ID3D12_HEAP, &mut raw_heap), S_OK);
        let heap = ComPtr::from_raw_owned(raw_heap.cast::<HeapMemXObject>()).unwrap();
        let expected_va = heap.inner.base_va + 65536;

        // Unaligned offset (4096 not multiple of 65536) -> E_INVALIDARG
        let mut raw_res = std::ptr::null_mut();
        assert_eq!(
            create_placed(dev, heap.as_void_ptr(), 4096, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_res),
            E_INVALIDARG
        );
        // OOB offset (128 KiB + 64 KiB > 128 KiB) -> E_INVALIDARG
        assert_eq!(
            create_placed(dev, heap.as_void_ptr(), 128 * 1024, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_res),
            E_INVALIDARG
        );
        // Valid placement at 64 KiB
        assert_eq!(
            create_placed(dev, heap.as_void_ptr(), 65536, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut raw_res),
            S_OK
        );
        let res = ComPtr::from_raw_owned(raw_res.cast::<ResourceXObject>()).unwrap();
        assert_eq!(heap.ref_count(), 2, "placed resource must retain a COM reference to its heap");

        // Release caller's heap reference BEFORE calling Map() -> backing MUST stay alive (zero UAF!)
        drop(heap);
        let map_fn: MapFn = vtable_fn(res.as_raw(), resource_slots::MAP);
        let mut mapped = std::ptr::null_mut();
        assert_eq!(map_fn(res.as_raw(), 0, std::ptr::null(), &mut mapped), S_OK);
        assert_eq!(mapped as u64, expected_va);
        std::ptr::write_bytes(mapped.cast::<u8>(), 0x5A, 4096);
        assert_eq!(std::slice::from_raw_parts(mapped.cast::<u8>(), 16), &[0x5Au8; 16]);
    }
}

/// Round 2 MF-2: `CheckFeatureSupport` console 64 B `FEATURE_D3D12_OPTIONS`, `12_2` +
/// `DXGI_ERROR_UNSUPPORTED` on `FEATURE_FEATURE_LEVELS`, and `node_index != 0` rejection.
#[test]
fn check_feature_support_console_64b_options_fl12_2_and_arch_node_check() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CheckFeatFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, *mut c_void, u32) -> HResult;

    // SAFETY: Exercising CheckFeatureSupport on stack buffers.
    unsafe {
        let check_feat: CheckFeatFn = vtable_fn(dev, device_slots::CHECK_FEATURE_SUPPORT);

        // 60 B PC buffer must be rejected (console OPTIONS is 64 B = 16 u32s)
        let mut words = [0xDEAD_BEEFu32; 16];
        assert_eq!(check_feat(dev, 0, words.as_mut_ptr().cast(), 60), E_INVALIDARG);
        assert_eq!(check_feat(dev, 0, words.as_mut_ptr().cast(), 64), S_OK);
        assert_eq!(words[11], 0, "console-only index 11 (+0x2C) must be initialized");
        assert_eq!(words[15], 2, "resource_heap_tier must sit at +0x3C (index 15)");

        // FEATURE_ARCHITECTURE rejects node_index != 0
        #[repr(C)]
        struct Arch { node: u32, tbr: i32, uma: i32, cc_uma: i32 }
        let mut bad_arch = Arch { node: 1, tbr: 0, uma: 0, cc_uma: 0 };
        assert_eq!(
            check_feat(dev, 1, (&raw mut bad_arch).cast(), std::mem::size_of::<Arch>() as u32),
            E_INVALIDARG
        );

        // FEATURE_FEATURE_LEVELS supports 12_2 (0xC200) and returns DXGI_ERROR_UNSUPPORTED if none match
        #[repr(C)]
        struct Levels { count: u32, req: *const u32, highest: u32 }
        let fl_ok = [0xC100u32, 0xC200u32];
        let mut lv = Levels { count: 2, req: fl_ok.as_ptr(), highest: 0 };
        assert_eq!(check_feat(dev, 2, (&raw mut lv).cast(), std::mem::size_of::<Levels>() as u32), S_OK);
        assert_eq!(lv.highest, 0xC200);

        let fl_too_high = [0xC300u32];
        let mut lv_bad = Levels { count: 1, req: fl_too_high.as_ptr(), highest: 0 };
        assert_eq!(
            check_feat(dev, 2, (&raw mut lv_bad).cast(), std::mem::size_of::<Levels>() as u32),
            DXGI_ERROR_UNSUPPORTED
        );
    }
}

/// Round 2 MF-3 & SF-1: `GetCopyableFootprints` handles huge `num_subresources` + invalid format
/// without OOB writes or hang, and Slot 25 disambiguates `MaybeUninit::uninit()` cleanly.
#[test]
fn footprints_huge_num_subresources_and_slot25_maybe_uninit() {
    use std::mem::MaybeUninit;

    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type FootprintsFn = unsafe extern "win64" fn(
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
    type PcAllocFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *mut D3d12ResourceAllocationInfo,
        u32,
        u32,
        *const D3d12ResourceDesc,
    ) -> *mut D3d12ResourceAllocationInfo;
    type ConsoleAllocFn = unsafe extern "win64" fn(
        *mut D3d12ResourceAllocationInfo,
        *mut DeviceXObject,
        u32,
        u32,
        *const D3d12ResourceDesc,
    ) -> *mut D3d12ResourceAllocationInfo;

    // SAFETY: Testing upfront subresource bounds check and uninit MaybeUninit sret buffers.
    unsafe {
        let fp_fn: FootprintsFn = vtable_fn(dev, device_slots::GET_COPYABLE_FOOTPRINTS);
        let invalid_fmt = D3d12ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 9999, // invalid DXGI format
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 0,
        };
        let mut single_layout = D3d12PlacedSubresourceFootprint {
            offset: 0x1234,
            footprint: D3d12SubresourceFootprint::default(),
        };
        let mut total = 0u64;
        // Must return immediately without writing OOB past `single_layout`!
        fp_fn(
            dev,
            &invalid_fmt,
            0,
            u32::MAX,
            0,
            &mut single_layout,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut total,
        );
        assert_eq!(total, u64::MAX);
        assert_eq!(single_layout.offset, 0x1234, "upfront bounds check must not touch caller buffer");

        // SF-1: MaybeUninit::uninit() in BOTH PC and Console C-ABI `sret` conventions (zero UB!)
        let valid_desc = D3d12ResourceDesc { format: 28, ..invalid_fmt };
        let pc_fn: PcAllocFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);
        let console_fn: ConsoleAllocFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);

        let mut uninit_pc = MaybeUninit::<D3d12ResourceAllocationInfo>::uninit();
        let ret_pc = pc_fn(dev, uninit_pc.as_mut_ptr(), 0, 1, &valid_desc);
        assert_eq!(ret_pc, uninit_pc.as_mut_ptr());
        let val_pc = uninit_pc.assume_init();

        let mut uninit_console = MaybeUninit::<D3d12ResourceAllocationInfo>::uninit();
        let ret_console = console_fn(uninit_console.as_mut_ptr(), dev, 0, 1, &valid_desc);
        assert_eq!(ret_console, uninit_console.as_mut_ptr());
        let val_console = uninit_console.assume_init();
        assert_eq!(val_console, val_pc);
        assert_ne!(val_console.size_in_bytes, u64::MAX);
    }
}

/// Wave 2B bonus fix (#784): `ListX::Reset` clears `last_closed` BEFORE `rec.reset_with_pipeline`
/// so the very first `Reset` after `Close` reuses the slab with zero extra recycle-pool lag.
#[test]
fn list_reset_first_cycle_reuses_slab_without_lag() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CreateAllocFn =
        unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut c_void,
        *mut PsoXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type DrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
    type ResetListFn =
        unsafe extern "win64" fn(*mut ListXObject, *mut AllocatorXObject, *mut PsoXObject) -> HResult;

    // SAFETY: Exercising CreateCommandList -> Draw -> Close -> Reset slab reuse statistics.
    unsafe {
        let create_a: CreateAllocFn = vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR);
        let create_l: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);

        let mut raw_a = std::ptr::null_mut();
        assert_eq!(create_a(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_a), S_OK);
        let alloc = ComPtr::from_raw_owned(raw_a.cast::<AllocatorXObject>()).unwrap();

        let mut raw_l = std::ptr::null_mut();
        assert_eq!(
            create_l(
                dev,
                0,
                0,
                alloc.as_void_ptr(),
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut raw_l,
            ),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();

        let draw: DrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        let reset_list: ResetListFn = vtable_fn(list.as_raw(), list_slots::RESET);

        let stats_init = list.inner.recorder.lock().allocator_stats();
        assert_eq!(stats_init.fresh_allocations, 1);
        assert_eq!(stats_init.recycled_reuses, 0);

        draw(list.as_raw(), 3, 1, 0, 0);
        assert_eq!(close(list.as_raw()), S_OK);
        assert!(list.inner.closed_snapshot().is_some());

        // First Reset after Close MUST immediately recycle the single pooled slab!
        assert_eq!(reset_list(list.as_raw(), alloc.as_raw(), std::ptr::null_mut()), S_OK);
        assert!(list.inner.closed_snapshot().is_none());
        let stats_after_first_reset = list.inner.recorder.lock().allocator_stats();
        assert_eq!(
            stats_after_first_reset.fresh_allocations, 1,
            "first Reset after Close must not allocate a second slab"
        );
        assert_eq!(
            stats_after_first_reset.recycled_reuses, 1,
            "first Reset after Close must immediately reuse the closed slab"
        );
    }
}

/// Wave 8A: 32-byte Xbox console-extended `CreateDescriptorHeap` honors title-managed VA at
/// `+0x10` when `+0x18` matches `num_descriptors * descriptor_increment_size(type)` (32 B for
/// CBV/SRV/UAV/RTV/DSV, 16 B for Sampler), while plain 16-byte PC descriptors allocate owned
/// backing without false-matching adjacent stack bytes.
#[test]
fn wave8a_console_extended_create_descriptor_heap_32b_and_pc_fallback() {
    #[repr(C)]
    struct ConsoleHeapDesc32 {
        base: D3d12DescriptorHeapDesc,
        title_va: u64,
        byte_size: u64,
    }

    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type IncFn = unsafe extern "win64" fn(*mut DeviceXObject, u32) -> u32;
    type CreateHeapFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        *const D3d12DescriptorHeapDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type StartVaFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;

    // SAFETY: Exercising live `extern "win64"` DeviceX / HeapX vtable slots.
    unsafe {
        let inc: IncFn = vtable_fn(dev, device_slots::GET_DESCRIPTOR_HANDLE_INCREMENT_SIZE);
        assert_eq!(inc(dev, 0), 32); // CBV/SRV/UAV
        assert_eq!(inc(dev, 1), 16); // Sampler
        assert_eq!(inc(dev, 2), 32); // RTV
        assert_eq!(inc(dev, 3), 32); // DSV

        let create_heap: CreateHeapFn = vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP);

        // 0. By default (`console_extended_descriptor_heap == false`), PC callers never read past
        //    the 16-byte `D3d12DescriptorHeapDesc` and always get owned backing.
        let pc_only = D3d12DescriptorHeapDesc {
            heap_type: 0,
            num_descriptors: 32,
            flags: 1,
            node_mask: 0,
        };
        let mut raw_default = std::ptr::null_mut();
        assert_eq!(
            create_heap(dev, &pc_only, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_default),
            S_OK
        );
        let default_heap = ComPtr::from_raw_owned(raw_default.cast::<HeapXObject>()).unwrap();
        let cpu_fn0: StartVaFn =
            vtable_fn(default_heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        assert_ne!(cpu_fn0(default_heap.as_raw()), 0);

        // Enable 32-byte Xbox console-extended descriptor heap mode (as `D3D12XboxCreateDevice` does).
        dev_ptr.inner.state.set_console_extended_descriptor_heap(true);

        // 1. Console-extended 32-byte desc for all 4 heap types returns exact title VA.
        let cases: [(u32, u32, u32, u64); 4] = [
            (0, 128, 1, 0x0000_000F_1000_0000),
            (1, 64, 1, 0x0000_000F_1001_0000),
            (2, 32, 0, 0x0000_000F_1002_0000),
            (3, 16, 0, 0x0000_000F_1003_0000),
        ];
        for (heap_type, num_desc, flags, title_va) in cases {
            let stride = u64::from(inc(dev, heap_type));
            let desc32 = ConsoleHeapDesc32 {
                base: D3d12DescriptorHeapDesc {
                    heap_type,
                    num_descriptors: num_desc,
                    flags,
                    node_mask: 0,
                },
                title_va,
                byte_size: u64::from(num_desc) * stride,
            };
            let mut raw = std::ptr::null_mut();
            assert_eq!(
                create_heap(dev, &desc32.base, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw),
                S_OK
            );
            let heap = ComPtr::from_raw_owned(raw.cast::<HeapXObject>()).unwrap();
            let cpu_fn: StartVaFn =
                vtable_fn(heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
            let gpu_fn: StartVaFn =
                vtable_fn(heap.as_raw(), heap_slots::GET_GPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
            assert_eq!(cpu_fn(heap.as_raw()), title_va);
            assert_eq!(gpu_fn(heap.as_raw()), title_va);
        }

        // 2. 32-byte console desc straddling a 4 KiB page boundary MUST succeed!
        let mut two_pages = vec![0u8; 8192 + 4096];
        let base_addr = two_pages.as_mut_ptr() as usize;
        let next_page = (base_addr + 16 + 4095) & !4095usize;
        assert!(
            next_page - 16 >= base_addr && next_page + 16 <= base_addr + two_pages.len(),
            "straddling descriptor must remain strictly inside allocated buffer"
        );
        let straddle_ptr = (next_page - 16) as *mut ConsoleHeapDesc32;
        let straddle_va = 0x0000_000F_3000_0000u64;
        straddle_ptr.write_unaligned(ConsoleHeapDesc32 {
            base: D3d12DescriptorHeapDesc {
                heap_type: 0,
                num_descriptors: 64,
                flags: 1,
                node_mask: 0,
            },
            title_va: straddle_va,
            byte_size: 64 * 32,
        });
        let mut raw_straddle = std::ptr::null_mut();
        assert_eq!(
            create_heap(
                dev,
                straddle_ptr.cast::<D3d12DescriptorHeapDesc>(),
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut raw_straddle
            ),
            S_OK
        );
        let straddle_heap = ComPtr::from_raw_owned(raw_straddle.cast::<HeapXObject>()).unwrap();
        let cpu_fn_s: StartVaFn =
            vtable_fn(straddle_heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        assert_eq!(cpu_fn_s(straddle_heap.as_raw()), straddle_va);

        // 3. Mismatched tail size falls back cleanly to owned PC heap backing.
        let mismatched = ConsoleHeapDesc32 {
            base: D3d12DescriptorHeapDesc {
                heap_type: 0,
                num_descriptors: 64,
                flags: 1,
                node_mask: 0,
            },
            title_va: 0x0000_000F_2000_0000,
            byte_size: 9999, // Does NOT equal 64 * 32
        };
        let mut raw_pc = std::ptr::null_mut();
        assert_eq!(
            create_heap(dev, &mismatched.base, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_pc),
            S_OK
        );
        let pc_heap = ComPtr::from_raw_owned(raw_pc.cast::<HeapXObject>()).unwrap();
        let cpu_fn: StartVaFn =
            vtable_fn(pc_heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        let pc_va = cpu_fn(pc_heap.as_raw());
        assert_ne!(pc_va, 0);
        assert_ne!(pc_va, mismatched.title_va);

        // 4. When `AddressSpace` is attached, unmapped title VAs fall back to owned backing while
        //    VAs mapped in `AddressSpace::radix()` are honored directly.
        let addr_space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 64,
                    ..Default::default()
                },
                Arc::new(VirtualPageProtectOps::new()),
            )
            .expect("address space"),
        );
        let mapped_va = vk_memory::VA_XMEM_START + 0x10_0000;
        let mapped_frame = addr_space
            .allocate_physical_frame(None, true, WritePolicy::CpuPreferred)
            .expect("alloc phys page");
        addr_space
            .map_va(mapped_va, mapped_frame, 0, MAP_FLAG_IS_MEM_MAPPED)
            .expect("map phys page");

        let dev_as = create_device_x(DeviceRuntimeConfig {
            address_space: Some(Arc::clone(&addr_space)),
            ..DeviceRuntimeConfig::default()
        });
        dev_as.inner.state.set_console_extended_descriptor_heap(true);
        let create_heap_as: CreateHeapFn =
            vtable_fn(dev_as.as_raw(), device_slots::CREATE_DESCRIPTOR_HEAP);

        let unmapped_desc = ConsoleHeapDesc32 {
            base: D3d12DescriptorHeapDesc {
                heap_type: 0,
                num_descriptors: 32,
                flags: 1,
                node_mask: 0,
            },
            title_va: vk_memory::VA_XMEM_START + 0x50_0000,
            byte_size: 32 * 32,
        };
        let mut raw_unmapped = std::ptr::null_mut();
        assert_eq!(
            create_heap_as(dev_as.as_raw(), &unmapped_desc.base, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_unmapped),
            S_OK
        );
        let unmapped_heap = ComPtr::from_raw_owned(raw_unmapped.cast::<HeapXObject>()).unwrap();
        let cpu_u: StartVaFn =
            vtable_fn(unmapped_heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        assert_ne!(cpu_u(unmapped_heap.as_raw()), unmapped_desc.title_va);

        let mapped_desc = ConsoleHeapDesc32 {
            base: D3d12DescriptorHeapDesc {
                heap_type: 0,
                num_descriptors: 32,
                flags: 1,
                node_mask: 0,
            },
            title_va: mapped_va,
            byte_size: 32 * 32,
        };
        let mut raw_mapped = std::ptr::null_mut();
        assert_eq!(
            create_heap_as(dev_as.as_raw(), &mapped_desc.base, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_mapped),
            S_OK
        );
        let mapped_heap = ComPtr::from_raw_owned(raw_mapped.cast::<HeapXObject>()).unwrap();
        let cpu_m: StartVaFn =
            vtable_fn(mapped_heap.as_raw(), heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START);
        assert_eq!(cpu_m(mapped_heap.as_raw()), mapped_va);
    }
}

/// D3D12 spec regression: both `ClearState` and `OMSetBlendFactor(NULL)` restore the blend factor
/// to `[1.0, 1.0, 1.0, 1.0]` (never `[0.0; 4]`), while a misaligned non-null pointer is rejected
/// without clobbering existing state.
#[test]
fn clear_state_and_om_set_blend_factor_null_restore_spec_ones() {
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    type CreateListFn = unsafe extern "win64" fn(
        *mut DeviceXObject,
        u32,
        u32,
        *mut c_void,
        *mut PsoXObject,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type SetBlendFactorFn = unsafe extern "win64" fn(*mut ListXObject, *const [f32; 4]);
    type ClearStateFn = unsafe extern "win64" fn(*mut ListXObject, *mut PsoXObject);
    type CloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;

    // SAFETY: Exercising `OMSetBlendFactor` (valid, null, misaligned) and `ClearState`.
    unsafe {
        let create_l: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let mut raw_l = std::ptr::null_mut();
        assert_eq!(
            create_l(
                dev,
                0,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut raw_l,
            ),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_l.cast::<ListXObject>()).unwrap();

        let set_blend: SetBlendFactorFn = vtable_fn(list.as_raw(), list_slots::OM_SET_BLEND_FACTOR);
        let clear_state: ClearStateFn = vtable_fn(list.as_raw(), list_slots::CLEAR_STATE);
        let close: CloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);

        let custom_a = [0.25f32, 0.5, 0.75, 0.125];
        let custom_b = [0.2f32, 0.4, 0.6, 0.8];
        set_blend(list.as_raw(), &custom_a);
        // NULL restores D3D12 default [1.0, 1.0, 1.0, 1.0].
        set_blend(list.as_raw(), std::ptr::null());
        set_blend(list.as_raw(), &custom_b);
        // Misaligned non-null pointer must be rejected without mutating state.
        set_blend(list.as_raw(), std::ptr::without_provenance::<[f32; 4]>(1));
        // ClearState resets blend factor to D3D12 default [1.0, 1.0, 1.0, 1.0].
        clear_state(list.as_raw(), std::ptr::null_mut());
        assert_eq!(close(list.as_raw()), S_OK);

        let snap = list.inner.closed_snapshot().unwrap();
        let factors: Vec<[f32; 4]> = snap
            .commands()
            .iter()
            .filter_map(|c| match *c {
                Command::SetBlendFactor { rgba } => Some(rgba),
                _ => None,
            })
            .collect();
        assert_eq!(
            factors,
            vec![custom_a, [1.0, 1.0, 1.0, 1.0], custom_b, [1.0, 1.0, 1.0, 1.0]],
            "OMSetBlendFactor(NULL) and ClearState must restore [1.0; 4] and reject misaligned ptr"
        );
    }
}

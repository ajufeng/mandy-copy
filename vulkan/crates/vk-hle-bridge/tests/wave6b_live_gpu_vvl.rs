//! Wave 6B Live End-to-End Guest COM -> Real Vulkan GPU Pixels + Sub-Allocator + Timeline
//! Present + Non-Blocking Multi-Segment `WaitValue` VVL + SyncVal Integration Tests.
//!
//! Device selection respects `MESA_VK_DEVICE_SELECT` / `LEONIDA_VK_DEVICE` (`DeviceSelection::from_env()`).

use std::ffi::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use vk_backend::{DeviceSelection, SurfaceMode, ValidationMode, VulkanInstance};
use vk_d3d12x::{
    D3D12XBOX_CHECKED_VERSION, D3D12XboxCreateDevice, D3d12CommandQueueDesc,
    D3d12ComputePipelineStateDescHead, D3d12ConstantBufferViewDesc, D3d12CpuDescriptorHandle,
    D3d12DescriptorHeapDesc, D3d12HeapDesc, D3d12HeapProperties, D3d12PipelineStateStreamDesc,
    D3d12Range, D3d12Rect, D3d12RenderTargetViewDesc, D3d12ResourceDesc, D3d12SamplerDesc,
    D3d12ShaderBytecode, D3d12ShaderResourceViewDesc, D3d12UnorderedAccessViewDesc,
    D3d12XboxCreateDeviceParameters, D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters,
    DeviceXObject, DxgiSampleDesc, FenceXObject, Guid, HResult, HeapXObject,
    IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP,
    IID_ID3D12_DEVICE, IID_ID3D12_FENCE, IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_HEAP,
    IID_ID3D12_PIPELINE_STATE, IID_ID3D12_RESOURCE, ListXObject, PsoXObject, QueueXObject,
    ResourceXObject, S_OK, device_slots, fence_slots, heap_slots, list_slots, queue_slots,
    resource_slots,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel};
use vk_present::SurfaceExtent;
use vk_textures::{DecodedTsharp, has_tsharp_index, tsharp_index_of};

fn try_boot_test_host(mut cfg: RuntimeConfig) -> Option<VulkanRuntimeHost> {
    cfg.surface_mode = SurfaceMode::Headless;
    cfg.validation = ValidationMode::Enabled;
    cfg.synchronization_validation = true;
    cfg.device_selection = DeviceSelection::from_env();
    match VulkanRuntimeHost::new_headless(cfg) {
        Ok(host) => Some(host),
        Err(err) => {
            eprintln!("SKIP: VulkanRuntimeHost unavailable: {err}");
            None
        }
    }
}

fn assert_zero_vvl_errors(instance: &VulkanInstance, ctx: &str) {
    let count = instance.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL/SyncVal errors during {ctx}, got {count}: {:?}",
        instance.validation_errors()
    );
}

#[test]
fn wave6b_pure_guest_com_zero_manual_binding_renders_and_presents_pixels() {
    let Some(host) = try_boot_test_host(RuntimeConfig {
        app_name: "wave6b-live-guest-com".to_owned(),
        surface_extent: SurfaceExtent::new(32, 32),
        enable_capture_readback: true,
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    // Install scoped active runtime so guest `D3D12XboxCreateDevice` hands out `host.device_x()`!
    let _active_guard = host.activate_d3d12_device();

    // SAFETY: Pure guest Win64 COM calls against `vk_d3d12x::D3D12XboxCreateDevice` with valid
    // descriptors and matched `IUnknown::Release()` teardown.
    unsafe {
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        type CreateQueueFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateAllocFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateListFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateDescHeapFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateHeapMemFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12HeapDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateResFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreatePlacedResFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut c_void,
            u64,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateComputePsoFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12ComputePipelineStateDescHead,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateCbvFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type CreateSrvFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut ResourceXObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type CreateUavFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut ResourceXObject,
            *mut ResourceXObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type CreateRtvFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut ResourceXObject,
            *const D3d12RenderTargetViewDesc,
            D3d12CpuDescriptorHandle,
        );
        type CreateSamplerFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type CreateFenceFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u64,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type HeapCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
        type ResMapFn = unsafe extern "win64" fn(
            *mut ResourceXObject,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> HResult;
        type ResUnmapFn = unsafe extern "win64" fn(*mut ResourceXObject, u32, *const D3d12Range);
        type ResGpuVaFn = unsafe extern "win64" fn(*mut ResourceXObject) -> u64;
        type ListCloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
        type ListSetPsoFn = unsafe extern "win64" fn(*mut ListXObject, *mut PsoXObject);
        type ListSetComputeConstsFn =
            unsafe extern "win64" fn(*mut ListXObject, u32, u32, *const u32, u32);
        type ListDispatchFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32);
        type ListClearRtvFn = unsafe extern "win64" fn(
            *mut ListXObject,
            D3d12CpuDescriptorHandle,
            *const [f32; 4],
            u32,
            *const D3d12Rect,
        );
        type ListCopyBufFn = unsafe extern "win64" fn(
            *mut ListXObject,
            *mut ResourceXObject,
            u64,
            *mut ResourceXObject,
            u64,
            u64,
        );
        type QueueExecFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);
        type QueueSignalFn =
            unsafe extern "win64" fn(*mut QueueXObject, *mut FenceXObject, u64) -> HResult;
        type QueuePresentXFn = unsafe extern "win64" fn(
            *mut QueueXObject,
            u32,
            *const D3d12XboxPresentPlaneParameters,
            *const D3d12XboxPresentParameters,
        ) -> HResult;
        type FenceCompletedFn = unsafe extern "win64" fn(*mut FenceXObject) -> u64;
        type FenceSetEventFn =
            unsafe extern "win64" fn(*mut FenceXObject, u64, *mut c_void) -> HResult;

        // 1. Guest calls `D3D12XboxCreateDevice` -> must receive the LIVE `host.device_x()`!
        let params = D3d12XboxCreateDeviceParameters {
            version: D3D12XBOX_CHECKED_VERSION,
            ..D3d12XboxCreateDeviceParameters::default()
        };
        let mut dev_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            D3D12XboxCreateDevice(std::ptr::null(), &params, &IID_ID3D12_DEVICE, &mut dev_raw),
            S_OK
        );
        assert_eq!(
            dev_raw.cast::<DeviceXObject>(),
            host.device_x_raw(),
            "D3D12XboxCreateDevice must hand out live host.device_x() under ActiveDeviceRuntimeGuard"
        );
        let dev = dev_raw.cast::<DeviceXObject>();

        // Verify C3.4: DeviceState and VulkanRuntimeHost share ONE Arc<Mutex<TextureRegistry>>!
        let dev_ref = &*dev;
        assert!(
            Arc::ptr_eq(&dev_ref.inner.state.texture_registry, host.texture_registry()),
            "DeviceState and VulkanRuntimeHost must share a single TextureRegistry instance"
        );

        let dev_vt = (*dev).vtable;
        let create_queue: CreateQueueFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_QUEUE));
        let create_alloc: CreateAllocFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_ALLOCATOR));
        let create_list: CreateListFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_LIST));
        let create_desc_heap: CreateDescHeapFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_DESCRIPTOR_HEAP));
        let create_heap_mem: CreateHeapMemFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_HEAP));
        let create_res: CreateResFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMITTED_RESOURCE));
        let create_placed: CreatePlacedResFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_PLACED_RESOURCE));
        let create_compute_pso: CreateComputePsoFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMPUTE_PIPELINE_STATE));
        let create_cbv: CreateCbvFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_CONSTANT_BUFFER_VIEW));
        let create_srv: CreateSrvFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_SHADER_RESOURCE_VIEW));
        let create_uav: CreateUavFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_UNORDERED_ACCESS_VIEW));
        let create_rtv: CreateRtvFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_RENDER_TARGET_VIEW));
        let create_sampler: CreateSamplerFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_SAMPLER));
        let create_fence: CreateFenceFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_FENCE));

        // 2. Create Queue, Allocator, List, Fence
        let mut queue_raw: *mut c_void = std::ptr::null_mut();
        let q_desc = D3d12CommandQueueDesc::default();
        assert_eq!(create_queue(dev, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut queue_raw), S_OK);
        let queue = queue_raw.cast::<QueueXObject>();

        let mut alloc_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_raw), S_OK);

        let mut list_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_list(
                dev,
                0,
                0,
                alloc_raw,
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut list_raw,
            ),
            S_OK
        );
        let list = list_raw.cast::<ListXObject>();

        let mut fence_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence_raw), S_OK);
        let fence = fence_raw.cast::<FenceXObject>();

        // 3. Create RTV, CBV/SRV/UAV, and Sampler descriptor heaps
        let mut rtv_heap_raw: *mut c_void = std::ptr::null_mut();
        let mut srv_heap_raw: *mut c_void = std::ptr::null_mut();
        let mut smp_heap_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc { heap_type: 2, num_descriptors: 4, flags: 0, node_mask: 0 },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut rtv_heap_raw,
            ),
            S_OK
        );
        assert_eq!(
            create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc { heap_type: 0, num_descriptors: 8, flags: 1, node_mask: 0 },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut srv_heap_raw,
            ),
            S_OK
        );
        assert_eq!(
            create_desc_heap(
                dev,
                &D3d12DescriptorHeapDesc { heap_type: 1, num_descriptors: 4, flags: 1, node_mask: 0 },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut smp_heap_raw,
            ),
            S_OK
        );
        let rtv_heap = rtv_heap_raw.cast::<HeapXObject>();
        let srv_heap = srv_heap_raw.cast::<HeapXObject>();
        let smp_heap = smp_heap_raw.cast::<HeapXObject>();
        let heap_cpu_start: HeapCpuStartFn = std::mem::transmute(
            (*(*rtv_heap).vtable).slot(heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START),
        );
        let rtv_handle = D3d12CpuDescriptorHandle { ptr: heap_cpu_start(rtv_heap) };
        let srv_base_va = heap_cpu_start(srv_heap);
        let smp_base_va = heap_cpu_start(smp_heap);

        // 4. CreateCommittedResource (src, dst, compute_out, 32x32 RGBA8 RT) + CreateHeap/PlacedResource
        //    ZERO manual `host.bind_d3d12_*()` calls!
        let heap_props = D3d12HeapProperties { heap_type: 1, ..D3d12HeapProperties::default() };
        let buf_desc = D3d12ResourceDesc {
            dimension: 1,
            alignment: 0,
            width: 512,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1,
            flags: 4, // ALLOW_UNORDERED_ACCESS
        };
        let mut src_raw: *mut c_void = std::ptr::null_mut();
        let mut dst_raw: *mut c_void = std::ptr::null_mut();
        let mut cs_out_raw: *mut c_void = std::ptr::null_mut();
        for out in [&mut src_raw, &mut dst_raw, &mut cs_out_raw] {
            assert_eq!(
                create_res(dev, &heap_props, 0, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, out),
                S_OK
            );
        }
        let src_res = src_raw.cast::<ResourceXObject>();
        let dst_res = dst_raw.cast::<ResourceXObject>();
        let cs_out_res = cs_out_raw.cast::<ResourceXObject>();

        // Also test CreateHeap + CreatePlacedResource live sub-allocation.
        let mut mem_heap_raw: *mut c_void = std::ptr::null_mut();
        let mem_heap_desc = D3d12HeapDesc {
            size_in_bytes: 256 * 1024,
            properties: heap_props,
            alignment: 64 * 1024,
            flags: 0,
        };
        assert_eq!(create_heap_mem(dev, &mem_heap_desc, &IID_ID3D12_HEAP, &mut mem_heap_raw), S_OK);
        let mut placed_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_placed(dev, mem_heap_raw, 0, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut placed_raw),
            S_OK
        );

        let tex_desc = D3d12ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width: 32,
            height: 32,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 0,
            flags: 1, // ALLOW_RENDER_TARGET
        };
        let mut rt_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(dev, &heap_props, 0, &tex_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut rt_raw),
            S_OK
        );
        let rt_res = rt_raw.cast::<ResourceXObject>();

        // Write source bytes strictly through guest COM `ID3D12Resource::Map` / `Unmap`!
        let res_vt = (*src_res).vtable;
        let res_map: ResMapFn = std::mem::transmute(res_vt.slot(resource_slots::MAP));
        let res_unmap: ResUnmapFn = std::mem::transmute(res_vt.slot(resource_slots::UNMAP));
        let res_gpu_va: ResGpuVaFn =
            std::mem::transmute(res_vt.slot(resource_slots::GET_GPU_VIRTUAL_ADDRESS));

        let expected_copy: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
        let mut mapped_src: *mut c_void = std::ptr::null_mut();
        assert_eq!(res_map(src_res, 0, std::ptr::null(), &mut mapped_src), S_OK);
        assert!(!mapped_src.is_null());
        std::ptr::copy_nonoverlapping(expected_copy.as_ptr(), mapped_src.cast::<u8>(), expected_copy.len());
        res_unmap(src_res, 0, std::ptr::null());

        // 5. Create CBV, SRV (texture T#), UAV (buffer V#), Sampler (S#), and RTV
        let cbv_desc = D3d12ConstantBufferViewDesc {
            buffer_location: res_gpu_va(src_res),
            size_in_bytes: 256,
            _pad: 0,
        };
        create_cbv(dev, (&cbv_desc as *const D3d12ConstantBufferViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: srv_base_va });
        let srv_desc = D3d12ShaderResourceViewDesc {
            format: 28,
            view_dimension: 4, // TEXTURE2D
            shader_4_component_mapping: 0x1688,
            param0: 0,
            param1: 1,
            ..D3d12ShaderResourceViewDesc::default()
        };
        let tsharp_va = srv_base_va + 32;
        create_srv(dev, rt_res, (&srv_desc as *const D3d12ShaderResourceViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: tsharp_va });
        let uav_desc = D3d12UnorderedAccessViewDesc {
            format: 0,
            view_dimension: 1, // BUFFER
            param0: 0,
            param1: 0,
            param2: 32,
            param3: 4,
            ..D3d12UnorderedAccessViewDesc::default()
        };
        create_uav(dev, cs_out_res, std::ptr::null_mut(), (&uav_desc as *const D3d12UnorderedAccessViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: srv_base_va + 64 });
        let smp_desc = D3d12SamplerDesc::default();
        create_sampler(dev, (&smp_desc as *const D3d12SamplerDesc).cast(), D3d12CpuDescriptorHandle { ptr: smp_base_va });
        create_rtv(dev, rt_res, std::ptr::null(), rtv_handle);

        // Verify real hardware T# was written to guest heap AND stamped with Bindless Set 0 slot!
        let mut tsharp_words = [0u32; 8];
        std::ptr::copy_nonoverlapping(tsharp_va as *const u32, tsharp_words.as_mut_ptr(), 8);
        let decoded_t = DecodedTsharp::decode(&tsharp_words).expect("valid GFX10 T# written to heap");
        assert_eq!(decoded_t.width, 32);
        assert_eq!(decoded_t.height, 32);
        assert!(has_tsharp_index(&tsharp_words), "T# dword6 must carry bindless Set 0 index tag");
        assert!(tsharp_index_of(&tsharp_words) >= 1, "bindless slot index must be >= 1");
        assert!(host.descriptor_manager().updates_written() >= 4);

        // 6. CreateComputePipelineState with raw RDNA2 machine code -> compiled live via PipelineCreationHook!
        let rdna_cs = synthetic_rdna2_store_lanes_kernel();
        let cs_desc = D3d12ComputePipelineStateDescHead {
            p_root_signature: std::ptr::null_mut(),
            cs: D3d12ShaderBytecode {
                p_shader_bytecode: rdna_cs.as_ptr(),
                byte_length: rdna_cs.len(),
            },
        };
        let mut pso_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_compute_pso(dev, &cs_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso_raw), S_OK);
        let pso = pso_raw.cast::<PsoXObject>();

        // 7. Record ClearRenderTargetView + CopyBufferRegion + Compute Dispatch + Close via COM!
        let list_vt = (*list).vtable;
        let list_clear_rtv: ListClearRtvFn =
            std::mem::transmute(list_vt.slot(list_slots::CLEAR_RENDER_TARGET_VIEW));
        let list_copy_buf: ListCopyBufFn =
            std::mem::transmute(list_vt.slot(list_slots::COPY_BUFFER_REGION));
        let list_set_pso: ListSetPsoFn =
            std::mem::transmute(list_vt.slot(list_slots::SET_PIPELINE_STATE));
        let list_set_cs_consts: ListSetComputeConstsFn =
            std::mem::transmute(list_vt.slot(list_slots::SET_COMPUTE_ROOT_32BIT_CONSTANTS));
        let list_dispatch: ListDispatchFn =
            std::mem::transmute(list_vt.slot(list_slots::DISPATCH));
        let list_close: ListCloseFn = std::mem::transmute(list_vt.slot(list_slots::CLOSE));

        let clear_color = [0.1f32, 1.0, 0.5, 1.0];
        list_clear_rtv(list, rtv_handle, &clear_color, 0, std::ptr::null());
        list_copy_buf(list, dst_res, 32, src_res, 0, expected_copy.len() as u64);

        let cs_out_bda = res_gpu_va(cs_out_res);
        assert_ne!(cs_out_bda, 0);
        let root_dwords = [cs_out_bda as u32, (cs_out_bda >> 32) as u32];
        list_set_pso(list, pso);
        list_set_cs_consts(list, 0, 2, root_dwords.as_ptr(), 0);
        list_dispatch(list, 1, 1, 1);
        assert_eq!(list_close(list), S_OK);

        // 8. Pure COM QueueX::ExecuteCommandLists -> LiveVulkanSubmitter -> vk-replay -> vk-scheduler!
        let q_vt = (*queue).vtable;
        let queue_exec: QueueExecFn =
            std::mem::transmute(q_vt.slot(queue_slots::EXECUTE_COMMAND_LISTS));
        let queue_signal: QueueSignalFn =
            std::mem::transmute(q_vt.slot(queue_slots::OLDER_SIGNAL + 2));
        let queue_present_x: QueuePresentXFn =
            std::mem::transmute(q_vt.slot(queue_slots::OLDER_PRESENT_X + 2));

        let lists_arr = [list];
        queue_exec(queue, 1, lists_arr.as_ptr());

        // 9. Pure COM QueueX::PresentX -> GPU timeline-chained PresentBridge -> PresentWorker!
        let plane_resources = [rt_raw];
        let plane = D3d12XboxPresentPlaneParameters {
            token: 1,
            resource_count: 1,
            pp_resources: plane_resources.as_ptr(),
            ..D3d12XboxPresentPlaneParameters::default()
        };
        let present_params = D3d12XboxPresentParameters {
            immediate_threshold_percent: 100.0,
            ..D3d12XboxPresentParameters::default()
        };
        assert_eq!(queue_present_x(queue, 1, &plane, &present_params), S_OK);
        assert_eq!(queue_signal(queue, fence, 1), S_OK);

        let f_vt = (*fence).vtable;
        let fence_completed: FenceCompletedFn =
            std::mem::transmute(f_vt.slot(fence_slots::GET_COMPLETED_VALUE));
        let fence_set_event: FenceSetEventFn =
            std::mem::transmute(f_vt.slot(fence_slots::SET_EVENT_ON_COMPLETION));
        assert_eq!(fence_set_event(fence, 1, std::ptr::null_mut()), S_OK);
        assert_eq!(fence_completed(fence), 1);

        // 10. Verify REAL GPU rendered pixels, GPU buffer copy, AND GPU compute shader output!
        assert_eq!(host.submitter().total_replayed_segments(), 1);
        assert_eq!(host.composed_present_count(), 1);
        let pstats = host.flush_present().expect("flush PresentWorker");
        assert!(pstats.frames_processed >= 1);

        let frame = host
            .headless_host()
            .expect("headless host")
            .last_captured_frame()
            .expect("captured GPU frame");
        assert_eq!(frame.extent, SurfaceExtent::new(32, 32));
        assert_eq!(frame.pixels.len(), 32 * 32 * 4);
        for px in frame.pixels.as_chunks::<4>().0 {
            assert!(px[0] >= 20 && px[0] <= 32, "expected R~25, got {:?}", px);
            assert!(px[1] >= 250, "expected G>=250, got {:?}", px);
            assert!(px[2] >= 120 && px[2] <= 136, "expected B~128, got {:?}", px);
            assert!(px[3] >= 250, "expected A>=250, got {:?}", px);
        }

        // Verify CopyBufferRegion via guest COM `Map()` readback!
        let mut mapped_dst: *mut c_void = std::ptr::null_mut();
        assert_eq!(res_map(dst_res, 0, std::ptr::null(), &mut mapped_dst), S_OK);
        let dst_slice = std::slice::from_raw_parts(mapped_dst.cast::<u8>().add(32), expected_copy.len());
        assert_eq!(dst_slice, expected_copy.as_slice(), "GPU CopyBufferRegion output mismatch");
        res_unmap(dst_res, 0, std::ptr::null());

        // Verify online-compiled RDNA2 compute shader output (lanes 0..32) via guest COM `Map()`!
        let mut mapped_cs: *mut c_void = std::ptr::null_mut();
        assert_eq!(res_map(cs_out_res, 0, std::ptr::null(), &mut mapped_cs), S_OK);
        let lane_words = std::slice::from_raw_parts(mapped_cs.cast::<u32>(), 32);
        for (lane, &val) in lane_words.iter().enumerate() {
            assert_eq!(val, lane as u32, "compute lane {lane} mismatch (got {val})");
        }
        res_unmap(cs_out_res, 0, std::ptr::null());

        // Release all COM objects cleanly.
        let release_com = |p: *mut c_void| {
            let vt = *(p as *const *const usize);
            let rel: ReleaseFn = std::mem::transmute(*vt.add(2));
            let _ = rel(p);
        };
        for obj in [
            pso_raw, rt_raw, placed_raw, mem_heap_raw, cs_out_raw, dst_raw, src_raw, smp_heap_raw,
            srv_heap_raw, rtv_heap_raw, fence_raw, list_raw, alloc_raw, queue_raw, dev_raw,
        ] {
            release_com(obj);
        }
    }

    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    assert_zero_vvl_errors(host.instance(), "wave6b_pure_guest_com_zero_manual_binding");
}

#[test]
fn wave6b_suballocator_prevents_vk_allocate_memory_explosion() {
    let Some(host) = try_boot_test_host(RuntimeConfig {
        app_name: "wave6b-suballoc-h5".to_owned(),
        surface_extent: SurfaceExtent::new(32, 32),
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    let dev = host.device_x_raw();
    // SAFETY: Valid COM vtable calls on `host.device_x_raw()` with matched releases.
    unsafe {
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        type CreateResFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;

        let create_res: CreateResFn =
            std::mem::transmute((*(*dev).vtable).slot(device_slots::CREATE_COMMITTED_RESOURCE));
        let heap_props = D3d12HeapProperties { heap_type: 1, ..D3d12HeapProperties::default() };
        let buf_desc = D3d12ResourceDesc {
            dimension: 1,
            width: 4096,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1,
            ..D3d12ResourceDesc::default()
        };
        let tex_desc = D3d12ResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            flags: 1,
            ..D3d12ResourceDesc::default()
        };

        let mut handles: Vec<*mut c_void> = Vec::with_capacity(80);
        for _ in 0..64 {
            let mut p: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                create_res(dev, &heap_props, 0, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut p),
                S_OK
            );
            handles.push(p);
        }
        for _ in 0..16 {
            let mut p: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                create_res(dev, &heap_props, 0, &tex_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut p),
                S_OK
            );
            handles.push(p);
        }

        let stats = host.submitter().suballoc_stats();
        assert!(
            stats.live_allocations >= 80,
            "expected >= 80 live sub-allocations, got {}",
            stats.live_allocations
        );
        assert!(
            stats.total_vk_allocations <= 4,
            "H5 regression: 80 live buffers/textures triggered {} vkAllocateMemory calls (expected <= 4 blocks)",
            stats.total_vk_allocations
        );

        for p in handles {
            let vt = *(p as *const *const usize);
            let rel: ReleaseFn = std::mem::transmute(*vt.add(2));
            let _ = rel(p);
        }
    }

    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    let _ = host.submitter().reclaim_retired();
    assert_zero_vvl_errors(host.instance(), "wave6b_suballocator_h5");
}

#[test]
fn wave6b_multi_segment_wait_value_non_blocking_no_self_deadlock() {
    let Some(host) = try_boot_test_host(RuntimeConfig {
        app_name: "wave6b-wait-value-nonblock".to_owned(),
        surface_extent: SurfaceExtent::new(16, 16),
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    let dev = host.device_x_raw();

    // SAFETY: Valid COM vtable calls on `host.device_x_raw()` with matched releases.
    unsafe {
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        type CreateQueueFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12CommandQueueDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateAllocFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u32,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateListFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u32,
            u32,
            *mut c_void,
            *mut c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type CreateResFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type ResGpuVaFn = unsafe extern "win64" fn(*mut ResourceXObject) -> u64;
        type ListWaitValue32Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u32, u64);
        type ListWriteValue32Fn = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u32);
        type ListCloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
        type QueueExecFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);

        let dev_vt = (*dev).vtable;
        let create_queue: CreateQueueFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_QUEUE));
        let create_alloc: CreateAllocFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_ALLOCATOR));
        let create_list: CreateListFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_LIST));
        let create_res: CreateResFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMITTED_RESOURCE));

        let mut queue_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_queue(dev, &D3d12CommandQueueDesc::default(), &IID_ID3D12_COMMAND_QUEUE, &mut queue_raw),
            S_OK
        );
        let queue = queue_raw.cast::<QueueXObject>();

        // Secondary compute queue (type = 2) that releases all 5 `WaitValue32` gates via GPU relay.
        let mut comp_q_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_queue(
                dev,
                &D3d12CommandQueueDesc { queue_type: 2, ..D3d12CommandQueueDesc::default() },
                &IID_ID3D12_COMMAND_QUEUE,
                &mut comp_q_raw,
            ),
            S_OK
        );
        let comp_q = comp_q_raw.cast::<QueueXObject>();

        let mut alloc_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_raw), S_OK);
        let mut comp_alloc_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_alloc(dev, 2, &IID_ID3D12_COMMAND_ALLOCATOR, &mut comp_alloc_raw), S_OK);

        let mut list_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_list(
                dev,
                0,
                0,
                alloc_raw,
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut list_raw,
            ),
            S_OK
        );
        let list = list_raw.cast::<ListXObject>();

        let mut sig_list_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_list(
                dev,
                0,
                2,
                comp_alloc_raw,
                std::ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut sig_list_raw,
            ),
            S_OK
        );
        let sig_list = sig_list_raw.cast::<ListXObject>();

        // Allocate real GPU-backed buffers for `scratch_va` and `gate_va` so all 6 Direct segments
        // and the AsyncCompute GPU relay execute end-to-end on Vulkan BDA memory!
        let heap_props = D3d12HeapProperties { heap_type: 1, ..D3d12HeapProperties::default() };
        let buf_desc = D3d12ResourceDesc {
            dimension: 1,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1,
            ..D3d12ResourceDesc::default()
        };
        let mut scratch_raw: *mut c_void = std::ptr::null_mut();
        let mut gate_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(dev, &heap_props, 0, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut scratch_raw),
            S_OK
        );
        assert_eq!(
            create_res(dev, &heap_props, 0, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut gate_raw),
            S_OK
        );
        let scratch_res = scratch_raw.cast::<ResourceXObject>();
        let gate_res = gate_raw.cast::<ResourceXObject>();
        let res_gpu_va: ResGpuVaFn =
            std::mem::transmute((*(*scratch_res).vtable).slot(resource_slots::GET_GPU_VIRTUAL_ADDRESS));
        let scratch_va = res_gpu_va(scratch_res);
        let gate_va = res_gpu_va(gate_res);

        // Record 5 WaitValue32 gates (`>= 1`, comparison=7) interleaved with WriteValue32 ops so
        // the list splits into 6 real non-empty segments held behind unmet gates!
        let list_vt = (*list).vtable;
        let list_wait32: ListWaitValue32Fn =
            std::mem::transmute(list_vt.slot(list_slots::OLDER_WAIT_VALUE_32 + 2));
        let list_write32: ListWriteValue32Fn =
            std::mem::transmute(list_vt.slot(list_slots::OLDER_WRITE_VALUE_32 + 2));
        let list_close: ListCloseFn = std::mem::transmute(list_vt.slot(list_slots::CLOSE));
        list_write32(list, scratch_va, 1, 0);
        for i in 0..5u64 {
            list_wait32(list, gate_va + i * 4, 7, 1, 0);
            list_write32(list, scratch_va, (i as u32) + 2, 0);
        }
        assert_eq!(list_close(list), S_OK);
        assert_eq!(
            (*list).inner.closed_snapshot().expect("closed list").segments().len(),
            6,
            "5 WaitValue32 gates must split the command list into 6 segments"
        );

        // Record AsyncCompute producer writing all 5 gate values to `1`.
        for i in 0..5u64 {
            list_write32(sig_list, gate_va + i * 4, 1, 0);
        }
        assert_eq!(list_close(sig_list), S_OK);

        // ExecuteCommandLists MUST return immediately (non-blocking) without waiting on any gate!
        let queue_exec: QueueExecFn =
            std::mem::transmute((*(*queue).vtable).slot(queue_slots::EXECUTE_COMMAND_LISTS));
        let t0 = Instant::now();
        let lists_arr = [list];
        queue_exec(queue, 1, lists_arr.as_ptr());
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_secs(1),
            "ExecuteCommandLists blocked on held multi-segment WaitValue gates ({elapsed:?})"
        );

        // Now submit the AsyncCompute producer from the SAME thread — releases all 5 held gates!
        let sig_arr = [sig_list];
        queue_exec(comp_q, 1, sig_arr.as_ptr());

        // Wait until all 7 segments (6 Direct + 1 AsyncCompute) have been dispatched & retired.
        let deadline = Instant::now() + Duration::from_secs(5);
        while host.scheduler_handle().stats().expect("stats").total_work_submits < 7
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(host.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
        let bytes = host
            .submitter()
            .read_buffer_bytes((*scratch_res).inner.id, 0, 4)
            .expect("readback scratch_res");
        assert_eq!(
            u32::from_le_bytes(bytes.try_into().unwrap()),
            6,
            "all 6 Direct segments must execute on GPU in order after AsyncCompute WaitValue32 relay"
        );

        for p in [gate_raw, scratch_raw, sig_list_raw, list_raw, comp_alloc_raw, alloc_raw, comp_q_raw, queue_raw] {
            let vt = *(p as *const *const usize);
            let rel: ReleaseFn = std::mem::transmute(*vt.add(2));
            let _ = rel(p);
        }
    }

    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    assert_eq!(host.submitter().total_replayed_segments(), 7);
    assert_zero_vvl_errors(host.instance(), "wave6b_wait_value_non_blocking");
}

#[test]
fn wave6b_round2_regressions_flat_index_descriptors_slot_reuse_subobjects_and_suballoc() {
    // MF1: Flat build `index.json` (without `manifest_version`) must NOT abort `VulkanRuntimeHost`
    // boot — falls back gracefully to `OnlineRustSpirvProvider`.
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let flat_dir = std::env::temp_dir().join(format!(
        "leonida_w6b_flat_index_{}_{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&flat_dir).expect("create temp flat shader dir");
    std::fs::write(
        flat_dir.join("index.json"),
        r#"{"cs_dummy": {"file": "cs_dummy.spv", "stage": "cs", "compiler": "rust"}}"#,
    )
    .expect("write flat index.json");

    let host_opt = try_boot_test_host(RuntimeConfig {
        app_name: "wave6b-round2-regressions".to_owned(),
        surface_extent: SurfaceExtent::new(32, 32),
        offline_spirv_dir: Some(flat_dir.clone()),
        ..RuntimeConfig::default()
    });
    let _ = std::fs::remove_dir_all(&flat_dir);
    let Some(host) = host_opt else {
        return;
    };
    assert!(
        host.offline_shader_provider().is_none(),
        "flat index.json must fall back cleanly to online shader provider"
    );

    // SF4: Alignment overflow (`u64::MAX`) returns `Err` instead of panicking in `VulkanSubAllocator`.
    assert!(
        host.submitter()
            .suballocator()
            .allocate(64, u64::MAX, 0, false, false, false)
            .is_err(),
        "alignment overflow must return Err rather than panicking"
    );

    let dev = host.device_x_raw();
    // SAFETY: Valid COM vtable calls on `host.device_x_raw()` with matched releases.
    unsafe {
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
        type CreateHeapFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12DescriptorHeapDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type HeapCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
        type CreateResFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12HeapProperties,
            u32,
            *const D3d12ResourceDesc,
            u32,
            *const c_void,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;
        type ResMapFn = unsafe extern "win64" fn(
            *mut ResourceXObject,
            u32,
            *const D3d12Range,
            *mut *mut c_void,
        ) -> HResult;
        type ResUnmapFn = unsafe extern "win64" fn(*mut ResourceXObject, u32, *const D3d12Range);
        type CreateSrvFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut ResourceXObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type CreateUavFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut ResourceXObject,
            *mut ResourceXObject,
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type CopySimpleFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            u32,
            D3d12CpuDescriptorHandle,
            D3d12CpuDescriptorHandle,
            u32,
        );
        type CreatePsoStreamFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12PipelineStateStreamDesc,
            *const Guid,
            *mut *mut c_void,
        ) -> HResult;

        let dev_vt = (*dev).vtable;
        let create_heap: CreateHeapFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_DESCRIPTOR_HEAP));
        let create_res: CreateResFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMITTED_RESOURCE));
        let create_srv: CreateSrvFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_SHADER_RESOURCE_VIEW));
        let create_uav: CreateUavFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_UNORDERED_ACCESS_VIEW));
        let copy_simple: CopySimpleFn =
            std::mem::transmute(dev_vt.slot(device_slots::COPY_DESCRIPTORS_SIMPLE));
        let create_pso_stream: CreatePsoStreamFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_PIPELINE_STATE_STREAM));

        // MF4: `Map()` writes directly into live GPU memory, and `bind_d3d12_buffer` MUST NOT
        // overwrite it with zeros.
        let heap_props = D3d12HeapProperties { heap_type: 1, ..D3d12HeapProperties::default() };
        let buf_desc = D3d12ResourceDesc {
            dimension: 1,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1,
            ..D3d12ResourceDesc::default()
        };
        let mut buf_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(dev, &heap_props, 0, &buf_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut buf_raw),
            S_OK
        );
        let buf_res = buf_raw.cast::<ResourceXObject>();
        let res_map: ResMapFn = std::mem::transmute((*(*buf_res).vtable).slot(resource_slots::MAP));
        let res_unmap: ResUnmapFn = std::mem::transmute((*(*buf_res).vtable).slot(resource_slots::UNMAP));
        let mut mapped: *mut c_void = std::ptr::null_mut();
        assert_eq!(res_map(buf_res, 0, std::ptr::null(), &mut mapped), S_OK);
        let sentinel = [0xDEu8, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE];
        std::ptr::copy_nonoverlapping(sentinel.as_ptr(), mapped.cast::<u8>(), sentinel.len());
        res_unmap(buf_res, 0, std::ptr::null());
        host.bind_d3d12_buffer(&*buf_res).expect("bind_d3d12_buffer");
        let readback = host
            .submitter()
            .read_buffer_bytes((*buf_res).inner.id, 0, sentinel.len())
            .expect("read_buffer_bytes");
        assert_eq!(
            readback.as_slice(),
            &sentinel,
            "MF4 regression: bind_d3d12_buffer overwrote live Map() contents"
        );

        // SF1: `mip_levels == 0` on 64x64 2D texture allocates full mip chain (7 mips).
        let mip0_desc = D3d12ResourceDesc {
            dimension: 3,
            width: 64,
            height: 64,
            depth_or_array_size: 12,
            mip_levels: 0,
            format: 28,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            flags: 4, // ALLOW_UNORDERED_ACCESS
            ..D3d12ResourceDesc::default()
        };
        let mut tex_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(dev, &heap_props, 0, &mip0_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut tex_raw),
            S_OK
        );
        let tex_res = tex_raw.cast::<ResourceXObject>();
        let tex_binding = host
            .submitter()
            .lookup_image_binding((*tex_res).inner.id)
            .expect("live image binding");
        assert_eq!(tex_binding.mip_levels, 7, "mip_levels=0 on 64x64 must allocate 7 mips");

        // SF3 + MF5 + MF6: CPU-only staging heap (`flags=0`) does NOT touch Set 0;
        // `CopyDescriptorsSimple` into `SHADER_VISIBLE` heap (`flags=1`) propagates & stamps `dw6`;
        // `TextureCube` (`param2 = f32::to_bits`), `TextureCubeArray`, and `Texture2D` UAV
        // (`param1 = PlaneSlice`) pack exact slice ranges; and destroying `tex_res` frees Set 0 slot!
        let mut cpu_heap_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_heap(
                dev,
                &D3d12DescriptorHeapDesc { heap_type: 0, num_descriptors: 8, flags: 0, node_mask: 0 },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut cpu_heap_raw,
            ),
            S_OK
        );
        let mut gpu_heap_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_heap(
                dev,
                &D3d12DescriptorHeapDesc { heap_type: 0, num_descriptors: 8, flags: 1, node_mask: 0 },
                &IID_ID3D12_DESCRIPTOR_HEAP,
                &mut gpu_heap_raw,
            ),
            S_OK
        );
        let cpu_heap = cpu_heap_raw.cast::<HeapXObject>();
        let gpu_heap = gpu_heap_raw.cast::<HeapXObject>();
        let cpu_start: HeapCpuStartFn = std::mem::transmute(
            (*(*cpu_heap).vtable).slot(heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START),
        );
        let cpu_va = cpu_start(cpu_heap);
        let gpu_va = cpu_start(gpu_heap);

        let before_updates = host.descriptor_manager().updates_written();
        let cube_srv = D3d12ShaderResourceViewDesc {
            format: 28,
            view_dimension: 9, // TEXTURECUBE
            shader_4_component_mapping: 0x1688,
            param0: 0,
            param1: 1,
            param2: 1.5f32.to_bits(), // ResourceMinLODClamp (NOT first_layer!)
            ..D3d12ShaderResourceViewDesc::default()
        };
        create_srv(dev, tex_res, (&cube_srv as *const D3d12ShaderResourceViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: cpu_va });
        let cube_arr_srv = D3d12ShaderResourceViewDesc {
            format: 28,
            view_dimension: 10, // TEXTURECUBEARRAY
            shader_4_component_mapping: 0x1688,
            param0: 0,
            param1: 1,
            param2: 6, // First2DArrayFace = 6
            param3: 2, // NumCubes = 2 -> 12 slices (6..=17)
            ..D3d12ShaderResourceViewDesc::default()
        };
        create_srv(dev, tex_res, (&cube_arr_srv as *const D3d12ShaderResourceViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: cpu_va + 32 });
        let tex2d_uav = D3d12UnorderedAccessViewDesc {
            format: 28,
            view_dimension: 4, // TEXTURE2D
            param0: 0,
            param1: 1, // PlaneSlice = 1 (NOT first_layer!)
            ..D3d12UnorderedAccessViewDesc::default()
        };
        create_uav(dev, tex_res, std::ptr::null_mut(), (&tex2d_uav as *const D3d12UnorderedAccessViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: cpu_va + 64 });
        assert_eq!(
            host.descriptor_manager().updates_written(),
            before_updates,
            "CPU-only staging heap must NOT pollute Bindless Set 0"
        );

        let cube_words = *(cpu_va as *const [u32; 8]);
        let cube_dec = DecodedTsharp::decode(&cube_words).expect("decode cube T#");
        assert_eq!((cube_dec.first_layer, cube_dec.layer_count), (0, 6), "TextureCube must be 6 faces starting at 0");
        let cubearr_words = *((cpu_va + 32) as *const [u32; 8]);
        let cubearr_dec = DecodedTsharp::decode(&cubearr_words).expect("decode cube array T#");
        assert_eq!((cubearr_dec.first_layer, cubearr_dec.layer_count), (6, 12), "TextureCubeArray must be 12 faces starting at 6");
        let uav_words = *((cpu_va + 64) as *const [u32; 8]);
        let uav_dec = DecodedTsharp::decode(&uav_words).expect("decode tex2d UAV T#");
        assert_eq!((uav_dec.first_layer, uav_dec.layer_count), (0, 1), "Texture2D UAV PlaneSlice must not shift array slice");

        // Propagate via `CopyDescriptorsSimple` from CPU-only -> `SHADER_VISIBLE` heap!
        copy_simple(
            dev,
            1,
            D3d12CpuDescriptorHandle { ptr: gpu_va },
            D3d12CpuDescriptorHandle { ptr: cpu_va },
            0,
        );
        assert!(
            host.descriptor_manager().updates_written() > before_updates,
            "CopyDescriptorsSimple into SHADER_VISIBLE heap must propagate to Set 0"
        );
        let gpu_words = *(gpu_va as *const [u32; 8]);
        assert!(has_tsharp_index(&gpu_words), "CopyDescriptorsSimple must stamp dw6 bindless index");
        let first_slot = tsharp_index_of(&gpu_words);

        // MF6 + MF3: Destroy `tex_res` -> `ReplayResourceTable` purged immediately AND bindless
        // view slot recycled cleanly upon next texture SRV!
        let tex_id = (*tex_res).inner.id;
        let rel_tex: ReleaseFn = std::mem::transmute(*(*(tex_raw as *const *const usize)).add(2));
        let _ = rel_tex(tex_raw);
        assert!(
            host.submitter().lookup_image_binding(tex_id).is_none(),
            "MF3 regression: destroyed resource still present in ReplayResourceTable"
        );
        let _ = host.submitter().reclaim_retired();

        let mut tex2_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(dev, &heap_props, 0, &mip0_desc, 0, std::ptr::null(), &IID_ID3D12_RESOURCE, &mut tex2_raw),
            S_OK
        );
        let tex2_res = tex2_raw.cast::<ResourceXObject>();
        create_srv(dev, tex2_res, (&cube_srv as *const D3d12ShaderResourceViewDesc).cast(), D3d12CpuDescriptorHandle { ptr: gpu_va + 32 });
        let gpu_words2 = *((gpu_va + 32) as *const [u32; 8]);
        assert_eq!(
            tsharp_index_of(&gpu_words2),
            first_slot,
            "MF6 regression: destroyed texture bindless slot was not recycled"
        );

        // SF2: `CreatePipelineState` subobject stream with BLEND (8) + RASTERIZER (10) +
        // DEPTH_STENCIL (11) + RTV_FORMATS (15) BEFORE `CS` (6) must skip them and compile `CS`!
        let cs_rdna = synthetic_rdna2_store_lanes_kernel();
        let mut stream: Vec<u8> = Vec::new();
        let mut push_subobj = |tag: u32, total_bytes: usize| -> usize {
            let start = stream.len();
            stream.resize(start + total_bytes, 0);
            stream[start..start + 4].copy_from_slice(&tag.to_le_bytes());
            start
        };
        push_subobj(8, 336);  // BLEND
        push_subobj(10, 48);  // RASTERIZER
        push_subobj(11, 56);  // DEPTH_STENCIL
        push_subobj(15, 40);  // RENDER_TARGET_FORMATS
        let cs_off = push_subobj(6, 24); // CS
        stream[cs_off + 8..cs_off + 16].copy_from_slice(&(cs_rdna.as_ptr() as usize).to_le_bytes());
        stream[cs_off + 16..cs_off + 24].copy_from_slice(&cs_rdna.len().to_le_bytes());

        let before_psos =
            host.pipeline_hook().compiled_psos() + host.pipeline_hook().enqueued_psos();
        let stream_desc = D3d12PipelineStateStreamDesc {
            size_in_bytes: stream.len(),
            p_pipeline_state_subobject_stream: stream.as_ptr().cast(),
        };
        let mut pso_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_pso_stream(dev, &stream_desc, &IID_ID3D12_PIPELINE_STATE, &mut pso_raw),
            S_OK
        );
        let after_psos =
            host.pipeline_hook().compiled_psos() + host.pipeline_hook().enqueued_psos();
        assert!(
            after_psos > before_psos,
            "SF2 regression: CreatePipelineState failed to skip non-shader subobjects before CS"
        );

        for p in [pso_raw, tex2_raw, gpu_heap_raw, cpu_heap_raw, buf_raw] {
            let vt = *(p as *const *const usize);
            let rel: ReleaseFn = std::mem::transmute(*vt.add(2));
            let _ = rel(p);
        }
    }

    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    assert_zero_vvl_errors(host.instance(), "wave6b_round2_regressions");
}

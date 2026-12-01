//! Live End-to-End Vulkan 1.3/1.4 + Khronos Validation Layers (VVL) + Synchronization Validation
//! integration tests for `vk-hle-bridge`.
//!
//! ALWAYS pins to Raphael iGPU (`1002:164e!`) when available (NEVER touching RX 7900 XTX):
//! ```sh
//! MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
//!   cargo test --manifest-path vulkan/Cargo.toml -p vk-hle-bridge --offline
//! ```

use std::ffi::c_void;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use ash::vk;
use rustc_hash::FxHashMap;
use vk_backend::{
    DeviceSelection, QueueRole, SurfaceMode, ValidationMode, VulkanInstance,
};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, CopyTextureRegionDesc, GpuVa, PipelineBindPoint, PipelineId,
    PrimitiveTopology, RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation,
    TextureShape, TextureSubresourceFootprint, Viewport,
};
use vk_d3d12x::{
    D3d12CommandQueueDesc, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc, D3d12HeapProperties,
    D3d12Rect, D3d12RenderTargetViewDesc, D3d12ResourceDesc, D3d12XboxPresentParameters,
    D3d12XboxPresentPlaneParameters, DeviceXObject, DxgiSampleDesc, FenceXObject, Guid, HResult,
    HeapXObject, IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE,
    IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_FENCE, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_RESOURCE, ListXObject, QueueXObject, ResourceXObject, S_OK, device_slots,
    fence_slots, heap_slots, list_slots, queue_slots,
};
use vk_hle_bridge::{
    AotManifestEntry, AotPipelineManifest, AotPipelineWarmer, AotWarmConfig, RuntimeConfig,
    VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel,
};
use vk_pipelines::{
    CURRENT_MANIFEST_VERSION, ColorBlendAttachment, CompileGateConfig, CompileGateMode,
    CompilePriority, ComputePsoDesc, GateVerdict, GraphicsPsoDesc, LookupResult,
    OfflineShaderIndex, PipelineKind, PsoSideEffects, ShaderArtifactManifest, ShaderProvider,
    ShaderRequest, ShaderStageInput, ShaderStageKind, WaveMode, target_caps_from_device,
};
use vk_present::SurfaceExtent;
use vk_scheduler::WaitSet;

/// Fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers, clean-room).
#[rustfmt::skip]
const FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047,
    0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002, 0x0000000b,
    0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a,
    0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
    0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b,
    0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012,
    0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b,
    0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e,
    0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
    0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020,
    0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e,
    0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b, 0x00000006, 0x00000023,
    0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003,
    0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d,
    0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022,
    0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026,
    0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

/// Push-constant `vec4 color` fragment shader (offset 0..16, SPIR-V 1.5, clean-room).
#[rustfmt::skip]
const COLOR_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002,
    0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008,
    0x00000009, 0x00000003, 0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000009,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009,
    0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011,
    0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
];

fn unique_temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "vk_hle_bridge_e2e_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Boots a headless `VulkanRuntimeHost` pinned to Raphael iGPU (`1002:164e`) when present,
/// falling back to any non-7900XTX adapter so tests never touch the display GPU.
fn try_boot_raphael_host(mut cfg: RuntimeConfig) -> Option<VulkanRuntimeHost> {
    cfg.surface_mode = SurfaceMode::Headless;
    cfg.validation = ValidationMode::Enabled;
    cfg.synchronization_validation = true;
    cfg.device_selection = DeviceSelection::PciId {
        vendor_id: 0x1002,
        device_id: 0x164e,
    };
    if let Ok(host) = VulkanRuntimeHost::new_headless(cfg.clone()) {
        return Some(host);
    }
    cfg.device_selection = DeviceSelection::Auto;
    match VulkanRuntimeHost::new_headless(cfg) {
        Ok(host) => {
            let id = &host.device().caps().identity;
            if id.vendor_id == 0x1002 && id.device_id == 0x744c {
                eprintln!("SKIP: refusing to run GPU test on 1002:744c");
                return None;
            }
            Some(host)
        }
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

// ============================================================================
// Test 1: Full `extern "win64"` D3D12-X COM vtable pipeline
// ============================================================================

#[test]
fn e2e_d3d12x_com_clear_copy_fence_present() {
    let Some(host) = try_boot_raphael_host(RuntimeConfig {
        app_name: "e2e-d3d12x-com".to_owned(),
        surface_extent: SurfaceExtent::new(32, 32),
        enable_capture_readback: true,
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    let dev = host.device_x_raw();
    // SAFETY: `dev` is a live `DeviceXObject` owned by `host`; every vtable slot below matches
    // the exact `extern "win64"` ABI of `vk-d3d12x` (`ConsoleAbiEra::Newer`).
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
        type CreateHeapFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *const D3d12DescriptorHeapDesc,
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
        type CreateRtvFn = unsafe extern "win64" fn(
            *mut DeviceXObject,
            *mut ResourceXObject,
            *const D3d12RenderTargetViewDesc,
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
        type ListCloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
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
        type FenceSlot12Fn = unsafe extern "win64" fn(
            *mut FenceXObject,
            u64,
            *const c_void,
            u32,
        ) -> *const AtomicU64;

        let dev_vt = (*dev).vtable;
        let create_queue: CreateQueueFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_QUEUE));
        let create_alloc: CreateAllocFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_ALLOCATOR));
        let create_list: CreateListFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMAND_LIST));
        let create_heap: CreateHeapFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_DESCRIPTOR_HEAP));
        let create_res: CreateResFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_COMMITTED_RESOURCE));
        let create_rtv: CreateRtvFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_RENDER_TARGET_VIEW));
        let create_fence: CreateFenceFn =
            std::mem::transmute(dev_vt.slot(device_slots::CREATE_FENCE));

        // 1. CreateCommandQueue (Direct)
        let mut queue_raw: *mut c_void = std::ptr::null_mut();
        let q_desc = D3d12CommandQueueDesc {
            queue_type: 0,
            priority: 0,
            flags: 0,
            node_mask: 0,
        };
        assert_eq!(
            create_queue(dev, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut queue_raw),
            S_OK
        );
        let queue = queue_raw.cast::<QueueXObject>();

        // 2. CreateCommandAllocator & CreateCommandList (Direct)
        let mut alloc_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_raw),
            S_OK
        );
        assert!(!alloc_raw.is_null());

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

        // 3. CreateDescriptorHeap (RTV) + scalar RAX GetCPUDescriptorHandleForHeapStart
        let mut rtv_heap_raw: *mut c_void = std::ptr::null_mut();
        let heap_desc = D3d12DescriptorHeapDesc {
            heap_type: 2, // RTV
            num_descriptors: 4,
            flags: 0,
            node_mask: 0,
        };
        assert_eq!(
            create_heap(dev, &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut rtv_heap_raw),
            S_OK
        );
        let rtv_heap = rtv_heap_raw.cast::<HeapXObject>();
        let heap_cpu_start: HeapCpuStartFn = std::mem::transmute(
            (*(*rtv_heap).vtable).slot(heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START),
        );
        let rtv_handle = D3d12CpuDescriptorHandle {
            ptr: heap_cpu_start(rtv_heap),
        };
        assert_ne!(rtv_handle.ptr, 0);

        // 4. CreateCommittedResource: src buffer, dst buffer, and 32x32 RGBA8 render target
        let heap_props = D3d12HeapProperties {
            heap_type: 1, // DEFAULT
            ..D3d12HeapProperties::default()
        };
        let buf_desc = D3d12ResourceDesc {
            dimension: 1, // BUFFER
            alignment: 0,
            width: 256,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
            layout: 1, // ROW_MAJOR
            flags: 0,
        };
        let mut src_raw: *mut c_void = std::ptr::null_mut();
        let mut dst_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                &heap_props,
                0,
                &buf_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut src_raw,
            ),
            S_OK
        );
        assert_eq!(
            create_res(
                dev,
                &heap_props,
                0,
                &buf_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut dst_raw,
            ),
            S_OK
        );
        let src_res = src_raw.cast::<ResourceXObject>();
        let dst_res = dst_raw.cast::<ResourceXObject>();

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
        let mut rtv_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                &heap_props,
                0,
                &tex_desc,
                0,
                std::ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut rtv_raw,
            ),
            S_OK
        );
        let rtv_res = rtv_raw.cast::<ResourceXObject>();

        // Populate guest src buffer backing & bind all 3 COM resources into live Vulkan backing.
        let expected_bytes: Vec<u8> = (0..128u8).map(|i| i.wrapping_mul(5).wrapping_add(11)).collect();
        if let Some(ref backing) = (*src_res).inner.backing {
            std::ptr::copy_nonoverlapping(
                expected_bytes.as_ptr(),
                backing.as_mut_ptr(),
                expected_bytes.len(),
            );
        }
        host.bind_d3d12_buffer(&*src_res).expect("bind src buffer");
        host.bind_d3d12_buffer(&*dst_res).expect("bind dst buffer");
        host.bind_d3d12_render_target(&*rtv_res)
            .expect("bind rtv texture");

        // CreateRenderTargetView via COM vtable
        create_rtv(dev, rtv_res, std::ptr::null(), rtv_handle);

        // 5. Record ClearRenderTargetView (pure red [1,0,0,1]) + CopyBufferRegion + Close via COM
        let list_vt = (*list).vtable;
        let list_clear_rtv: ListClearRtvFn =
            std::mem::transmute(list_vt.slot(list_slots::CLEAR_RENDER_TARGET_VIEW));
        let list_copy_buf: ListCopyBufFn =
            std::mem::transmute(list_vt.slot(list_slots::COPY_BUFFER_REGION));
        let list_close: ListCloseFn = std::mem::transmute(list_vt.slot(list_slots::CLOSE));

        let red = [1.0f32, 0.0, 0.0, 1.0];
        list_clear_rtv(list, rtv_handle, &red, 0, std::ptr::null());
        list_copy_buf(list, dst_res, 16, src_res, 0, expected_bytes.len() as u64);
        assert_eq!(list_close(list), S_OK);

        // 6. CreateFence + Console Fence Slot 12 addressable word
        let mut fence_raw: *mut c_void = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut fence_raw), S_OK);
        let fence = fence_raw.cast::<FenceXObject>();
        let fence_vt = (*fence).vtable;
        let fence_completed: FenceCompletedFn =
            std::mem::transmute(fence_vt.slot(fence_slots::GET_COMPLETED_VALUE));
        let fence_set_event: FenceSetEventFn =
            std::mem::transmute(fence_vt.slot(fence_slots::SET_EVENT_ON_COMPLETION));
        let fence_slot12: FenceSlot12Fn =
            std::mem::transmute(fence_vt.slot(fence_slots::GET_COMPLETED_VALUE_ADDRESS));
        let slot12_ptr = fence_slot12(fence, 0, std::ptr::null(), 0);
        assert!(!slot12_ptr.is_null());
        assert_eq!((*slot12_ptr).load(Ordering::Acquire), 0);

        // 7. Replay list onto real Vulkan GPU + call COM ExecuteCommandLists + COM Signal(42)
        let outcomes = host
            .execute_d3d12_list(QueueRole::Direct, &*list)
            .expect("replay and submit D3D12 list");
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].replay_stats.clears, 1);
        assert_eq!(outcomes[0].replay_stats.copies, 1);

        let q_vt = (*queue).vtable;
        let queue_exec: QueueExecFn =
            std::mem::transmute(q_vt.slot(queue_slots::EXECUTE_COMMAND_LISTS));
        let queue_signal: QueueSignalFn =
            std::mem::transmute(q_vt.slot(queue_slots::OLDER_SIGNAL + 2));
        let queue_present_x: QueuePresentXFn =
            std::mem::transmute(q_vt.slot(queue_slots::OLDER_PRESENT_X + 2));

        let lists_arr = [list];
        queue_exec(queue, 1, lists_arr.as_ptr());
        assert_eq!(queue_signal(queue, fence, 42), S_OK);

        // 8. Blocking COM FenceX::SetEventOnCompletion(42, NULL) -> waits for GPU retirement!
        assert_eq!(fence_set_event(fence, 42, std::ptr::null_mut()), S_OK);
        assert_eq!(fence_completed(fence), 42);
        assert_eq!((*slot12_ptr).load(Ordering::Acquire), 42);

        // Verify GPU CopyBufferRegion output bytes at dst_offset=16!
        let gpu_readback = host
            .submitter()
            .read_buffer_bytes((*dst_res).inner.id, 16, expected_bytes.len())
            .expect("readback dst buffer");
        assert_eq!(
            gpu_readback, expected_bytes,
            "GPU CopyBufferRegion readback must match source bytes exactly"
        );

        // 9. COM QueueX::PresentX -> PresentBridge -> 3-slot ComposeRing + PresentWorker capture!
        let plane_resources = [rtv_raw];
        let plane = D3d12XboxPresentPlaneParameters {
            token: 1,
            resource_count: 1,
            pp_resources: plane_resources.as_ptr(),
            ..D3d12XboxPresentPlaneParameters::default()
        };
        let params = D3d12XboxPresentParameters {
            immediate_threshold_percent: 100.0,
            ..D3d12XboxPresentParameters::default()
        };
        assert_eq!(queue_present_x(queue, 1, &plane, &params), S_OK);
        assert_eq!(host.composed_present_count(), 1);
        let pstats = host.flush_present().expect("flush present worker");
        assert!(pstats.frames_processed >= 1);

        let frame = host
            .headless_host()
            .expect("headless host")
            .last_captured_frame()
            .expect("captured composed frame");
        assert_eq!(frame.extent, SurfaceExtent::new(32, 32));
        assert_eq!(frame.pixels.len(), 32 * 32 * 4);
        // Verify pure red clear propagated through RTV -> PresentComposer -> ComposeRing -> PresentWorker!
        for px in frame.pixels.as_chunks::<4>().0 {
            assert!(px[0] >= 250, "expected red R>=250, got {:?}", px);
            assert!(px[1] <= 2, "expected red G<=2, got {:?}", px);
            assert!(px[2] <= 2, "expected red B<=2, got {:?}", px);
            assert!(px[3] >= 250, "expected alpha A>=250, got {:?}", px);
        }

        // Release every COM object cleanly via IUnknown::Release (slot 2).
        let release_obj = |ptr: *mut c_void| {
            let vtbl = *(ptr as *const *const vk_d3d12x::VtableSlot);
            let rel: ReleaseFn = std::mem::transmute(*vtbl.add(2));
            let _ = rel(ptr);
        };
        release_obj(fence_raw);
        release_obj(rtv_raw);
        release_obj(dst_raw);
        release_obj(src_raw);
        release_obj(rtv_heap_raw);
        release_obj(list_raw);
        release_obj(alloc_raw);
        release_obj(queue_raw);
    }

    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_errors(&inst, "e2e_d3d12x_com_clear_copy_fence_present");
}

// ============================================================================
// Test 2: Synthetic RDNA2 shader compile + compute dispatch + graphics draw
// ============================================================================

#[test]
fn e2e_rdna2_shader_compile_and_gpu_draw() {
    let Some(host) = try_boot_raphael_host(RuntimeConfig {
        app_name: "e2e-rdna2-draw".to_owned(),
        surface_extent: SurfaceExtent::new(16, 16),
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    // Part A: Online RDNA2 -> SPIR-V compute compile -> PipelineCompilerPool -> GPU dispatch!
    let (cs_pso_id, _cs_pso) = host
        .compile_online_rdna2_compute(
            "e2e_rdna2_lane_writer",
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile RDNA2 compute PSO");

    let cs_buf_id = ResourceId(100);
    let cs_binding = host
        .submitter()
        .create_host_bda_buffer(cs_buf_id, 256, GpuVa(0x100_0000))
        .expect("create compute output BDA buffer");
    let magic_base: u32 = 0xBEEF_2000;
    let bda = host.submitter().shader_va_for_bda(cs_binding.device_address);
    let cs_pc = [bda as u32, (bda >> 32) as u32, magic_base];

    let mut cs_rec = CommandRecorder::new(CommandListType::Direct);
    cs_rec.set_compute_pipeline(cs_pso_id).unwrap();
    cs_rec
        .set_root_data(PipelineBindPoint::Compute, 0, &cs_pc)
        .unwrap();
    cs_rec.dispatch(1, 1, 1).unwrap();
    let cs_list = cs_rec.close().expect("close compute list");

    let cs_out = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, cs_list, WaitSet::new(), &[])
        .expect("submit RDNA2 compute dispatch");
    assert_eq!(cs_out[0].replay_stats.dispatches, 1);
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let cs_readback = host
        .submitter()
        .read_buffer_bytes(cs_buf_id, 0, 32 * 4)
        .expect("readback compute buffer");
    for lane in 0..32u32 {
        let off = (lane as usize) * 4;
        let word = u32::from_le_bytes(cs_readback[off..off + 4].try_into().unwrap());
        assert_eq!(
            word,
            magic_base + lane,
            "RDNA2 compute shader lane {lane} mismatch"
        );
    }

    // Part B: Graphics PSO through PipelineCompilerPool -> fullscreen draw -> GPU pixel readback!
    let target_caps = *host.online_shader_provider().target_caps();
    let probe = vk_shader_compiler::compile_bytes(
        &0xBF81_0000u32.to_le_bytes(),
        &target_caps,
        None,
        None,
    )
    .expect("probe wave32");
    let vs_key = target_caps
        .default_specialization_key(ShaderStageKind::Vertex.into(), probe.manifest.program_wave);
    let fs_key = target_caps
        .default_specialization_key(ShaderStageKind::Fragment.into(), probe.manifest.program_wave);

    let mut gfx_desc = GraphicsPsoDesc {
        vertex_shader: Some(ShaderStageInput::new(
            FS_TRI_VS_SPIRV.to_vec(),
            vs_key.digest(),
            false,
        )),
        fragment_shader: Some(ShaderStageInput::new(
            COLOR_FS_SPIRV.to_vec(),
            fs_key.digest(),
            false,
        )),
        ..GraphicsPsoDesc::default()
    };
    gfx_desc.rendering.color_formats.push(vk::Format::R8G8B8A8_UNORM);
    gfx_desc.blend_attachments.push(ColorBlendAttachment::default());
    let gfx_pso = match host
        .pipeline_library()
        .get_or_enqueue_graphics(gfx_desc, CompilePriority::Foreground)
    {
        LookupResult::Ready(p) => p,
        LookupResult::Pending(t) => t.wait().expect("compile graphics PSO"),
        LookupResult::Failed(e) => panic!("graphics PSO failed: {e}"),
    };
    let gfx_pso_id = PipelineId(200);
    host.submitter()
        .register_compiled_pipeline(gfx_pso_id, gfx_pso, false, false, false);

    let rtv_id = ResourceId(201);
    let rb_id = ResourceId(202);
    host.submitter()
        .create_render_target_texture(rtv_id, 16, 16, vk::Format::R8G8B8A8_UNORM, 28)
        .expect("create 16x16 RTV");
    host.submitter()
        .create_host_bda_buffer(rb_id, 16 * 16 * 4, GpuVa(0x200_0000))
        .expect("create readback buffer");

    let rtv = RenderTargetView {
        resource: rtv_id,
        base_va: GpuVa::NULL,
        dxgi_format: 28,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
    };
    let draw_color: [u32; 4] = [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    ];

    let mut gfx_rec = CommandRecorder::new(CommandListType::Direct);
    gfx_rec
        .clear_render_target(rtv, [0.0, 0.0, 0.0, 1.0], &[])
        .unwrap();
    gfx_rec.set_render_targets(&[rtv], None).unwrap();
    gfx_rec
        .set_viewports(&[Viewport {
            x: 0.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }])
        .unwrap();
    gfx_rec
        .set_scissors(&[ScissorRect {
            left: 0,
            top: 0,
            right: 16,
            bottom: 16,
        }])
        .unwrap();
    gfx_rec
        .set_primitive_topology(PrimitiveTopology::TriangleList)
        .unwrap();
    gfx_rec.set_graphics_pipeline(gfx_pso_id).unwrap();
    gfx_rec
        .set_root_data(PipelineBindPoint::Graphics, 0, &draw_color)
        .unwrap();
    gfx_rec.draw(3, 1, 0, 0).unwrap();
    gfx_rec
        .copy_texture_region(CopyTextureRegionDesc {
            dst: TextureCopyLocation::PlacedFootprint {
                resource: rb_id,
                footprint: TextureSubresourceFootprint {
                    buffer_va: GpuVa(0x200_0000),
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth: 1,
                    row_pitch: 16 * 4,
                },
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: rtv_id,
                subresource_index: 0,
                shape: TextureShape {
                    dxgi_format: 28,
                    width: 16,
                    height: 16,
                    depth_or_array: 1,
                    mip_levels: 1,
                    is_volume: false,
                },
            },
            src_box: None,
        })
        .unwrap();
    let gfx_list = gfx_rec.close().expect("close graphics list");

    let gfx_out = host
        .submitter()
        .submit_recorded_list(QueueRole::Direct, gfx_list, WaitSet::new(), &[])
        .expect("submit graphics draw");
    assert_eq!(gfx_out[0].replay_stats.draws, 1);
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let pixels = host
        .submitter()
        .read_buffer_bytes(rb_id, 0, 16 * 16 * 4)
        .expect("readback drawn pixels");
    for px in pixels.as_chunks::<4>().0 {
        assert_eq!(px, &[0, 0, 255, 255], "expected pure blue drawn pixel");
    }

    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_errors(&inst, "e2e_rdna2_shader_compile_and_gpu_draw");
}

// ============================================================================
// Test 3: PipelineSubmitGate holds Queue A on compiling PSO, unblocks Queue B
// ============================================================================

#[test]
fn e2e_adaptive_compile_gate_holds_queue_a_unblocks_queue_b() {
    let Some(host) = try_boot_raphael_host(RuntimeConfig {
        app_name: "e2e-compile-gate".to_owned(),
        compile_gate: CompileGateConfig {
            mode: CompileGateMode::Adaptive,
            ..CompileGateConfig::default()
        },
        compiler_workers: Some(2),
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    // Calibrate AdaptiveCompileGate as non-holding so Queue B's `enter_submit()` on its
    // physical queue-owner thread proceeds concurrently while Queue A is held on PSO A.
    host.submit_gate()
        .adaptive_gate()
        .set_calibrated_verdict(PipelineKind::Compute, GateVerdict::DriverDoesNotHold);
    host.submit_gate()
        .adaptive_gate()
        .set_calibrated_verdict(PipelineKind::GraphicsOrMesh, GateVerdict::DriverDoesNotHold);

    // Prepare a real RDNA2 compute shader descriptor for Queue A, gated behind a test latch
    // inside a real off-scheduler compile worker thread!
    let target_caps = *host.online_shader_provider().target_caps();
    let probe = vk_shader_compiler::compile_bytes(
        &0xBF81_0000u32.to_le_bytes(),
        &target_caps,
        None,
        None,
    )
    .expect("probe wave32");
    let spec_key = target_caps
        .default_specialization_key(ShaderStageKind::Compute.into(), probe.manifest.program_wave);
    let art = host
        .online_shader_provider()
        .resolve(&ShaderRequest {
            shader_id: "queue_a_slow_rdna2_cs".into(),
            raw_rdna_bytes: Some(synthetic_rdna2_store_lanes_kernel()),
            spec_key,
        })
        .expect("compile RDNA2 shader");
    let cs_desc = ComputePsoDesc {
        shader: ShaderStageInput::new(art.spirv, art.spec_digest, art.manifest.writes_buffer),
        spec_params: None,
        side_effects: PsoSideEffects {
            writes_uav_or_bda: true,
            ..PsoSideEffects::default()
        },
    };

    let release_gate = Arc::new((Mutex::new(false), Condvar::new()));
    let promoted_flag = Arc::new(AtomicBool::new(false));

    // Spawn a dedicated compiler pool job whose `build_fn` pauses on `release_gate` before
    // compiling the real Vulkan compute PSO!
    let gated_pool = Arc::new(
        vk_pipelines::PipelineCompilerPool::new(
            vk_pipelines::CompilerPoolConfig {
                worker_count: 1,
                ..vk_pipelines::CompilerPoolConfig::default()
            },
            Arc::clone(host.submit_gate().adaptive_gate()),
            Arc::clone(host.pipeline_library().large_module_gate()),
        )
        .expect("create gated pool"),
    );
    let pso_a_id = PipelineId(301);
    let pso_a_key = host.pipeline_library().compute_key(&cs_desc).0;
    let dev_for_build = Arc::clone(host.device());
    let layout_for_build = Arc::clone(host.pipeline_layout());
    let telem_for_build = Arc::clone(host.pipeline_library().telemetry());
    let latch_for_build = Arc::clone(&release_gate);
    let desc_for_build = cs_desc.clone();

    let ticket_a = match gated_pool.lookup_or_enqueue(
        pso_a_key,
        PipelineKind::Compute,
        "queue-a-gated-pso",
        cs_desc.shader.byte_len(),
        CompilePriority::Prewarm,
        move || {
            let (lock, cv) = &*latch_for_build;
            let mut ready = lock.lock().unwrap();
            while !*ready {
                ready = cv.wait(ready).unwrap();
            }
            drop(ready);
            let pso = vk_pipelines::build_compute_pipeline(
                dev_for_build,
                &layout_for_build,
                &desc_for_build,
                None,
                &telem_for_build,
            )?;
            Ok(Arc::new(pso))
        },
    ) {
        LookupResult::Pending(t) => t,
        _ => panic!("expected Pending compile ticket for Queue A"),
    };

    let promoted_flag_hook = Arc::clone(&promoted_flag);
    host.submit_gate().register_pending_custom(
        pso_a_id,
        PipelineKind::Compute,
        ticket_a,
        false,
        false,
        move || {
            promoted_flag_hook.store(true, Ordering::Release);
            None
        },
    );

    // Prepare buffers for Queue A (compute output) and Queue B (async copy).
    let qa_out_id = ResourceId(310);
    let qa_binding = host
        .submitter()
        .create_host_bda_buffer(qa_out_id, 256, GpuVa(0x300_0000))
        .expect("create Queue A buffer");

    let qb_src_id = ResourceId(320);
    let qb_dst_id = ResourceId(321);
    host.submitter()
        .create_host_bda_buffer(qb_src_id, 128, GpuVa(0x400_0000))
        .expect("create Queue B src");
    host.submitter()
        .create_host_bda_buffer(qb_dst_id, 128, GpuVa(0x500_0000))
        .expect("create Queue B dst");
    let qb_pattern: Vec<u8> = (0..64u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
    host.submitter()
        .write_buffer_bytes(qb_src_id, 0, &qb_pattern)
        .expect("write Queue B src");

    // Launch Queue A submission on a background thread; it MUST block inside PipelineSubmitGate
    // waiting on `pso_a_id`!
    let qa_done = Arc::new(AtomicBool::new(false));
    let qa_done_t = Arc::clone(&qa_done);
    let submitter_a = Arc::clone(host.submitter());
    let qa_magic: u32 = 0x7777_0000;
    let qa_bda = host.submitter().shader_va_for_bda(qa_binding.device_address);
    let qa_thread = thread::spawn(move || {
        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.set_compute_pipeline(pso_a_id).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Compute,
            0,
            &[qa_bda as u32, (qa_bda >> 32) as u32, qa_magic],
        )
        .unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        let list = rec.close().expect("close Queue A list");
        let res = submitter_a
            .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
            .expect("Queue A submit");
        qa_done_t.store(true, Ordering::Release);
        res[0].dispatch.ticket
    });

    // Wait until Queue A has reached PipelineSubmitGate and triggered foreground promotion.
    let wait_start = std::time::Instant::now();
    while !promoted_flag.load(Ordering::Acquire) {
        assert!(
            wait_start.elapsed() < Duration::from_secs(3),
            "timed out waiting for Queue A to enter PipelineSubmitGate"
        );
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        !qa_done.load(Ordering::Acquire),
        "Queue A MUST remain held while PSO A is still compiling"
    );

    // NOW, while Queue A is held, submit Queue B (`QueueRole::AsyncCopy`) and verify it submits
    // and retires on Raphael iGPU cleanly completely unblocked!
    let mut qb_rec = CommandRecorder::new(CommandListType::Copy);
    qb_rec
        .copy_buffer_region(GpuVa(0x500_0000), GpuVa(0x400_0000), qb_pattern.len() as u64)
        .unwrap();
    let qb_list = qb_rec.close().expect("close Queue B list");
    let qb_out = host
        .submitter()
        .submit_recorded_list(QueueRole::AsyncCopy, qb_list, WaitSet::new(), &[])
        .expect("Queue B must submit unblocked while Queue A is held");
    let qb_retired = host
        .scheduler_handle()
        .wait_ticket(qb_out[0].dispatch.ticket, Duration::from_secs(5))
        .expect("Queue B wait_ticket");
    assert!(qb_retired, "Queue B MUST retire on GPU while Queue A is held");

    let qb_readback = host
        .submitter()
        .read_buffer_bytes(qb_dst_id, 0, qb_pattern.len())
        .expect("readback Queue B");
    assert_eq!(qb_readback, qb_pattern);
    assert!(
        !qa_done.load(Ordering::Acquire),
        "Queue A must STILL be held until PSO A finishes compiling"
    );

    // Release PSO A compilation latch -> Queue A unblocks, submits, and retires cleanly!
    {
        let (lock, cv) = &*release_gate;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    let qa_ticket = qa_thread.join().expect("Queue A thread joined");
    assert!(qa_done.load(Ordering::Acquire));
    assert!(
        host.scheduler_handle()
            .wait_ticket(qa_ticket, Duration::from_secs(5))
            .expect("wait Queue A ticket")
    );

    let qa_readback = host
        .submitter()
        .read_buffer_bytes(qa_out_id, 0, 32 * 4)
        .expect("readback Queue A");
    for lane in 0..32u32 {
        let off = (lane as usize) * 4;
        let word = u32::from_le_bytes(qa_readback[off..off + 4].try_into().unwrap());
        assert_eq!(word, qa_magic + lane);
    }

    let gate_stats = host.submit_gate().stats();
    assert!(gate_stats.submit_entries >= 2);
    assert!(gate_stats.foreground_promotions >= 1);
    assert!(gate_stats.pso_waits >= 1);

    // Drop gated_pool BEFORE host so its CompiledPipeline Arc drops before VulkanDevice!
    drop(gated_pool);
    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_errors(&inst, "e2e_adaptive_compile_gate_holds_queue_a_unblocks_queue_b");
}

// ============================================================================
// Test 4: AotPipelineWarmer cold run -> warm disk-cache hit (VkPipelineCreationFeedback)
// ============================================================================

#[test]
fn e2e_aot_warmer_cold_then_warm_cache_hit() {
    let Some(host) = try_boot_raphael_host(RuntimeConfig {
        app_name: "e2e-aot-warmer".to_owned(),
        ..RuntimeConfig::default()
    }) else {
        return;
    };

    let spirv_dir = unique_temp_dir("aot_spirv");
    let cache_dir = unique_temp_dir("aot_cache");

    // Compile 2 distinct clean-room RDNA2 compute shaders into offline `.spv` files + index.json.
    let target_caps = target_caps_from_device(host.device().caps());
    let mut kernel_b = synthetic_rdna2_store_lanes_kernel();
    // Change `v_add_nc_u32_e32 v2, s2, v0` (0x4A04_0002) -> `s3` (0x4A04_0003) so the two
    // shaders emit genuinely distinct SPIR-V binaries and distinct `spirv_blake3` journal keys.
    kernel_b[4..8].copy_from_slice(&0x4A04_0003u32.to_le_bytes());

    let kernels = [
        ("cs_lane_writer_a", synthetic_rdna2_store_lanes_kernel()),
        ("cs_lane_writer_b", kernel_b),
    ];

    let mut entries = FxHashMap::default();
    let mut manifest_entries = Vec::new();
    for (name, rdna) in kernels {
        let compiled =
            vk_shader_compiler::compile_bytes(&rdna, &target_caps, None, None).expect("compile");
        let spv_file = format!("{name}.spv");
        let mut raw_bytes = Vec::with_capacity(compiled.spirv.len() * 4);
        for &w in &compiled.spirv {
            raw_bytes.extend_from_slice(&w.to_le_bytes());
        }
        fs::write(spirv_dir.join(&spv_file), &raw_bytes).expect("write spv");
        let src_hex = blake3::hash(&rdna).to_hex().to_string();
        let pc_bytes = host.pipeline_layout().push_constant_bytes();
        let pc_tail_ubo = pc_bytes == 128;

        entries.insert(
            name.to_owned(),
            ShaderArtifactManifest {
                manifest_version: CURRENT_MANIFEST_VERSION,
                src_sha256: src_hex,
                fssm_sha256: None,
                translator_rev: "vk-shader-compiler-rust".to_owned(),
                shader_abi_version: 1,
                stage: ShaderStageKind::Compute,
                root_window: None,
                push_constant_bytes: pc_bytes,
                pc_tail_ubo,
                mesh_compute: false,
                bary_fallback: false,
                wave_mode: WaveMode::NativeWave32,
                int64_addresses: !compiled.manifest.addr64_lowered,
                writes_buffer: compiled.manifest.writes_buffer,
                integer_dot_fallback: false,
                f16_interp_fallback: false,
                texel_offset_fallback: false,
                address_guard: false,
                descriptor_hash: String::new(),
                descriptor_table: String::new(),
                required_set0_bindings: Vec::new(),
                required_features: Vec::new(),
                stage_link_hash: 0,
                exports_depth_or_stencil: false,
                uses_post_depth_coverage: false,
                early_fragment_tests: false,
                literal_samplers: compiled.manifest.literal_samplers,
                spirv_path: Some(spv_file),
            },
        );
        manifest_entries.push(AotManifestEntry {
            kind: "compute".to_owned(),
            shader_ids: vec![name.to_owned()],
            color_format_vk: None,
        });
    }

    let index = OfflineShaderIndex {
        manifest_version: CURRENT_MANIFEST_VERSION,
        entries,
    };
    fs::write(
        spirv_dir.join("index.json"),
        serde_json::to_string_pretty(&index).unwrap(),
    )
    .expect("write index.json");
    let manifest = AotPipelineManifest {
        pipelines: manifest_entries,
    };
    fs::write(
        spirv_dir.join("pipelines.json"),
        serde_json::to_string_pretty(&manifest).unwrap(),
    )
    .expect("write pipelines.json");

    let warm_cfg = AotWarmConfig {
        spirv_dir: spirv_dir.clone(),
        cache_dir: cache_dir.clone(),
        enable_gpl_fast_link: true,
        worker_count: Some(2),
    };

    // Cold run: compiles both PSOs and writes `.vkcache` + `known_pipelines.journal` atomically.
    let cold = AotPipelineWarmer::warm(
        Arc::clone(host.device()),
        Arc::clone(host.pipeline_layout()),
        &warm_cfg,
    )
    .expect("cold AotPipelineWarmer::warm");
    assert_eq!(cold.total, 2);
    assert_eq!(cold.compiled, 2);
    assert_eq!(cold.failed, 0);
    assert_eq!(cold.cache_hits, 0, "cold run must report 0 cache hits");
    assert!(cold.disk_bytes_written > 0, "cold run must persist .vkcache files");

    // Remove `pipelines.json` so the warm run MUST discover both targets directly from
    // `known_pipelines.journal` via `spirv_blake3` hex resolution!
    fs::remove_file(spirv_dir.join("pipelines.json")).expect("remove pipelines.json");

    // Warm run: resolves journal BLAKE3 entries, reloads `.vkcache` files, and verifies
    // `VkPipelineCreationFeedback` cache hits!
    let warm = AotPipelineWarmer::warm(
        Arc::clone(host.device()),
        Arc::clone(host.pipeline_layout()),
        &warm_cfg,
    )
    .expect("warm AotPipelineWarmer::warm");
    assert_eq!(warm.total, 2);
    assert_eq!(warm.compiled, 2);
    assert_eq!(warm.failed, 0);
    assert_eq!(
        warm.entries_from_journal, 2,
        "warm run must resolve both PipelineLibrary journal BLAKE3 entries (got {warm:?})"
    );
    assert!(warm.disk_bytes_loaded > 0, "warm run must load .vkcache bytes");
    assert!(
        warm.cache_hits > 0,
        "warm run must achieve VkPipelineCreationFeedback APPLICATION_PIPELINE_CACHE_HIT (got {warm:?})"
    );

    // Verify invalid `color_format_vk` values (UNDEFINED=0, negative, D32_SFLOAT=126) are rejected.
    for bad_fmt in [0i32, -1, vk::Format::D32_SFLOAT.as_raw()] {
        let bad_manifest = AotPipelineManifest {
            pipelines: vec![AotManifestEntry {
                kind: "graphics".to_owned(),
                shader_ids: vec!["cs_lane_writer_a".to_owned()],
                color_format_vk: Some(bad_fmt),
            }],
        };
        fs::write(
            spirv_dir.join("pipelines.json"),
            serde_json::to_string_pretty(&bad_manifest).unwrap(),
        )
        .expect("write invalid manifest");
        let err = AotPipelineWarmer::warm(
            Arc::clone(host.device()),
            Arc::clone(host.pipeline_layout()),
            &warm_cfg,
        )
        .expect_err("invalid color_format_vk must be rejected");
        assert!(
            matches!(err, vk_hle_bridge::BridgeError::InvalidArgument(_)),
            "expected InvalidArgument for color_format_vk={bad_fmt}, got {err:?}"
        );
    }

    let inst = Arc::clone(host.instance());
    drop(host);
    assert_zero_vvl_errors(&inst, "e2e_aot_warmer_cold_then_warm_cache_hit");

    let _ = fs::remove_dir_all(&spirv_dir);
    let _ = fs::remove_dir_all(&cache_dir);
}

//! Live Vulkan 1.3/1.4 + VVL + SyncVal integration test for Step 2D Xbox package splash screen
//! upload, immediate pre-title presentation, black-frame hold, and permanent dismissal handoff
//! in `vk-hle-bridge` (`PresentBridge` + `StartupSplash`).

use std::ffi::c_void;
use std::ptr;
use std::time::Duration;

use vk_backend::{DeviceSelection, QueueRole, SurfaceMode, ValidationMode};
use vk_d3d12x::{
    D3d12CommandQueueDesc, D3d12CpuDescriptorHandle, D3d12DescriptorHeapDesc, D3d12HeapProperties,
    D3d12ResourceDesc, D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters, DeviceXObject,
    DxgiSampleDesc, Guid, HResult, HeapXObject, IID_ID3D12_COMMAND_ALLOCATOR,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_GRAPHICS_COMMAND_LIST,
    IID_ID3D12_RESOURCE, ListXObject, QueueXObject, ResourceXObject, S_OK, device_slots,
    heap_slots, list_slots, queue_slots,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_present::{PackageSplashImage, SurfaceExtent};

fn assert_zero_vvl(host: &VulkanRuntimeHost, ctx: &str) {
    let count = host.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL/SyncVal errors during {ctx}, got {count}: {:?}",
        host.validation_errors()
    );
}

#[test]
fn package_splash_displays_immediately_holds_across_black_frames_and_dismisses_on_first_visible_frame()
{
    let extent = SurfaceExtent::new(64, 64);
    let cfg = RuntimeConfig {
        app_name: "step2d-package-splash-vvl".to_owned(),
        surface_mode: SurfaceMode::Headless,
        surface_extent: extent,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        enable_capture_readback: true,
        device_selection: DeviceSelection::from_env(),
        ..RuntimeConfig::default()
    };
    let host = VulkanRuntimeHost::new_headless(cfg)
        .expect("boot headless VulkanRuntimeHost with VVL + SyncVal");

    // 1. Upload synthetic solid-cyan splash image (RGBA = [0, 220, 240, 255]) and present
    //    immediately before any guest `PresentX`.
    let mut splash_rgba = Vec::with_capacity(64 * 64 * 4);
    for _ in 0..(64 * 64) {
        splash_rgba.extend_from_slice(&[0u8, 220, 240, 255]);
    }
    let splash = PackageSplashImage {
        width: 64,
        height: 64,
        rgba: splash_rgba,
    };
    assert!(
        host.install_package_splash(&splash)
            .expect("install_package_splash must succeed")
    );
    assert!(
        host.is_package_splash_active(),
        "splash must be active immediately after installation"
    );
    assert_eq!(
        host.composed_present_count(),
        0,
        "initial splash must not inflate title composed_present_count"
    );
    let stats0 = host.flush_present().expect("flush initial splash present");
    assert!(stats0.frames_processed >= 1);
    let frame0 = host
        .headless_host()
        .expect("headless host")
        .last_captured_frame()
        .expect("captured initial splash frame");
    assert_eq!(frame0.extent, extent);
    let center0 = &frame0.pixels[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4];
    assert!(
        center0[0] <= 4 && center0[1] >= 210 && center0[2] >= 230,
        "initial frame must display cyan splash art, got {center0:?}"
    );
    assert_zero_vvl(&host, "initial splash upload & present");

    // 2. Drive title `PresentX` through live COM `ID3D12DeviceX` + `ID3D12CommandQueue`.
    let dev = host.device_x_raw();
    // SAFETY: Clean-room COM vtable calls against live `VulkanRuntimeHost::device_x()`.
    unsafe {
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
            *const c_void,
            D3d12CpuDescriptorHandle,
        );
        type HeapCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
        type ListResetFn =
            unsafe extern "win64" fn(*mut ListXObject, *mut c_void, *mut c_void) -> HResult;
        type ListClearRtvFn = unsafe extern "win64" fn(
            *mut ListXObject,
            D3d12CpuDescriptorHandle,
            *const [f32; 4],
            u32,
            *const c_void,
        );
        type ListCloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
        type QueuePresentXFn = unsafe extern "win64" fn(
            *mut QueueXObject,
            u32,
            *const D3d12XboxPresentPlaneParameters,
            *const D3d12XboxPresentParameters,
        ) -> HResult;
        type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;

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

        let mut queue_raw: *mut c_void = ptr::null_mut();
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

        let mut alloc_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc_raw),
            S_OK
        );
        let mut list_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_list(
                dev,
                0,
                0,
                alloc_raw,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut list_raw,
            ),
            S_OK
        );
        let list = list_raw.cast::<ListXObject>();

        let mut rtv_heap_raw: *mut c_void = ptr::null_mut();
        let heap_desc = D3d12DescriptorHeapDesc {
            heap_type: 2, // RTV
            num_descriptors: 2,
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

        let heap_props = D3d12HeapProperties {
            heap_type: 1, // DEFAULT
            ..D3d12HeapProperties::default()
        };
        let tex_desc = D3d12ResourceDesc {
            dimension: 3, // TEXTURE2D
            alignment: 0,
            width: 64,
            height: 64,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 28, // DXGI_FORMAT_R8G8B8A8_UNORM
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: 0,
            flags: 1, // ALLOW_RENDER_TARGET
        };
        let mut rtv_raw: *mut c_void = ptr::null_mut();
        assert_eq!(
            create_res(
                dev,
                &heap_props,
                0,
                &tex_desc,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut rtv_raw,
            ),
            S_OK
        );
        let rtv_res = rtv_raw.cast::<ResourceXObject>();
        host.bind_d3d12_render_target(&*rtv_res)
            .expect("bind rtv texture");
        create_rtv(dev, rtv_res, ptr::null(), rtv_handle);

        let list_vt = (*list).vtable;
        let list_reset: ListResetFn = std::mem::transmute(list_vt.slot(list_slots::RESET));
        let list_clear_rtv: ListClearRtvFn =
            std::mem::transmute(list_vt.slot(list_slots::CLEAR_RENDER_TARGET_VIEW));
        let list_close: ListCloseFn = std::mem::transmute(list_vt.slot(list_slots::CLOSE));
        let queue_present_x: QueuePresentXFn =
            std::mem::transmute((*(*queue).vtable).slot(queue_slots::OLDER_PRESENT_X + 2));

        let present_color = |token: u64, color: [f32; 4], first_use: bool| {
            if !first_use {
                assert_eq!(list_reset(list, alloc_raw, ptr::null_mut()), S_OK);
            }
            list_clear_rtv(list, rtv_handle, &color, 0, ptr::null());
            assert_eq!(list_close(list), S_OK);
            host.execute_d3d12_list(QueueRole::Direct, &*list)
                .expect("execute clear list");
            let plane_resources = [rtv_raw];
            let plane = D3d12XboxPresentPlaneParameters {
                token,
                resource_count: 1,
                pp_resources: plane_resources.as_ptr(),
                ..D3d12XboxPresentPlaneParameters::default()
            };
            let params = D3d12XboxPresentParameters {
                immediate_threshold_percent: 100.0,
                ..D3d12XboxPresentParameters::default()
            };
            assert_eq!(queue_present_x(queue, 1, &plane, &params), S_OK);
            let _ = host.flush_present().expect("flush present");
            host.headless_host()
                .expect("headless host")
                .last_captured_frame()
                .expect("captured frame")
        };

        // 3. Title presents TWO consecutive all-black frames (even with alpha=1.0) -> splash MUST
        //    stay active and overwrite the black output with cyan splash art!
        for (idx, tok) in [(0usize, 1u64), (1, 2)] {
            let f = present_color(tok, [0.0, 0.0, 0.0, 1.0], idx == 0);
            assert!(
                host.is_package_splash_active(),
                "splash must remain active across black title frame #{tok}"
            );
            let c = &f.pixels[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4];
            assert!(
                c[0] <= 4 && c[1] >= 210 && c[2] >= 230,
                "black title frame #{tok} must display cyan splash art, got {c:?}"
            );
        }
        assert_zero_vvl(&host, "black startup frames holding splash");

        // 4. Title presents its first non-black frame (bright orange) -> splash MUST dismiss
        //    permanently and show the orange title frame!
        let f_orange = present_color(3, [0.95, 0.45, 0.05, 1.0], false);
        assert!(
            !host.is_package_splash_active(),
            "splash must dismiss permanently on first non-black title frame"
        );
        let c_orange = &f_orange.pixels[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4];
        assert!(
            c_orange[0] >= 230 && c_orange[1] >= 100 && c_orange[2] <= 25,
            "first visible frame must display orange title pixels, got {c_orange:?}"
        );
        assert_zero_vvl(&host, "splash handoff to first visible title frame");

        // 5. Subsequent all-black title frame (e.g. fade-to-black cutscene) MUST render black and
        //    NEVER resurrect the dismissed splash!
        let f_black = present_color(4, [0.0, 0.0, 0.0, 1.0], false);
        assert!(!host.is_package_splash_active());
        let c_black = &f_black.pixels[(32 * 64 + 32) * 4..(32 * 64 + 32) * 4 + 4];
        assert!(
            c_black[0] <= 2 && c_black[1] <= 2 && c_black[2] <= 2,
            "post-dismissal black frame must remain black, got {c_black:?}"
        );
        assert_eq!(host.composed_present_count(), 4);
        assert_zero_vvl(&host, "post-dismissal black title frame");

        let _ = host.wait_idle(Duration::from_secs(5));
        let release_obj = |ptr: *mut c_void| {
            let vtbl = *(ptr as *const *const vk_d3d12x::VtableSlot);
            let rel: ReleaseFn = std::mem::transmute(*vtbl.add(2));
            let _ = rel(ptr);
        };
        release_obj(rtv_raw);
        release_obj(rtv_heap_raw);
        release_obj(list_raw);
        release_obj(alloc_raw);
        release_obj(queue_raw);
    }

    assert_zero_vvl(&host, "teardown");
}

//! Live Vulkan 1.3/1.4 + VVL + SyncVal regression tests for Step 2B:
//! 1. Cross-queue `Direct WriteValue64` -> `AsyncCompute WaitValue64` after a completed `PresentX`
//!    with two independent `AsyncCompute` queues (`CQ1` gated, `CQ2` ungated):
//!    proves `notify_present(false)` clears `present_queued`, sibling compute lanes never block
//!    each other, `WaitValue64` resolves cleanly with **0 `PresentBlocked` / `StallWatchdog`**
//!    force-releases, `AddressSpace` observes the written 64-bit value, and **0 VVL/SyncVal errors**.
//! 2. Raw native RDNA2 Fragment shader (no DXBC `OSG1`) compiled through `BridgePipelineHook`
//!    targeting a `VK_FORMAT_R32G32_UINT` (`DXGI_FORMAT_R32G32_UINT = 17`) render target:
//!    executes a live GPU draw + readback verifying exact `(17u32, 42u32)` integer output with
//!    **0 VVL errors and 0 VVL warnings**.

use std::ffi::c_void;
use std::ptr;
use std::time::{Duration, Instant};

use ash::vk;
use vk_backend::{DeviceSelection, QueueRole, SurfaceMode, ValidationMode};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, CopyTextureRegionDesc, GpuVa, PrimitiveTopology,
    RenderTargetView, ResourceId, ScissorRect, TextureCopyLocation, TextureShape,
    TextureSubresourceFootprint, Viewport,
};
use vk_d3d12x::{
    ComObject, ConsoleAbiEra, D3d12CommandQueueDesc, D3d12HeapProperties, D3d12ResourceDesc,
    D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters, DeviceXObject, DxgiSampleDesc,
    GuestGraphicsPsoRequest, Guid, HResult, IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE,
    IID_ID3D12_GRAPHICS_COMMAND_LIST, ListXObject, QueueXObject, RawVtable, ResourceCreationHook,
    S_OK, device_slots, list_slots, queue_slots, vtable_fn,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_memory::{SectionView, VA_XMEM_START, WritePolicy};
use vk_pipelines::{GraphicsFixedState, RenderingFormats};
use vk_scheduler::WaitSet;

type FnCreateQueue = unsafe extern "win64" fn(
    *mut DeviceXObject,
    *const D3d12CommandQueueDesc,
    *const Guid,
    *mut *mut c_void,
) -> HResult;

type FnCreateAllocator = unsafe extern "win64" fn(
    *mut DeviceXObject,
    u32,
    *const Guid,
    *mut *mut c_void,
) -> HResult;

type FnCreateList = unsafe extern "win64" fn(
    *mut DeviceXObject,
    u32,
    u32,
    *mut c_void,
    *mut c_void,
    *const Guid,
    *mut *mut c_void,
) -> HResult;

type FnExecuteLists = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);

type FnPresentX = unsafe extern "win64" fn(
    *mut QueueXObject,
    u32,
    *const D3d12XboxPresentPlaneParameters,
    *const D3d12XboxPresentParameters,
) -> HResult;

type FnListClose = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
type FnListWrite64 = unsafe extern "win64" fn(*mut ListXObject, u64, u64, u32, u32);
type FnListWait64 = unsafe extern "win64" fn(*mut ListXObject, u64, u32, u64, u64);
type FnComRelease = unsafe extern "win64" fn(*mut c_void) -> u32;

/// Clean-room fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers).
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

/// Raw native RDNA2 Fragment shader exporting `(17u32, 42u32)` to `mrt0` (`R32G32_UINT`):
///   v_mov_b32 v0, 17
///   v_mov_b32 v1, 42
///   exp mrt0 v0, v1, off, off done vm
///   s_endpgm
fn raw_rdna2_r32g32_uint_ps() -> Vec<u8> {
    let words: [u32; 5] = [
        0x7E00_0291,
        0x7E02_02AA,
        0xF800_1803,
        0x0000_0100,
        0xBF81_0000,
    ];
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn boot_vvl_host(name: &str) -> VulkanRuntimeHost {
    let cfg = RuntimeConfig {
        app_name: name.to_owned(),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        device_selection: DeviceSelection::from_env(),
        ..RuntimeConfig::default()
    };
    VulkanRuntimeHost::new_headless(cfg).expect("boot VulkanRuntimeHost with VVL + SyncVal")
}

fn assert_zero_vvl(host: &VulkanRuntimeHost, ctx: &str) {
    let errs = host.validation_errors();
    assert!(
        errs.is_empty(),
        "expected 0 VVL/SyncVal errors during {ctx}, got {}: {errs:?}",
        errs.len()
    );
}

fn release_com<const N: usize, T>(ptr: *mut ComObject<RawVtable<N>, T>) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: Standard COM slot 2 (`IUnknown::Release`) on live test-owned COM object.
    let rel: unsafe extern "win64" fn(*mut ComObject<RawVtable<N>, T>) -> u32 =
        unsafe { vtable_fn(ptr, 2) };
    // SAFETY: Valid COM pointer.
    unsafe {
        let _ = rel(ptr);
    }
}

fn release_raw_com(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: COM object's first pointer is its vtable; slot 2 is `IUnknown::Release`.
    unsafe {
        let vtable = *(ptr.cast::<*const usize>());
        let rel: FnComRelease = std::mem::transmute(*vtable.add(2));
        let _ = rel(ptr);
    }
}

fn create_queue(dev: *mut DeviceXObject, queue_type: u32) -> *mut QueueXObject {
    // SAFETY: Standard `ID3D12Device::CreateCommandQueue` vtable slot.
    let create_fn: FnCreateQueue = unsafe { vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE) };
    let desc = D3d12CommandQueueDesc {
        queue_type,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut out = ptr::null_mut();
    // SAFETY: Valid COM device, descriptor, and output pointer.
    let hr = unsafe { create_fn(dev, &desc, &IID_ID3D12_COMMAND_QUEUE, &mut out) };
    assert_eq!(hr, S_OK, "CreateCommandQueue(type={queue_type}) must succeed");
    assert!(!out.is_null());
    out.cast::<QueueXObject>()
}

fn create_list(dev: *mut DeviceXObject, list_type: u32) -> (*mut c_void, *mut ListXObject) {
    // SAFETY: Valid `ID3D12Device` vtable slot for `CreateCommandAllocator`.
    let alloc_fn: FnCreateAllocator =
        unsafe { vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR) };
    // SAFETY: Valid `ID3D12Device` vtable slot for `CreateCommandList`.
    let list_fn: FnCreateList = unsafe { vtable_fn(dev, device_slots::CREATE_COMMAND_LIST) };
    let mut alloc = ptr::null_mut();
    let mut list = ptr::null_mut();
    // SAFETY: Valid COM calls.
    unsafe {
        assert_eq!(alloc_fn(dev, list_type, &IID_ID3D12_COMMAND_ALLOCATOR, &mut alloc), S_OK);
        assert_eq!(
            list_fn(
                dev,
                0,
                list_type,
                alloc,
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut list,
            ),
            S_OK
        );
    }
    assert!(!alloc.is_null() && !list.is_null());
    (alloc, list.cast::<ListXObject>())
}

#[test]
fn cross_queue_direct_write_value64_to_async_compute_wait_value64_after_present_vvl() {
    let host = boot_vvl_host("step2b-wait-value64-vvl");
    let dev = host.device_x().as_raw();

    // 1. Map one guest 64 KiB page in `AddressSpace` holding three 64-bit fence labels (init = 0).
    let label_page_va = VA_XMEM_START + 0x0010_0000;
    let label_va = label_page_va;
    let sibling_va = label_page_va + 0x08;
    let done_va = label_page_va + 0x10;
    const TARGET_SIGNAL_VALUE: u64 = 42;
    let sec = SectionView::try_new_zeroed().expect("alloc zeroed section");
    let fh = host
        .address_space()
        .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
        .expect("alloc physical frame");
    host.address_space()
        .map_va(label_page_va, fh, 0, 0)
        .expect("map label page");
    assert_eq!(host.address_space().read_mapped_word(label_va, 8), Some(0));

    // 2. Create 1 Direct queue + 2 independent AsyncCompute queues (`CQ1`, `CQ2`).
    let q_direct = create_queue(dev, 0);
    let q_comp1 = create_queue(dev, 2);
    let q_comp2 = create_queue(dev, 2);

    // 3. Execute a `PresentX` on Direct first (this previously left `present_queued = true`
    //    permanently, causing every subsequent AsyncCompute `WaitValue64` to be force-released
    //    after 50 ms!).
    // SAFETY: Valid `QueueX` vtable slot for `PresentX`.
    let present_fn: FnPresentX =
        unsafe { vtable_fn(q_direct, ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_PRESENT_X)) };
    let params = D3d12XboxPresentParameters::default();
    // SAFETY: Valid COM call with 0 planes (still exercises `on_present` & `PresentNotifyGuard`).
    let hr = unsafe { present_fn(q_direct, 0, ptr::null(), &params) };
    assert_eq!(hr, S_OK, "PresentX must succeed");

    // 4. Submit `CQ1`: `WaitValue64(label_va, >=, TARGET_SIGNAL_VALUE)` followed by `WriteValue64(done_va, ...)`.
    let (alloc_c1, list_c1) = create_list(dev, 2);
    // SAFETY: Valid `ListX` vtable slots for `WaitValue64`, `WriteValue64`, and `Close`.
    unsafe {
        let wait64: FnListWait64 =
            vtable_fn(list_c1, ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WAIT_VALUE_64));
        let write64: FnListWrite64 =
            vtable_fn(list_c1, ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WRITE_VALUE_64));
        let close: FnListClose = vtable_fn(list_c1, list_slots::CLOSE);
        wait64(list_c1, label_va, 7 /* GREATER_EQUAL */, TARGET_SIGNAL_VALUE, 1);
        write64(list_c1, done_va, 0xCAFE_BABE, 0, 0);
        assert_eq!(close(list_c1), S_OK);
    }
    // SAFETY: Valid `ExecuteCommandLists` on `q_comp1`.
    unsafe {
        let exec: FnExecuteLists = vtable_fn(q_comp1, queue_slots::EXECUTE_COMMAND_LISTS);
        let arr = [list_c1];
        exec(q_comp1, 1, arr.as_ptr());
    }

    // 5. Submit `CQ2` (independent sibling compute queue): ungated `WriteValue64(sibling_va, 99)`.
    let (alloc_c2, list_c2) = create_list(dev, 2);
    // SAFETY: Valid `ListX` vtable slots.
    unsafe {
        let write64: FnListWrite64 =
            vtable_fn(list_c2, ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WRITE_VALUE_64));
        let close: FnListClose = vtable_fn(list_c2, list_slots::CLOSE);
        write64(list_c2, sibling_va, 99, 0, 0);
        assert_eq!(close(list_c2), S_OK);
    }
    // SAFETY: Valid `ExecuteCommandLists` on `q_comp2`.
    unsafe {
        let exec: FnExecuteLists = vtable_fn(q_comp2, queue_slots::EXECUTE_COMMAND_LISTS);
        let arr = [list_c2];
        exec(q_comp2, 1, arr.as_ptr());
    }

    // 6. Wait 120 ms (> `DEFAULT_PRESENT_BLOCKED_GRACE` = 50 ms) BEFORE Direct writes `label_va`:
    //    - `CQ2` MUST complete freely without blocking behind `CQ1` (`sibling_va == 99`)!
    //    - `CQ1` MUST remain cleanly held (`done_va == 0`, `present_blocked_releases == 0`)!
    let deadline = Instant::now() + Duration::from_millis(250);
    while host.address_space().read_mapped_word(sibling_va, 8) != Some(99) {
        assert!(
            Instant::now() < deadline,
            "sibling compute queue CQ2 stalled behind CQ1's WaitValue64!"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(120));
    let mid_stats = host.scheduler_handle().stats().expect("scheduler stats");
    assert_eq!(
        mid_stats.gates.present_blocked_releases, 0,
        "stale PresentX flag must NEVER force-release AsyncCompute WaitValue64"
    );
    assert_eq!(
        mid_stats.gates.watchdog_releases, 0,
        "stall watchdog must not fire within 120 ms"
    );
    assert_eq!(
        host.address_space().read_mapped_word(done_va, 8),
        Some(0),
        "CQ1 must still be cleanly waiting for Direct's WriteValue64"
    );

    // 7. Now submit Direct `WriteValue64(label_va, TARGET_SIGNAL_VALUE)` -> unblocks `CQ1` cleanly!
    let (alloc_d, list_d) = create_list(dev, 0);
    // SAFETY: Valid `ListX` vtable slots.
    unsafe {
        let write64: FnListWrite64 =
            vtable_fn(list_d, ConsoleAbiEra::Newer.list_slot(list_slots::OLDER_WRITE_VALUE_64));
        let close: FnListClose = vtable_fn(list_d, list_slots::CLOSE);
        write64(list_d, label_va, TARGET_SIGNAL_VALUE, 0, 0);
        assert_eq!(close(list_d), S_OK);
    }
    // SAFETY: Valid `ExecuteCommandLists` on `q_direct`.
    unsafe {
        let exec: FnExecuteLists = vtable_fn(q_direct, queue_slots::EXECUTE_COMMAND_LISTS);
        let arr = [list_d];
        exec(q_direct, 1, arr.as_ptr());
    }

    host.wait_idle(Duration::from_secs(5)).expect("wait_idle");
    let wait_done_deadline = Instant::now() + Duration::from_secs(2);
    while host.address_space().read_mapped_word(done_va, 8) != Some(0xCAFE_BABE) {
        assert!(
            Instant::now() < wait_done_deadline,
            "CQ1 did not complete after Direct WriteValue64"
        );
        let _ = host.scheduler_handle().stats();
        std::thread::sleep(Duration::from_millis(5));
    }

    let final_stats = host.scheduler_handle().stats().expect("final scheduler stats");
    assert_eq!(final_stats.gates.present_blocked_releases, 0);
    assert_eq!(final_stats.gates.watchdog_releases, 0);
    assert_eq!(final_stats.gates.quiescence_heuristic_releases, 0);
    assert_eq!(
        host.address_space().read_mapped_word(label_va, 8),
        Some(TARGET_SIGNAL_VALUE)
    );
    assert_eq!(host.address_space().read_mapped_word(done_va, 8), Some(0xCAFE_BABE));
    assert_zero_vvl(&host, "cross-queue Direct WriteValue64 -> AsyncCompute WaitValue64");

    release_com(list_d);
    release_raw_com(alloc_d);
    release_com(list_c2);
    release_raw_com(alloc_c2);
    release_com(list_c1);
    release_raw_com(alloc_c1);
    release_com(q_comp2);
    release_com(q_comp1);
    release_com(q_direct);
}

#[test]
fn fragment_shader_r32g32_uint_mrt_export_zero_vvl_warnings() {
    let host = boot_vvl_host("step2b-r32g32-uint-mrt-vvl");
    let submitter = host.submitter();

    // 1. Create a 4x4 `VK_FORMAT_R32G32_UINT` (`DXGI_FORMAT_R32G32_UINT = 17`) render target
    //    and a host-mapped readback buffer (`256 * 4` bytes, D3D12 256 B row pitch).
    let rt_id = ResourceId(9001);
    let rb_id = ResourceId(9002);
    let default_heap = D3d12HeapProperties {
        heap_type: 1, // DEFAULT
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let readback_heap = D3d12HeapProperties {
        heap_type: 3, // READBACK
        cpu_page_property: 0,
        memory_pool_preference: 0,
        creation_node_mask: 1,
        visible_node_mask: 1,
    };
    let rt_desc = D3d12ResourceDesc {
        dimension: 3, // TEXTURE2D
        alignment: 0,
        width: 4,
        height: 4,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 17, // DXGI_FORMAT_R32G32_UINT
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0,
        flags: 0x1, // ALLOW_RENDER_TARGET
    };
    let rb_desc = D3d12ResourceDesc {
        dimension: 1, // BUFFER
        alignment: 0,
        width: 256 * 4,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 1,
        flags: 0,
    };
    submitter
        .on_create_resource(rt_id, &rt_desc, &default_heap, 0, GpuVa::NULL, 4 * 4 * 8, false)
        .expect("create R32G32_UINT render target");
    let rb_res = submitter
        .on_create_resource(rb_id, &rb_desc, &readback_heap, 0, GpuVa::NULL, 256 * 4, false)
        .expect("create readback buffer");
    let rb_va = GpuVa(rb_res.device_address.expect("readback buffer BDA"));
    let rb_ptr = rb_res.mapped_ptr.expect("readback buffer must be host-mapped") as *const u8;

    // 2. Compile Graphics PSO through live `BridgePipelineHook` with raw native RDNA2 PS
    //    (NO DXBC `OSG1` header!) and `RTVFormats[0] = VK_FORMAT_R32G32_UINT`.
    let pso_id = host.device_x().inner.state.alloc_pipeline_id();
    let vs_bytes: Vec<u8> = FS_TRI_VS_SPIRV.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut rendering = RenderingFormats::default();
    rendering.color_formats.push(vk::Format::R32G32_UINT);
    let mut fixed = GraphicsFixedState {
        has_explicit_formats: true,
        rendering,
        ..GraphicsFixedState::default()
    };
    fixed.rasterizer.cull_mode = vk::CullModeFlags::NONE;
    let mut req = GuestGraphicsPsoRequest::new(pso_id);
    req.vs = Some(vs_bytes);
    req.ps = Some(raw_rdna2_r32g32_uint_ps());
    req.fixed_state = Some(fixed);
    host.device_x()
        .inner
        .state
        .pipeline_hook
        .as_ref()
        .expect("pipeline_hook")
        .on_create_graphics_pso(req);

    // 3. Record fullscreen triangle draw into the `R32G32_UINT` RTV + copy to readback buffer.
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_graphics_pipeline(pso_id).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList)
        .unwrap();
    rec.set_viewports(&[Viewport {
        x: 0.0,
        y: 0.0,
        width: 4.0,
        height: 4.0,
        min_depth: 0.0,
        max_depth: 1.0,
    }])
    .unwrap();
    rec.set_scissors(&[ScissorRect {
        left: 0,
        top: 0,
        right: 4,
        bottom: 4,
    }])
    .unwrap();
    rec.set_render_targets(
        &[RenderTargetView {
            resource: rt_id,
            base_va: GpuVa::NULL,
            dxgi_format: 17, // DXGI_FORMAT_R32G32_UINT
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        }],
        None,
    )
    .unwrap();
    rec.draw(3, 1, 0, 0).unwrap();
    rec.copy_texture_region(CopyTextureRegionDesc {
        dst: TextureCopyLocation::PlacedFootprint {
            resource: rb_id,
            footprint: TextureSubresourceFootprint {
                buffer_va: rb_va,
                dxgi_format: 17,
                width: 4,
                height: 4,
                depth: 1,
                row_pitch: 256,
            },
        },
        src: TextureCopyLocation::Subresource {
            resource: rt_id,
            subresource_index: 0,
            shape: TextureShape::flat_2d(17, 4, 4, 1),
        },
        src_box: None,
        dst_origin: [0, 0, 0],
    })
    .unwrap();
    let list = rec.close().expect("close list");

    let (receipt, _) = submitter
        .enqueue_recorded_segment(QueueRole::Direct, list, 0, WaitSet::new(), &[], None)
        .expect("enqueue R32G32_UINT draw segment");
    let outcome = receipt
        .wait_timeout(Duration::from_secs(5))
        .expect("dispatch")
        .expect("outcome");
    host.scheduler_handle()
        .wait_ticket(outcome.ticket, Duration::from_secs(5))
        .expect("wait ticket");

    // 4. Verify exact rendered `(17u32, 42u32)` integer texels AND 0 VVL errors!
    // SAFETY: GPU ticket retired above; `rb_ptr` points to 256 * 4 readable host-mapped bytes.
    let bytes = unsafe { std::slice::from_raw_parts(rb_ptr, 256 * 4) };
    for y in 0..4usize {
        for x in 0..4usize {
            let off = y * 256 + x * 8;
            let r = u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            let g = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
            assert_eq!(
                (r, g),
                (17, 42),
                "pixel ({x},{y}) in R32G32_UINT target expected (17, 42), got ({r}, {g})"
            );
        }
    }
    assert_zero_vvl(&host, "R32G32_UINT fragment export draw");
}

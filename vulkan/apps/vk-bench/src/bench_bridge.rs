//! Wave 3 GPU Benchmark Suite: End-to-End Runtime Integration Bridge (`vk-hle-bridge`).
//!
//! - `bridge/gpu_e2e_d3d12x_frame_loop`: Real `VulkanRuntimeHost` end-to-end Win64 COM frame loop:
//!   `ListX::Reset` -> `ClearRenderTargetView` + `CopyBufferRegion` -> `Close` ->
//!   `ExecuteCommandLists` -> `QueueScheduler` -> `LiveVulkanSubmitter` -> `vk-replay` ->
//!   `PresentX` 3-slot headless compose -> `FenceX` retire -> `AllocatorX::Reset`.
//! - `bridge/gpu_e2e_rdna2_compute_dispatch`: Real `VulkanRuntimeHost` compiling/caching a
//!   synthetic RDNA2 compute shader once outside timing, then measuring live `vk-scheduler` ->
//!   `LiveVulkanSubmitter` -> `vk-replay` compute dispatch + timeline wait round-trip.

use std::ffi::c_void;
use std::hint::black_box;
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use vk_backend::QueueRole;
use vk_cmd_ir::{CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, ResourceId};
use vk_d3d12x::{
    AllocatorXObject, ComPtr, ConsoleAbiEra, D3d12CommandQueueDesc, D3d12CpuDescriptorHandle,
    D3d12DescriptorHeapDesc, D3d12HeapProperties, D3d12Rect, D3d12RenderTargetViewDesc,
    D3d12ResourceDesc, D3d12XboxPresentParameters, D3d12XboxPresentPlaneParameters, DeviceXObject,
    DxgiSampleDesc, FenceXObject, Guid, HResult, HeapXObject, IID_ID3D12_COMMAND_ALLOCATOR,
    IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_DESCRIPTOR_HEAP, IID_ID3D12_FENCE,
    IID_ID3D12_GRAPHICS_COMMAND_LIST, IID_ID3D12_RESOURCE, ListXObject, PsoXObject, QueueXObject,
    ResourceXObject, S_OK, allocator_slots, device_slots, fence_slots, heap_slots, list_slots,
    queue_slots, vtable_fn,
};
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel};
use vk_pipelines::CompilePriority;
use vk_present::SurfaceExtent;
use vk_scheduler::WaitSet;

use crate::stats::{BenchConfig, BenchResult, TargetSpec, Throughput, measure_samples};

const SUITE_BRIDGE: &str = "bridge";
const BENCH_FRAME_LOOP: &str = "gpu_e2e_d3d12x_frame_loop";
const BENCH_RDNA2_DISPATCH: &str = "gpu_e2e_rdna2_compute_dispatch";

type CreateQueueFn = unsafe extern "win64" fn(
    *mut DeviceXObject,
    *const D3d12CommandQueueDesc,
    *const Guid,
    *mut *mut c_void,
) -> HResult;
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
type CreateFenceFn =
    unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult;
type AllocResetFn = unsafe extern "win64" fn(*mut AllocatorXObject) -> HResult;
type HeapCpuStartFn = unsafe extern "win64" fn(*mut HeapXObject) -> u64;
type ListResetFn =
    unsafe extern "win64" fn(*mut ListXObject, *mut AllocatorXObject, *mut PsoXObject) -> HResult;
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
type QueueSignalFn = unsafe extern "win64" fn(*mut QueueXObject, *mut FenceXObject, u64) -> HResult;
type QueuePresentXFn = unsafe extern "win64" fn(
    *mut QueueXObject,
    u32,
    *const D3d12XboxPresentPlaneParameters,
    *const D3d12XboxPresentParameters,
) -> HResult;
type FenceCompletedFn = unsafe extern "win64" fn(*mut FenceXObject) -> u64;
type FenceSetEventFn =
    unsafe extern "win64" fn(*mut FenceXObject, u64, *mut c_void) -> HResult;

/// Helper creating one committed D3D12-X resource and adopting ownership immediately in `ComPtr`.
fn create_committed_resource(
    dev: *mut DeviceXObject,
    create_res: CreateResFn,
    heap_props: &D3d12HeapProperties,
    desc: &D3d12ResourceDesc,
) -> ComPtr<vk_d3d12x::ResourceVtable, vk_d3d12x::ResourceXInner> {
    let mut raw: *mut c_void = ptr::null_mut();
    // SAFETY: `dev` is a live `DeviceXObject`; `create_res` is its `CREATE_COMMITTED_RESOURCE`
    // vtable entry; `heap_props`, `desc`, `IID_ID3D12_RESOURCE`, and `&mut raw` are valid.
    // On `S_OK`, `raw` is a newly created refcount-1 `ResourceXObject` adopted uniquely into `ComPtr`.
    unsafe {
        assert_eq!(
            create_res(
                dev,
                heap_props,
                0,
                desc,
                0,
                ptr::null(),
                &IID_ID3D12_RESOURCE,
                &mut raw,
            ),
            S_OK
        );
        ComPtr::from_raw_owned(raw.cast::<ResourceXObject>())
            .expect("CreateCommittedResource must return non-null ResourceXObject")
    }
}

fn bench_bridge_gpu_e2e_d3d12x_frame_loop(
    cfg: &BenchConfig,
    host: &VulkanRuntimeHost,
    results: &mut Vec<BenchResult>,
) {
    const COPY_BYTES: usize = 256;
    let dev = host.device_x_raw();
    let expected_bytes: Vec<u8> = (0..COPY_BYTES)
        .map(|i| ((i as u8).wrapping_mul(7)).wrapping_add(13))
        .collect();

    // SAFETY: `dev` is a live `DeviceXObject` owned by `host`; each `device_slots::*` constant
    // matches the exact `extern "win64"` signature in `vk-d3d12x` (`ConsoleAbiEra::Newer`).
    let (create_queue, create_alloc, create_list, create_heap, create_res, create_rtv, create_fence): (
        CreateQueueFn,
        CreateAllocFn,
        CreateListFn,
        CreateHeapFn,
        CreateResFn,
        CreateRtvFn,
        CreateFenceFn,
    ) = unsafe {
        (
            vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE),
            vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR),
            vtable_fn(dev, device_slots::CREATE_COMMAND_LIST),
            vtable_fn(dev, device_slots::CREATE_DESCRIPTOR_HEAP),
            vtable_fn(dev, device_slots::CREATE_COMMITTED_RESOURCE),
            vtable_fn(dev, device_slots::CREATE_RENDER_TARGET_VIEW),
            vtable_fn(dev, device_slots::CREATE_FENCE),
        )
    };

    // Each `Create*` call is adopted into its RAII `ComPtr` immediately so an assertion failure
    // or panic in any subsequent creation step cannot leak earlier COM objects.
    let q_desc = D3d12CommandQueueDesc {
        queue_type: 0,
        priority: 0,
        flags: 0,
        node_mask: 0,
    };
    let mut raw_queue: *mut c_void = ptr::null_mut();
    // SAFETY: `dev` and `q_desc` are valid; `S_OK` returns a unique refcount-1 `QueueXObject`.
    let queue = unsafe {
        assert_eq!(
            create_queue(dev, &q_desc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_queue),
            S_OK
        );
        ComPtr::from_raw_owned(raw_queue.cast::<QueueXObject>()).unwrap()
    };

    let mut raw_alloc: *mut c_void = ptr::null_mut();
    // SAFETY: `dev` is valid; `S_OK` returns a unique refcount-1 `AllocatorXObject`.
    let alloc = unsafe {
        assert_eq!(
            create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_alloc),
            S_OK
        );
        ComPtr::from_raw_owned(raw_alloc.cast::<AllocatorXObject>()).unwrap()
    };

    let mut raw_list: *mut c_void = ptr::null_mut();
    // SAFETY: `dev` and `alloc` are valid live COM objects; `S_OK` returns a unique `ListXObject`.
    let list = unsafe {
        assert_eq!(
            create_list(
                dev,
                0,
                0,
                alloc.as_void_ptr(),
                ptr::null_mut(),
                &IID_ID3D12_GRAPHICS_COMMAND_LIST,
                &mut raw_list,
            ),
            S_OK
        );
        ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap()
    };

    let heap_desc = D3d12DescriptorHeapDesc {
        heap_type: 2, // RTV
        num_descriptors: 4,
        flags: 0,
        node_mask: 0,
    };
    let mut raw_heap: *mut c_void = ptr::null_mut();
    // SAFETY: `dev` and `heap_desc` are valid; `S_OK` returns a unique refcount-1 `HeapXObject`.
    let rtv_heap = unsafe {
        assert_eq!(
            create_heap(dev, &heap_desc, &IID_ID3D12_DESCRIPTOR_HEAP, &mut raw_heap),
            S_OK
        );
        ComPtr::from_raw_owned(raw_heap.cast::<HeapXObject>()).unwrap()
    };
    // SAFETY: `rtv_heap` is live and `GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START` returns scalar u64.
    let rtv_handle = unsafe {
        let heap_cpu_start: HeapCpuStartFn = vtable_fn(
            rtv_heap.as_raw(),
            heap_slots::GET_CPU_DESCRIPTOR_HANDLE_FOR_HEAP_START,
        );
        D3d12CpuDescriptorHandle {
            ptr: heap_cpu_start(rtv_heap.as_raw()),
        }
    };
    assert_ne!(rtv_handle.ptr, 0);

    let heap_props = D3d12HeapProperties {
        heap_type: 1, // DEFAULT
        ..D3d12HeapProperties::default()
    };
    let buf_desc = D3d12ResourceDesc {
        dimension: 1, // BUFFER
        alignment: 0,
        width: 512,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 0,
        sample_desc: DxgiSampleDesc {
            count: 1,
            quality: 0,
        },
        layout: 1, // ROW_MAJOR
        flags: 0,
    };
    let src_res = create_committed_resource(dev, create_res, &heap_props, &buf_desc);
    let dst_res = create_committed_resource(dev, create_res, &heap_props, &buf_desc);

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
    let rtv_res = create_committed_resource(dev, create_res, &heap_props, &tex_desc);

    // Populate guest source buffer backing (bounds-checked) and bind all 3 COM resources into Vulkan.
    // SAFETY: `src_res`, `dst_res`, and `rtv_res` are live uniquely owned `ComPtr<ResourceXObject>`s
    // with no concurrent writers; `backing.len() >= expected_bytes.len()` is asserted before
    // `ptr::copy_nonoverlapping`, and `expected_bytes` is a disjoint heap `Vec`.
    unsafe {
        let backing = (*src_res.as_raw())
            .inner
            .backing
            .as_ref()
            .expect("DEFAULT buffer ResourceXObject must own host backing");
        assert!(
            backing.len() >= expected_bytes.len(),
            "src buffer backing ({}B) smaller than COPY_BYTES ({}B)",
            backing.len(),
            expected_bytes.len()
        );
        ptr::copy_nonoverlapping(
            expected_bytes.as_ptr(),
            backing.as_mut_ptr(),
            expected_bytes.len(),
        );
        host.bind_d3d12_buffer(&*src_res.as_raw())
            .expect("bind src buffer");
        host.bind_d3d12_buffer(&*dst_res.as_raw())
            .expect("bind dst buffer");
        host.bind_d3d12_render_target(&*rtv_res.as_raw())
            .expect("bind rtv texture");
        create_rtv(dev, rtv_res.as_raw(), ptr::null(), rtv_handle);
    }

    let mut raw_fence: *mut c_void = ptr::null_mut();
    // SAFETY: `dev` is valid; `S_OK` returns a unique refcount-1 `FenceXObject`.
    let fence = unsafe {
        assert_eq!(
            create_fence(dev, 0, 0, &IID_ID3D12_FENCE, &mut raw_fence),
            S_OK
        );
        ComPtr::from_raw_owned(raw_fence.cast::<FenceXObject>()).unwrap()
    };

    // Resolve COM vtable entries using `ConsoleAbiEra::Newer.queue_slot(...)` (no hardcoded +2).
    let abi_era = ConsoleAbiEra::Newer;
    // SAFETY: All COM objects (`alloc`, `list`, `queue`, `fence`) are live `ComPtr`s whose
    // vtable layouts match `ConsoleAbiEra::Newer`; list starts open and is closed cleanly here.
    let (
        alloc_reset,
        list_reset,
        list_clear_rtv,
        list_copy_buf,
        list_close,
        queue_exec,
        queue_signal,
        queue_present_x,
        fence_set_event,
        fence_completed,
    ) = unsafe {
        let alloc_reset: AllocResetFn = vtable_fn(alloc.as_raw(), allocator_slots::RESET);
        let list_reset: ListResetFn = vtable_fn(list.as_raw(), list_slots::RESET);
        let list_clear_rtv: ListClearRtvFn =
            vtable_fn(list.as_raw(), list_slots::CLEAR_RENDER_TARGET_VIEW);
        let list_copy_buf: ListCopyBufFn =
            vtable_fn(list.as_raw(), list_slots::COPY_BUFFER_REGION);
        let list_close: ListCloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        let queue_exec: QueueExecFn =
            vtable_fn(queue.as_raw(), queue_slots::EXECUTE_COMMAND_LISTS);
        let queue_signal: QueueSignalFn =
            vtable_fn(queue.as_raw(), abi_era.queue_slot(queue_slots::OLDER_SIGNAL));
        let queue_present_x: QueuePresentXFn = vtable_fn(
            queue.as_raw(),
            abi_era.queue_slot(queue_slots::OLDER_PRESENT_X),
        );
        let fence_set_event: FenceSetEventFn =
            vtable_fn(fence.as_raw(), fence_slots::SET_EVENT_ON_COMPLETION);
        let fence_completed: FenceCompletedFn =
            vtable_fn(fence.as_raw(), fence_slots::GET_COMPLETED_VALUE);

        // Close freshly created list so every frame begins uniformly with `ListX::Reset`.
        assert_eq!(list_close(list.as_raw()), S_OK);
        (
            alloc_reset,
            list_reset,
            list_clear_rtv,
            list_copy_buf,
            list_close,
            queue_exec,
            queue_signal,
            queue_present_x,
            fence_set_event,
            fence_completed,
        )
    };

    let plane_resources = [rtv_res.as_void_ptr()];
    let present_params = D3d12XboxPresentParameters {
        immediate_threshold_percent: 100.0,
        ..D3d12XboxPresentParameters::default()
    };

    let run_one_frame = |frame_seq: u64| {
        let r = ((frame_seq & 0xFF) as f32) / 255.0;
        let clear_color = [r, 0.25, 0.75, 1.0];
        let plane = D3d12XboxPresentPlaneParameters {
            token: frame_seq,
            resource_count: 1,
            pp_resources: plane_resources.as_ptr(),
            ..D3d12XboxPresentPlaneParameters::default()
        };

        // SAFETY: All COM objects (`alloc`, `list`, `src_res`, `dst_res`, `rtv_res`, `queue`,
        // `fence`) are live RAII `ComPtr`s with no concurrent access; `&*list.as_raw()` is valid
        // for `execute_d3d12_list`; `alloc_reset` runs strictly after `fence_set_event` retires.
        let outcomes = unsafe {
            assert_eq!(
                list_reset(list.as_raw(), alloc.as_raw(), ptr::null_mut()),
                S_OK
            );
            list_clear_rtv(
                list.as_raw(),
                rtv_handle,
                black_box(&clear_color),
                0,
                ptr::null(),
            );
            list_copy_buf(
                list.as_raw(),
                dst_res.as_raw(),
                16,
                src_res.as_raw(),
                0,
                COPY_BYTES as u64,
            );
            assert_eq!(list_close(list.as_raw()), S_OK);

            let outcomes = host
                .execute_d3d12_list(QueueRole::Direct, &*list.as_raw())
                .expect("execute_d3d12_list");

            let lists_arr = [list.as_raw()];
            queue_exec(queue.as_raw(), 1, lists_arr.as_ptr());
            assert_eq!(queue_signal(queue.as_raw(), fence.as_raw(), frame_seq), S_OK);
            assert_eq!(
                queue_present_x(queue.as_raw(), 1, &plane, &present_params),
                S_OK
            );
            assert_eq!(
                fence_set_event(fence.as_raw(), frame_seq, ptr::null_mut()),
                S_OK
            );
            assert_eq!(fence_completed(fence.as_raw()), frame_seq);
            assert_eq!(alloc_reset(alloc.as_raw()), S_OK);
            outcomes
        };
        let present_stats = host.flush_present().expect("flush PresentWorker");
        (outcomes, present_stats)
    };

    // Pre-loop dry run outside timing verifying both `ClearRenderTargetView` and `CopyBufferRegion`
    // replayed onto the GPU (`clears == 1`, `copies == 1`) before timed iterations begin.
    let mut frame_seq = 1u64;
    let (dry_outcomes, _) = run_one_frame(frame_seq);
    assert_eq!(dry_outcomes.len(), 1);
    assert_eq!(
        dry_outcomes[0].replay_stats.clears, 1,
        "ClearRenderTargetView must replay 1 clear"
    );
    assert_eq!(
        dry_outcomes[0].replay_stats.copies, 1,
        "CopyBufferRegion must replay 1 copy"
    );
    drop(dry_outcomes);

    let (warmup, iters) = cfg.resolve_counts(2, 20);
    let stats = measure_samples(warmup, iters, 1.0, || {
        frame_seq = frame_seq.wrapping_add(1);
        // Return owned outputs so drops occur strictly after `start.elapsed()`.
        run_one_frame(frame_seq)
    });

    // Post-loop correctness verification outside timing.
    // SAFETY: `dst_res` is live and its Vulkan buffer was written by `CopyBufferRegion`.
    let dst_id = unsafe { (*dst_res.as_raw()).inner.id };
    let readback = host
        .submitter()
        .read_buffer_bytes(dst_id, 16, COPY_BYTES)
        .expect("readback CopyBufferRegion dst");
    assert_eq!(
        readback, expected_bytes,
        "GPU CopyBufferRegion output must match guest source bytes"
    );
    assert!(
        host.composed_present_count() >= (1 + warmup + iters) as u64,
        "PresentX must compose every frame through 3-slot ComposeRing"
    );

    // Keep `_rtv_heap` alive until all COM commands referencing `rtv_handle` have finished.
    drop(rtv_heap);

    let fps = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_BRIDGE,
        BENCH_FRAME_LOOP,
        stats,
        Throughput::Fps(fps),
        TargetSpec::max_mean_ms(16.6),
        format!(
            "COM Reset->ClearRTV+Copy({COPY_BYTES}B)->Close->Exec->Replay->PresentX(64x64 3-slot)->Fence+AllocReset"
        ),
    ));
}

fn bench_bridge_gpu_e2e_rdna2_compute_dispatch(
    cfg: &BenchConfig,
    host: &VulkanRuntimeHost,
    results: &mut Vec<BenchResult>,
) {
    // Compile & cache the synthetic RDNA2 compute shader ONCE outside timing.
    let (cs_pso_id, _cs_pso) = host
        .compile_online_rdna2_compute(
            "bench_rdna2_lane_writer",
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile synthetic RDNA2 compute PSO");

    let cs_buf_id = ResourceId(9_001);
    let cs_binding = host
        .submitter()
        .create_host_bda_buffer(cs_buf_id, 256, GpuVa(0x0100_0000))
        .expect("create host-visible BDA buffer for compute dispatch");
    // Explicitly zero freshly allocated `VkDeviceMemory` so readback proves GPU writes.
    host.submitter()
        .write_buffer_bytes(cs_buf_id, 0, &[0u8; 256])
        .expect("zero compute BDA buffer");

    let magic_base: u32 = 0xBEEF_4000;
    let bda = cs_binding.device_address;
    let cs_pc = [bda as u32, (bda >> 32) as u32, magic_base];

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(cs_pso_id).unwrap();
    rec.set_root_data(PipelineBindPoint::Compute, 0, &cs_pc)
        .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let cs_list = rec.close().expect("close RDNA2 compute command list");
    let sched_handle = host.scheduler_handle();

    let (warmup, iters) = cfg.resolve_counts(3, 30);
    let stats = measure_samples(warmup, iters, 1.0, || {
        let outcomes = host
            .submitter()
            .submit_recorded_list(
                QueueRole::Direct,
                black_box(Arc::clone(&cs_list)),
                WaitSet::new(),
                &[],
            )
            .expect("submit RDNA2 compute dispatch");
        let ticket = outcomes
            .last()
            .expect("compute submit produces segment")
            .dispatch
            .ticket;
        let retired = sched_handle
            .wait_ticket(ticket, Duration::from_secs(5))
            .expect("wait_ticket for compute dispatch");
        assert!(retired, "RDNA2 compute dispatch must retire before timeout");
        // Return owned outcomes so drops occur strictly after `start.elapsed()`.
        (outcomes, retired)
    });

    // Post-loop GPU output verification outside timing: prove all 32 lanes executed on the GPU.
    let readback = host
        .submitter()
        .read_buffer_bytes(cs_buf_id, 0, 32 * 4)
        .expect("readback RDNA2 compute BDA output");
    for lane in 0..32u32 {
        let off = (lane as usize) * 4;
        let word = u32::from_le_bytes(readback[off..off + 4].try_into().unwrap());
        assert_eq!(
            word,
            magic_base + lane,
            "RDNA2 compute lane {lane} output mismatch"
        );
    }

    let ops = if stats.mean_ns > 0.0 {
        1e9 / stats.mean_ns
    } else {
        0.0
    };
    results.push(BenchResult::from_stats(
        SUITE_BRIDGE,
        BENCH_RDNA2_DISPATCH,
        stats,
        Throughput::OpsPerSec(ops),
        TargetSpec::max_mean_ms(10.0),
        "cached RDNA2->SPIR-V CS -> LiveVulkanSubmitter -> vk-replay -> vk-scheduler timeline wait (32 lanes verified)",
    ));
}

/// Runs the `"bridge"` (`vk-hle-bridge`) GPU benchmark suite after any shared `GpuContext`
/// device has been shut down, verifying idle retirement and 0 VVL errors on the host's
/// `VulkanInstance` after deterministic teardown.
pub fn run(
    cfg: &BenchConfig,
    gpu_available: bool,
    results: &mut Vec<BenchResult>,
) -> Result<u64, String> {
    crate::bench_wave8b::run_cpu_only(cfg, results);

    let run_frame_loop = cfg.matches(SUITE_BRIDGE, BENCH_FRAME_LOOP);
    let run_rdna2_dispatch = cfg.matches(SUITE_BRIDGE, BENCH_RDNA2_DISPATCH);
    let run_wave8b_gpu = crate::bench_wave8b::needs_gpu(cfg);
    if !run_frame_loop && !run_rdna2_dispatch && !run_wave8b_gpu {
        return Ok(0);
    }

    if !gpu_available {
        if run_frame_loop {
            results.push(BenchResult::skipped(
                SUITE_BRIDGE,
                BENCH_FRAME_LOOP,
                "GPU disabled (--no-gpu or unavailable)",
            ));
        }
        if run_rdna2_dispatch {
            results.push(BenchResult::skipped(
                SUITE_BRIDGE,
                BENCH_RDNA2_DISPATCH,
                "GPU disabled (--no-gpu or unavailable)",
            ));
        }
        crate::bench_wave8b::push_gpu_skipped(cfg, results);
        return Ok(0);
    }

    let host = VulkanRuntimeHost::new_headless(RuntimeConfig {
        app_name: "vk-bench-bridge".to_owned(),
        surface_extent: SurfaceExtent::new(64, 64),
        enable_capture_readback: false,
        ..RuntimeConfig::default()
    })
    .map_err(|e| format!("VulkanRuntimeHost::new_headless failed: {e}"))?;

    if run_frame_loop {
        bench_bridge_gpu_e2e_d3d12x_frame_loop(cfg, &host, results);
    }
    if run_rdna2_dispatch {
        bench_bridge_gpu_e2e_rdna2_compute_dispatch(cfg, &host, results);
    }
    if run_wave8b_gpu {
        crate::bench_wave8b::run_gpu(cfg, &host, results);
    }

    let wait_res = host.wait_idle(Duration::from_secs(5));
    let inst = Arc::clone(host.instance());
    drop(host);

    let errs = inst.validation_error_count();
    if errs > 0 {
        return Err(format!(
            "VVL reported {errs} validation error(s) in vk-hle-bridge suite: {:?}",
            inst.validation_errors()
        ));
    }
    match wait_res {
        Ok(true) => Ok(errs),
        Ok(false) => Err("VulkanRuntimeHost::wait_idle timed out after 5s".to_owned()),
        Err(err) => Err(format!("VulkanRuntimeHost::wait_idle failed: {err}")),
    }
}

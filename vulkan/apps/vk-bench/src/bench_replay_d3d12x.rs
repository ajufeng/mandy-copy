//! Suites 6 & 7: Xbox D3D12-X COM ABI (`vk-d3d12x`) and Vulkan Replay Engine (`vk-replay`).
//!
//! - `d3d12x/com_record_1k_draws`: `extern "win64"` COM vtable 1k-draw loop + 0-alloc check.
//! - `d3d12x/device_resource_alloc_info`: Slot 25 PC+Xbox `sret` + Slot 13 `CheckFeatureSupport`.
//! - `d3d12x/execute_command_lists_handoff`: `QueueX::ExecuteCommandLists` -> `QueueScheduler`.
//! - `replay/gpu_encode_1k_draws_barriers`: `ReplayRecorder` 1k draws + `sync2` barriers on GPU.
//! - `replay/gpu_indirect_clamp_and_predication`: GPU `ExecuteIndirect` clamp + 64-bit
//!   `SetPredication` + `BreadcrumbRing` snapshot round-trip.

use std::cell::RefCell;
use std::ffi::c_void;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use vk_backend::{BindlessConfig, PipelineLayoutMode, QueueRole, UnifiedPipelineLayout, VulkanDevice};
use vk_cmd_ir::{
    BarrierAccess, BarrierSync, CommandListType, CommandRecorder, CommandSignatureId,
    ExecuteIndirectDesc, GpuVa, IndirectCommandKind, PipelineBindPoint, PipelineId, PredicationOp,
    PrimitiveTopology, RenderTargetView, ResourceBarrier, ResourceId, ScissorRect, SliceRef,
    Viewport,
};
use vk_d3d12x::{
    AllocatorXObject, ComPtr, ConsoleAbiEra, D3d12CommandQueueDesc, D3d12ResourceAllocationInfo,
    D3d12ResourceDesc, DeviceRuntimeConfig, DeviceXObject, DxgiSampleDesc, FenceXObject, Guid,
    HResult, IID_ID3D12_COMMAND_ALLOCATOR, IID_ID3D12_COMMAND_QUEUE, IID_ID3D12_FENCE1,
    IID_ID3D12_GRAPHICS_COMMAND_LIST6_X, ListXObject, PsoXObject, QueueXObject, S_OK,
    create_device_x, device_slots, fence_slots, list_slots, queue_slots, vtable_fn,
};
use vk_memory::select_memory_type;
use vk_pipelines::dynamic_states_for_caps;
use vk_replay::{
    OwnedBdaBuffer, ReplayBufferBinding, ReplayContext, ReplayImageBinding, ReplayImageView,
    ReplayPipelineEntry, ReplayRecorder, ReplayResourceTable,
};
use vk_scheduler::{QueueScheduler, SchedulerConfig, SchedulerHandle, SubmitWork};

use crate::stats::{
    AllocTracker, BenchConfig, BenchResult, GpuContext, TargetSpec, TargetStatus, Throughput,
    measure_samples, measure_with_setup,
};

const SUITE_D3D12X: &str = "d3d12x";
const SUITE_REPLAY: &str = "replay";
const DRAWS_1K: usize = 1_000;

/// Fullscreen triangle vertex shader (SPIR-V 1.5, zero vertex buffers).
#[rustfmt::skip]
const BENCH_FS_TRI_VS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x0000002a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x00000018, 0x0000001c, 0x00030047, 0x00000016, 0x00000002, 0x00050048, 0x00000016, 0x00000000, 0x0000000b, 0x00000000, 0x00050048,
    0x00000016, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x00000016, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x00000016, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x0000001c,
    0x0000000b, 0x0000002a, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040015, 0x00000008,
    0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000003, 0x0004001c, 0x0000000a, 0x00000007, 0x00000009, 0x00040020, 0x0000000b, 0x00000007, 0x0000000a, 0x0004002b, 0x00000006,
    0x0000000d, 0xbf800000, 0x0005002c, 0x00000007, 0x0000000e, 0x0000000d, 0x0000000d, 0x0004002b, 0x00000006, 0x0000000f, 0x40400000, 0x0005002c, 0x00000007, 0x00000010, 0x0000000f, 0x0000000d,
    0x0005002c, 0x00000007, 0x00000011, 0x0000000d, 0x0000000f, 0x0006002c, 0x0000000a, 0x00000012, 0x0000000e, 0x00000010, 0x00000011, 0x00040017, 0x00000013, 0x00000006, 0x00000004, 0x0004002b,
    0x00000008, 0x00000014, 0x00000001, 0x0004001c, 0x00000015, 0x00000006, 0x00000014, 0x0006001e, 0x00000016, 0x00000013, 0x00000006, 0x00000015, 0x00000015, 0x00040020, 0x00000017, 0x00000003,
    0x00000016, 0x0004003b, 0x00000017, 0x00000018, 0x00000003, 0x00040015, 0x00000019, 0x00000020, 0x00000001, 0x0004002b, 0x00000019, 0x0000001a, 0x00000000, 0x00040020, 0x0000001b, 0x00000001,
    0x00000019, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000001, 0x0004002b, 0x00000019, 0x0000001e, 0x00000003, 0x00040020, 0x00000020, 0x00000007, 0x00000007, 0x0004002b, 0x00000006, 0x00000023,
    0x00000000, 0x0004002b, 0x00000006, 0x00000024, 0x3f800000, 0x00040020, 0x00000028, 0x00000003, 0x00000013, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003b, 0x0000000b, 0x0000000c, 0x00000007, 0x0003003e, 0x0000000c, 0x00000012, 0x0004003d, 0x00000019, 0x0000001d, 0x0000001c, 0x0005008b, 0x00000019, 0x0000001f, 0x0000001d, 0x0000001e,
    0x00050041, 0x00000020, 0x00000021, 0x0000000c, 0x0000001f, 0x0004003d, 0x00000007, 0x00000022, 0x00000021, 0x00050051, 0x00000006, 0x00000025, 0x00000022, 0x00000000, 0x00050051, 0x00000006,
    0x00000026, 0x00000022, 0x00000001, 0x00070050, 0x00000013, 0x00000027, 0x00000025, 0x00000026, 0x00000023, 0x00000024, 0x00050041, 0x00000028, 0x00000029, 0x00000018, 0x0000001a, 0x0003003e,
    0x00000029, 0x00000027, 0x000100fd, 0x00010038,
];

/// Push-constant `vec4 color` fragment shader (offset 0..16, SPIR-V 1.5).
#[rustfmt::skip]
const BENCH_COLOR_FS_SPIRV: &[u32] = &[
    0x07230203, 0x00010500, 0x000d000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a,
    0x00000002, 0x00050048, 0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007,
    0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000009,
    0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000009, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000009,
    0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011,
    0x00000010, 0x0003003e, 0x00000009, 0x00000011, 0x000100fd, 0x00010038,
];

// ============================================================================
// Suite 6: Xbox D3D12-X COM ABI (`vk-d3d12x`)
// ============================================================================

type CreateQueueFn = unsafe extern "win64" fn(*mut DeviceXObject, *const D3d12CommandQueueDesc, *const Guid, *mut *mut c_void) -> HResult;
type CreateAllocFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, *const Guid, *mut *mut c_void) -> HResult;
type CreateListFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, u32, *mut c_void, *mut PsoXObject, *const Guid, *mut *mut c_void) -> HResult;
type CreateFenceFn = unsafe extern "win64" fn(*mut DeviceXObject, u64, u32, *const Guid, *mut *mut c_void) -> HResult;
type CheckFeatureFn = unsafe extern "win64" fn(*mut DeviceXObject, u32, *mut c_void, u32) -> HResult;
type AllocInfoPcFn = unsafe extern "win64" fn(*mut DeviceXObject, *mut D3d12ResourceAllocationInfo, u32, u32, *const D3d12ResourceDesc) -> *mut D3d12ResourceAllocationInfo;
type AllocInfoXboxFn = unsafe extern "win64" fn(*mut D3d12ResourceAllocationInfo, *mut DeviceXObject, u32, u32, *const D3d12ResourceDesc) -> *mut D3d12ResourceAllocationInfo;
type ListCloseFn = unsafe extern "win64" fn(*mut ListXObject) -> HResult;
type ListResetFn = unsafe extern "win64" fn(*mut ListXObject, *mut AllocatorXObject, *mut PsoXObject) -> HResult;
type ListTopoFn = unsafe extern "win64" fn(*mut ListXObject, u32);
type ListDrawFn = unsafe extern "win64" fn(*mut ListXObject, u32, u32, u32, u32);
type QueueExecFn = unsafe extern "win64" fn(*mut QueueXObject, u32, *const *mut ListXObject);
type QueueSignalFn = unsafe extern "win64" fn(*mut QueueXObject, *mut FenceXObject, u64) -> HResult;
type FenceSlot12Fn = unsafe extern "win64" fn(*mut FenceXObject, u64, *const c_void, u32) -> *const AtomicU64;

fn bench_d3d12x_com_record_1k_draws(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_D3D12X, "com_record_1k_draws") { return; }
    let dev_ptr = create_device_x(DeviceRuntimeConfig { abi_era: ConsoleAbiEra::Newer, ..Default::default() });
    let dev = dev_ptr.as_raw();
    // SAFETY: `dev` is a live `DeviceXObject`; vtable slots match `vk-d3d12x::abi`.
    let (alloc, list, set_topo, draw, close, reset) = unsafe {
        let create_alloc: CreateAllocFn = vtable_fn(dev, device_slots::CREATE_COMMAND_ALLOCATOR);
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let (mut raw_alloc, mut raw_list) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(create_alloc(dev, 0, &IID_ID3D12_COMMAND_ALLOCATOR, &mut raw_alloc), S_OK);
        let alloc = ComPtr::from_raw_owned(raw_alloc.cast::<AllocatorXObject>()).unwrap();
        assert_eq!(create_list(dev, 0, 0, alloc.as_void_ptr(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST6_X, &mut raw_list), S_OK);
        let list = ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap();
        let set_topo: ListTopoFn = vtable_fn(list.as_raw(), list_slots::IA_SET_PRIMITIVE_TOPOLOGY);
        let draw: ListDrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let close: ListCloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        let reset: ListResetFn = vtable_fn(list.as_raw(), list_slots::RESET);
        (alloc, list, set_topo, draw, close, reset)
    };
    let (list_raw, alloc_raw) = (list.as_raw(), alloc.as_raw());
    // Warm internal CommandArena + CommandRecorder recycle pool (2 cycles so `last_closed` drops
    // its prior snapshot into the recycle pool), then assert 0 heap allocations during 1k draws.
    // SAFETY: `list_raw` and `alloc_raw` are live COM objects; list starts open.
    let steady_allocs = unsafe {
        for cycle in 0..2 {
            if cycle > 0 {
                assert_eq!(reset(list_raw, alloc_raw, std::ptr::null_mut()), S_OK);
            }
            set_topo(list_raw, 4);
            for d in 0..DRAWS_1K as u32 { draw(list_raw, 3, 1, d, 0); }
            assert_eq!(close(list_raw), S_OK);
        }
        assert_eq!(reset(list_raw, alloc_raw, std::ptr::null_mut()), S_OK);
        let tracker = AllocTracker::start();
        set_topo(list_raw, 4);
        for d in 0..DRAWS_1K as u32 { draw(list_raw, 3, 1, black_box(d), 0); }
        let counts = tracker.counts();
        drop(tracker);
        assert_eq!(close(list_raw), S_OK);
        counts
    };
    struct CloseGuard(*mut ListXObject, ListCloseFn);
    impl Drop for CloseGuard {
        fn drop(&mut self) {
            // SAFETY: `self.0` is open and live for the duration of this benchmark.
            unsafe { let _ = (self.1)(self.0); }
        }
    }
    let (warmup, iters) = cfg.resolve_counts(5, 100);
    let stats = measure_with_setup(
        warmup, iters, DRAWS_1K as f64,
        |_| {
            // SAFETY: `list_raw` is closed after every iteration; reset is unmeasured.
            unsafe { assert_eq!(reset(list_raw, alloc_raw, std::ptr::null_mut()), S_OK); }
        },
        |_| {
            // SAFETY: `list_raw` is open for `extern "win64"` COM vtable recording.
            unsafe {
                set_topo(list_raw, 4);
                for d in 0..DRAWS_1K as u32 { draw(list_raw, 3, 1, d, 0); }
            }
            CloseGuard(list_raw, close)
        },
    );

    let draws_per_sec = if stats.mean_ns > 0.0 { 1e9 / stats.mean_ns } else { 0.0 };
    let status = if steady_allocs.is_zero() && stats.p50_ns < 500.0 { TargetStatus::Pass } else { TargetStatus::Warn };
    results.push(BenchResult::from_stats(
        SUITE_D3D12X, "com_record_1k_draws", stats, Throughput::DrawsPerSec(draws_per_sec),
        TargetSpec::Explicit { label: "0 allocs & < 500 ns/draw".to_owned(), status },
        format!("extern \"win64\" COM vtable 1k draws; steady allocs={} ({} B)", steady_allocs.allocs + steady_allocs.reallocs, steady_allocs.bytes),
    ));
}

fn bench_d3d12x_device_resource_alloc_info(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_D3D12X, "device_resource_alloc_info") {
        return;
    }

    const BATCH: usize = 64;
    let dev_ptr = create_device_x(DeviceRuntimeConfig::default());
    let dev = dev_ptr.as_raw();

    // SAFETY: `dev` is a live `DeviceXObject`; slot 25 handles both PC and Xbox `sret`.
    let (alloc_pc, alloc_xbox, check_feat) = unsafe {
        let alloc_pc: AllocInfoPcFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);
        let alloc_xbox: AllocInfoXboxFn = vtable_fn(dev, device_slots::GET_RESOURCE_ALLOCATION_INFO);
        let check_feat: CheckFeatureFn = vtable_fn(dev, device_slots::CHECK_FEATURE_SUPPORT);
        (alloc_pc, alloc_xbox, check_feat)
    };

    let d16s8 = D3d12ResourceDesc {
        dimension: 3, alignment: 0, width: 1920, height: 1080, depth_or_array_size: 1,
        mip_levels: 1, format: 118, sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0, flags: 2,
    };
    let rgba8 = D3d12ResourceDesc {
        dimension: 3, alignment: 0, width: 1024, height: 1024, depth_or_array_size: 1,
        mip_levels: 5, format: 28, sample_desc: DxgiSampleDesc { count: 1, quality: 0 },
        layout: 0, flags: 1,
    };

    let (warmup, iters) = cfg.resolve_counts(10, 400);
    let stats = measure_samples(warmup, iters, (BATCH * 4) as f64, || {
        let (mut acc, mut ai_pc, mut ai_xbox) = (
            0u64,
            D3d12ResourceAllocationInfo::default(),
            D3d12ResourceAllocationInfo::default(),
        );
        let (mut opts_buf, mut arch_buf) = ([0u32; 16], [0u32; 4]);
        for _ in 0..BATCH {
            // SAFETY: Valid stack buffers & live `DeviceXObject` for PC+Xbox sret & feature checks.
            unsafe {
                let p1 = alloc_pc(dev, &mut ai_pc, 0, 1, &d16s8);
                let p2 = alloc_xbox(&mut ai_xbox, dev, 0, 1, &rgba8);
                let h1 = check_feat(dev, 0, opts_buf.as_mut_ptr().cast::<c_void>(), 64);
                let h2 = check_feat(dev, 1, arch_buf.as_mut_ptr().cast::<c_void>(), 16);
                debug_assert_eq!(p1, &raw mut ai_pc);
                debug_assert_eq!(p2, &raw mut ai_xbox);
                debug_assert_eq!(h1, S_OK);
                debug_assert_eq!(h2, S_OK);
            }
            acc = acc
                .wrapping_add(ai_pc.size_in_bytes)
                .wrapping_add(ai_xbox.size_in_bytes)
                .wrapping_add(u64::from(opts_buf[15]))
                .wrapping_add(u64::from(arch_buf[2]));
        }
        acc
    });

    let ops = if stats.mean_ns > 0.0 { 1e9 / stats.mean_ns } else { 0.0 };
    results.push(BenchResult::from_stats(
        SUITE_D3D12X, "device_resource_alloc_info", stats, Throughput::OpsPerSec(ops),
        TargetSpec::max_p50_ns(500.0),
        "Slot 25 PC+Xbox sret GetResourceAllocationInfo + Slot 13 CheckFeatureSupport",
    ));
}

fn bench_d3d12x_execute_command_lists_handoff(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    if !cfg.matches(SUITE_D3D12X, "execute_command_lists_handoff") {
        return;
    }

    let scheduler = QueueScheduler::spawn_mock(SchedulerConfig {
        max_frames: 64,
        credit_capacity: 256,
        mock_auto_retire: true,
        ..SchedulerConfig::default()
    })
    .expect("spawn mock QueueScheduler");
    let dev_ptr = create_device_x(DeviceRuntimeConfig {
        abi_era: ConsoleAbiEra::Newer,
        scheduler: Some(scheduler.handle()),
        ..Default::default()
    });
    let dev = dev_ptr.as_raw();

    // SAFETY: Creating QueueX, ListX, and FenceX through live `DeviceXObject` vtable slots.
    let (queue, list, fence, exec_lists, q_signal, fence_word) = unsafe {
        let create_queue: CreateQueueFn = vtable_fn(dev, device_slots::CREATE_COMMAND_QUEUE);
        let create_list: CreateListFn = vtable_fn(dev, device_slots::CREATE_COMMAND_LIST);
        let create_fence: CreateFenceFn = vtable_fn(dev, device_slots::CREATE_FENCE);

        let qdesc = D3d12CommandQueueDesc::default();
        let mut raw_q = std::ptr::null_mut();
        assert_eq!(create_queue(dev, &qdesc, &IID_ID3D12_COMMAND_QUEUE, &mut raw_q), S_OK);
        let queue = ComPtr::from_raw_owned(raw_q.cast::<QueueXObject>()).unwrap();

        let mut raw_list = std::ptr::null_mut();
        assert_eq!(
            create_list(dev, 0, 0, std::ptr::null_mut(), std::ptr::null_mut(), &IID_ID3D12_GRAPHICS_COMMAND_LIST6_X, &mut raw_list),
            S_OK
        );
        let list = ComPtr::from_raw_owned(raw_list.cast::<ListXObject>()).unwrap();
        let set_topo: ListTopoFn = vtable_fn(list.as_raw(), list_slots::IA_SET_PRIMITIVE_TOPOLOGY);
        let draw: ListDrawFn = vtable_fn(list.as_raw(), list_slots::DRAW_INSTANCED);
        let close: ListCloseFn = vtable_fn(list.as_raw(), list_slots::CLOSE);
        set_topo(list.as_raw(), 4);
        for d in 0..16u32 {
            draw(list.as_raw(), 3, 1, d, 0);
        }
        assert_eq!(close(list.as_raw()), S_OK);

        let mut raw_fence = std::ptr::null_mut();
        assert_eq!(create_fence(dev, 0, 0, &IID_ID3D12_FENCE1, &mut raw_fence), S_OK);
        let fence = ComPtr::from_raw_owned(raw_fence.cast::<FenceXObject>()).unwrap();
        let slot12: FenceSlot12Fn = vtable_fn(fence.as_raw(), fence_slots::GET_COMPLETED_VALUE_ADDRESS);
        let word_ptr = slot12(fence.as_raw(), 0, std::ptr::null(), 0);
        assert!(!word_ptr.is_null());

        let exec_lists: QueueExecFn = vtable_fn(queue.as_raw(), queue_slots::EXECUTE_COMMAND_LISTS);
        let q_signal: QueueSignalFn = vtable_fn(
            queue.as_raw(),
            ConsoleAbiEra::Newer.queue_slot(queue_slots::OLDER_SIGNAL),
        );
        (queue, list, fence, exec_lists, q_signal, word_ptr)
    };

    let (q_raw, list_ptrs) = (queue.as_raw(), [list.as_raw()]);
    let (warmup, iters) = cfg.resolve_counts(10, 400);
    let stats = measure_samples(warmup, iters, 1.0, || {
        // SAFETY: `q_raw` and `list_ptrs[0]` are live COM objects; `list` is closed.
        unsafe { exec_lists(q_raw, 1, list_ptrs.as_ptr()) };
        queue.inner.submitted_lists.load(Ordering::Relaxed)
    });

    // Drain via FenceX Slot 12 before shutting down mock scheduler.
    // SAFETY: `q_raw`, `fence`, and `fence_word` stay valid until `scheduler.shutdown()`.
    unsafe {
        assert_eq!(q_signal(q_raw, fence.as_raw(), 1), S_OK);
        let deadline = Instant::now() + Duration::from_secs(2);
        while (*fence_word).load(Ordering::Acquire) < 1 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!((*fence_word).load(Ordering::Acquire), 1);
    }

    drop((list, queue, fence, dev_ptr));
    scheduler.shutdown();

    let submits_per_sec = if stats.mean_ns > 0.0 { 1e9 / stats.mean_ns } else { 0.0 };
    results.push(BenchResult::from_stats(
        SUITE_D3D12X, "execute_command_lists_handoff", stats, Throughput::SubmitsPerSec(submits_per_sec),
        TargetSpec::max_p50_us(50.0),
        "extern \"win64\" QueueX::ExecuteCommandLists -> QueueScheduler enqueue",
    ));
}

// ============================================================================
// Suite 7: Live GPU Vulkan Replay Helpers & Benchmarks (`vk-replay`)
// ============================================================================

struct BenchColorImage {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    extent: vk::Extent3D,
}

impl BenchColorImage {
    fn new(device: Arc<VulkanDevice>, width: u32, height: u32) -> Self {
        let raw = device.raw();
        let format = vk::Format::R8G8B8A8_UNORM;
        let extent = vk::Extent3D { width, height, depth: 1 };
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D).format(format).extent(extent)
            .mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: Valid 2D RGBA8 image create info on live `device`.
        let image = unsafe { raw.create_image(&img_ci, None) }.expect("create_image");
        // SAFETY: `image` is live.
        let reqs = unsafe { raw.get_image_memory_requirements(image) };
        let mt = select_memory_type(
            device.vulkan_memory_facts(), reqs.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::DEVICE_LOCAL, reqs.size,
        )
        .expect("device-local memory type");
        // SAFETY: `mt` satisfies `reqs`.
        let memory = unsafe {
            raw.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(reqs.size).memory_type_index(mt), None)
        }.expect("allocate_memory");
        // SAFETY: Offset 0 is aligned.
        unsafe { raw.bind_image_memory(image, memory, 0) }.expect("bind_image_memory");
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image).view_type(vk::ImageViewType::TYPE_2D).format(format)
            .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1));
        // SAFETY: `image` is bound to `memory`.
        let view = unsafe { raw.create_image_view(&view_ci, None) }.expect("create_image_view");
        Self { device, image, memory, view, extent }
    }

    fn binding(&self) -> ReplayImageBinding {
        ReplayImageBinding {
            image: self.image, format: vk::Format::R8G8B8A8_UNORM, dxgi_format: 28,
            aspects: vk::ImageAspectFlags::COLOR, extent: self.extent, mip_levels: 1,
            array_layers: 1, samples: vk::SampleCountFlags::TYPE_1, is_volume: false,
            simultaneous_access: false, sampled_in_general: false, presentable: false,
        }
    }

    fn view_binding(&self, resource: ResourceId) -> ReplayImageView {
        ReplayImageView {
            resource, view: self.view, image: self.image, format: vk::Format::R8G8B8A8_UNORM,
            aspects: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent2D { width: self.extent.width, height: self.extent.height },
            mip_level: 0, base_array_layer: 0, layer_count: 1,
        }
    }
}

impl Drop for BenchColorImage {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: Caller waits for device idle before dropping benchmark image resources.
        unsafe {
            raw.destroy_image_view(self.view, None);
            raw.destroy_image(self.image, None);
            raw.free_memory(self.memory, None);
        }
    }
}

struct BenchGraphicsPso {
    device: Arc<VulkanDevice>,
    unified_layout: UnifiedPipelineLayout,
    base: vk::Pipeline,
}

impl BenchGraphicsPso {
    fn new(device: Arc<VulkanDevice>) -> Self {
        let bindless = BindlessConfig::from_capabilities(device.caps());
        let unified_layout = UnifiedPipelineLayout::new(
            Arc::clone(&device), bindless, PipelineLayoutMode::ForceFull160,
        )
        .expect("UnifiedPipelineLayout::new");
        let raw = device.raw();
        // SAFETY: Validated SPIR-V 1.5 shader binaries.
        let vs_mod = unsafe { raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(BENCH_FS_TRI_VS_SPIRV), None) }.expect("vs module");
        // SAFETY: Validated SPIR-V 1.5 shader binaries.
        let fs_mod = unsafe { raw.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(BENCH_COLOR_FS_SPIRV), None) }.expect("fs module");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs_mod).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs_mod).name(c"main"),
        ];
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = if device.caps().extended_dynamic_state {
            vk::PipelineViewportStateCreateInfo::default()
        } else {
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1)
        };
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL).cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default();
        let blend_att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_att);
        let dyn_states: Vec<vk::DynamicState> = dynamic_states_for_caps(device.caps(), false, false)
            .into_iter()
            .filter(|s| matches!(*s, vk::DynamicState::VIEWPORT | vk::DynamicState::SCISSOR | vk::DynamicState::VIEWPORT_WITH_COUNT | vk::DynamicState::SCISSOR_WITH_COUNT | vk::DynamicState::PRIMITIVE_TOPOLOGY | vk::DynamicState::PRIMITIVE_RESTART_ENABLE | vk::DynamicState::BLEND_CONSTANTS | vk::DynamicState::STENCIL_REFERENCE))
            .collect();
        let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let color_fmts = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_fmts);
        let gp_ci = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia)
            .viewport_state(&vp).rasterization_state(&rast).multisample_state(&ms)
            .depth_stencil_state(&ds).color_blend_state(&blend).dynamic_state(&dyn_ci)
            .layout(unified_layout.pipeline_layout()).push_next(&mut rendering)];
        // SAFETY: All pipeline create info structs and shader modules are live.
        let base = unsafe { raw.create_graphics_pipelines(vk::PipelineCache::null(), &gp_ci, None) }
            .expect("create_graphics_pipelines")[0];
        // SAFETY: Shader modules are no longer required after pipeline creation.
        unsafe {
            raw.destroy_shader_module(vs_mod, None);
            raw.destroy_shader_module(fs_mod, None);
        }
        Self { device, unified_layout, base }
    }

    fn entry(&self) -> ReplayPipelineEntry {
        ReplayPipelineEntry {
            base: self.base, masked_twin: None, rect_list_gs: None,
            sample_mask_failed: false, is_mesh: false, dynamic_vertex_stride: false, primitive_restart_enable: false, inline_vb_table: false,
            vertex_binding_mask: 0, code_base: 0,
            layout: self.unified_layout.pipeline_layout(),
            push_constant_stages: self.unified_layout.push_constant_stages(),
            push_constant_bytes: self.unified_layout.push_constant_bytes(),
        }
    }
}

impl Drop for BenchGraphicsPso {
    fn drop(&mut self) {
        // SAFETY: Caller drains GPU work before dropping benchmark pipeline.
        unsafe { self.device.raw().destroy_pipeline(self.base, None) };
    }
}

fn submit_and_wait_cb(handle: &SchedulerHandle, cmd: vk::CommandBuffer) {
    // SAFETY: Caller guarantees `cmd` is closed and remains valid until `wait_ticket` completes.
    let receipt = unsafe { handle.submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmd)) }
        .expect("submit CB");
    let outcome = receipt.wait().expect("dispatch outcome");
    handle.wait_ticket(outcome.ticket, Duration::from_secs(10)).expect("wait_ticket");
}

struct BenchCmdPool {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl BenchCmdPool {
    fn new(device: Arc<VulkanDevice>) -> Self {
        let raw = device.raw();
        let family = device.queues().by_role(QueueRole::Direct).family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: Valid direct queue family on `device`.
        let pool = unsafe { raw.create_command_pool(&pool_ci, None) }.expect("create_command_pool");
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        // SAFETY: `pool` is live.
        let cmd = unsafe { raw.allocate_command_buffers(&alloc_ci) }.expect("alloc_cb")[0];
        Self { device, pool, cmd }
    }

    fn reset_and_begin(&self) {
        let raw = self.device.raw();
        let begin_ci = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `self.cmd` is not in-flight on the GPU.
        unsafe {
            raw.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).expect("reset_cb");
            raw.begin_command_buffer(self.cmd, &begin_ci).expect("begin_cb");
        }
    }

    fn end(&self) {
        // SAFETY: `self.cmd` is in the recording state.
        unsafe { self.device.raw().end_command_buffer(self.cmd) }.expect("end_cb");
    }
}

impl Drop for BenchCmdPool {
    fn drop(&mut self) {
        // SAFETY: All submissions referencing `self.pool` have retired before drop.
        unsafe { self.device.raw().destroy_command_pool(self.pool, None) };
    }
}

fn make_host_bda_buffer(
    device: Arc<VulkanDevice>,
    size: u64,
    guest_va: u64,
) -> (OwnedBdaBuffer, ReplayBufferBinding) {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::INDIRECT_BUFFER;
    let buf = OwnedBdaBuffer::new(
        device, size, usage,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        true,
    )
    .expect("OwnedBdaBuffer::new");
    let binding = ReplayBufferBinding {
        buffer: buf.raw(), offset: 0, size: buf.size(),
        device_address: buf.device_address(), guest_va: GpuVa(guest_va),
    };
    (buf, binding)
}

fn setup_basic_rt_pass(rec: &mut CommandRecorder, rtv_id: ResourceId, pso_id: PipelineId) {
    let rtv = RenderTargetView {
        resource: rtv_id, base_va: GpuVa(0), dxgi_format: 28,
        mip_slice: 0, first_array_slice: 0, array_size: 1,
    };
    rec.set_render_targets(&[rtv], None).unwrap();
    rec.clear_render_target(rtv, [0.0, 0.0, 0.25, 1.0], &[]).unwrap();
    rec.set_viewports(&[Viewport { x: 0.0, y: 0.0, width: 8.0, height: 8.0, min_depth: 0.0, max_depth: 1.0 }]).unwrap();
    rec.set_scissors(&[ScissorRect { left: 0, top: 0, right: 8, bottom: 8 }]).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::TriangleList).unwrap();
    rec.set_graphics_pipeline(pso_id).unwrap();
}

fn bench_replay_gpu_encode_1k_draws_barriers(
    cfg: &BenchConfig,
    gpu: Option<&GpuContext>,
    results: &mut Vec<BenchResult>,
) {
    if !cfg.matches(SUITE_REPLAY, "gpu_encode_1k_draws_barriers") {
        return;
    }
    let Some(gpu) = gpu else {
        results.push(BenchResult::skipped(
            SUITE_REPLAY, "gpu_encode_1k_draws_barriers", "GPU disabled (--no-gpu or unavailable)",
        ));
        return;
    };

    let device = Arc::clone(&gpu.device);
    let pso = BenchGraphicsPso::new(Arc::clone(&device));
    let mut ctx = ReplayContext::new(Arc::clone(&device), pso.unified_layout.tier(), Some(&pso.unified_layout))
        .expect("ReplayContext::new");
    let rtv_img = BenchColorImage::new(Arc::clone(&device), 8, 8);
    let (_sync_buf, sync_buf_b) = make_host_bda_buffer(Arc::clone(&device), 256, 0x100_0000);
    let (rtv_id, buf_id, pso_id) = (ResourceId(1), ResourceId(2), PipelineId(10));

    let resources = RefCell::new(ReplayResourceTable::new(device.caps().separate_depth_stencil_layouts));
    {
        let mut r = resources.borrow_mut();
        r.insert_image(rtv_id, rtv_img.binding(), vk::ImageLayout::UNDEFINED);
        r.insert_view(rtv_img.view_binding(rtv_id));
        r.insert_buffer(buf_id, sync_buf_b);
        r.insert_pipeline(pso_id, pso.entry());
    }

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    setup_basic_rt_pass(&mut rec, rtv_id, pso_id);
    let sync2_barrier = [ResourceBarrier::EnhancedBuffer {
        resource: buf_id, offset: 0, size: 256,
        sync_before: BarrierSync(1 << 4), sync_after: BarrierSync(1 << 4), // PIXEL_SHADING
        access_before: BarrierAccess(1 << 4), access_after: BarrierAccess(1 << 4), // UNORDERED_ACCESS
    }];
    for d in 0..DRAWS_1K {
        if d % 100 == 0 {
            let c = ((d / 100) as f32) * 0.1;
            rec.set_root_data(
                PipelineBindPoint::Graphics, 0,
                &[c.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits(), 1.0f32.to_bits()],
            ).unwrap();
        }
        if d > 0 && d % 50 == 0 {
            rec.resource_barriers(&sync2_barrier).unwrap();
        }
        rec.draw(3, 1, 0, 0).unwrap();
    }
    let list = rec.close().expect("close 1k-draw list");

    let cb = BenchCmdPool::new(Arc::clone(&device));
    let mut replay = ReplayRecorder::new(pso.unified_layout.tier());
    let (warmup, iters) = cfg.resolve_counts(3, 40);
    let mut last_barriers = 0u64;

    let stats = measure_with_setup(
        warmup,
        iters,
        DRAWS_1K as f64,
        |_| {
            resources.borrow_mut().insert_image(rtv_id, rtv_img.binding(), vk::ImageLayout::UNDEFINED);
            cb.reset_and_begin();
        },
        |_| {
            let mut res = resources.borrow_mut();
            // SAFETY: `cb.cmd` is freshly begun outside dynamic rendering.
            let seg = unsafe {
                replay.replay_segment_into_raw_cmd(
                    &mut ctx, cb.cmd, QueueRole::Direct, &mut res, &list, &list.segments()[0],
                )
            }
            .expect("replay 1k draws + sync2 barriers");
            cb.end();
            last_barriers = seg.stats.barriers;
            debug_assert_eq!(seg.stats.draws, DRAWS_1K as u64);
            seg
        },
    );

    // Submit the final recorded CB once on live GPU to verify VVL + SyncVal cleanliness.
    let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
        .expect("QueueScheduler::spawn");
    submit_and_wait_cb(&scheduler.handle(), cb.cmd);
    scheduler.shutdown();
    let _ = device.wait_idle();

    let draws_per_sec = if stats.mean_ns > 0.0 { 1e9 / stats.mean_ns } else { 0.0 };
    results.push(BenchResult::from_stats(
        SUITE_REPLAY, "gpu_encode_1k_draws_barriers", stats, Throughput::DrawsPerSec(draws_per_sec),
        TargetSpec::max_p50_us(20.0),
        format!("ReplayRecorder 1k draws + {last_barriers} sync2 barriers -> VkCommandBuffer (GPU verified)"),
    ));
}

fn bench_replay_gpu_indirect_clamp_and_predication(
    cfg: &BenchConfig,
    gpu: Option<&GpuContext>,
    results: &mut Vec<BenchResult>,
) {
    if !cfg.matches(SUITE_REPLAY, "gpu_indirect_clamp_and_predication") {
        return;
    }
    let Some(gpu) = gpu else {
        results.push(BenchResult::skipped(
            SUITE_REPLAY, "gpu_indirect_clamp_and_predication", "GPU disabled (--no-gpu or unavailable)",
        ));
        return;
    };

    let device = Arc::clone(&gpu.device);
    let pso = BenchGraphicsPso::new(Arc::clone(&device));
    let mut ctx = ReplayContext::new(Arc::clone(&device), pso.unified_layout.tier(), Some(&pso.unified_layout))
        .expect("ReplayContext::new");

    let (mut ind_args, ind_args_b) = make_host_bda_buffer(Arc::clone(&device), 64, 0x100_0000);
    let args_bytes: Vec<u8> = [0xFFFF_FFFFu32, 0xFFFF_FFFF, 0, 0, 3, 1, 0, 0]
        .iter().flat_map(|w| w.to_le_bytes()).collect();
    ind_args.write_bytes(0, &args_bytes).unwrap();

    let (mut ind_cnt, ind_cnt_b) = make_host_bda_buffer(Arc::clone(&device), 16, 0x110_0000);
    ind_cnt.write_bytes(0, &9999u32.to_le_bytes()).unwrap();

    let (mut pred_buf, pred_b) = make_host_bda_buffer(Arc::clone(&device), 32, 0x120_0000);
    pred_buf.write_bytes(0, &0x0000_0001_0000_0000u64.to_le_bytes()).unwrap();

    let (mut pcopy_src, pcopy_src_b) = make_host_bda_buffer(Arc::clone(&device), 64, 0x130_0000);
    pcopy_src.write_bytes(0, &[0xABu8; 32]).unwrap();
    let (mut pcopy_dst, pcopy_dst_b) = make_host_bda_buffer(Arc::clone(&device), 64, 0x140_0000);
    pcopy_dst.write_bytes(0, &[0x11u8; 32]).unwrap();

    let rtv_img = BenchColorImage::new(Arc::clone(&device), 8, 8);
    let (rtv_id, pso_id) = (ResourceId(20), PipelineId(1));

    let mut resources = ReplayResourceTable::new(device.caps().separate_depth_stencil_layouts);
    resources.insert_buffer(ResourceId(1), ind_args_b);
    resources.insert_buffer(ResourceId(2), ind_cnt_b);
    resources.insert_buffer(ResourceId(3), pred_b);
    resources.insert_buffer(ResourceId(4), pcopy_src_b);
    resources.insert_buffer(ResourceId(5), pcopy_dst_b);
    resources.insert_image(rtv_id, rtv_img.binding(), vk::ImageLayout::UNDEFINED);
    resources.insert_view(rtv_img.view_binding(rtv_id));
    resources.insert_pipeline(pso_id, pso.entry());

    let mut rec = CommandRecorder::new(CommandListType::Direct);
    setup_basic_rt_pass(&mut rec, rtv_id, pso_id);
    rec.set_root_data(
        PipelineBindPoint::Graphics, 0,
        &[1.0f32.to_bits(), 0.0f32.to_bits(), 0.0f32.to_bits(), 1.0f32.to_bits()],
    ).unwrap();
    rec.execute_indirect(
        ExecuteIndirectDesc {
            signature: CommandSignatureId(1), kind: IndirectCommandKind::Draw, max_command_count: 2,
            arg_buffer_va: GpuVa(0x100_0000), arg_stride_bytes: 16, draw_arg_offset_bytes: 0,
            count_buffer_va: Some(GpuVa(0x110_0000)), root_args: SliceRef::EMPTY,
        },
        &[],
    ).unwrap();
    rec.set_predication(GpuVa(0x120_0000), PredicationOp::EqualZero).unwrap();
    rec.copy_buffer_region(GpuVa(0x140_0000), GpuVa(0x130_0000), 32).unwrap();
    rec.set_predication(GpuVa(0), PredicationOp::EqualZero).unwrap();
    let list = rec.close().expect("close indirect+predication list");

    let scheduler = QueueScheduler::spawn(Arc::clone(&device), SchedulerConfig::default())
        .expect("QueueScheduler::spawn");
    let handle = scheduler.handle();
    let cb = BenchCmdPool::new(Arc::clone(&device));
    let mut replay = ReplayRecorder::new(pso.unified_layout.tier());

    let (warmup, iters) = cfg.resolve_counts(2, 20);
    let mut last_crumbs = 0usize;
    let stats = measure_with_setup(
        warmup,
        iters,
        1.0,
        |iter_idx| {
            if iter_idx > 0 {
                assert_eq!(pcopy_dst.read_bytes(0, 32).unwrap(), vec![0xABu8; 32]);
            }
            pcopy_dst.write_bytes(0, &[0x11u8; 32]).unwrap();
            cb.reset_and_begin();
        },
        |_| {
            // SAFETY: `cb.cmd` is recording outside dynamic rendering.
            let seg = unsafe {
                replay.replay_segment_into_raw_cmd(
                    &mut ctx, cb.cmd, QueueRole::Direct, &mut resources, &list, &list.segments()[0],
                )
            }
            .expect("replay indirect clamp + 64-bit predication");
            cb.end();
            submit_and_wait_cb(&handle, cb.cmd);

            let recent = ctx.breadcrumbs.ring().recent(16);
            let marker_pair = ctx.breadcrumbs.read_queue_markers(QueueRole::Direct);
            last_crumbs = recent.len();
            assert!(!recent.is_empty(), "BreadcrumbRing must capture GPU work");
            // Return `recent` itself so `Vec` teardown happens strictly after `start.elapsed()`.
            (seg, recent, marker_pair)
        },
    );
    assert_eq!(pcopy_dst.read_bytes(0, 32).unwrap(), vec![0xABu8; 32]);

    scheduler.shutdown();
    let _ = device.wait_idle();

    let ops = if stats.mean_ns > 0.0 { 1e9 / stats.mean_ns } else { 0.0 };
    results.push(BenchResult::from_stats(
        SUITE_REPLAY, "gpu_indirect_clamp_and_predication", stats, Throughput::OpsPerSec(ops),
        TargetSpec::max_mean_ms(10.0),
        format!("ExecuteIndirect clamp + 64-bit SetPredication + BreadcrumbRing ({last_crumbs} entries, backend={:?})", ctx.breadcrumbs.backend()),
    ));
}

pub fn run(cfg: &BenchConfig, gpu: Option<&GpuContext>, results: &mut Vec<BenchResult>) {
    bench_d3d12x_com_record_1k_draws(cfg, results);
    bench_d3d12x_device_resource_alloc_info(cfg, results);
    bench_d3d12x_execute_command_lists_handoff(cfg, results);
    bench_replay_gpu_encode_1k_draws_barriers(cfg, gpu, results);
    bench_replay_gpu_indirect_clamp_and_predication(cfg, gpu, results);
}

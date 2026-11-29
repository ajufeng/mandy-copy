//! Steady-state zero-heap-allocation verification using a custom `#[global_allocator]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use vk_cmd_ir::{
    BarrierAccess, BarrierLayout, BarrierSync, BuildRaytracingAsDesc, ClearDepthStencilFlags,
    CommandListType, CommandRecorder, CommandSignatureId, CompareOp, CopyClipResult,
    CopyTextureRegionDesc, DebugMarkerKind, DepthStencilView, DepthStencilViewFlags,
    DescriptorHeapBinding, DescriptorHeapId, DescriptorHeapKind, DescriptorHeapsBinding,
    DiscardRegionInput, ExecuteIndirectDesc, GpuVa, IndexBufferView, IndexFormat,
    IndirectCommandKind, IndirectRootArg, IndirectRootArgKind, PipelineBindPoint, PipelineId,
    PipelineSyncFlags, PredicationOp, PrimitiveTopology, QueryHeapId, QueryKind, RaytracingAsKind,
    RaytracingGeometryInput, RecordedCommandList, RenderTargetView, ResolveQueryDesc,
    ResolveSubresourceDesc, ResourceBarrier, ResourceId, ResourceStates, ScissorRect, SliceRef,
    TextureCopyLocation, TextureShape, ValueSize, VertexBufferView, Viewport, WriteValueFlags,
    XdxrBoxFormat, record_bundle,
};

struct CountingAllocator;

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

static TRACKING_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static REALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static TEST_SERIAL: Mutex<()> = Mutex::new(());

thread_local! {
    static COUNT_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

#[inline]
fn should_count() -> bool {
    TRACKING_ENABLED.load(Ordering::Relaxed)
        && COUNT_THIS_THREAD.try_with(Cell::get).unwrap_or(false)
}

// SAFETY: Delegates all allocation/deallocation/reallocation calls directly to `std::alloc::System`
// while atomically incrementing lock-free counters when tracking is enabled on the current thread.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_count() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc` layout invariants; forwarded to `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Caller upholds `GlobalAlloc::dealloc` invariants; forwarded to `System`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_count() {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::alloc_zeroed` invariants; forwarded to `System`.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if should_count() {
            REALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        // SAFETY: Caller upholds `GlobalAlloc::realloc` invariants; forwarded to `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

struct AllocTracker;

impl AllocTracker {
    fn start() -> Self {
        ALLOC_COUNT.store(0, Ordering::SeqCst);
        REALLOC_COUNT.store(0, Ordering::SeqCst);
        ALLOC_BYTES.store(0, Ordering::SeqCst);
        COUNT_THIS_THREAD.with(|c| c.set(true));
        TRACKING_ENABLED.store(true, Ordering::SeqCst);
        Self
    }

    fn counts(&self) -> (usize, usize, usize) {
        (
            ALLOC_COUNT.load(Ordering::SeqCst),
            REALLOC_COUNT.load(Ordering::SeqCst),
            ALLOC_BYTES.load(Ordering::SeqCst),
        )
    }
}

impl Drop for AllocTracker {
    fn drop(&mut self) {
        TRACKING_ENABLED.store(false, Ordering::SeqCst);
        COUNT_THIS_THREAD.with(|c| c.set(false));
    }
}

fn record_representative_frame(
    rec: &mut CommandRecorder,
    bundle: &RecordedCommandList,
    frame_idx: u32,
) {
    let heaps = DescriptorHeapsBinding {
        cbv_srv_uav: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(1),
            kind: DescriptorHeapKind::CbvSrvUav,
            gpu_va: GpuVa(0x0010_0000),
            num_descriptors: 8192,
            stride_bytes: 32,
        }),
        sampler: Some(DescriptorHeapBinding {
            heap: DescriptorHeapId(2),
            kind: DescriptorHeapKind::Sampler,
            gpu_va: GpuVa(0x0020_0000),
            num_descriptors: 256,
            stride_bytes: 16,
        }),
    };
    let viewports = [
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 960.0,
            height: 540.0,
            min_depth: 0.0,
            max_depth: 1.0,
        },
    ];
    let scissors = [
        ScissorRect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        },
        ScissorRect {
            left: 0,
            top: 0,
            right: 960,
            bottom: 540,
        },
    ];
    let rtvs = [
        RenderTargetView {
            resource: ResourceId(10),
            base_va: GpuVa(0x2_0000_0000),
            dxgi_format: 28,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        },
        RenderTargetView {
            resource: ResourceId(11),
            base_va: GpuVa(0x2_0100_0000),
            dxgi_format: 10,
            mip_slice: 0,
            first_array_slice: 0,
            array_size: 1,
        },
    ];
    let dsv = DepthStencilView {
        resource: ResourceId(12),
        base_va: GpuVa(0x2_0200_0000),
        dxgi_format: 118,
        mip_slice: 0,
        first_array_slice: 0,
        array_size: 1,
        flags: DepthStencilViewFlags::default(),
    };
    let vbs = [
        VertexBufferView {
            va: GpuVa(0x2_1000_0000),
            size_bytes: 65536,
            stride_bytes: 32,
        },
        VertexBufferView {
            va: GpuVa(0x2_1001_0000),
            size_bytes: 16384,
            stride_bytes: 16,
        },
    ];
    let barriers = [
        ResourceBarrier::Transition {
            resource: ResourceId(10),
            subresource: 0,
            before: ResourceStates::COMMON,
            after: ResourceStates::RENDER_TARGET,
        },
        ResourceBarrier::Uav {
            resource: Some(ResourceId(20)),
        },
        ResourceBarrier::EnhancedTexture {
            resource: ResourceId(11),
            first_mip: 0,
            mip_count: 1,
            first_array_slice: 0,
            array_size: 1,
            sync_before: BarrierSync(1),
            sync_after: BarrierSync(2),
            access_before: BarrierAccess(1),
            access_after: BarrierAccess(2),
            layout_before: BarrierLayout::Common,
            layout_after: BarrierLayout::RenderTarget,
        },
    ];

    rec.debug_marker(DebugMarkerKind::BeginEvent, 0xFF00_FF00, "main_pass")
        .unwrap();
    rec.resource_barriers(&barriers).unwrap();
    rec.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    rec.set_descriptor_heaps(heaps).unwrap();
    rec.set_render_targets(&rtvs, Some(dsv)).unwrap();
    rec.clear_render_target(rtvs[0], [0.0, 0.0, 0.0, 1.0], &scissors[..1])
        .unwrap();
    rec.clear_depth_stencil(
        dsv,
        ClearDepthStencilFlags {
            clear_depth: true,
            clear_stencil: true,
        },
        0.0,
        0,
        &[],
    )
    .unwrap();
    rec.set_viewports(&viewports).unwrap();
    rec.set_scissors(&scissors).unwrap();
    rec.set_depth_bounds(0.0, 1.0).unwrap();
    rec.set_blend_factor([1.0; 4]).unwrap();
    rec.set_stencil_ref(1).unwrap();
    rec.set_graphics_pipeline(PipelineId(100)).unwrap();
    rec.set_sample_mask_raw((1u64 << 0) | (1u64 << 48)).unwrap();
    rec.set_compute_pipeline(PipelineId(200)).unwrap();
    rec.set_primitive_topology(PrimitiveTopology::QuadList)
        .unwrap();
    rec.set_vertex_buffers(0, &vbs).unwrap();
    rec.set_index_buffer(IndexBufferView {
        va: GpuVa(0x2_2000_0000),
        size_bytes: 8192,
        format: IndexFormat::U32,
    })
    .unwrap();
    rec.set_root_data(PipelineBindPoint::Graphics, 0, &[frame_idx, 1, 2, 3])
        .unwrap();
    rec.set_root_gpu_va(PipelineBindPoint::Compute, 4, GpuVa(0x2_3000_0000))
        .unwrap();
    rec.set_predication(GpuVa(0x2_4000_0000), PredicationOp::EqualZero)
        .unwrap();

    rec.begin_query(QueryHeapId(1), QueryKind::Occlusion, 0)
        .unwrap();
    rec.draw(24, 1, 0, 0).unwrap();
    rec.draw_indexed(36, 4, 0, 0, 0).unwrap();
    rec.dispatch(8, 8, 1).unwrap();
    rec.dispatch_mesh(4, 2, 1).unwrap();
    rec.execute_indirect(
        ExecuteIndirectDesc {
            signature: CommandSignatureId(3),
            kind: IndirectCommandKind::DispatchMesh,
            max_command_count: 16,
            arg_buffer_va: GpuVa(0x2_5000_0000),
            arg_stride_bytes: 24,
            draw_arg_offset_bytes: 8,
            count_buffer_va: Some(GpuVa(0x2_5001_0000)),
            root_args: SliceRef::EMPTY,
        },
        &[IndirectRootArg {
            arg_byte_offset: 0,
            root_dword_offset: 0,
            num_dwords: 2,
            kind: IndirectRootArgKind::Constant,
        }],
    )
    .unwrap();
    rec.execute_bundle(bundle).unwrap();

    // First mid-list WaitValue -> Segment 0 -> Segment 1.
    rec.write_value(
        GpuVa(0x2_6000_0000),
        u64::from(frame_idx),
        ValueSize::U64,
        WriteValueFlags::Immediate,
    )
    .unwrap();
    rec.wait_value(
        GpuVa(0x2_6000_0000),
        u64::from(frame_idx),
        u64::MAX,
        CompareOp::Ge,
        ValueSize::U64,
    )
    .unwrap();

    // Copies & clears in Segment 1.
    rec.copy_buffer_region(GpuVa(0x2_7000_0000), GpuVa(0x2_7100_0000), 4096)
        .unwrap();
    rec.copy_memory(GpuVa(0x2_7200_0000), GpuVa(0x2_7200_0100), 2048)
        .unwrap();
    let clip_outcome = rec
        .copy_texture_region_clipped(CopyTextureRegionDesc {
            dst: TextureCopyLocation::Subresource {
                resource: ResourceId(30),
                subresource_index: 2,
                shape: TextureShape::flat_2d(98, 128, 128, 8),
            },
            dst_origin: [0, 0, 0],
            src: TextureCopyLocation::Subresource {
                resource: ResourceId(31),
                subresource_index: 0,
                shape: TextureShape::flat_2d(3, 32, 32, 1),
            },
            src_box: None,
        })
        .unwrap();
    assert!(matches!(clip_outcome, CopyClipResult::Clipped(_)));
    rec.copy_resource(ResourceId(32), ResourceId(33)).unwrap();
    rec.resolve_subresource(ResolveSubresourceDesc {
        dst: ResourceId(34),
        dst_subresource: 0,
        src: ResourceId(35),
        src_subresource: 0,
        dxgi_format: 28,
    })
    .unwrap();
    rec.discard_resource(
        ResourceId(35),
        Some(DiscardRegionInput {
            first_subresource: 0,
            num_subresources: 1,
            rects: &scissors[..1],
        }),
    )
    .unwrap();
    rec.clear_uav_uint(
        ResourceId(20),
        GpuVa(0x2_8000_0000),
        GpuVa(0x2_8000_1000),
        [0, 1, 2, 3],
        &[],
    )
    .unwrap();
    rec.clear_uav_float(
        ResourceId(21),
        GpuVa(0x2_8000_2000),
        GpuVa(0x2_8000_3000),
        [0.0, 0.5, 1.0, 1.0],
        &[],
    )
    .unwrap();
    rec.build_raytracing_as(
        BuildRaytracingAsDesc {
            dst_va: GpuVa(0x2_9000_0000),
            scratch_va: GpuVa(0x2_9100_0000),
            src_va: None,
            kind: RaytracingAsKind::Blas,
            box_format: XdxrBoxFormat::Box16,
            element_count: 128,
            build_flags: 0,
            inputs: SliceRef::EMPTY,
        },
        &[RaytracingGeometryInput {
            vertex_or_instance_va: GpuVa(0x2_9200_0000),
            index_va: Some(GpuVa(0x2_9300_0000)),
            transform_va: None,
            count: 128,
            vertex_stride: 12,
            index_count: 384,
            index_format: IndexFormat::U32,
            flags: 0,
        }],
    )
    .unwrap();

    // Second mid-list WaitValue -> Segment 1 -> Segment 2 (3 segments total -> tests SmallVec reuse).
    rec.wait_value(
        GpuVa(0x2_6000_0008),
        1,
        0xFFFF_FFFF,
        CompareOp::Eq,
        ValueSize::U32,
    )
    .unwrap();
    rec.draw(6, 1, 0, 0).unwrap();
    rec.end_query(QueryHeapId(1), QueryKind::Occlusion, 0)
        .unwrap();
    rec.resolve_query_data(ResolveQueryDesc {
        heap: QueryHeapId(1),
        kind: QueryKind::Occlusion,
        start_index: 0,
        count: 1,
        dst_va: GpuVa(0x2_A000_0000),
    })
    .unwrap();
    rec.write_value(
        GpuVa(0x2_6000_0010),
        0,
        ValueSize::U64,
        WriteValueFlags::GpuTimestamp,
    )
    .unwrap();
    rec.debug_marker(DebugMarkerKind::EndEvent, 0, "").unwrap();
}

#[test]
fn counting_allocator_sanity_detects_heap_alloc() {
    let _guard = TEST_SERIAL.lock().unwrap();
    let tracker = AllocTracker::start();
    let boxed = black_box(Box::new(0x1234_5678u64));
    let (allocs, _, bytes) = tracker.counts();
    drop(boxed);
    assert!(allocs >= 1, "counting allocator must observe Box::new");
    assert!(bytes >= 8, "counting allocator must count allocated bytes");
}

#[test]
fn steady_state_100_cycles_zero_heap_allocations() {
    let _guard = TEST_SERIAL.lock().unwrap();

    let bundle = record_bundle(|b| {
        b.set_graphics_pipeline(PipelineId(300))?;
        b.set_sample_mask(0x6)?;
        b.set_root_data(PipelineBindPoint::Graphics, 8, &[11, 22, 33, 44])?;
        b.draw(12, 1, 0, 0)?;
        Ok(())
    })
    .unwrap();

    let mut rec = CommandRecorder::new(CommandListType::Direct);

    // Warmup cycle 0: warms the Arc<RecordedCommandList>, arena slabs, command vec, and segment vec.
    record_representative_frame(&mut rec, &bundle, 0);
    let warmup_snap = rec.close().unwrap();
    assert_eq!(warmup_snap.segments().len(), 3);
    let warmup_slab_growth = warmup_snap.arena_stats().slab_growth_events;
    drop(warmup_snap);
    rec.reset().unwrap();

    // Measured steady state: 100 full record -> close -> inspect -> drop -> reset cycles.
    let tracker = AllocTracker::start();
    let mut total_restored_ops = 0usize;
    for cycle in 1..=100u32 {
        record_representative_frame(&mut rec, &bundle, cycle);
        let snap = rec.close().unwrap();
        assert_eq!(snap.segments().len(), 3);
        for seg in snap.segments() {
            if let Some(state) = seg.entry_state {
                state.emit_restore_ops(snap.arena(), |_op| {
                    total_restored_ops += 1;
                });
            }
        }
        assert_eq!(snap.arena_stats().slab_growth_events, warmup_slab_growth);
        drop(snap);
        rec.reset().unwrap();
    }
    let (allocs, reallocs, bytes) = tracker.counts();
    drop(tracker);

    assert!(total_restored_ops > 0);
    assert_eq!(
        allocs, 0,
        "expected EXACTLY 0 heap allocations across 100 steady-state cycles, got {allocs}"
    );
    assert_eq!(
        reallocs, 0,
        "expected EXACTLY 0 heap reallocations across 100 steady-state cycles, got {reallocs}"
    );
    assert_eq!(
        bytes, 0,
        "expected EXACTLY 0 heap bytes allocated across 100 steady-state cycles, got {bytes}"
    );
    assert_eq!(rec.allocator_stats().fresh_allocations, 1);
    assert_eq!(rec.allocator_stats().recycled_reuses, 101);
}

#[test]
fn steady_state_double_buffered_in_flight_zero_heap_allocations() {
    let _guard = TEST_SERIAL.lock().unwrap();

    let bundle = record_bundle(|b| {
        b.set_graphics_pipeline(PipelineId(400))?;
        b.draw(3, 1, 0, 0)?;
        Ok(())
    })
    .unwrap();

    let mut rec = CommandRecorder::new(CommandListType::Direct);

    // Warm up 2 overlapping in-flight slots so pool stabilizes at 2 buffers.
    record_representative_frame(&mut rec, &bundle, 0);
    let mut prev_in_flight = rec.close().unwrap();
    rec.reset().unwrap(); // allocates buffer 2 while buffer 1 is in flight

    record_representative_frame(&mut rec, &bundle, 1);
    let next_in_flight = rec.close().unwrap();
    drop(prev_in_flight); // buffer 1 retires
    prev_in_flight = next_in_flight;
    rec.reset().unwrap(); // recycles buffer 1

    // 50 double-buffered frames with 1 previous snapshot always held in flight during recording.
    let tracker = AllocTracker::start();
    for cycle in 2..52u32 {
        record_representative_frame(&mut rec, &bundle, cycle);
        let current = rec.close().unwrap();
        assert_eq!(current.segments().len(), 3);
        assert_eq!(prev_in_flight.segments().len(), 3);
        drop(prev_in_flight);
        prev_in_flight = current;
        rec.reset().unwrap();
    }
    let (allocs, reallocs, bytes) = tracker.counts();
    drop(tracker);
    drop(prev_in_flight);

    assert_eq!(allocs, 0, "double-buffered steady state must perform 0 allocs");
    assert_eq!(reallocs, 0, "double-buffered steady state must perform 0 reallocs");
    assert_eq!(bytes, 0, "double-buffered steady state must allocate 0 bytes");
    assert_eq!(rec.allocator_stats().fresh_allocations, 2);
}

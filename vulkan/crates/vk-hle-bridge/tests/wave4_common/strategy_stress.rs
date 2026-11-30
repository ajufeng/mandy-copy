//! Wave 4.1 Test 1 & Test 2 implementations:
//! - Forced memory strategy matrix (`RebarHostSparse` & `DeviceLocalStagedSparse`)
//! - Multi-threaded `SUBMIT_ASYNC` 1 µs overwrite isolation under BOTH strategies.

use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use ash::vk;
use vk_backend::{
    BindlessConfig, DeviceConfig, DeviceSelection, InstanceConfig, PipelineLayoutMode, QueueRole,
    QuirkOverrides, SurfaceMode, UnifiedPipelineLayout, ValidationMode, VulkanDevice,
    VulkanInstance, ZERO_PAGE_BYTES,
};
use vk_cmd_ir::{CommandListType, CommandRecorder, PipelineBindPoint};
use vk_hle_bridge::{RuntimeConfig, synthetic_rdna2_store_lanes_kernel};
use vk_memory::{
    AddressSpace, AddressSpaceConfig, FrameHandle, MAP_FLAG_IS_MEM_MAPPED, MappingLease,
    MemoryBackingKind, MemoryBackingStrategy, MemoryBudgetTracker, PhysFrameId, SectionView,
    UploadPlan, VirtualPageProtectOps, WritePolicy,
    backing::device_local_staged::DeviceLocalStagedSparse,
    backing::rebar_host_sparse::RebarHostSparse,
};
use vk_pipelines::{
    CompilePriority, ComputePsoDesc, PipelineCacheTelemetry, PsoSideEffects, ShaderStageInput,
    build_compute_pipeline, target_caps_from_device,
};
use vk_replay::OwnedBdaBuffer;
use vk_scheduler::{QueueScheduler, SchedulerConfig, SparseBatch, SparseBindOp, SubmitWork, WaitSet};

use super::{
    BlockingSubmitGate, OneShotDirectCmd, OwnedCommandPool, SparsePageFixture,
    assert_zero_vvl_and_quiescence, rdna2_copy_u32_lanes_kernel, try_boot_vvl_host_opt,
};

fn build_backing_strategy(
    device: &VulkanDevice,
    strategy: MemoryBackingKind,
) -> (Box<dyn MemoryBackingStrategy>, MemoryBudgetTracker) {
    let mem_facts = device.vulkan_memory_facts();
    let heap_budget_bytes = device
        .caps()
        .total_device_local_bytes
        .max(1024 * 1024 * 1024);
    let budget = MemoryBudgetTracker::new(heap_budget_bytes, mem_facts.has_memory_budget);
    let backing: Box<dyn MemoryBackingStrategy> = match strategy {
        MemoryBackingKind::RebarHostSparse => {
            Box::new(RebarHostSparse::try_new(mem_facts).expect("RebarHostSparse::try_new"))
        }
        MemoryBackingKind::DeviceLocalStagedSparse => Box::new(
            DeviceLocalStagedSparse::try_new(mem_facts)
                .expect("DeviceLocalStagedSparse::try_new"),
        ),
        MemoryBackingKind::HeadlessLavapipeSparse => unreachable!(),
    };
    (backing, budget)
}

/// Test 1: Forced strategy matrix (`RebarHostSparse` & `DeviceLocalStagedSparse`).
pub fn run_forced_strategy_matrix() {
    for (idx, strategy) in [
        MemoryBackingKind::RebarHostSparse,
        MemoryBackingKind::DeviceLocalStagedSparse,
    ]
    .into_iter()
    .enumerate()
    {
        let Some(host) = try_boot_vvl_host_opt(
            RuntimeConfig {
                app_name: format!("w4-strategy-{strategy:?}"),
                forced_memory_strategy: Some(strategy),
                ..RuntimeConfig::default()
            },
            idx == 0,
        ) else {
            return;
        };
        assert_eq!(host.memory_strategy(), strategy);

        let (mut backing, mut budget) = build_backing_strategy(host.device(), strategy);
        assert_eq!(backing.kind(), strategy);
        let slot = backing.allocate_slot(&mut budget).expect("allocate_slot");
        let unit = backing.unit_info(slot.unit_id).expect("unit_info");
        if strategy == MemoryBackingKind::DeviceLocalStagedSparse {
            assert!(!backing.allows_host_map_sparse_units());
            assert!(!unit.host_mapped);
        } else {
            assert!(backing.allows_host_map_sparse_units());
            assert!(unit.host_mapped);
        }

        let fixture = SparsePageFixture::new(Arc::clone(host.device()), strategy, 1);
        assert_eq!(fixture.strategy, strategy);
        if strategy == MemoryBackingKind::DeviceLocalStagedSparse {
            assert_eq!(
                fixture.sparse_map_calls, 0,
                "DeviceLocalStagedSparse MUST perform 0 vkMapMemory calls on sparse units"
            );
        } else {
            assert_eq!(fixture.sparse_map_calls, 1);
        }

        let sched = host.scheduler_handle();
        let mut sparse_batch = SparseBatch::new();
        sparse_batch.ops.push(SparseBindOp::Bind {
            frame_id: Some(PhysFrameId(1)),
            buffer: fixture.buffer,
            resource_offset: 0,
            size: ZERO_PAGE_BYTES,
            memory: fixture.memory,
            memory_offset: 0,
        });
        // SAFETY: `fixture.buffer` and `fixture.memory` remain live until GPU idle before drop.
        let bind_out = unsafe { sched.submit_sparse(sparse_batch) }
            .expect("submit_sparse")
            .wait()
            .expect("dispatch sparse");
        assert!(
            sched
                .wait_ticket(bind_out.ticket, Duration::from_secs(5))
                .expect("wait sparse bind")
        );

        let mut staging_buf = OwnedBdaBuffer::new(
            Arc::clone(host.device()),
            4096,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )
        .expect("staging buffer");
        let readback_buf = OwnedBdaBuffer::new(
            Arc::clone(host.device()),
            4096,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
            true,
        )
        .expect("readback buffer");

        let src_words: Vec<u32> = (0..32u32).map(|i| 0xC0DE_1000u32 + i * 3).collect();
        let src_bytes: Vec<u8> = src_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let fh = FrameHandle::new(PhysFrameId(1), 1);
        let upload_plan = backing
            .plan_upload(fh, slot, 0, src_bytes.len() as u64, false, 1)
            .expect("plan_upload");

        // 1. GPU clear sparse buffer [0..1024) to 0x2222_2222, then upload per strategy.
        let shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
        let raw = host.device().raw();
        let clear_bar = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
            .buffer(fixture.buffer)
            .offset(0)
            .size(1024)];
        let dep_clear = vk::DependencyInfo::default().buffer_memory_barriers(&clear_bar);
        // SAFETY: `shot.cmd` is recording and `fixture.buffer` page 0 is bound.
        unsafe {
            raw.cmd_fill_buffer(shot.cmd, fixture.buffer, 0, 1024, 0x2222_2222);
            raw.cmd_pipeline_barrier2(shot.cmd, &dep_clear);
        }
        shot.end_submit_and_wait(&sched);

        match upload_plan {
            UploadPlan::DirectHostWrite { page_offset, .. } => {
                assert_eq!(strategy, MemoryBackingKind::RebarHostSparse);
                fixture.direct_host_write(page_offset as usize, &src_bytes);
            }
            UploadPlan::StagedCopy {
                needs_war_waw_barrier,
                ..
            } => {
                assert_eq!(strategy, MemoryBackingKind::DeviceLocalStagedSparse);
                assert!(needs_war_waw_barrier);
                staging_buf.write_bytes(0, &src_bytes).expect("write staging");
                let up_shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
                let pre = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .buffer(fixture.buffer)
                    .offset(0)
                    .size(src_bytes.len() as u64)];
                let post = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .buffer(fixture.buffer)
                    .offset(0)
                    .size(src_bytes.len() as u64)];
                let rgn = [vk::BufferCopy::default().size(src_bytes.len() as u64)];
                let d1 = vk::DependencyInfo::default().buffer_memory_barriers(&pre);
                let d2 = vk::DependencyInfo::default().buffer_memory_barriers(&post);
                // SAFETY: `up_shot.cmd` is recording; `staging_buf` and `fixture.buffer` are valid.
                unsafe {
                    raw.cmd_pipeline_barrier2(up_shot.cmd, &d1);
                    raw.cmd_copy_buffer(up_shot.cmd, staging_buf.raw(), fixture.buffer, &rgn);
                    raw.cmd_pipeline_barrier2(up_shot.cmd, &d2);
                }
                up_shot.end_submit_and_wait(&sched);
            }
        }

        // 2. GPU buffer copy inside sparse buffer ([0..128) -> [256..384)).
        let copy_shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
        let copy_rgn = [vk::BufferCopy::default()
            .src_offset(0)
            .dst_offset(256)
            .size(128)];
        let copy_post = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .buffer(fixture.buffer)
            .offset(256)
            .size(128)];
        let d_copy = vk::DependencyInfo::default().buffer_memory_barriers(&copy_post);
        // SAFETY: `copy_shot.cmd` is recording and ranges `[0..128)` and `[256..384)` are disjoint.
        unsafe {
            raw.cmd_copy_buffer(copy_shot.cmd, fixture.buffer, fixture.buffer, &copy_rgn);
            raw.cmd_pipeline_barrier2(copy_shot.cmd, &d_copy);
        }
        copy_shot.end_submit_and_wait(&sched);

        // 3. Online-compiled RDNA2 compute shaders operating directly on the sparse BDA!
        let (copy_pso, _) = host
            .compile_online_rdna2_compute(
                "w4_s1_copy_lanes",
                rdna2_copy_u32_lanes_kernel(),
                CompilePriority::Foreground,
            )
            .expect("compile copy lanes");
        let (store_pso, _) = host
            .compile_online_rdna2_compute(
                "w4_s1_store_lanes",
                synthetic_rdna2_store_lanes_kernel(),
                CompilePriority::Foreground,
            )
            .expect("compile store lanes");
        let sparse_src_bda = host.submitter().shader_va_for_bda(fixture.device_address + 256);
        let sparse_copy_dst_bda = host.submitter().shader_va_for_bda(fixture.device_address + 512);
        let sparse_store_dst_bda = host.submitter().shader_va_for_bda(fixture.device_address + 768);
        let magic_base: u32 = 0x5A5A_0000;

        let mut rec = CommandRecorder::new(CommandListType::Direct);
        rec.set_compute_pipeline(copy_pso).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Compute,
            0,
            &[
                sparse_src_bda as u32,
                (sparse_src_bda >> 32) as u32,
                sparse_copy_dst_bda as u32,
                (sparse_copy_dst_bda >> 32) as u32,
            ],
        )
        .unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        rec.set_compute_pipeline(store_pso).unwrap();
        rec.set_root_data(
            PipelineBindPoint::Compute,
            0,
            &[
                sparse_store_dst_bda as u32,
                (sparse_store_dst_bda >> 32) as u32,
                magic_base,
            ],
        )
        .unwrap();
        rec.dispatch(1, 1, 1).unwrap();
        let list = rec.close().expect("close compute list");
        host.submitter()
            .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
            .expect("submit RDNA2 compute");
        assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

        // 4. Plan & execute GPU readback from sparse buffer -> cached readback buffer.
        let lease = MappingLease {
            va: 0x2_0000_0000,
            frame_id: PhysFrameId(1),
            frame_gen: 1,
            mapping_gen: 1,
        };
        let rb_plan = backing
            .plan_readback(lease, slot, 512, 512, 2)
            .expect("plan_readback");
        assert_eq!(rb_plan.len, 512);
        let rb_shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
        let pre_rb = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .buffer(fixture.buffer)
            .offset(512)
            .size(512)];
        let post_rb = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .buffer(readback_buf.raw())
            .offset(0)
            .size(512)];
        let rb_rgn = [vk::BufferCopy::default()
            .src_offset(512)
            .dst_offset(0)
            .size(512)];
        let d_rb1 = vk::DependencyInfo::default().buffer_memory_barriers(&pre_rb);
        let d_rb2 = vk::DependencyInfo::default().buffer_memory_barriers(&post_rb);
        // SAFETY: `rb_shot.cmd` is recording; `fixture.buffer` and `readback_buf` are valid.
        unsafe {
            raw.cmd_pipeline_barrier2(rb_shot.cmd, &d_rb1);
            raw.cmd_copy_buffer(rb_shot.cmd, fixture.buffer, readback_buf.raw(), &rb_rgn);
            raw.cmd_pipeline_barrier2(rb_shot.cmd, &d_rb2);
        }
        rb_shot.end_submit_and_wait(&sched);

        let got = readback_buf.read_bytes(0, 512).expect("readback sparse");
        assert_eq!(
            &got[0..128],
            src_bytes.as_slice(),
            "strategy={strategy:?} sparse copy + RDNA2 copy_lanes readback mismatch"
        );
        for off in (128..256).step_by(4) {
            assert_eq!(
                u32::from_le_bytes(got[off..off + 4].try_into().unwrap()),
                0x2222_2222,
                "strategy={strategy:?} cleared region mismatch at {off}"
            );
        }
        for lane in 0..32u32 {
            let off = 256 + (lane as usize) * 4;
            let got_w = u32::from_le_bytes(got[off..off + 4].try_into().unwrap());
            assert_eq!(
                got_w,
                magic_base + lane,
                "strategy={strategy:?} RDNA2 store_lanes lane {lane} mismatch"
            );
        }

        let gstats = sched.stats().expect("scheduler stats").gates;
        drop(readback_buf);
        drop(staging_buf);
        drop(fixture);
        let inst = Arc::clone(host.instance());
        drop(host);
        assert_zero_vvl_and_quiescence(
            &inst,
            Some(gstats),
            &format!("w4_forced_strategy_matrix({strategy:?})"),
        );
    }
}

/// Test 2: Multi-threaded `SUBMIT_ASYNC` 1 µs overwrite isolation under BOTH strategies.
pub fn run_submit_async_1us_overwrite_isolation() {
    for (idx, strategy) in [
        MemoryBackingKind::RebarHostSparse,
        MemoryBackingKind::DeviceLocalStagedSparse,
    ]
    .into_iter()
    .enumerate()
    {
        let inst_cfg = InstanceConfig {
            app_name: format!("w4-async-1us-{strategy:?}"),
            api_version: vk::make_api_version(0, 1, 4, 0),
            surface_mode: SurfaceMode::Headless,
            validation: ValidationMode::Enabled,
            synchronization_validation: true,
            request_swapchain_colorspace: false,
        };
        let instance = match VulkanInstance::new(&inst_cfg) {
            Ok(i) => Arc::new(i),
            Err(err) if idx == 0 => {
                eprintln!("SKIP: VulkanInstance unavailable: {err}");
                return;
            }
            Err(err) => panic!("VulkanInstance failed on {strategy:?}: {err}"),
        };
        let dev_cfg = DeviceConfig {
            selection: DeviceSelection::from_env(),
            allow_bring_up_tier: true,
            quirk_overrides: QuirkOverrides::from_env(),
            enable_swapchain: false,
            ..DeviceConfig::default()
        };
        let device = match VulkanDevice::new(Arc::clone(&instance), &dev_cfg) {
            Ok(d) => Arc::new(d),
            Err(err) if idx == 0 => {
                eprintln!("SKIP: VulkanDevice unavailable: {err}");
                return;
            }
            Err(err) => panic!("VulkanDevice failed on {strategy:?}: {err}"),
        };

        let gate = BlockingSubmitGate::new(false);
        let space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 64,
                    piece_hash_lru_cap_bytes: 1024 * 1024,
                    snapshot_ring_bytes: 2 * 1024 * 1024,
                    ..Default::default()
                },
                Arc::new(VirtualPageProtectOps::new()),
            )
            .expect("AddressSpace::try_new"),
        );
        let (mut backing, mut budget) = build_backing_strategy(&device, strategy);
        let backing_slot = backing.allocate_slot(&mut budget).expect("allocate_slot");

        // Declare ALL GPU resources BEFORE `scheduler` so Rust reverse-drop order ALWAYS
        // drains & shuts down `QueueScheduler` idle before any Vulkan handle drops on unwind!
        let fixture = SparsePageFixture::new(Arc::clone(&device), strategy, 1);
        assert_eq!(fixture.strategy, strategy);
        if strategy == MemoryBackingKind::DeviceLocalStagedSparse {
            assert_eq!(fixture.sparse_map_calls, 0);
        }
        let layout = Arc::new(
            UnifiedPipelineLayout::new(
                Arc::clone(&device),
                BindlessConfig::from_capabilities(device.caps()),
                PipelineLayoutMode::Auto,
            )
            .expect("UnifiedPipelineLayout"),
        );
        let target_caps = target_caps_from_device(device.caps());
        let compiled = vk_shader_compiler::compile_bytes(
            &rdna2_copy_u32_lanes_kernel(),
            &target_caps,
            None,
            None,
        )
        .expect("compile copy_lanes");
        let telem = PipelineCacheTelemetry::new();
        let copy_pso = build_compute_pipeline(
            Arc::clone(&device),
            &layout,
            &ComputePsoDesc {
                shader: ShaderStageInput::new(
                    compiled.spirv,
                    compiled.spec_digest,
                    compiled.manifest.writes_buffer,
                ),
                spec_params: None,
                side_effects: PsoSideEffects {
                    writes_uav_or_bda: true,
                    ..PsoSideEffects::default()
                },
            },
            None,
            &telem,
        )
        .expect("build copy_pso");
        let mut staging = OwnedBdaBuffer::new(
            Arc::clone(&device),
            4096,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )
        .expect("staging ring");
        let out_list1 = OwnedBdaBuffer::new(
            Arc::clone(&device),
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
            true,
        )
        .expect("out_list1");
        let out_list2 = OwnedBdaBuffer::new(
            Arc::clone(&device),
            256,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::HOST_CACHED,
            true,
        )
        .expect("out_list2");
        let cmd_pool = OwnedCommandPool::new_direct(Arc::clone(&device), 3);
        let (cmd_sentinel, cmd_l1, cmd_l2) = (cmd_pool.cmds[0], cmd_pool.cmds[1], cmd_pool.cmds[2]);

        let sched_cfg = SchedulerConfig {
            max_frames: 64,
            submit_credits: Some(space.submit_credits().clone()),
            ..SchedulerConfig::default()
        }
        .with_submit_gate(Arc::clone(&gate) as Arc<dyn vk_scheduler::SubmitGate>);
        let scheduler =
            QueueScheduler::spawn(Arc::clone(&device), sched_cfg).expect("spawn QueueScheduler");
        let sched = scheduler.handle();

        let mut sbatch = SparseBatch::new();
        sbatch.ops.push(SparseBindOp::Bind {
            frame_id: Some(PhysFrameId(0)),
            buffer: fixture.buffer,
            resource_offset: 0,
            size: ZERO_PAGE_BYTES,
            memory: fixture.memory,
            memory_offset: 0,
        });
        // SAFETY: `fixture` is declared before `scheduler` and stays live until GPU idle.
        let bind_out = unsafe { sched.submit_sparse(sbatch) }
            .expect("submit_sparse")
            .wait()
            .expect("dispatch sparse");
        assert!(sched.wait_ticket(bind_out.ticket, Duration::from_secs(5)).unwrap());

        let sec = SectionView::try_new_zeroed().expect("tracked guest page");
        let handle = space
            .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::CpuPreferred)
            .expect("alloc guest frame");
        space
            .map_va(0x2_0000_0000, handle, 1, MAP_FLAG_IS_MEM_MAPPED)
            .expect("map guest va");

        let raw = device.raw();
        let staging_raw = staging.raw();
        let record_upload_and_dispatch =
            |cmd: vk::CommandBuffer, staging_off: u64, dst_buf: &OwnedBdaBuffer| {
                let begin_ci = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                let pre = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .buffer(fixture.buffer)
                    .offset(0)
                    .size(128)];
                let copy_rgn = [vk::BufferCopy::default()
                    .src_offset(staging_off)
                    .dst_offset(0)
                    .size(128)];
                let post_copy = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COPY)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .buffer(fixture.buffer)
                    .offset(0)
                    .size(128)];
                let post_cs = [vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)
                    .buffer(dst_buf.raw())
                    .offset(0)
                    .size(128)];
                let dst_bda = dst_buf.device_address();
                let pc_words: [u32; 4] = [
                    fixture.device_address as u32,
                    (fixture.device_address >> 32) as u32,
                    dst_bda as u32,
                    (dst_bda >> 32) as u32,
                ];
                let mut pc_bytes = [0u8; 16];
                for (i, w) in pc_words.iter().enumerate() {
                    pc_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
                }
                let d1 = vk::DependencyInfo::default().buffer_memory_barriers(&pre);
                let d2 = vk::DependencyInfo::default().buffer_memory_barriers(&post_copy);
                let d3 = vk::DependencyInfo::default().buffer_memory_barriers(&post_cs);
                // SAFETY: `cmd` was reset after retirement; all buffers & PSO outlive `scheduler`.
                unsafe {
                    raw.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                        .expect("reset cmd");
                    raw.begin_command_buffer(cmd, &begin_ci).expect("begin");
                    raw.cmd_pipeline_barrier2(cmd, &d1);
                    raw.cmd_copy_buffer(cmd, staging_raw, fixture.buffer, &copy_rgn);
                    raw.cmd_pipeline_barrier2(cmd, &d2);
                    raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, copy_pso.raw());
                    raw.cmd_push_constants(
                        cmd,
                        layout.pipeline_layout(),
                        layout.push_constant_stages(),
                        0,
                        &pc_bytes,
                    );
                    raw.cmd_dispatch(cmd, 1, 1, 1);
                    raw.cmd_pipeline_barrier2(cmd, &d3);
                    raw.end_command_buffer(cmd).expect("end");
                }
            };

        for round in 0..3u32 {
            let pat_a: Vec<u8> = (0..32u32)
                .flat_map(|i| (0xA100_0000u32 + round * 0x100 + i).to_le_bytes())
                .collect();
            let pat_b: Vec<u8> = (0..32u32)
                .flat_map(|i| (0xB200_0000u32 + round * 0x100 + i).to_le_bytes())
                .collect();

            // Verify BOTH strategies route in-flight conflicts via `UploadPlan::StagedCopy`
            // (so `RebarHostSparse` never stomps mapped VRAM while `List_1` is in-flight).
            let conflict_plan = backing
                .plan_upload(handle, backing_slot, 0, 128, true, u64::from(round + 1))
                .expect("in-flight plan_upload");
            assert!(
                matches!(
                    conflict_plan,
                    UploadPlan::StagedCopy {
                        needs_war_waw_barrier: true,
                        ..
                    }
                ),
                "strategy={strategy:?} must stage in-flight overwrites with WAR+WAW barrier"
            );

            // RAII hold guard releases `BlockingSubmitGate` even if an assertion panics!
            let hold_guard = gate.hold_guard();
            // SAFETY: Recording an empty no-op primary command buffer as the held sentinel.
            unsafe {
                raw.reset_command_buffer(cmd_sentinel, vk::CommandBufferResetFlags::empty())
                    .expect("reset sentinel");
                let begin_ci = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                raw.begin_command_buffer(cmd_sentinel, &begin_ci).unwrap();
                raw.end_command_buffer(cmd_sentinel).unwrap();
            }
            // SAFETY: `cmd_sentinel` belongs to `cmd_pool` which outlives `scheduler`.
            let sent_rx = unsafe {
                sched
                    .submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmd_sentinel))
                    .expect("submit sentinel")
            };
            let t_hold = Instant::now();
            while gate.blocked_waiters() == 0 {
                assert!(
                    t_hold.elapsed() < Duration::from_secs(3),
                    "timed out waiting for physical queue owner to enter BlockingSubmitGate"
                );
                thread::yield_now();
            }

            // Dedicated title thread captures `snap1` (Pattern A), keeps `snap1` ALIVE across the
            // 1 µs spin + Pattern B overwrite + `snap2` capture (coexisting in `SnapshotRing`),
            // and ONLY THEN stages `snap1` and `snap2` while `BlockingSubmitGate` is still held!
            let (rx1, rx2) = thread::scope(|s| {
                let title = s.spawn(|| {
                    sec.write_bytes(0, &pat_a).unwrap();
                    space.dirty_bitset().set(handle.id);
                    let credit1 = space.submit_credits().acquire().expect("credit1");
                    let snap1 = space
                        .capture_submission_snapshot(credit1)
                        .expect("capture snap1");
                    assert!(!snap1.delta.payload.is_overflow());
                    assert!(
                        snap1
                            .delta
                            .spans
                            .iter()
                            .any(|sp| sp.page_offset == 0 && sp.len >= 128)
                    );

                    // 1 µs later, while `snap1` is STILL alive in `SnapshotRing` and scheduler is
                    // STILL held busy, overwrite the exact same guest bytes with Pattern B!
                    let t_1us = Instant::now();
                    while t_1us.elapsed() < Duration::from_micros(1) {
                        std::hint::spin_loop();
                    }
                    assert!(
                        gate.blocked_waiters() >= 1,
                        "QueueScheduler physical owner MUST still be held during 1 µs overwrite"
                    );

                    sec.write_bytes(0, &pat_b).unwrap();
                    space.dirty_bitset().set(handle.id);
                    let credit2 = space.submit_credits().acquire().expect("credit2");
                    let snap2 = space
                        .capture_submission_snapshot(credit2)
                        .expect("capture snap2");
                    assert!(!snap2.delta.payload.is_overflow());
                    assert!(
                        snap2
                            .delta
                            .spans
                            .iter()
                            .any(|sp| sp.page_offset == 0 && sp.len >= 128)
                    );

                    // ONLY AFTER guest memory was overwritten with Pattern B and BOTH snapshots
                    // coexist in `SnapshotRing`, read their payloads into the GPU staging ring!
                    staging
                        .write_bytes(0, &snap1.delta.payload.as_slice()[..128])
                        .expect("stage snap1");
                    staging
                        .write_bytes(1024, &snap2.delta.payload.as_slice()[..128])
                        .expect("stage snap2");
                    record_upload_and_dispatch(cmd_l1, 0, &out_list1);
                    record_upload_and_dispatch(cmd_l2, 1024, &out_list2);

                    let mut work1 = SubmitWork::from_command_buffer(cmd_l1);
                    work1.touched_frames.push(PhysFrameId(0));
                    // SAFETY: `cmd_l1` and referenced buffers outlive `scheduler`.
                    let r1 = unsafe {
                        sched
                            .submit_with_snapshot(QueueRole::Direct, work1, snap1)
                            .expect("submit List_1")
                    };
                    let mut work2 = SubmitWork::from_command_buffer(cmd_l2);
                    work2.touched_frames.push(PhysFrameId(0));
                    // SAFETY: `cmd_l2` and referenced buffers outlive `scheduler`.
                    let r2 = unsafe {
                        sched
                            .submit_with_snapshot(QueueRole::Direct, work2, snap2)
                            .expect("submit List_2")
                    };
                    (r1, r2)
                });
                title.join().expect("title thread joined")
            });

            drop(hold_guard);
            let _ = sent_rx.wait().expect("sentinel dispatch");
            let out1 = rx1.wait().expect("List_1 dispatch");
            let out2 = rx2.wait().expect("List_2 dispatch");
            assert!(sched.wait_ticket(out1.ticket, Duration::from_secs(5)).unwrap());
            assert!(sched.wait_ticket(out2.ticket, Duration::from_secs(5)).unwrap());
            backing.reclaim_completed(u64::from(round + 1));

            let got_l1 = out_list1.read_bytes(0, 128).expect("read out_list1");
            let got_l2 = out_list2.read_bytes(0, 128).expect("read out_list2");
            assert_eq!(
                got_l1, pat_a,
                "strategy={strategy:?} round={round}: List_1 MUST observe 100% Pattern A"
            );
            assert_eq!(
                got_l2, pat_b,
                "strategy={strategy:?} round={round}: List_2 MUST observe 100% Pattern B"
            );
        }

        assert!(gate.entered_count() >= 9);
        let gstats = sched.stats().expect("stats").gates;
        scheduler.shutdown();
        drop(cmd_pool);
        drop(copy_pso);
        drop(layout);
        drop(out_list2);
        drop(out_list1);
        drop(staging);
        drop(fixture);
        drop(device);
        assert_zero_vvl_and_quiescence(
            &instance,
            Some(gstats),
            &format!("w4_submit_async_1us_overwrite_isolation({strategy:?})"),
        );
    }
}

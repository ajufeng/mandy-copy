//! Live Vulkan 1.3 + Khronos Validation Layers + Synchronization Validation integration
//! tests for `vk-scheduler`.
//!
//! ALWAYS pin Raphael iGPU (NEVER run on RX 7900 XTX):
//! `MESA_VK_DEVICE_SELECT='1002:164e!' VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --manifest-path vulkan/Cargo.toml -p vk-scheduler --offline -- --nocapture`

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use ash::vk;
use smallvec::smallvec;
use vk_backend::{
    DeviceConfig, InstanceConfig, QueueRole, QuirkOverride, QuirkOverrides, SparseRange,
    SurfaceMode, ValidationMode, VulkanDevice, VulkanInstance, ZERO_PAGE_BYTES,
};
use vk_cmd_ir::{GpuVa, ValueSize};
use vk_memory::{
    PhysFrameId, arena_buffer_create_flags, arena_buffer_usage_flags, select_memory_type,
    vk_memory_allocate_flags_info,
};
use vk_scheduler::{
    AtomicValueMemory, FENCE_DEVICE_LOST_VALUE, FenceId, GateCompareOp, GateConfig, GatePredicate,
    QueueScheduler, SchedulerConfig, SparseBatch, SubmitWork,
};

fn try_create_vvl_device(
    quirk_overrides: QuirkOverrides,
) -> Option<(Arc<VulkanInstance>, Arc<VulkanDevice>)> {
    let inst_cfg = InstanceConfig {
        app_name: "vk-scheduler-vvl-test".to_owned(),
        api_version: vk::make_api_version(0, 1, 4, 0),
        surface_mode: SurfaceMode::Headless,
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        request_swapchain_colorspace: false,
    };
    let instance = match VulkanInstance::new(&inst_cfg) {
        Ok(i) => Arc::new(i),
        Err(err) => {
            eprintln!("SKIP: VulkanInstance unavailable in environment: {err}");
            return None;
        }
    };
    let devs = match instance.enumerate_physical_devices() {
        Ok(d) if !d.is_empty() => d,
        Ok(_) => {
            eprintln!("SKIP: no Vulkan physical devices exposed");
            return None;
        }
        Err(err) => {
            eprintln!("SKIP: enumerate_physical_devices failed: {err}");
            return None;
        }
    };
    let _ = devs;

    if instance.is_validation_active() {
        assert!(
            instance.is_sync_validation_active(),
            "VK_EXT_validation_features Synchronization Validation must be active"
        );
    }

    let dev_cfg = DeviceConfig {
        allow_bring_up_tier: true,
        quirk_overrides,
        ..DeviceConfig::default()
    };
    let device = match VulkanDevice::new(instance.clone(), &dev_cfg) {
        Ok(d) => Arc::new(d),
        Err(err) => {
            eprintln!("SKIP: VulkanDevice unavailable: {err}");
            return None;
        }
    };
    eprintln!(
        "vk-scheduler VVL device: {} (driver={:?}, vvl={}, sync_val={}, zero_page_quirk={})",
        device.caps().identity.device_name,
        device.caps().identity.driver_id,
        instance.is_validation_active(),
        instance.is_sync_validation_active(),
        device.quirks().sparse_unbind_zero_page,
    );
    Some((instance, device))
}

fn assert_zero_vvl_errors(instance: &VulkanInstance, context: &str) {
    let count = instance.validation_error_count();
    assert_eq!(
        count,
        0,
        "expected 0 VVL / Sync Validation errors during {context}, got {count}: {:?}",
        instance.validation_errors()
    );
}

fn create_host_buffer(
    device: &VulkanDevice,
    size: u64,
    usage: vk::BufferUsageFlags,
    families: &[u32],
) -> (vk::Buffer, vk::DeviceMemory) {
    let raw = device.raw();
    let mut ci = vk::BufferCreateInfo::default().size(size).usage(usage);
    if families.len() > 1 {
        ci = ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(families);
    } else {
        ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    // SAFETY: `raw` is a valid device and `ci` is spec-compliant.
    let buf = unsafe { raw.create_buffer(&ci, None) }.expect("create_buffer");
    // SAFETY: `buf` is live.
    let req = unsafe { raw.get_buffer_memory_requirements(buf) };
    let mem_type = select_memory_type(
        device.vulkan_memory_facts(),
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
        req.size,
    )
    .expect("host-visible coherent memory type");
    let alloc_ci = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    // SAFETY: `alloc_ci` uses a probed valid memory type.
    let mem = unsafe { raw.allocate_memory(&alloc_ci, None) }.expect("allocate_memory");
    // SAFETY: `mem` satisfies `buf`'s memory requirements.
    unsafe { raw.bind_buffer_memory(buf, mem, 0) }.expect("bind_buffer_memory");
    (buf, mem)
}

fn read_u32_buffer(device: &VulkanDevice, mem: vk::DeviceMemory, count: usize) -> Vec<u32> {
    let raw = device.raw();
    let byte_len = (count * std::mem::size_of::<u32>()) as u64;
    // SAFETY: `mem` is host-visible + coherent and has at least `byte_len` bytes.
    let ptr = unsafe {
        raw.map_memory(mem, 0, byte_len, vk::MemoryMapFlags::empty())
            .expect("map_memory")
    };
    // SAFETY: `ptr` is valid for `count` `u32` values (host-coherent after GPU wait).
    let words = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), count).to_vec() };
    // SAFETY: Matches `map_memory` above.
    unsafe { raw.unmap_memory(mem) };
    words
}

fn create_pool_and_cmds(
    device: &VulkanDevice,
    family_index: u32,
    count: u32,
) -> (vk::CommandPool, Vec<vk::CommandBuffer>) {
    let raw = device.raw();
    let pool_ci = vk::CommandPoolCreateInfo::default()
        .queue_family_index(family_index)
        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
    // SAFETY: `family_index` was created on `device`.
    let pool = unsafe { raw.create_command_pool(&pool_ci, None) }.expect("create_command_pool");
    let alloc_ci = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(count);
    // SAFETY: `pool` is valid.
    let cmds =
        unsafe { raw.allocate_command_buffers(&alloc_ci) }.expect("allocate_command_buffers");
    (pool, cmds)
}

#[test]
fn vvl_multi_queue_timeline_submit2_copy_and_readback() {
    let Some((instance, device)) = try_create_vvl_device(QuirkOverrides::default()) else {
        return;
    };

    let cfg = SchedulerConfig {
        max_frames: 256,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn(device.clone(), cfg).expect("spawn QueueScheduler");
    let handle = sched.handle();

    let raw = device.raw();
    let copy_fam = device.queues().async_copy.family_index;
    let direct_fam = device.queues().direct.family_index;
    let mut families = vec![direct_fam];
    if copy_fam != direct_fam {
        families.push(copy_fam);
    }

    const WORD_COUNT: usize = 1024;
    const BYTE_LEN: u64 = (WORD_COUNT * 4) as u64;
    const FILL_PATTERN: u32 = 0xA55A_1234;

    let (src_buf, src_mem) = create_host_buffer(
        &device,
        BYTE_LEN,
        vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
        &families,
    );
    let (readback_buf, readback_mem) = create_host_buffer(
        &device,
        BYTE_LEN,
        vk::BufferUsageFlags::TRANSFER_DST,
        &families,
    );

    let (copy_pool, copy_cmds) = create_pool_and_cmds(&device, copy_fam, 1);
    let (direct_pool, direct_cmds) = create_pool_and_cmds(&device, direct_fam, 1);

    // 1. Record buffer fill on AsyncCopy queue.
    let begin_ci = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `copy_cmds[0]` is a valid primary command buffer; `src_buf` is live.
    unsafe {
        raw.begin_command_buffer(copy_cmds[0], &begin_ci)
            .expect("begin copy cmd");
        raw.cmd_fill_buffer(copy_cmds[0], src_buf, 0, BYTE_LEN, FILL_PATTERN);
        raw.end_command_buffer(copy_cmds[0]).expect("end copy cmd");
    }

    // 2. Record copy-to-readback + host visibility barrier on Direct queue.
    let region = [vk::BufferCopy::default().size(BYTE_LEN)];
    let host_barrier = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)
        .buffer(readback_buf)
        .offset(0)
        .size(BYTE_LEN)];
    let dep_info = vk::DependencyInfo::default().buffer_memory_barriers(&host_barrier);
    // SAFETY: `direct_cmds[0]` is valid; `src_buf` and `readback_buf` are live.
    unsafe {
        raw.begin_command_buffer(direct_cmds[0], &begin_ci)
            .expect("begin direct cmd");
        raw.cmd_copy_buffer(direct_cmds[0], src_buf, readback_buf, &region);
        raw.cmd_pipeline_barrier2(direct_cmds[0], &dep_info);
        raw.end_command_buffer(direct_cmds[0])
            .expect("end direct cmd");
    }

    // 3. Submit AsyncCopy fill -> timeline wait -> Direct copy-to-readback -> caller-thread wait!
    // SAFETY: `copy_cmds[0]` and `src_buf` belong to `device` and stay alive until `wait_idle`.
    let copy_out = unsafe {
        handle.submit(
            QueueRole::AsyncCopy,
            SubmitWork::from_command_buffer(copy_cmds[0]),
        )
    }
    .expect("submit AsyncCopy")
    .wait()
    .expect("AsyncCopy dispatched");

    let mut direct_work = SubmitWork::from_command_buffer(direct_cmds[0]);
    direct_work
        .extra_waits
        .add(copy_out.ticket, vk::PipelineStageFlags2::COPY);
    // SAFETY: `direct_cmds[0]`, `src_buf`, and `readback_buf` belong to `device` and stay alive.
    let direct_out = unsafe { handle.submit(QueueRole::Direct, direct_work) }
        .expect("submit Direct")
        .wait()
        .expect("Direct dispatched");
    assert_eq!(
        direct_out
            .waited_on
            .get(QueueRole::AsyncCopy)
            .map(|w| w.ticket),
        Some(copy_out.ticket)
    );

    assert!(
        handle
            .wait_ticket(direct_out.ticket, Duration::from_secs(5))
            .expect("wait Direct ticket"),
        "Direct timeline ticket must complete within 5s"
    );

    // 4. Verify exact bytes on CPU.
    let words = read_u32_buffer(&device, readback_mem, WORD_COUNT);
    assert_eq!(words.len(), WORD_COUNT);
    for (idx, &w) in words.iter().enumerate() {
        assert_eq!(w, FILL_PATTERN, "mismatch at word {idx}");
    }

    // 5. Clean teardown in reverse order.
    assert!(handle.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    // SAFETY: GPU work has retired cleanly.
    unsafe {
        raw.destroy_command_pool(direct_pool, None);
        raw.destroy_command_pool(copy_pool, None);
        raw.destroy_buffer(readback_buf, None);
        raw.destroy_buffer(src_buf, None);
        raw.free_memory(readback_mem, None);
        raw.free_memory(src_mem, None);
    }
    sched.shutdown();
    drop(device);
    assert_zero_vvl_errors(&instance, "multi-queue timeline vkQueueSubmit2 copy & readback");
}

fn run_four_step_sparse_mode_test(force_zero_page: bool, label: &str) {
    let quirk_override = if force_zero_page {
        QuirkOverride::ForceOn
    } else {
        QuirkOverride::ForceOff
    };
    let Some((instance, device)) = try_create_vvl_device(QuirkOverrides {
        sparse_unbind_zero_page: quirk_override,
        ..QuirkOverrides::default()
    }) else {
        return;
    };
    assert_eq!(device.quirks().sparse_unbind_zero_page, force_zero_page);

    let cfg = SchedulerConfig {
        max_frames: 256,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn(device.clone(), cfg).expect("spawn QueueScheduler");
    let handle = sched.handle();

    let raw = device.raw();
    let arena_caps = device.arena_capabilities();
    let unique_fams = device.queues().unique_family_indices();
    let total_size = 4 * ZERO_PAGE_BYTES;

    let mut sparse_ci = vk::BufferCreateInfo::default()
        .flags(arena_buffer_create_flags(false))
        .size(total_size)
        .usage(arena_buffer_usage_flags(&arena_caps));
    if unique_fams.len() > 1 {
        sparse_ci = sparse_ci
            .sharing_mode(vk::SharingMode::CONCURRENT)
            .queue_family_indices(&unique_fams);
    } else {
        sparse_ci = sparse_ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
    }
    // SAFETY: `sparse_ci` uses probed supported sparse flags.
    let sparse_buf = unsafe { raw.create_buffer(&sparse_ci, None) }.expect("create sparse buffer");
    // SAFETY: `sparse_buf` is valid.
    let sparse_req = unsafe { raw.get_buffer_memory_requirements(sparse_buf) };

    let alloc_sparse_page = || -> vk::DeviceMemory {
        let mem_type = select_memory_type(
            device.vulkan_memory_facts(),
            sparse_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ZERO_PAGE_BYTES,
        )
        .expect("sparse backing memory type");
        let mut alloc_flags = vk_memory_allocate_flags_info(false);
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(ZERO_PAGE_BYTES)
            .memory_type_index(mem_type)
            .push_next(&mut alloc_flags);
        // SAFETY: Valid sparse-compatible memory allocation with DEVICE_ADDRESS.
        unsafe { raw.allocate_memory(&alloc_ci, None) }.expect("alloc sparse backing page")
    };
    let mem_a = alloc_sparse_page();
    let mem_b = alloc_sparse_page();

    let direct_fam = device.queues().direct.family_index;
    let (readback_buf, readback_mem) = create_host_buffer(
        &device,
        ZERO_PAGE_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        &[direct_fam],
    );
    let (direct_pool, direct_cmds) = create_pool_and_cmds(&device, direct_fam, 3);
    let frame_id = PhysFrameId(0);

    let record_fill_and_readback = |cmd: vk::CommandBuffer, pattern: u32| {
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let copy_region = [vk::BufferCopy::default().size(ZERO_PAGE_BYTES)];
        let fill_to_copy = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .buffer(sparse_buf)
            .offset(0)
            .size(ZERO_PAGE_BYTES)];
        let dep_copy = vk::DependencyInfo::default().buffer_memory_barriers(&fill_to_copy);
        let copy_to_host = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .buffer(readback_buf)
            .offset(0)
            .size(ZERO_PAGE_BYTES)];
        let dep_host = vk::DependencyInfo::default().buffer_memory_barriers(&copy_to_host);
        // SAFETY: `cmd`, `sparse_buf`, and `readback_buf` are valid.
        unsafe {
            raw.begin_command_buffer(cmd, &begin_ci).expect("begin cmd");
            raw.cmd_fill_buffer(cmd, sparse_buf, 0, ZERO_PAGE_BYTES, pattern);
            raw.cmd_pipeline_barrier2(cmd, &dep_copy);
            raw.cmd_copy_buffer(cmd, sparse_buf, readback_buf, &copy_region);
            raw.cmd_pipeline_barrier2(cmd, &dep_host);
            raw.end_command_buffer(cmd).expect("end cmd");
        }
    };

    let record_readback = |cmd: vk::CommandBuffer| {
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let copy_region = [vk::BufferCopy::default().size(ZERO_PAGE_BYTES)];
        let copy_to_host = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .buffer(readback_buf)
            .offset(0)
            .size(ZERO_PAGE_BYTES)];
        let dep_host = vk::DependencyInfo::default().buffer_memory_barriers(&copy_to_host);
        // SAFETY: `cmd`, `sparse_buf`, and `readback_buf` are valid.
        unsafe {
            raw.begin_command_buffer(cmd, &begin_ci).expect("begin cmd");
            raw.cmd_copy_buffer(cmd, sparse_buf, readback_buf, &copy_region);
            raw.cmd_pipeline_barrier2(cmd, &dep_host);
            raw.end_command_buffer(cmd).expect("end cmd");
        }
    };

    // Steps 1 -> 2 -> 3 pipelined WITHOUT `.wait()` between submit and submit_sparse!
    let mut bind_a = SparseBatch::new();
    bind_a.push_bind(sparse_buf, 0, ZERO_PAGE_BYTES, mem_a, 0, Some(frame_id));
    // SAFETY: `sparse_buf` and `mem_a` belong to `device` and stay alive until `wait_idle`.
    let r_bind_a = unsafe { handle.submit_sparse(bind_a) }.expect("submit bind_a");

    record_fill_and_readback(direct_cmds[0], 0x1122_3344);
    let mut write_a = SubmitWork::from_command_buffer(direct_cmds[0]);
    write_a.touched_frames = smallvec![frame_id];
    // SAFETY: `direct_cmds[0]`, `sparse_buf`, and `readback_buf` belong to `device` and stay alive.
    let r_write_a = unsafe { handle.submit(QueueRole::Direct, write_a) }.expect("submit write_a");

    let mut unbind_batch = SparseBatch::new();
    unbind_batch.push_unbind(
        sparse_buf,
        SparseRange::new(0, ZERO_PAGE_BYTES),
        Some(total_size),
        Some(frame_id),
    );
    // SAFETY: `sparse_buf` belongs to `device` and stays alive until `wait_idle`.
    let r_unbind = unsafe { handle.submit_sparse(unbind_batch) }.expect("submit unbind");

    let bind_a_out = r_bind_a.wait().expect("bind_a dispatched");
    let write_a_out = r_write_a.wait().expect("write_a dispatched");
    let unbind_out = r_unbind.wait().expect("unbind dispatched");
    assert_eq!(bind_a_out.ticket.role, QueueRole::SparseBind);
    assert!(unbind_out.ticket.value > bind_a_out.ticket.value);

    // Verify zero reads after unbind when backed by ZeroPage or strict non-resident residency.
    if force_zero_page || device.caps().residency_non_resident_strict {
        record_readback(direct_cmds[1]);
        let mut read_zero = SubmitWork::from_command_buffer(direct_cmds[1]);
        read_zero.touched_frames = smallvec![frame_id];
        // SAFETY: `direct_cmds[1]`, `sparse_buf`, and `readback_buf` are live on `device`.
        let read_zero_out = unsafe { handle.submit(QueueRole::Direct, read_zero) }
            .expect("submit read_zero")
            .wait()
            .expect("read_zero dispatched");
        assert!(
            handle
                .wait_ticket(read_zero_out.ticket, Duration::from_secs(5))
                .expect("wait read_zero")
        );
        let words = read_u32_buffer(&device, readback_mem, (ZERO_PAGE_BYTES / 4) as usize);
        assert!(
            words.iter().all(|&w| w == 0),
            "unbound page under {label} must read all zeros"
        );
    } else {
        assert!(
            handle
                .wait_ticket(write_a_out.ticket, Duration::from_secs(5))
                .expect("wait write_a")
        );
    }

    // Step 4: Rebind `mem_b` -> Direct writes 0x5566_7788 -> readback verifies!
    let mut bind_b = SparseBatch::new();
    bind_b.push_bind(sparse_buf, 0, ZERO_PAGE_BYTES, mem_b, 0, Some(frame_id));
    // SAFETY: `sparse_buf` and `mem_b` belong to `device` and stay alive until `wait_idle`.
    let bind_b_out = unsafe { handle.submit_sparse(bind_b) }
        .expect("submit sparse bind_b")
        .wait()
        .expect("bind_b dispatched");

    let recycle_ticket = handle
        .backing_recycle_ticket(&[frame_id])
        .expect("backing_recycle_ticket");
    assert_eq!(recycle_ticket, bind_b_out.ticket);

    record_fill_and_readback(direct_cmds[2], 0x5566_7788);
    let mut write_b = SubmitWork::from_command_buffer(direct_cmds[2]);
    write_b.touched_frames = smallvec![frame_id];
    // SAFETY: `direct_cmds[2]`, `sparse_buf`, and `readback_buf` belong to `device` and stay alive.
    let write_b_out = unsafe { handle.submit(QueueRole::Direct, write_b) }
        .expect("submit write_b")
        .wait()
        .expect("write_b dispatched");
    assert!(
        handle
            .wait_ticket(write_b_out.ticket, Duration::from_secs(5))
            .expect("wait write_b")
    );
    let words_b = read_u32_buffer(&device, readback_mem, (ZERO_PAGE_BYTES / 4) as usize);
    assert!(
        words_b.iter().all(|&w| w == 0x5566_7788),
        "rebound page under {label} must read exact 0x5566_7788"
    );

    assert!(handle.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    // SAFETY: All GPU work and sparse binds retired cleanly.
    unsafe {
        raw.destroy_command_pool(direct_pool, None);
        raw.destroy_buffer(readback_buf, None);
        raw.destroy_buffer(sparse_buf, None);
        raw.free_memory(readback_mem, None);
        raw.free_memory(mem_b, None);
        raw.free_memory(mem_a, None);
    }
    sched.shutdown();
    drop(device);
    assert_zero_vvl_errors(&instance, label);
}

#[test]
fn vvl_four_step_sparse_rebind_to_zero_page() {
    run_four_step_sparse_mode_test(true, "4-step sparse RebindToZeroPage");
}

#[test]
fn vvl_four_step_sparse_unbind_null() {
    run_four_step_sparse_mode_test(false, "4-step sparse UnbindNull");
}

#[test]
fn vvl_simulated_inject_device_lost_and_drop_zero_vuid_errors() {
    let Some((instance, device)) = try_create_vvl_device(QuirkOverrides {
        sparse_unbind_zero_page: QuirkOverride::ForceOn,
        ..QuirkOverrides::default()
    }) else {
        return;
    };

    let cfg = SchedulerConfig {
        max_frames: 128,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn(device.clone(), cfg).expect("spawn QueueScheduler");
    let handle = sched.handle();

    let raw = device.raw();
    let direct_fam = device.queues().direct.family_index;
    let (buf, mem) = create_host_buffer(
        &device,
        ZERO_PAGE_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        &[direct_fam],
    );
    let (pool, cmds) = create_pool_and_cmds(&device, direct_fam, 1);

    let begin_ci = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cmds[0]` and `buf` are valid on `device`.
    unsafe {
        raw.begin_command_buffer(cmds[0], &begin_ci)
            .expect("begin cmd");
        raw.cmd_fill_buffer(cmds[0], buf, 0, ZERO_PAGE_BYTES, 0xDEAD_BEEF);
        raw.end_command_buffer(cmds[0]).expect("end cmd");
    }

    let fence_word = handle.register_fence(FenceId(99), 1);

    // Submit real GPU work and immediately trigger simulated inject_device_lost WITHOUT waiting!
    // SAFETY: `cmds[0]` and `buf` remain alive until after `sched` drops and drains `device.wait_idle()`.
    let _out = unsafe { handle.submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmds[0])) }
        .expect("submit")
        .wait()
        .expect("dispatched");

    handle.inject_device_lost("simulated live VVL device loss");
    assert_eq!(
        fence_word.load(Ordering::Acquire),
        FENCE_DEVICE_LOST_VALUE,
        "Fence Slot 12 word must immediately poison to u64::MAX on DeviceLost"
    );

    // Dropping QueueScheduler must NOT call vkGetDeviceFaultInfoEXT on a live VkDevice
    // (`VUID-07336`) AND must still wait idle before destroying semaphores (`VUID-05149`)!
    drop(sched);

    // SAFETY: `QueueScheduler::drop` waited `device.wait_idle()` cleanly.
    unsafe {
        raw.destroy_command_pool(pool, None);
        raw.destroy_buffer(buf, None);
        raw.free_memory(mem, None);
    }
    drop(device);
    assert_zero_vvl_errors(&instance, "simulated inject_device_lost + drop");
}

#[test]
fn vvl_graceful_shutdown_and_drop_zero_leaked_handles() {
    let Some((instance, device)) = try_create_vvl_device(QuirkOverrides {
        sparse_unbind_zero_page: QuirkOverride::ForceOn,
        ..QuirkOverrides::default()
    }) else {
        return;
    };

    let mem = Arc::new(AtomicValueMemory::new());
    let cfg = SchedulerConfig {
        max_frames: 128,
        gate_config: GateConfig {
            stall_timeout: Duration::from_secs(60),
            present_blocked_grace: Duration::from_secs(60),
            ..GateConfig::default()
        },
        value_memory: mem,
        ..SchedulerConfig::default()
    };
    let sched = QueueScheduler::spawn(device.clone(), cfg).expect("spawn QueueScheduler");
    let handle = sched.handle();

    // SAFETY: Empty SubmitWork carries zero raw Vulkan command buffers.
    let ckpt = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }
        .expect("submit checkpoint")
        .wait()
        .expect("checkpoint dispatched");
    assert!(
        handle
            .wait_ticket(ckpt.ticket, Duration::from_secs(5))
            .expect("wait checkpoint")
    );

    let mut held = SubmitWork::new();
    held.entry_gate = Some(GatePredicate::new(
        GpuVa(0x80_0000),
        1,
        GateCompareOp::Never,
        ValueSize::U64,
    ));
    // SAFETY: Empty SubmitWork carries zero raw Vulkan command buffers.
    let held_receipt =
        unsafe { handle.submit(QueueRole::AsyncCompute, held) }.expect("submit held gate");

    drop(sched);

    let err = held_receipt
        .wait()
        .expect_err("held gate must unwind cleanly with Shutdown on Drop");
    assert!(err.is_shutdown());

    drop(device);
    assert_zero_vvl_errors(&instance, "QueueScheduler Drop with ZeroPage & TimelinePool");
}

#[test]
fn vvl_blocking_submit_gate_on_direct_never_blocks_l0_or_async_compute() {
    use parking_lot::{Condvar, Mutex};
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;
    use std::thread::ThreadId;
    use std::time::Instant;
    use vk_scheduler::{ALL_QUEUE_ROLES, SubmitGate, SubmitGateGuard};

    struct LiveTargetedGate {
        target_tid: Mutex<Option<ThreadId>>,
        entered: Mutex<bool>,
        cv: Condvar,
        sleep_duration: Duration,
    }
    impl SubmitGate for LiveTargetedGate {
        fn enter_submit(&self) -> SubmitGateGuard<'_> {
            if *self.target_tid.lock() == Some(std::thread::current().id()) {
                {
                    let mut g = self.entered.lock();
                    *g = true;
                    self.cv.notify_all();
                }
                std::thread::sleep(self.sleep_duration);
            }
            SubmitGateGuard::noop()
        }
    }

    let Some((instance, device)) = try_create_vvl_device(QuirkOverrides::default()) else {
        return;
    };

    let gate = Arc::new(LiveTargetedGate {
        target_tid: Mutex::new(None),
        entered: Mutex::new(false),
        cv: Condvar::new(),
        sleep_duration: Duration::from_millis(500),
    });

    let cfg = SchedulerConfig {
        max_frames: 128,
        ..SchedulerConfig::default()
    }
    .with_submit_gate(gate.clone());
    let sched = QueueScheduler::spawn(device.clone(), cfg).expect("spawn QueueScheduler");
    let handle = sched.handle();

    // Verify exact physical VkQueue deduplication on live GPU!
    let unique_vk_queues: HashSet<vk::Queue> = ALL_QUEUE_ROLES
        .iter()
        .map(|&r| device.queues().by_role(r).queue)
        .collect();
    assert_eq!(
        handle.queue_owner_count(),
        unique_vk_queues.len(),
        "owner thread count must match distinct physical VkQueue count"
    );
    for &a in &ALL_QUEUE_ROLES {
        for &b in &ALL_QUEUE_ROLES {
            let same_vk = device.queues().by_role(a).queue == device.queues().by_role(b).queue;
            let same_tid = handle.queue_owner_thread_id(a) == handle.queue_owner_thread_id(b);
            assert_eq!(same_vk, same_tid, "owner deduplication mismatch for {a:?} vs {b:?}");
        }
    }

    let direct_tid = handle.queue_owner_thread_id(QueueRole::Direct).unwrap();
    let compute_tid = handle.queue_owner_thread_id(QueueRole::AsyncCompute).unwrap();
    *gate.target_tid.lock() = Some(direct_tid);

    let raw = device.raw();
    let direct_fam = device.queues().direct.family_index;
    let compute_fam = device.queues().async_compute.family_index;
    const BYTE_LEN: u64 = 4096;

    let (buf_a, mem_a) = create_host_buffer(
        &device,
        BYTE_LEN,
        vk::BufferUsageFlags::TRANSFER_DST,
        &[direct_fam],
    );
    let (buf_b, mem_b) = create_host_buffer(
        &device,
        BYTE_LEN,
        vk::BufferUsageFlags::TRANSFER_DST,
        &[compute_fam],
    );
    let (pool_a, cmds_a) = create_pool_and_cmds(&device, direct_fam, 1);
    let (pool_b, cmds_b) = create_pool_and_cmds(&device, compute_fam, 1);

    let record_fill = |cmd: vk::CommandBuffer, buf: vk::Buffer, pattern: u32| {
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let barrier = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .buffer(buf)
            .offset(0)
            .size(BYTE_LEN)];
        let dep = vk::DependencyInfo::default().buffer_memory_barriers(&barrier);
        // SAFETY: `cmd` and `buf` are valid live Vulkan handles on `device`.
        unsafe {
            raw.begin_command_buffer(cmd, &begin_ci).expect("begin");
            raw.cmd_fill_buffer(cmd, buf, 0, BYTE_LEN, pattern);
            raw.cmd_pipeline_barrier2(cmd, &dep);
            raw.end_command_buffer(cmd).expect("end");
        }
    };
    record_fill(cmds_a[0], buf_a, 0x1111_2222);
    record_fill(cmds_b[0], buf_b, 0x3333_4444);

    let fid = FenceId(500);
    let fence_word = handle.register_fence(fid, 0);

    // 1. Submit real GPU fill on Direct -> Direct's owner blocks 500 ms inside SubmitGate!
    // SAFETY: `cmds_a[0]` and `buf_a` remain live until after `wait_idle`.
    let r_a = unsafe {
        handle.submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmds_a[0]))
    }
    .expect("submit Direct");

    {
        let mut g = gate.entered.lock();
        if !*g {
            let _ = gate.cv.wait_for(&mut g, Duration::from_secs(2));
        }
        assert!(*g, "Direct owner must enter SubmitGate");
    }

    // 2. While Direct's owner is blocked 500 ms in SubmitGate: L0 CPU fence signal, stats, and
    //    (when AsyncCompute has its own physical VkQueue) real GPU submit on AsyncCompute run freely!
    let t_check = Instant::now();
    handle.signal_fence_cpu(fid, 999).expect("signal_fence_cpu");
    assert_eq!(fence_word.load(Ordering::Acquire), 999);
    let _ = handle.stats().expect("stats while Direct is blocked");

    let ran_b_concurrently = AtomicBool::new(false);
    if compute_tid != direct_tid {
        // SAFETY: `cmds_b[0]` and `buf_b` remain live until after `wait_idle`.
        let out_b = unsafe {
            handle.submit(
                QueueRole::AsyncCompute,
                SubmitWork::from_command_buffer(cmds_b[0]),
            )
        }
        .expect("submit AsyncCompute")
        .wait_timeout(Duration::from_millis(250))
        .expect("poll AsyncCompute")
        .expect("AsyncCompute must submit while Direct is blocked 500 ms in SubmitGate");
        assert!(
            handle
                .wait_ticket(out_b.ticket, Duration::from_secs(5))
                .expect("wait AsyncCompute")
        );
        let words_b = read_u32_buffer(&device, mem_b, (BYTE_LEN / 4) as usize);
        assert!(words_b.iter().all(|&w| w == 0x3333_4444));
        ran_b_concurrently.store(true, Ordering::Release);
    }
    assert!(
        t_check.elapsed() < Duration::from_millis(300),
        "L0 & AsyncCompute took {:?} while Direct was blocked 500 ms",
        t_check.elapsed()
    );
    if compute_tid != direct_tid {
        assert!(ran_b_concurrently.load(Ordering::Acquire));
    }

    // 3. Direct finishes after its 500 ms SubmitGate hold and writes exact pattern.
    let out_a = r_a
        .wait_timeout(Duration::from_secs(2))
        .expect("wait Direct")
        .expect("Direct dispatched");
    assert!(
        handle
            .wait_ticket(out_a.ticket, Duration::from_secs(5))
            .expect("wait Direct ticket")
    );
    let words_a = read_u32_buffer(&device, mem_a, (BYTE_LEN / 4) as usize);
    assert!(words_a.iter().all(|&w| w == 0x1111_2222));

    assert!(handle.wait_idle(Duration::from_secs(5)).expect("wait_idle"));
    // SAFETY: All GPU work has retired cleanly.
    unsafe {
        raw.destroy_command_pool(pool_b, None);
        raw.destroy_command_pool(pool_a, None);
        raw.destroy_buffer(buf_b, None);
        raw.destroy_buffer(buf_a, None);
        raw.free_memory(mem_b, None);
        raw.free_memory(mem_a, None);
    }
    sched.shutdown();
    drop(device);
    assert_zero_vvl_errors(
        &instance,
        "live blocking SubmitGate on Direct + concurrent L0 & AsyncCompute",
    );
}

#[test]
fn vvl_owner_thread_panic_poisons_fences_and_drops_with_zero_vuid_errors() {
    use std::sync::atomic::AtomicUsize;
    use vk_scheduler::{SubmitGate, SubmitGateGuard};

    struct PanicOnSecondSubmit(AtomicUsize);
    impl SubmitGate for PanicOnSecondSubmit {
        fn enter_submit(&self) -> SubmitGateGuard<'_> {
            if self.0.fetch_add(1, Ordering::AcqRel) == 1 {
                panic!("simulated live owner-thread panic inside SubmitGate");
            }
            SubmitGateGuard::noop()
        }
    }

    let Some((instance, device)) = try_create_vvl_device(QuirkOverrides {
        sparse_unbind_zero_page: QuirkOverride::ForceOn,
        ..QuirkOverrides::default()
    }) else {
        return;
    };

    let cfg = SchedulerConfig {
        max_frames: 64,
        ..SchedulerConfig::default()
    }
    .with_submit_gate(Arc::new(PanicOnSecondSubmit(AtomicUsize::new(0))));
    let sched = QueueScheduler::spawn(device.clone(), cfg).expect("spawn QueueScheduler");
    let handle = sched.handle();

    let raw = device.raw();
    let direct_fam = device.queues().direct.family_index;
    let (buf, mem) = create_host_buffer(
        &device,
        ZERO_PAGE_BYTES,
        vk::BufferUsageFlags::TRANSFER_DST,
        &[direct_fam],
    );
    let (pool, cmds) = create_pool_and_cmds(&device, direct_fam, 1);
    let begin_ci = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    // SAFETY: `cmds[0]` and `buf` are valid on `device`.
    unsafe {
        raw.begin_command_buffer(cmds[0], &begin_ci).expect("begin");
        raw.cmd_fill_buffer(cmds[0], buf, 0, ZERO_PAGE_BYTES, 0xABCD_1234);
        raw.end_command_buffer(cmds[0]).expect("end");
    }

    let fence_word = handle.register_fence(FenceId(901), 7);

    // 1st submit succeeds on live GPU.
    // SAFETY: `cmds[0]` and `buf` stay alive until after `sched` drops.
    let _ok = unsafe {
        handle.submit(QueueRole::Direct, SubmitWork::from_command_buffer(cmds[0]))
    }
    .expect("submit 1")
    .wait()
    .expect("1st submit succeeds");

    // 2nd submit panics inside SubmitGate on Direct's owner thread -> DeviceLost + u64::MAX!
    // SAFETY: Empty SubmitWork carries zero raw Vulkan command buffers.
    let err = unsafe { handle.submit(QueueRole::Direct, SubmitWork::new()) }
        .expect("submit 2")
        .wait()
        .expect_err("owner panic must return DeviceLost");
    assert!(err.is_device_lost());
    assert!(handle.is_device_lost());
    assert_eq!(fence_word.load(Ordering::Acquire), FENCE_DEVICE_LOST_VALUE);

    // Drop must drain L0 -> join owners -> device.wait_idle() -> destroy semaphores/ZeroPage cleanly!
    drop(sched);
    // SAFETY: `QueueScheduler::drop` waited `device.wait_idle()`.
    unsafe {
        raw.destroy_command_pool(pool, None);
        raw.destroy_buffer(buf, None);
        raw.free_memory(mem, None);
    }
    drop(device);
    assert_zero_vvl_errors(&instance, "live owner-thread panic + clean drop");
}

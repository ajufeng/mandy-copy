//! End-to-end GPU verification of Title Quirk contracts #1–#4 (§3.10).

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{QueueRole, SparseRange, ZERO_PAGE_BYTES};
use vk_cmd_ir::{
    CommandListType, CommandRecorder, GpuVa, PipelineBindPoint, PipelineSyncFlags, ResourceId,
};
use vk_hle_bridge::{VulkanRuntimeHost, synthetic_rdna2_store_lanes_kernel};
use vk_memory::{
    AddressSpace, AddressSpaceConfig, ArenaAddressingStrategy, ArenaCapabilities, BackingSlot,
    DescriptorPatchPlan, GuestPageNumber, MAP_FLAG_IS_MEM_MAPPED, MemoryBackingKind,
    MemoryBackingStrategy, PhysFrameId, SectionView, VirtualPageProtectOps, WritePolicy,
    arena::chunk_table::ChunkTableArena, arena::single_buffer::SingleBufferArena,
    backing::device_local_staged::DeviceLocalStagedSparse,
};
use vk_pipelines::CompilePriority;
use vk_scheduler::{SparseBatch, SparseBindOp, WaitSet};
use vk_textures::{has_tsharp_index, is_zombie_tsharp, tsharp_index_of, tsharp_index_word};

use super::{
    OneShotDirectCmd, SparsePageFixture, rdna2_author_bda_table_kernel,
    rdna2_copy_u32_lanes_kernel, rdna2_pointer_chase_kernel,
};

/// Runs Title Quirk contracts #1–#4 against a live `VulkanRuntimeHost`.
pub fn run_quirks_1_to_4(host: &VulkanRuntimeHost) {
    verify_quirk1_gpu_authored_bda_pointer_chasing(host);
    verify_quirk2_dual_home_plain_data_and_filtered_tsharp(host);
    verify_quirk3_dangling_tail_and_zombie_tsharp(host);
    verify_quirk4_freed_physical_page_reuse_aba(host);
}

fn verify_quirk1_gpu_authored_bda_pointer_chasing(host: &VulkanRuntimeHost) {
    let arena_caps = host.device().arena_capabilities();
    let single_arena = SingleBufferArena::from_probed(&arena_caps, 0x10_0000_0000)
        .expect("SingleBufferArena::from_probed");
    assert_eq!(
        single_arena.translate_va(0x4000).unwrap().device_address,
        0x10_0000_4000
    );

    let split_caps = ArenaCapabilities {
        max_buffer_size: 256 * 1024,
        sparse_address_space_size: 4 * 1024 * 1024,
        sparse_headroom_bytes: 0,
        target_aperture_bytes: 512 * 1024,
        supports_capture_replay: false,
        supports_conditional_rendering: false,
        supports_acceleration_structure: false,
    };
    let mut chunk_bdas = [0x20_0000_0000u64, 0x30_0000_0000u64].into_iter();
    let chunk_arena = ChunkTableArena::try_create(&split_caps, Some(256 * 1024), |_, _, _| {
        Ok(chunk_bdas.next().unwrap())
    })
    .expect("ChunkTableArena::try_create");
    assert_eq!(
        chunk_arena.translate_va(0x100).unwrap().device_address,
        0x20_0000_0100
    );
    assert_eq!(
        chunk_arena
            .translate_va(256 * 1024 + 0x200)
            .unwrap()
            .device_address,
        0x30_0000_0200
    );

    let (author_pso, _) = host
        .compile_online_rdna2_compute(
            "w4_q1_author_bda",
            rdna2_author_bda_table_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile author_bda_table");
    let (chase_pso, _) = host
        .compile_online_rdna2_compute(
            "w4_q1_chase_bda",
            rdna2_pointer_chase_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile pointer_chase");

    let ptr_table_id = ResourceId(1101);
    let single_dst_id = ResourceId(1102);
    let chunk0_dst_id = ResourceId(1103);
    let chunk1_dst_id = ResourceId(1104);

    let ptr_tbl = host
        .submitter()
        .create_host_bda_buffer(ptr_table_id, 512, GpuVa(0x2100_0000))
        .expect("ptr table");
    let single_dst = host
        .submitter()
        .create_host_bda_buffer(single_dst_id, 256, GpuVa(0x2101_0000))
        .expect("single dst");
    let chunk0_dst = host
        .submitter()
        .create_host_bda_buffer(chunk0_dst_id, 256, GpuVa(0x2102_0000))
        .expect("chunk0 dst");
    let chunk1_dst = host
        .submitter()
        .create_host_bda_buffer(chunk1_dst_id, 256, GpuVa(0x2103_0000))
        .expect("chunk1 dst");

    let sva = |bda: u64| host.submitter().shader_va_for_bda(bda);
    // `rdna2_author_bda_table_kernel` uses 32-bit `v_add_nc_u32_e32` without carry into `v3`;
    // assert no low-32 wrap across the 256-byte target window!
    for dst in [&single_dst, &chunk0_dst, &chunk1_dst] {
        let va = sva(dst.device_address);
        assert!(
            ((va & 0xFFFF_FFFF) + 256) <= 0x1_0000_0000,
            "target shader VA {va:#x} straddles 4 GiB low-word boundary"
        );
    }

    // 1A: Single-buffer GPU-authored BDA pointer chasing.
    let ptr_tbl_va = sva(ptr_tbl.device_address);
    let single_dst_va = sva(single_dst.device_address);
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(author_pso).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            ptr_tbl_va as u32,
            (ptr_tbl_va >> 32) as u32,
            single_dst_va as u32,
            (single_dst_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    rec.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    rec.set_compute_pipeline(chase_pso).unwrap();
    let magic_single: u32 = 0x21AA_0000;
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            ptr_tbl_va as u32,
            (ptr_tbl_va >> 32) as u32,
            magic_single,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close q1 single list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit q1 single");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let single_bytes = host
        .submitter()
        .read_buffer_bytes(single_dst_id, 0, 32 * 4)
        .expect("readback q1 single");
    for lane in 0..32u32 {
        let word = u32::from_le_bytes(single_bytes[(lane as usize) * 4..][..4].try_into().unwrap());
        assert_eq!(word, magic_single + lane, "Quirk #1 single-buffer lane {lane}");
    }

    // 1B: Split-chunk GPU-authored BDA pointer chasing (lanes 0..16 -> chunk0, 16..32 -> chunk1).
    let chunk0_ptrs_id = ResourceId(1105);
    let chunk1_ptrs_id = ResourceId(1106);
    let c0_ptrs = host
        .submitter()
        .create_host_bda_buffer(chunk0_ptrs_id, 512, GpuVa(0x2104_0000))
        .expect("c0 ptrs");
    let c1_ptrs = host
        .submitter()
        .create_host_bda_buffer(chunk1_ptrs_id, 512, GpuVa(0x2105_0000))
        .expect("c1 ptrs");

    let c0_ptrs_va = sva(c0_ptrs.device_address);
    let c1_ptrs_va = sva(c1_ptrs.device_address);
    let chunk0_dst_va = sva(chunk0_dst.device_address);
    let chunk1_dst_va = sva(chunk1_dst.device_address);
    let mut rec2 = CommandRecorder::new(CommandListType::Direct);
    rec2.set_compute_pipeline(author_pso).unwrap();
    rec2.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            c0_ptrs_va as u32,
            (c0_ptrs_va >> 32) as u32,
            chunk0_dst_va as u32,
            (chunk0_dst_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec2.dispatch(1, 1, 1).unwrap();
    rec2.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            c1_ptrs_va as u32,
            (c1_ptrs_va >> 32) as u32,
            chunk1_dst_va as u32,
            (chunk1_dst_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec2.dispatch(1, 1, 1).unwrap();
    rec2.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    rec2.copy_buffer_region(GpuVa(0x2100_0000), GpuVa(0x2104_0000), 16 * 8)
        .unwrap();
    rec2.copy_buffer_region(
        GpuVa(0x2100_0000 + 16 * 8),
        GpuVa(0x2105_0000 + 16 * 8),
        16 * 8,
    )
    .unwrap();
    rec2.global_pipeline_sync(PipelineSyncFlags::FULL).unwrap();
    let magic_split: u32 = 0x22BB_0000;
    rec2.set_compute_pipeline(chase_pso).unwrap();
    rec2.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            ptr_tbl_va as u32,
            (ptr_tbl_va >> 32) as u32,
            magic_split,
        ],
    )
    .unwrap();
    rec2.dispatch(1, 1, 1).unwrap();
    let list2 = rec2.close().expect("close q1 split list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list2, WaitSet::new(), &[])
        .expect("submit q1 split");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let c0_bytes = host
        .submitter()
        .read_buffer_bytes(chunk0_dst_id, 0, 16 * 4)
        .expect("readback chunk0");
    let c1_bytes = host
        .submitter()
        .read_buffer_bytes(chunk1_dst_id, 16 * 4, 16 * 4)
        .expect("readback chunk1");
    for lane in 0..16u32 {
        let w0 = u32::from_le_bytes(c0_bytes[(lane as usize) * 4..][..4].try_into().unwrap());
        assert_eq!(w0, magic_split + lane, "Quirk #1 split chunk0 lane {lane}");
        let w1 = u32::from_le_bytes(c1_bytes[(lane as usize) * 4..][..4].try_into().unwrap());
        assert_eq!(
            w1,
            magic_split + 16 + lane,
            "Quirk #1 split chunk1 lane {}",
            16 + lane
        );
    }
}

fn verify_quirk2_dual_home_plain_data_and_filtered_tsharp(host: &VulkanRuntimeHost) {
    let raw_heap_id = ResourceId(1201);
    let filtered_id = ResourceId(1202);
    let raw_rb_id = ResourceId(1203);
    let filt_rb_id = ResourceId(1204);

    let raw_b = host
        .submitter()
        .create_host_bda_buffer(raw_heap_id, 256, GpuVa(0x1200_0000))
        .expect("raw heap page");
    let filt_b = host
        .submitter()
        .create_host_bda_buffer(filtered_id, 256, GpuVa(0x1201_0000))
        .expect("filtered alias page");
    let raw_rb_b = host
        .submitter()
        .create_host_bda_buffer(raw_rb_id, 256, GpuVa(0x1202_0000))
        .expect("raw readback buf");
    let filt_rb_b = host
        .submitter()
        .create_host_bda_buffer(filt_rb_id, 256, GpuVa(0x1203_0000))
        .expect("filtered readback buf");

    let plain_words: [u32; 4] = [512, 256, 1280, 720];
    let mut page_bytes = vec![0u8; 128];
    for (i, w) in plain_words.iter().enumerate() {
        page_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    let mut raw_tsharp = [0u32; 8];
    raw_tsharp[0] = 0x0001_0000;
    raw_tsharp[3] = 9 << 28;
    for (i, w) in raw_tsharp.iter().enumerate() {
        page_bytes[32 + i * 4..32 + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }

    host.submitter()
        .write_buffer_bytes(raw_heap_id, 0, &page_bytes)
        .expect("write raw heap");
    host.submitter()
        .write_buffer_bytes(filtered_id, 0, &page_bytes)
        .expect("write filtered alias");

    let mut staged = DeviceLocalStagedSparse::try_new(host.device().vulkan_memory_facts())
        .expect("DeviceLocalStagedSparse::try_new");
    let tagged_dword6 = tsharp_index_word(77, 1);
    let plan = staged
        .plan_descriptor_patch(
            0x2000_0000,
            BackingSlot {
                unit_id: 0,
                slot_in_unit: 0,
            },
            56,
            &tagged_dword6.to_le_bytes(),
            false,
            1,
        )
        .expect("plan_descriptor_patch");

    // Verify host-RAM filtered descriptor shadow captured the exact dword 6 patch.
    let shadow = staged
        .read_filtered_descriptor_shadow(0x2000_0000)
        .expect("filtered descriptor shadow page");
    assert_eq!(
        u32::from_le_bytes(shadow[56..60].try_into().unwrap()),
        tagged_dword6
    );

    // Apply `DescriptorPatchPlan::InlineUpdateBuffer` ON THE GPU via `vkCmdUpdateBuffer` + sync2!
    match plan {
        DescriptorPatchPlan::InlineUpdateBuffer {
            page_offset, bytes, ..
        } => {
            assert_eq!(page_offset, 56);
            let shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
            let raw = host.device().raw();
            let post = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::CLEAR)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .buffer(filt_b.buffer)
                .offset(u64::from(page_offset))
                .size(bytes.len() as u64)];
            let dep = vk::DependencyInfo::default().buffer_memory_barriers(&post);
            // SAFETY: `shot.cmd` is recording outside dynamic rendering; `bytes` is 4-byte aligned.
            unsafe {
                raw.cmd_update_buffer(shot.cmd, filt_b.buffer, u64::from(page_offset), &bytes);
                raw.cmd_pipeline_barrier2(shot.cmd, &dep);
            }
            shot.end_submit_and_wait(&host.scheduler_handle());
        }
        other => panic!("expected InlineUpdateBuffer for 4B dword 6 patch, got {other:?}"),
    }

    // Dispatch live RDNA2 compute shader reading BOTH raw heap AND filtered alias via GPU BDA!
    let (copy_pso, _) = host
        .compile_online_rdna2_compute(
            "w4_q2_copy_bda",
            rdna2_copy_u32_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile copy kernel");
    let sva = |bda: u64| host.submitter().shader_va_for_bda(bda);
    let raw_va = sva(raw_b.device_address);
    let raw_rb_va = sva(raw_rb_b.device_address);
    let filt_va = sva(filt_b.device_address);
    let filt_rb_va = sva(filt_rb_b.device_address);
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(copy_pso).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            raw_va as u32,
            (raw_va >> 32) as u32,
            raw_rb_va as u32,
            (raw_rb_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[
            filt_va as u32,
            (filt_va >> 32) as u32,
            filt_rb_va as u32,
            (filt_rb_va >> 32) as u32,
        ],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close q2 list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit q2");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    // Raw BDA GPU readback MUST return plain `[512, 256, 1280, 720]` intact & untagged dword 6!
    let raw_out = host
        .submitter()
        .read_buffer_bytes(raw_rb_id, 0, 64)
        .expect("readback q2 raw");
    let got_plain: [u32; 4] = core::array::from_fn(|i| {
        u32::from_le_bytes(raw_out[i * 4..(i + 1) * 4].try_into().unwrap())
    });
    assert_eq!(got_plain, plain_words, "Quirk #2 plain data corrupted in raw BDA");
    assert_eq!(
        u32::from_le_bytes(raw_out[56..60].try_into().unwrap()),
        0,
        "Quirk #2 raw BDA view must NOT be tagged"
    );

    // Filtered alias GPU readback MUST carry the GPU-updated `0xA`-tagged bindless index 77!
    let filt_out = host
        .submitter()
        .read_buffer_bytes(filt_rb_id, 32, 32)
        .expect("readback q2 filtered");
    let filt_words: [u32; 8] = core::array::from_fn(|i| {
        u32::from_le_bytes(filt_out[i * 4..(i + 1) * 4].try_into().unwrap())
    });
    assert!(has_tsharp_index(&filt_words));
    assert_eq!(tsharp_index_of(&filt_words), 77);
}

fn verify_quirk3_dangling_tail_and_zombie_tsharp(host: &VulkanRuntimeHost) {
    let zombie: [u32; 8] = [0, 0x10, 0, 9 << 28, 0, 0, 0, 0];
    assert!(is_zombie_tsharp(&zombie));
    assert_eq!(tsharp_index_of(&zombie), 0);
    assert_eq!(tsharp_index_word(0, 1), 0);

    let fixture = SparsePageFixture::new(
        Arc::clone(host.device()),
        MemoryBackingKind::DeviceLocalStagedSparse,
        2,
    );
    let sched = host.scheduler_handle();
    let mut bind_batch = SparseBatch::new();
    bind_batch.ops.push(SparseBindOp::Bind {
        frame_id: Some(PhysFrameId(30)),
        buffer: fixture.buffer,
        resource_offset: 0,
        size: ZERO_PAGE_BYTES,
        memory: fixture.memory,
        memory_offset: 0,
    });
    bind_batch.ops.push(SparseBindOp::Unbind {
        frame_id: Some(PhysFrameId(31)),
        buffer: fixture.buffer,
        range: SparseRange::new(ZERO_PAGE_BYTES, ZERO_PAGE_BYTES),
        buffer_size: Some(fixture.size),
    });
    // SAFETY: `fixture.buffer` and `fixture.memory` remain live until GPU idle before drop.
    let sparse_out = unsafe { sched.submit_sparse(bind_batch) }
        .expect("submit_sparse q3")
        .wait()
        .expect("dispatch sparse q3");
    assert!(
        sched
            .wait_ticket(sparse_out.ticket, Duration::from_secs(5))
            .expect("wait sparse q3")
    );

    let mut rb = vk_replay::OwnedBdaBuffer::new(
        Arc::clone(host.device()),
        256,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
        true,
    )
    .expect("q3 readback buffer");
    // Pre-fill `rb` with non-zero poison bytes (`0xDD`) so asserting all-zero readback proves
    // the GPU actually overwrote `rb` with zeros from the unbound/`ZeroPage` sparse tail!
    rb.write_bytes(0, &[0xDDu8; 256]).expect("poison q3 rb");
    assert_eq!(rb.read_bytes(0, 256).unwrap(), vec![0xDDu8; 256]);

    let shot = OneShotDirectCmd::begin(Arc::clone(host.device()));
    let raw = host.device().raw();
    let region = [vk::BufferCopy::default()
        .src_offset(ZERO_PAGE_BYTES)
        .dst_offset(0)
        .size(256)];
    let post = [vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ)
        .buffer(rb.raw())
        .offset(0)
        .size(256)];
    let dep = vk::DependencyInfo::default().buffer_memory_barriers(&post);
    // SAFETY: `shot.cmd` is recording; page 1 is safely bound to ZeroPage or NULL.
    unsafe {
        raw.cmd_copy_buffer(shot.cmd, fixture.buffer, rb.raw(), &region);
        raw.cmd_pipeline_barrier2(shot.cmd, &dep);
    }
    shot.end_submit_and_wait(&sched);

    let tail_bytes = rb.read_bytes(0, 256).expect("readback q3 OOB tail");
    assert!(
        tail_bytes.iter().all(|&b| b == 0),
        "Quirk #3 unbound/ZeroPage OOB tail must overwrite poison with all zeros"
    );
    drop(rb);
    drop(fixture);
}

fn verify_quirk4_freed_physical_page_reuse_aba(host: &VulkanRuntimeHost) {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(
        AddressSpaceConfig {
            max_frames: 64,
            piece_hash_lru_cap_bytes: 1024 * 1024,
            snapshot_ring_bytes: 1024 * 1024,
            ..Default::default()
        },
        os,
    )
    .expect("AddressSpace::try_new");

    let gpn = GuestPageNumber(42);
    let va_old = 0x2_0000_0000u64;
    let va_new = 0x2_0001_0000u64;

    let sec_a = SectionView::try_new_zeroed().expect("sec A");
    sec_a.write_bytes(0, &[0xAAu8; 64]).unwrap();
    let h_a = space
        .allocate_guest_page(gpn, Arc::clone(&sec_a), WritePolicy::CpuPreferred)
        .expect("alloc gpn A");
    space
        .map_va(va_old, h_a, 1, MAP_FLAG_IS_MEM_MAPPED)
        .expect("map va_old");
    let lease_a = space.capture_lease(va_old).expect("capture lease A");
    assert!(space.validate_lease(lease_a));

    let detached = space.free_guest_page(gpn).expect("free gpn");
    assert_eq!(detached, h_a);
    assert!(space.validate_lease(lease_a));

    let sec_b = SectionView::try_new_zeroed().expect("sec B");
    sec_b.write_bytes(0, &[0xBBu8; 64]).unwrap();
    let h_b = space
        .allocate_guest_page(gpn, Arc::clone(&sec_b), WritePolicy::CpuPreferred)
        .expect("realloc gpn B");
    assert_ne!(h_a, h_b, "Quirk #4 reused guest page MUST get fresh FrameHandle");
    space
        .map_va(va_new, h_b, 2, MAP_FLAG_IS_MEM_MAPPED)
        .expect("map va_new");

    space.unmap_va(va_old).expect("unmap va_old");
    space
        .map_va(va_old, h_b, 1, MAP_FLAG_IS_MEM_MAPPED)
        .expect("remap va_old -> h_b");
    assert!(!space.validate_lease(lease_a));

    let b_buf_id = ResourceId(1401);
    let b_bind = host
        .submitter()
        .create_host_bda_buffer(b_buf_id, 256, GpuVa(0x1400_0000))
        .expect("q4 B buffer");
    let (store_pso, _) = host
        .compile_online_rdna2_compute(
            "w4_q4_store",
            synthetic_rdna2_store_lanes_kernel(),
            CompilePriority::Foreground,
        )
        .expect("compile q4 store");
    let mut rec = CommandRecorder::new(CommandListType::Direct);
    rec.set_compute_pipeline(store_pso).unwrap();
    let b_va = host.submitter().shader_va_for_bda(b_bind.device_address);
    rec.set_root_data(
        PipelineBindPoint::Compute,
        0,
        &[b_va as u32, (b_va >> 32) as u32, 0x4444_0000u32],
    )
    .unwrap();
    rec.dispatch(1, 1, 1).unwrap();
    let list = rec.close().expect("close q4 list");
    host.submitter()
        .submit_recorded_list(QueueRole::Direct, list, WaitSet::new(), &[])
        .expect("submit q4");
    assert!(host.wait_idle(Duration::from_secs(5)).expect("wait idle"));

    let gpu_b_bytes = host
        .submitter()
        .read_buffer_bytes(b_buf_id, 0, 16)
        .expect("readback q4 B");
    let stale_applied = space
        .mirror_gpu_write_and_patch_baseline(lease_a, 0, &[0xEEu8; 16])
        .expect("mirror stale lease_a");
    assert!(!stale_applied, "Quirk #4 stale ABA lease MUST be rejected");

    // Verify rejected stale `lease_a` left `sec_b[0..16)` completely untouched (`0xBB`)!
    let mut untouched = [0u8; 16];
    sec_b.read_bytes(0, &mut untouched).unwrap();
    assert_eq!(
        untouched, [0xBBu8; 16],
        "Quirk #4 stale ABA mirror must NOT modify reused page sec_b"
    );

    let lease_b = space.capture_lease(va_old).expect("capture lease B");
    assert!(
        space
            .mirror_gpu_write_and_patch_baseline(lease_b, 0, &gpu_b_bytes)
            .expect("mirror live lease_b")
    );
    let mut check = [0u8; 16];
    sec_b.read_bytes(0, &mut check).unwrap();
    assert_eq!(check.as_slice(), gpu_b_bytes.as_slice());
}

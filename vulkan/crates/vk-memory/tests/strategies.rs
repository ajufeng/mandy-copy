//! Layer 1 unit tests for vendor-isolated capability-driven strategies:
//! - `RebarHostSparse`, `DeviceLocalStagedSparse`, and `HeadlessLavapipeSparse`
//! - `SingleBufferArena` (512 GiB on 1 TiB + OOM halving probe)
//! - `ChunkedCaptureReplayArena` (2–4 GiB chunks + mismatch detection) & `ChunkTableArena`
//! - `FrameQueueUseTable` cross-queue timeline waits

use ash::vk;
use vk_memory::arena::chunk_table::ChunkTableArena;
use vk_memory::arena::chunked_capture_replay::ChunkedCaptureReplayArena;
use vk_memory::arena::single_buffer::SingleBufferArena;
use vk_memory::backing::device_local_staged::DeviceLocalStagedSparse;
use vk_memory::backing::headless_lavapipe::HeadlessLavapipeSparse;
use vk_memory::backing::rebar_host_sparse::RebarHostSparse;
use vk_memory::{
    ArenaAddressingKind, ArenaAddressingStrategy, ArenaCapabilities, DescriptorPatchPlan,
    FrameHandle, FrameQueueUseTable, MAX_STAGING_BURST_CHUNK_BYTES, MappingLease,
    MemoryBackingKind, MemoryBackingStrategy, MemoryBudgetTracker, MemoryCapabilities, MemoryError,
    MemoryHeapInfo, MemoryTypeInfo, PAGE_SIZE, PhysFrameId, SPARSE_UNIT_BYTES, SlotResidencyState,
    UploadPlan, select_arena_kind, select_backing_kind, vk_memory_allocate_flags_info,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;
const TIB: u64 = 1024 * GIB;

fn rebar_host_caps() -> MemoryCapabilities {
    MemoryCapabilities {
        // Both DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT (bit 0) and sysram HOST_VISIBLE|HOST_COHERENT (bit 1)
        sparse_memory_type_bits: 0b011,
        linear_memory_type_bits: 0b111,
        memory_types: vec![
            MemoryTypeInfo {
                index: 0,
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                heap_index: 0,
            },
            MemoryTypeInfo {
                index: 1,
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                heap_index: 1,
            },
            MemoryTypeInfo {
                index: 2,
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                heap_index: 1,
            },
        ],
        memory_heaps: vec![
            MemoryHeapInfo {
                size: 16 * GIB,
                flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
            },
            MemoryHeapInfo {
                size: 32 * GIB,
                flags: vk::MemoryHeapFlags::empty(),
            },
        ],
        residency_non_resident_strict: true,
        has_memory_budget: true,
        sparse_block_size: PAGE_SIZE,
    }
}

fn device_local_only_sparse_caps() -> MemoryCapabilities {
    MemoryCapabilities {
        // Sparse buffer exposes ONLY type 0 (DEVICE_LOCAL, zero HOST_VISIBLE bits!).
        sparse_memory_type_bits: 0b001,
        // Non-sparse staging/readback buffers can use ReBAR (type 1) and cached sysram (type 2).
        linear_memory_type_bits: 0b111,
        memory_types: vec![
            MemoryTypeInfo {
                index: 0,
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
                heap_index: 0,
            },
            MemoryTypeInfo {
                index: 1,
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL
                    | vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
                heap_index: 0,
            },
            MemoryTypeInfo {
                index: 2,
                property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
                heap_index: 1,
            },
        ],
        memory_heaps: vec![
            MemoryHeapInfo {
                size: 12 * GIB,
                flags: vk::MemoryHeapFlags::DEVICE_LOCAL,
            },
            MemoryHeapInfo {
                size: 32 * GIB,
                flags: vk::MemoryHeapFlags::empty(),
            },
        ],
        residency_non_resident_strict: true,
        has_memory_budget: true,
        sparse_block_size: PAGE_SIZE,
    }
}

#[test]
fn rebar_host_sparse_direct_conflict_staging_and_sysram_spill() {
    let caps = rebar_host_caps();
    assert_eq!(
        select_backing_kind(&caps, None).unwrap(),
        MemoryBackingKind::RebarHostSparse
    );
    // Forced DeviceLocalStagedSparse also works on ReBAR cards for Layer 2 VVL CI matrix!
    assert_eq!(
        select_backing_kind(&caps, Some(MemoryBackingKind::DeviceLocalStagedSparse)).unwrap(),
        MemoryBackingKind::DeviceLocalStagedSparse
    );

    let mut strat = RebarHostSparse::try_new(&caps).unwrap();
    assert!(strat.allows_host_map_sparse_units());

    // Tight VRAM budget permitting exactly 1 VRAM 32 MiB unit, forcing unit 2 to spill to sysram.
    let mut budget = MemoryBudgetTracker::new(1024 * MIB, true);
    budget.update_driver_budget(544 * MIB, 0); // 544 - 512 headroom = 32 MiB available!

    let mut first_unit_slots = Vec::new();
    for _ in 0..512 {
        first_unit_slots.push(strat.allocate_slot(&mut budget).unwrap());
    }
    assert_eq!(strat.stats().vram_units, 1);
    assert_eq!(strat.stats().sysram_units, 0);

    // 513th slot overflows VRAM headroom -> spills cleanly to sysram sparse type!
    let spilled = strat.allocate_slot(&mut budget).unwrap();
    assert_eq!(strat.stats().sysram_units, 1);
    assert!(strat.unit_info(spilled.unit_id).unwrap().is_sysram_spill);

    let frame = FrameHandle::new(PhysFrameId(1), 1);
    // Uncontended -> fast DirectHostWrite.
    let direct = strat
        .plan_upload(frame, first_unit_slots[0], 0, 4096, false, 1)
        .unwrap();
    assert!(matches!(direct, UploadPlan::DirectHostWrite { .. }));

    // In-flight GPU conflict -> StagedCopy with WAR+WAW barrier (zero CPU stall!).
    let conflict = strat
        .plan_upload(frame, first_unit_slots[0], 0, 4096, true, 2)
        .unwrap();
    assert!(matches!(
        conflict,
        UploadPlan::StagedCopy {
            needs_war_waw_barrier: true,
            ..
        }
    ));

    // Freeing a slot recycles O(1) without allocating a new unit.
    strat.free_slot(first_unit_slots[0]);
    let reused = strat.allocate_slot(&mut budget).unwrap();
    assert_eq!(reused, first_unit_slots[0]);
}

#[test]
fn device_local_staged_no_host_map_burst_chunking_and_descriptor_shadow() {
    let caps = device_local_only_sparse_caps();
    // Automatically selected strictly by capability probe (zero vendor IDs!).
    assert_eq!(
        select_backing_kind(&caps, None).unwrap(),
        MemoryBackingKind::DeviceLocalStagedSparse
    );
    // Forcing RebarHostSparse when sparse_memory_type_bits has zero HOST_VISIBLE bits fails cleanly!
    assert!(matches!(
        select_backing_kind(&caps, Some(MemoryBackingKind::RebarHostSparse)),
        Err(MemoryError::IncompatibleCapabilities(_))
    ));

    let mut strat = DeviceLocalStagedSparse::try_new(&caps).unwrap();
    assert!(!strat.allows_host_map_sparse_units());
    assert_eq!(strat.sparse_memory_type_index(), 0);
    assert_eq!(strat.staging_memory_type_index(), 1); // ReBAR staging ring!
    assert_eq!(strat.readback_memory_type_index(), 2); // Cached sysram readback ring!

    let mut budget = MemoryBudgetTracker::new(12 * GIB, true);
    let slot = strat.allocate_slot(&mut budget).unwrap();
    let unit = strat.unit_info(slot.unit_id).unwrap();
    assert!(!unit.host_mapped);
    assert!(!unit.is_sysram_spill);

    // 200 MiB initial asset burst (> 128 MiB StagingRing) MUST chunk into <= 64 MiB sub-batches
    // (64 + 64 + 64 + 8 MiB) and request timeline recycle before the 3rd chunk!
    let frame = FrameHandle::new(PhysFrameId(5), 1);
    let burst_plan = strat
        .plan_upload(frame, slot, 0, 200 * MIB, false, 10)
        .unwrap();
    match burst_plan {
        UploadPlan::StagedCopy {
            chunks,
            needs_war_waw_barrier,
            ..
        } => {
            assert!(needs_war_waw_barrier);
            assert_eq!(chunks.len(), 4);
            for c in &chunks {
                assert!(c.len <= MAX_STAGING_BURST_CHUNK_BYTES);
            }
            assert_eq!(chunks[0].len, 64 * MIB);
            assert_eq!(chunks[1].len, 64 * MIB);
            assert_eq!(chunks[2].len, 64 * MIB);
            assert_eq!(chunks[3].len, 8 * MIB);
            assert!(!chunks[0].requires_recycle_submit);
            assert!(!chunks[1].requires_recycle_submit);
            assert!(chunks[2].requires_recycle_submit);
        }
        UploadPlan::DirectHostWrite { .. } => {
            panic!("DeviceLocalStagedSparse must NEVER emit DirectHostWrite!")
        }
    }

    // Dual-home filtered descriptor shadow: empty patch -> NoOp (never empty vkCmdUpdateBuffer),
    // 4 B `dword 6` refill -> InlineUpdateBuffer, 8 KiB batch -> StagedDescriptorCopy!
    let table_va = 0x0010_0000u64;
    let p_empty = strat
        .plan_descriptor_patch(table_va, slot, 0, &[], false, 10)
        .unwrap();
    assert_eq!(p_empty, DescriptorPatchPlan::NoOp);

    let dword6 = 0x0000_0042u32.to_le_bytes();
    let p_small = strat
        .plan_descriptor_patch(table_va, slot, 24, &dword6, false, 11)
        .unwrap();
    assert!(matches!(
        p_small,
        DescriptorPatchPlan::InlineUpdateBuffer { .. }
    ));

    let big_patch = vec![0x77u8; 8192];
    let p_big = strat
        .plan_descriptor_patch(table_va, slot, 1024, &big_patch, false, 12)
        .unwrap();
    assert!(matches!(
        p_big,
        DescriptorPatchPlan::StagedDescriptorCopy { .. }
    ));

    let shadow = strat.read_filtered_descriptor_shadow(table_va).unwrap();
    assert_eq!(&shadow[24..28], &dword6);
    assert_eq!(&shadow[1024..1024 + 8192], big_patch.as_slice());

    // Cached sysram ReadbackRing reserve + full rejection (never overwrites in-flight readbacks!) + reclaim.
    let lease = MappingLease {
        va: 0x2_0000_0000,
        frame_id: PhysFrameId(5),
        frame_gen: 1,
        mapping_gen: 3,
    };
    let rb = strat.plan_readback(lease, slot, 0, 256, 13).unwrap();
    assert_eq!(rb.lease, lease);
    // Attempting a 16 MiB readback while 256 B is still in flight MUST return OutOfMemory!
    assert!(matches!(
        strat.plan_readback(lease, slot, 0, 16 * 1024 * 1024, 14),
        Err(MemoryError::OutOfMemory(_))
    ));
    strat.reclaim_completed(13);
    // After timeline 13 retires, full 16 MiB readback succeeds cleanly!
    assert!(
        strat
            .plan_readback(lease, slot, 0, 16 * 1024 * 1024, 15)
            .is_ok()
    );
    strat.reclaim_completed(15);

    // OOM never spills sparse units to sysram on DeviceLocalStagedSparse.
    let mut empty_budget = MemoryBudgetTracker::new(12 * GIB, true);
    empty_budget.update_driver_budget(1536 * MIB, 0); // headroom consumes entire budget
    for _ in 1..512 {
        let _ = strat.allocate_slot(&mut empty_budget).unwrap();
    }
    assert!(matches!(
        strat.allocate_slot(&mut empty_budget),
        Err(MemoryError::OutOfMemory(_))
    ));
    assert_eq!(strat.stats().sysram_units, 0);

    // Check allocate flags include DEVICE_ADDRESS.
    let flags_plain = vk_memory_allocate_flags_info(false);
    assert!(flags_plain.flags.contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS));
    assert!(!flags_plain
        .flags
        .contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY));
    let flags_cr = vk_memory_allocate_flags_info(true);
    assert!(flags_cr
        .flags
        .contains(vk::MemoryAllocateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY));
}

#[test]
fn headless_lavapipe_selected_when_non_resident_not_strict() {
    let mut caps = rebar_host_caps();
    caps.residency_non_resident_strict = false;
    assert_eq!(
        select_backing_kind(&caps, None).unwrap(),
        MemoryBackingKind::HeadlessLavapipeSparse
    );
    let strat = HeadlessLavapipeSparse::try_new(&caps, true).unwrap();
    assert!(strat.address_guard_enabled());
    assert!(strat.allows_host_map_sparse_units());
}

#[test]
fn single_buffer_arena_512gib_on_1tib_and_oom_halving_probe() {
    let caps = ArenaCapabilities {
        max_buffer_size: TIB,
        sparse_address_space_size: TIB,
        sparse_headroom_bytes: 512 * GIB,
        target_aperture_bytes: 512 * GIB,
        supports_capture_replay: true,
        supports_conditional_rendering: true,
        supports_acceleration_structure: true,
    };
    assert_eq!(
        select_arena_kind(&caps, None).unwrap(),
        ArenaAddressingKind::SingleBuffer
    );

    let arena = SingleBufferArena::from_probed(&caps, 0x1000_0000_0000).unwrap();
    assert_eq!(arena.aperture_bytes(), 512 * GIB);
    assert_eq!(arena.chunks().len(), 1);
    assert!(!arena
        .create_flags()
        .contains(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY));
    assert!(arena.usage_flags().contains(
        vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    ));

    let tr = arena.translate_va(0x2_0001_0000).unwrap();
    assert_eq!(tr.chunk_index, 0);
    assert_eq!(tr.buffer_offset, 0x2_0001_0000);
    assert_eq!(tr.device_address, 0x1000_0000_0000 + 0x2_0001_0000);
    assert!(arena.translate_va(512 * GIB).is_none());

    // OOM halving probe: fails at 512 GiB and 256 GiB, succeeds at 128 GiB!
    let mut attempts = Vec::new();
    let probed = SingleBufferArena::try_create_with_probe(&caps, 64 * GIB, |sz, _u, _c| {
        attempts.push(sz);
        if sz > 128 * GIB {
            Err(MemoryError::Vulkan(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY))
        } else {
            Ok(0x2000_0000_0000)
        }
    })
    .unwrap();
    assert_eq!(attempts, vec![512 * GIB, 256 * GIB, 128 * GIB]);
    assert_eq!(probed.aperture_bytes(), 128 * GIB);
}

#[test]
fn chunked_capture_replay_and_chunk_table_fallback() {
    let caps = ArenaCapabilities {
        max_buffer_size: 0xFFFF_FFFC, // ~4 GiB (rounds to 2 GiB power-of-two chunk)
        sparse_address_space_size: 128 * TIB,
        sparse_headroom_bytes: TIB,
        target_aperture_bytes: 8 * GIB,
        supports_capture_replay: true,
        supports_conditional_rendering: false,
        supports_acceleration_structure: false,
    };
    assert_eq!(
        select_arena_kind(&caps, None).unwrap(),
        ArenaAddressingKind::ChunkedCaptureReplay
    );

    let base = 0x4000_0000_0000u64;
    let cr = ChunkedCaptureReplayArena::try_create(&caps, None, |sz, _u, flags, want| {
        assert!(flags.contains(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY));
        assert_eq!(sz, 2 * GIB);
        Ok(want.unwrap_or(base))
    })
    .unwrap();
    assert_eq!(cr.chunks().len(), 4);
    assert_eq!(cr.aperture_bytes(), 8 * GIB);
    let t = cr.translate_va(5 * GIB + 0x1234).unwrap();
    assert_eq!(t.chunk_index, 2);
    assert_eq!(t.buffer_offset, GIB + 0x1234);
    assert_eq!(t.device_address, base + 5 * GIB + 0x1234);

    // Driver refuses capture-replay placement -> exact CaptureReplayMismatch error!
    let mismatch = ChunkedCaptureReplayArena::try_create(&caps, None, |_sz, _u, _f, want| {
        match want {
            None => Ok(base),
            Some(expected) => Ok(expected + 0x1000_0000), // driver placed chunk elsewhere
        }
    });
    assert!(matches!(
        mismatch,
        Err(MemoryError::CaptureReplayMismatch { .. })
    ));

    // Fallback to ChunkTableArena with arbitrary non-adjacent BDAs works cleanly!
    let fake_bdas = [
        0x1000_0000_0000u64,
        0x9000_0000_0000u64,
        0x3000_0000_0000u64,
        0x7000_0000_0000u64,
    ];
    let mut idx = 0usize;
    let table_arena = ChunkTableArena::try_create(&caps, None, |_sz, _u, flags| {
        assert!(!flags.contains(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY));
        let bda = fake_bdas[idx];
        idx += 1;
        Ok(bda)
    })
    .unwrap();
    assert_eq!(table_arena.chunk_base_table(), &fake_bdas);
    let tr2 = table_arena.translate_va(3 * GIB + 0x5678).unwrap();
    assert_eq!(tr2.chunk_index, 1);
    assert_eq!(tr2.buffer_offset, GIB + 0x5678);
    assert_eq!(tr2.device_address, 0x9000_0000_0000 + GIB + 0x5678);
}

#[test]
fn frame_queue_use_table_tracks_cross_queue_waits_without_conflating_timelines() {
    let mut table = FrameQueueUseTable::new(16);
    let fid = PhysFrameId(4);
    table.record_use(fid, 0, 100);
    table.record_use(fid, 2, 5);

    let completed = [99, 0, 5, 0, 0, 0, 0, 0];
    assert!(table.in_flight_on_any_queue(fid, &completed));
    // Target queue 1 must wait ONLY on queue 0 (val 100), NOT queue 2 (already completed at 5).
    let waits = table.cross_queue_waits(fid, 1, &completed);
    assert_eq!(waits.as_slice(), &[(0, 100)]);

    let all_done = [100, 0, 5, 0, 0, 0, 0, 0];
    assert!(!table.in_flight_on_any_queue(fid, &all_done));
    assert!(table.cross_queue_waits(fid, 1, &all_done).is_empty());
    assert_eq!(SPARSE_UNIT_BYTES, 32 * MIB);
}

#[test]
fn cold_slot_oom_eviction_prioritizes_unmapped_then_lru_shared_clean_never_gpu_dirty_or_pinned() {
    // 1. DeviceLocalStagedSparse: VRAM exhausted after 1 unit (512 slots).
    {
        let caps = device_local_only_sparse_caps();
        let mut strat = DeviceLocalStagedSparse::try_new(&caps).unwrap();
        let mut budget = MemoryBudgetTracker::new(1024 * MIB, true);
        budget.update_driver_budget(544 * MIB, 0); // headroom 512 MiB -> exactly 1 unit (32 MiB)

        let mut slots = Vec::with_capacity(512);
        for _ in 0..512 {
            slots.push(strat.allocate_slot(&mut budget).unwrap());
        }
        assert_eq!(strat.stats().vram_units, 1);

        let f_gpu_dirty = FrameHandle::new(PhysFrameId(10), 1);
        let f_pinned_unmapped = FrameHandle::new(PhysFrameId(11), 1);
        let f_pinned_clean = FrameHandle::new(PhysFrameId(12), 1);
        let f_clean_old = FrameHandle::new(PhysFrameId(13), 1);
        let f_clean_new = FrameHandle::new(PhysFrameId(14), 1);
        let f_unmapped = FrameHandle::new(PhysFrameId(15), 1);

        strat.set_slot_residency(slots[0], Some(f_gpu_dirty), SlotResidencyState::GpuDirty, false);
        strat.set_slot_residency(
            slots[1],
            Some(f_pinned_unmapped),
            SlotResidencyState::UnmappedDetached,
            true,
        );
        strat.set_slot_residency(
            slots[2],
            Some(f_pinned_clean),
            SlotResidencyState::SharedClean,
            true,
        );
        strat.set_slot_residency(
            slots[3],
            Some(f_clean_old),
            SlotResidencyState::SharedClean,
            false,
        );
        strat.set_slot_residency(
            slots[4],
            Some(f_clean_new),
            SlotResidencyState::SharedClean,
            false,
        );
        // Mark slots[5] unmapped AFTER slots[3] so its lru_seq is newer — unmapped MUST still win!
        strat.set_slot_residency(
            slots[5],
            Some(f_unmapped),
            SlotResidencyState::UnmappedDetached,
            false,
        );
        // Touch slots[3] so slots[4] becomes the LRU SharedClean victim!
        strat.touch_slot(slots[3]);

        // 1st OOM allocation MUST evict unpinned UnmappedDetached (slots[5]).
        let rec1 = strat.allocate_slot(&mut budget).unwrap();
        assert_eq!(rec1, slots[5]);
        let ev1 = strat.drain_evicted_slots();
        assert_eq!(ev1.len(), 1);
        assert_eq!(ev1[0].slot, slots[5]);
        assert_eq!(ev1[0].frame, Some(f_unmapped));
        assert_eq!(ev1[0].previous_state, SlotResidencyState::UnmappedDetached);

        // 2nd OOM allocation MUST evict LRU SharedClean (slots[4], since slots[3] was touched).
        let rec2 = strat.allocate_slot(&mut budget).unwrap();
        assert_eq!(rec2, slots[4]);
        let ev2 = strat.drain_evicted_slots();
        assert_eq!(ev2.len(), 1);
        assert_eq!(ev2[0].slot, slots[4]);
        assert_eq!(ev2[0].frame, Some(f_clean_new));
        assert_eq!(ev2[0].previous_state, SlotResidencyState::SharedClean);

        // 3rd OOM allocation MUST evict remaining SharedClean (slots[3]).
        let rec3 = strat.allocate_slot(&mut budget).unwrap();
        assert_eq!(rec3, slots[3]);
        let ev3 = strat.drain_evicted_slots();
        assert_eq!(ev3.len(), 1);
        assert_eq!(ev3[0].slot, slots[3]);
        assert_eq!(ev3[0].frame, Some(f_clean_old));

        // 4th OOM allocation MUST FAIL: only GpuDirty, pinned UnmappedDetached, pinned SharedClean,
        // and CpuDirty slots remain — NONE may ever be evicted!
        assert!(matches!(
            strat.allocate_slot(&mut budget),
            Err(MemoryError::OutOfMemory(_))
        ));
        assert_eq!(strat.stats().evicted_slots, 3);
        assert_eq!(strat.stats().oom_failures, 1);
        assert_eq!(strat.stats().sysram_units, 0);
    }

    // 2. RebarHostSparse (without sysram spill): reclaims cold VRAM slots on OOM, never evicts GpuDirty/pinned.
    {
        let mut caps = rebar_host_caps();
        caps.sparse_memory_type_bits = 0b001; // VRAM ReBAR only, no sysram spill type
        let mut strat = RebarHostSparse::try_new(&caps).unwrap();
        let mut budget = MemoryBudgetTracker::new(1024 * MIB, true);
        budget.update_driver_budget(544 * MIB, 0);

        let mut slots = Vec::with_capacity(512);
        for _ in 0..512 {
            slots.push(strat.allocate_slot(&mut budget).unwrap());
        }
        strat.set_slot_residency(
            slots[0],
            Some(FrameHandle::new(PhysFrameId(20), 1)),
            SlotResidencyState::GpuDirty,
            false,
        );
        strat.set_slot_residency(
            slots[1],
            Some(FrameHandle::new(PhysFrameId(21), 1)),
            SlotResidencyState::SharedClean,
            true,
        );
        strat.set_slot_residency(
            slots[2],
            Some(FrameHandle::new(PhysFrameId(22), 1)),
            SlotResidencyState::SharedClean,
            false,
        );
        strat.set_slot_residency(
            slots[3],
            Some(FrameHandle::new(PhysFrameId(23), 1)),
            SlotResidencyState::UnmappedDetached,
            false,
        );

        let r1 = strat.allocate_slot(&mut budget).unwrap();
        assert_eq!(r1, slots[3]);
        let r2 = strat.allocate_slot(&mut budget).unwrap();
        assert_eq!(r2, slots[2]);
        assert!(matches!(
            strat.allocate_slot(&mut budget),
            Err(MemoryError::OutOfMemory(_))
        ));
        assert_eq!(strat.stats().evicted_slots, 2);
        assert_eq!(strat.stats().oom_failures, 1);
    }
}

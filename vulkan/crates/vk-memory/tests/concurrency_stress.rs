//! Layer 1 multi-threaded concurrency stress tests for `vk-memory` (zero GPU needed):
//! - `SUBMIT_ASYNC` 1 us overwrite stress test (verifying exact submission-time bytes)
//! - Multi-threaded `KernelWritePin` + `arm_cold_mapped_frames` + VEH + new-alias mapping stress
//! - Injected `VirtualProtect` failure & `MEM_PRIVATE` `GetWriteWatch(RESET)` verification
//! - Synchronized baseline GPU `WriteValue` mirror + stale lease rejection
//! - 64-frame-per-submit cold arm cap verification

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::Duration;

use vk_memory::{
    AddressSpace, AddressSpaceConfig, FrameHandle, FrameState, GuestPageNumber, HostBox, HostVec,
    MAP_FLAG_IS_MEM_MAPPED, PAGE_SIZE, PAGE_SIZE_USIZE, PageProtectOps, PhysFrameId,
    PieceHashStore, PrivateRegion, SectionView, SubmissionSnapshot, TitleWritePolicy,
    TlsfAllocator, VehAction, VirtualPageProtectOps, WritePolicy,
};

fn test_config() -> AddressSpaceConfig {
    AddressSpaceConfig {
        max_frames: 256,
        submit_credits: 32,
        piece_hash_lru_cap_bytes: 2 * 1024 * 1024,
        snapshot_ring_bytes: 2 * 1024 * 1024,
    }
}

/// Writes `data` to `sec` at `offset` while modeling the real OS fault path: if `va` is
/// guarded read-only, invokes `handle_veh_write_fault(va)` before writing.
fn simulated_title_write(
    space: &AddressSpace,
    va: u64,
    sec: &SectionView,
    offset: usize,
    data: &[u8],
) {
    if space.is_va_guarded(va) {
        let action = space.handle_veh_write_fault(va + (offset as u64));
        assert!(
            matches!(
                action,
                VehAction::ContinueExecution | VehAction::ContinueSearch
            ),
            "unexpected VEH action"
        );
    }
    sec.write_bytes(offset, data).unwrap();
}

#[test]
fn submit_async_1us_overwrite_preserves_exact_submission_time_bytes() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = Arc::new(
        AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>).unwrap(),
    );

    let va = 0x2_0000_0000u64;
    let va_remap = 0x2_0010_0000u64;
    os.register_page(va, 1, false);
    os.register_page(va_remap, 2, false);
    let sec = SectionView::try_new_zeroed().unwrap();
    let handle = space
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::CpuPreferred)
        .unwrap();
    let sec_alt = SectionView::try_new_zeroed().unwrap();
    let handle_alt = space
        .allocate_physical_frame(Some(sec_alt), true, WritePolicy::CpuPreferred)
        .unwrap();
    space.map_va(va, handle, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();

    let (tx, rx) = mpsc::channel::<(u32, SubmissionSnapshot)>();
    let iterations = 120u32;

    // Deliberately slowed consumer modeling a busy QueueScheduler GPU replay thread.
    let space_consumer = Arc::clone(&space);
    let consumer = thread::spawn(move || {
        let mut gpu_mirror = Box::new([0u8; PAGE_SIZE_USIZE]);
        let mut prev_seq = 0u64;
        let mut verified = 0u32;

        for (iter_idx, snap) in rx {
            // Delay slightly so producer is guaranteed to have overwritten live memory
            // AND unmapped/remapped `va_remap` 1 us after submit!
            if iter_idx % 8 == 0 {
                thread::sleep(Duration::from_micros(250));
            }
            assert!(snap.submit_space_seq >= prev_seq);
            let deltas = space_consumer.drain_mapping_deltas_up_to(snap.submit_space_seq);
            for d in &deltas {
                assert!(
                    d.space_seq <= snap.submit_space_seq,
                    "post-submit remap leaked into earlier snapshot!"
                );
            }
            prev_seq = snap.submit_space_seq;

            for span in &snap.delta.spans {
                if span.frame == handle {
                    let s = span.page_offset as usize;
                    let e = s + (span.len as usize);
                    gpu_mirror[s..e].copy_from_slice(snap.delta.span_bytes(span));
                }
            }

            // Verify all three regions (buffer data @0, descriptor slot @4096, indirect args @8192)
            // contain the EXACT pattern written for `iter_idx` — zero contamination from `iter_idx + 1`!
            let expected_buf = iter_idx.wrapping_mul(0x0101_0101).to_le_bytes();
            let expected_desc = (iter_idx ^ 0xA5A5_5A5A).to_le_bytes();
            let expected_ind = (iter_idx.wrapping_add(77)).to_le_bytes();

            assert_eq!(
                &gpu_mirror[0..4],
                &expected_buf,
                "buffer overwrite leak at iter {iter_idx}"
            );
            assert_eq!(
                &gpu_mirror[4096..4100],
                &expected_desc,
                "descriptor overwrite leak at iter {iter_idx}"
            );
            assert_eq!(
                &gpu_mirror[8192..8196],
                &expected_ind,
                "indirect-arg overwrite leak at iter {iter_idx}"
            );
            verified += 1;
        }
        assert_eq!(verified, iterations);
    });

    // Title thread: write pattern K -> capture_submission_snapshot -> ~1 us later overwrite
    // AND unmap/remap `va_remap` before consumer drains!
    for iter_idx in 0..iterations {
        let buf_pat = iter_idx.wrapping_mul(0x0101_0101).to_le_bytes();
        let desc_pat = (iter_idx ^ 0xA5A5_5A5A).to_le_bytes();
        let ind_pat = (iter_idx.wrapping_add(77)).to_le_bytes();

        simulated_title_write(&space, va, &sec, 0, &buf_pat);
        simulated_title_write(&space, va, &sec, 4096, &desc_pat);
        simulated_title_write(&space, va, &sec, 8192, &ind_pat);

        let credit = space.submit_credits().acquire().unwrap();
        let snap = space.capture_submission_snapshot(credit).unwrap();
        tx.send((iter_idx, snap)).unwrap();

        // Wait ~1 microsecond then immediately clobber the exact same bytes AND remap `va_remap`!
        thread::sleep(Duration::from_micros(1));
        let clobber = 0xDEAD_C0DEu32.to_le_bytes();
        simulated_title_write(&space, va, &sec, 0, &clobber);
        simulated_title_write(&space, va, &sec, 4096, &clobber);
        simulated_title_write(&space, va, &sec, 8192, &clobber);
        space
            .map_va(va_remap, handle_alt, 2, MAP_FLAG_IS_MEM_MAPPED)
            .unwrap();
        space.unmap_va(va_remap).unwrap();
    }

    drop(tx);
    consumer.join().unwrap();
    assert_eq!(space.submit_credits().in_flight(), 0);
}

#[test]
fn kernel_write_pin_arm_and_new_alias_concurrent_stress_loses_zero_writes() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = Arc::new(
        AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>).unwrap(),
    );
    // Disable hot promotion (`k_promote = 9`) so `arm_cold_mapped_frames` continuously races
    // KernelWritePin, VEH write faults, and new-alias maps across all 600 iterations!
    space.set_write_policy(TitleWritePolicy {
        k_promote: 9,
        ..Default::default()
    });

    let va_a = 0x2_0000_0000u64;
    let va_b = 0x2_0040_0000u64;
    let va_c = 0x2_0080_0000u64; // Dynamically mapped/unmapped writable alias!
    os.register_page(va_a, 1, false);
    os.register_page(va_b, 2, false);
    os.register_page(va_c, 3, false);

    let sec = SectionView::try_new_zeroed().unwrap();
    let handle = space
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::CpuPreferred)
        .unwrap();
    space.map_va(va_a, handle, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
    space.map_va(va_b, handle, 2, MAP_FLAG_IS_MEM_MAPPED).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<SubmissionSnapshot>();

    // Consumer thread (simulating QueueScheduler) continuously drains snapshots and
    // applies every captured delta to `gpu_mirror`, releasing SnapshotRing & SubmitCredits!
    let t_consumer = thread::spawn(move || {
        let mut gpu_mirror = Box::new([0u8; PAGE_SIZE_USIZE]);
        for snap in rx {
            for span in &snap.delta.spans {
                if span.frame == handle {
                    let s = span.page_offset as usize;
                    let e = s + (span.len as usize);
                    gpu_mirror[s..e].copy_from_slice(snap.delta.span_bytes(span));
                }
            }
        }
        gpu_mirror
    });

    // Thread 1 (KernelWriter): pins alias A via RAII KernelWritePin, writes slice [0..8].
    let t_kernel = {
        let space = Arc::clone(&space);
        let sec = Arc::clone(&sec);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let mut counter = 1u64;
            while !stop.load(Ordering::Relaxed) {
                let pin = space.begin_kernel_write(va_a, PAGE_SIZE).unwrap();
                sec.write_bytes(0, &counter.to_le_bytes()).unwrap();
                pin.finish(true);
                if counter.is_multiple_of(10) {
                    thread::sleep(Duration::from_micros(50));
                }
                counter += 1;
                if counter > 600 {
                    break;
                }
            }
            counter - 1
        })
    };

    // Thread 2 (TitleAliasWriter): writes via alias B (triggering VEH faults), slice [256..264].
    let t_alias_b = {
        let space = Arc::clone(&space);
        let sec = Arc::clone(&sec);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let mut counter = 1u64;
            while !stop.load(Ordering::Relaxed) {
                simulated_title_write(&space, va_b, &sec, 256, &counter.to_le_bytes());
                if counter.is_multiple_of(10) {
                    thread::sleep(Duration::from_micros(50));
                }
                counter += 1;
                if counter > 600 {
                    break;
                }
            }
            counter - 1
        })
    };

    // Thread 3 (XmemMapper): repeatedly maps & unmaps new writable alias C and writes [512..520].
    let t_xmem = {
        let space = Arc::clone(&space);
        let os = Arc::clone(&os);
        let sec = Arc::clone(&sec);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            let mut counter = 1u64;
            while !stop.load(Ordering::Relaxed) {
                os.register_page(va_c, 3, false);
                space.map_va(va_c, handle, 3, MAP_FLAG_IS_MEM_MAPPED).unwrap();
                sec.write_bytes(512, &counter.to_le_bytes()).unwrap();
                space
                    .unmap_va_with(va_c, || {
                        os.unregister_page(va_c);
                    })
                    .unwrap();
                if counter.is_multiple_of(10) {
                    thread::sleep(Duration::from_micros(100));
                }
                counter += 1;
                if counter > 300 {
                    break;
                }
            }
            counter - 1
        })
    };

    // Thread 4 (Submitter): continuously captures submission snapshots & arms cold pages.
    let t_submit = {
        let space = Arc::clone(&space);
        let stop = Arc::clone(&stop);
        thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let credit = space.submit_credits().acquire().unwrap();
                let snap = space.capture_submission_snapshot(credit).unwrap();
                let _ = tx.send(snap);
            }
            tx
        })
    };

    let k_final = t_kernel.join().unwrap();
    let b_final = t_alias_b.join().unwrap();
    let c_final = t_xmem.join().unwrap();
    stop.store(true, Ordering::Release);
    let tx = t_submit.join().unwrap();

    // Perform two final quiesced submission snapshots to drain any in-flight dirty bits.
    for _ in 0..2 {
        let credit = space.submit_credits().acquire().unwrap();
        let snap = space.capture_submission_snapshot(credit).unwrap();
        tx.send(snap).unwrap();
    }
    drop(tx);

    let gpu_mirror = t_consumer.join().unwrap();

    let mut final_host = Box::new([0u8; PAGE_SIZE_USIZE]);
    sec.read_page_snapshot(&mut final_host);

    assert_eq!(
        u64::from_le_bytes(gpu_mirror[0..8].try_into().unwrap()),
        k_final,
        "lost kernel write"
    );
    assert_eq!(
        u64::from_le_bytes(gpu_mirror[256..264].try_into().unwrap()),
        b_final,
        "lost alias B write"
    );
    assert_eq!(
        u64::from_le_bytes(gpu_mirror[512..520].try_into().unwrap()),
        c_final,
        "lost new-alias C write"
    );
    assert_eq!(gpu_mirror, final_host);

    // Verify clean quiescent invariants: zero dangling pins, zero in-flight credits,
    // and cold arming actively executed throughout the stress test!
    assert_eq!(
        space
            .watch_entry(handle.id)
            .unwrap()
            .kernel_pin_count
            .load(Ordering::Acquire),
        0
    );
    assert_eq!(space.submit_credits().in_flight(), 0);
    assert!(
        space.coherence_telemetry().batched_protect_calls > 10,
        "expected continuous cold arming during stress test"
    );
}

#[test]
fn arm_failure_leaves_frame_dirty_and_mem_private_uses_write_watch() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>)
        .unwrap();

    // 1. Mapped page with injected VirtualProtect(RO) failure must NOT flip IS_GUARDED.
    let va_mapped = 0x2_0000_0000u64;
    os.register_page(va_mapped, 1, false);
    os.inject_protect_failure(va_mapped);
    let sec_mapped = SectionView::try_new_zeroed().unwrap();
    sec_mapped.write_bytes(0, &[0xAB; 16]).unwrap();
    let h_mapped = space
        .allocate_physical_frame(Some(sec_mapped), true, WritePolicy::CpuPreferred)
        .unwrap();
    space
        .map_va(va_mapped, h_mapped, 1, MAP_FLAG_IS_MEM_MAPPED)
        .unwrap();

    // 2. Private page (`is_mem_mapped = false`) tracked via GetWriteWatch(RESET).
    let va_priv = 0x2_1000_0000u64;
    os.register_page(va_priv, 2, false);
    let sec_priv = SectionView::try_new_zeroed().unwrap();
    let h_priv = space
        .allocate_physical_frame(Some(Arc::clone(&sec_priv)), false, WritePolicy::CpuPreferred)
        .unwrap();
    space.map_va(va_priv, h_priv, 2, 0).unwrap();
    space.register_private_region(PrivateRegion {
        base_va: va_priv,
        byte_len: PAGE_SIZE,
        reservation_id: 2,
    });

    // Initial submit: mapped page fails VirtualProtect -> stays unguarded & dirty!
    let c1 = space.submit_credits().acquire().unwrap();
    let _s1 = space.capture_submission_snapshot(c1).unwrap();
    assert!(!space.is_va_guarded(va_mapped));
    assert!(space.dirty_bitset().contains(h_mapped.id));
    assert!(space.coherence_telemetry().arm_failures >= 1);

    // Clear injected failure; next submit arms mapped page cleanly.
    os.clear_protect_failure(va_mapped);
    let c2 = space.submit_credits().acquire().unwrap();
    let _s2 = space.capture_submission_snapshot(c2).unwrap();
    assert!(space.is_va_guarded(va_mapped));
    assert_eq!(
        space
            .watch_entry(h_mapped.id)
            .unwrap()
            .load_state(Ordering::Acquire),
        FrameState::SharedClean
    );

    // Mutate MEM_PRIVATE page and trigger write-watch dirty bit -> captured cleanly!
    sec_priv.write_bytes(512, &0x1234_5678u32.to_le_bytes()).unwrap();
    os.mark_write_watch_dirty(va_priv);
    let c3 = space.submit_credits().acquire().unwrap();
    let s3 = space.capture_submission_snapshot(c3).unwrap();
    assert_eq!(s3.delta.spans.len(), 1);
    assert_eq!(s3.delta.spans[0].frame, h_priv);
    assert_eq!(s3.delta.spans[0].page_offset, 512);
    assert_eq!(s3.delta.spans[0].len, 256);
}

#[test]
fn mirror_gpu_write_preserves_neighbor_cpu_edit_and_rejects_stale_lease() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>)
        .unwrap();

    let va = 0x2_0000_0000u64;
    os.register_page(va, 1, false);
    let sec = SectionView::try_new_zeroed().unwrap();
    let handle = space
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::GpuPreferred)
        .unwrap();
    space.map_va(va, handle, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
    space.install_mixed_page_baseline(handle).unwrap();
    let lease = space.capture_lease(va).unwrap();

    // CPU edits bytes 32..36 in piece 0 while GPU WriteValue writes bytes 0..8 in piece 0.
    sec.write_bytes(32, &0xCAFE_BABEu32.to_le_bytes()).unwrap();
    assert!(
        space
            .mirror_gpu_write_and_patch_baseline(lease, 0, &0x0102_0304_0506_0708u64.to_le_bytes())
            .unwrap()
    );

    // Next submission diff MUST emit ONLY bytes 32..36 (never overwriting GPU's 0..8!).
    let credit = space.submit_credits().acquire().unwrap();
    let snap = space.capture_submission_snapshot(credit).unwrap();
    assert_eq!(snap.delta.spans.len(), 1);
    assert_eq!(snap.delta.spans[0].page_offset, 32);
    assert_eq!(snap.delta.spans[0].len, 4);
    assert_eq!(
        snap.delta.span_bytes(&snap.delta.spans[0]),
        &0xCAFE_BABEu32.to_le_bytes()
    );

    // Unmapping and remapping invalidates `lease` -> stale GPU mirror returns Ok(false)!
    space.unmap_va(va).unwrap();
    space.map_va(va, handle, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
    assert!(
        !space
            .mirror_gpu_write_and_patch_baseline(lease, 0, &[0xFF; 8])
            .unwrap()
    );
}

#[test]
fn cold_arm_is_capped_at_64_frames_per_submit() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>)
        .unwrap();

    let base_va = 0x2_0000_0000u64;
    let total = 96usize;
    for i in 0..total {
        let va = base_va + (i as u64) * PAGE_SIZE;
        os.register_page(va, 1, false);
        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        space.map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
    }

    // Pass 1 arms at most 64 cold frames, leaving 32 dirty for pass 2.
    let c1 = space.submit_credits().acquire().unwrap();
    let _s1 = space.capture_submission_snapshot(c1).unwrap();
    let guarded_after_1 = (0..total)
        .filter(|&i| space.is_va_guarded(base_va + (i as u64) * PAGE_SIZE))
        .count();
    assert_eq!(guarded_after_1, 64);

    // Pass 2 arms the remaining 32 frames.
    let c2 = space.submit_credits().acquire().unwrap();
    let _s2 = space.capture_submission_snapshot(c2).unwrap();
    let guarded_after_2 = (0..total)
        .filter(|&i| space.is_va_guarded(base_va + (i as u64) * PAGE_SIZE))
        .count();
    assert_eq!(guarded_after_2, total);
}

#[test]
fn host_alloc_zero_cap_and_aligned_zst_are_properly_aligned() {
    #[repr(align(64))]
    struct AlignedZst64;

    let z = HostBox::try_new(AlignedZst64).unwrap();
    assert_eq!((z.as_ptr() as usize) % 64, 0);

    let v = HostVec::<u64>::try_with_capacity(0).unwrap();
    assert_eq!((v.as_ptr() as usize) % core::mem::align_of::<u64>(), 0);
    assert_eq!(v.as_slice().len(), 0);
}

#[test]
fn tlsf_exact_fit_aligned_64k_and_512_slots_in_32mib() {
    let mut exact = TlsfAllocator::new(PAGE_SIZE);
    let a = exact.allocate(PAGE_SIZE, PAGE_SIZE).unwrap();
    assert_eq!(a.offset, 0);
    assert_eq!(a.size, PAGE_SIZE);
    assert!(exact.free(a));

    // All 512 x 64 KiB-aligned slots inside a 32 MiB pool MUST allocate cleanly!
    let mut pool = TlsfAllocator::new(32 * 1024 * 1024);
    let mut allocs = Vec::with_capacity(512);
    for i in 0..512 {
        let slot = pool
            .allocate(PAGE_SIZE, PAGE_SIZE)
            .unwrap_or_else(|| panic!("64 KiB aligned slot {i}/512 failed"));
        assert_eq!(slot.offset % PAGE_SIZE, 0);
        allocs.push(slot);
    }
    assert_eq!(pool.free_bytes(), 0);
    for slot in allocs {
        assert!(pool.free(slot));
    }
    assert_eq!(pool.free_bytes(), 32 * 1024 * 1024);
}

#[test]
fn kernel_write_pin_held_across_free_unmap_defers_recycle_without_underflow() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(
        AddressSpaceConfig {
            max_frames: 2, // Force slot reuse pressure!
            submit_credits: 8,
            piece_hash_lru_cap_bytes: 512 * 1024,
            snapshot_ring_bytes: 512 * 1024,
        },
        Arc::clone(&os) as Arc<dyn PageProtectOps>,
    )
    .unwrap();

    let va = 0x2_0000_0000u64;
    os.register_page(va, 1, false);
    let sec1 = SectionView::try_new_zeroed().unwrap();
    let h1 = space
        .allocate_guest_page(GuestPageNumber(16), sec1, WritePolicy::CpuPreferred)
        .unwrap();
    space.map_va(va, h1, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();

    // Hold KernelWritePin while guest page is freed AND VA is unmapped!
    let pin = space.begin_kernel_write(va, PAGE_SIZE).unwrap();
    space.free_guest_page(GuestPageNumber(16)).unwrap();
    space.unmap_va(va).unwrap();

    // Allocating a second frame gets the OTHER slot (h1 cannot be recycled while pinned!).
    let sec2 = SectionView::try_new_zeroed().unwrap();
    let h2 = space
        .allocate_guest_page(GuestPageNumber(16), sec2, WritePolicy::CpuPreferred)
        .unwrap();
    assert_ne!(h2.id, h1.id);

    // A 3rd allocation fails CapacityExceeded while h1 is still pinned.
    let sec3 = SectionView::try_new_zeroed().unwrap();
    assert!(
        space
            .allocate_guest_page(GuestPageNumber(32), sec3, WritePolicy::CpuPreferred)
            .is_err()
    );

    // Dropping/finishing the pin decrements h1's pin_count cleanly to 0 without underflow!
    pin.finish(true);
    assert_eq!(
        space
            .watch_entry(h1.id)
            .unwrap()
            .kernel_pin_count
            .load(Ordering::Acquire),
        0
    );

    // Now h1's slot is reclaimed cleanly on next allocation with bumped frame_gen!
    let sec4 = SectionView::try_new_zeroed().unwrap();
    let h3 = space
        .allocate_guest_page(GuestPageNumber(32), sec4, WritePolicy::CpuPreferred)
        .unwrap();
    assert_eq!(h3.id, h1.id);
    assert!(h3.frame_gen > h1.frame_gen);
}

#[test]
fn cold_frame_written_once_per_10_submits_never_promotes_to_hot() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>)
        .unwrap();

    let va = 0x2_0000_0000u64;
    os.register_page(va, 1, false);
    let sec = SectionView::try_new_zeroed().unwrap();
    let h = space
        .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::CpuPreferred)
        .unwrap();
    space.map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();

    for submit in 0..80u32 {
        if submit % 10 == 0 {
            simulated_title_write(&space, va, &sec, 0, &submit.to_le_bytes());
        }
        let credit = space.submit_credits().acquire().unwrap();
        let _snap = space.capture_submission_snapshot(credit).unwrap();
        assert!(
            !space.watch_entry(h.id).unwrap().is_hot(Ordering::Acquire),
            "infrequent 1/10 cold page falsely promoted at submit {submit}"
        );
    }
}

#[test]
fn piece_hash_store_bounds_baselines_and_compacts_lru_queue_below_cap() {
    // 1. Baseline cap enforcement: 200 KiB cap holds at most 2-3 baselines (66 KiB each).
    let cap = 200 * 1024;
    let mut store = PieceHashStore::new(cap);
    let page = [0x33u8; PAGE_SIZE_USIZE];
    for i in 0..8u32 {
        let h = FrameHandle::new(PhysFrameId(i), 1);
        store.install_baseline(h, &page);
        store.evict_to_cap(|_| true);
        assert!(
            store.total_bytes_used() <= cap,
            "total_bytes_used {} exceeded cap {}",
            store.total_bytes_used(),
            cap
        );
    }

    // 2. Below-cap `lru_queue` compaction prevents unbounded growth on repeated touches.
    let mut small = PieceHashStore::new(1024 * 1024);
    let h = FrameHandle::new(PhysFrameId(0), 1);
    let mut live = [0u8; PAGE_SIZE_USIZE];
    let mut out = Vec::new();
    for iter in 0..1000u32 {
        live[0..4].copy_from_slice(&iter.to_le_bytes());
        out.clear();
        small.diff_frame_and_update(h, &live, &mut out);
        small.evict_to_cap(|_| true);
    }
    assert!(
        small.lru_queue_len() <= 256,
        "lru_queue grew unbounded below cap: {}",
        small.lru_queue_len()
    );
}

#[test]
fn unmap_va_range_with_bumps_all_pages_before_os_syscall() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>)
        .unwrap();

    let base_va = 0x2_0000_0000u64;
    for i in 0..4u64 {
        let va = base_va + i * PAGE_SIZE;
        os.register_page(va, 1, false);
        let sec = SectionView::try_new_zeroed().unwrap();
        let h = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .unwrap();
        space.map_va(va, h, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
    }

    // Arm all 4 pages first.
    let c = space.submit_credits().acquire().unwrap();
    let _ = space.capture_submission_snapshot(c).unwrap();
    for i in 0..4u64 {
        assert!(space.is_va_guarded(base_va + i * PAGE_SIZE));
    }

    // Multi-page unmap MUST clear IS_GUARDED and unmap ALL 4 pages BEFORE callback runs!
    let mut callback_ran = false;
    let count = space
        .unmap_va_range_with(base_va, 4 * PAGE_SIZE, || {
            callback_ran = true;
            for i in 0..4u64 {
                let va = base_va + i * PAGE_SIZE;
                let leaf = space.radix().load(va).unwrap();
                assert!(!leaf.is_mapped());
                assert!(!leaf.is_guarded());
                os.unregister_page(va);
            }
        })
        .unwrap();
    assert!(callback_ran);
    assert_eq!(count, 4);
}

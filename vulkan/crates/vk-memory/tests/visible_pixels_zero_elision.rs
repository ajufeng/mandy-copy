//! Clean-room unit tests for lazy zero-page elision, partial 256 B upload, zero-overwrite
//! soundness, and initial guarded XMem mapping + `KernelWritePin`.

use std::sync::Arc;

use vk_memory::simd_hash::is_all_zero_256;
use vk_memory::{
    AddressSpace, AddressSpaceConfig, MAP_FLAG_IS_GUARDED, MAP_FLAG_IS_MEM_MAPPED, PAGE_SIZE,
    PIECE_SIZE, PageProtectOps, SectionView, VA_XMEM_START, VirtualPageProtectOps, WritePolicy,
};

fn test_config() -> AddressSpaceConfig {
    AddressSpaceConfig {
        max_frames: 64,
        submit_credits: 16,
        piece_hash_lru_cap_bytes: 2 * 1024 * 1024,
        snapshot_ring_bytes: 2 * 1024 * 1024,
    }
}

#[test]
fn simd_zero_detector_handles_all_zero_and_single_nonzero_bytes() {
    let mut piece = [0u8; PIECE_SIZE];
    assert!(is_all_zero_256(&piece));
    for idx in [0usize, 1, 31, 32, 127, 128, 255] {
        piece[idx] = 1;
        assert!(!is_all_zero_256(&piece), "byte {idx} must break zero check");
        piece[idx] = 0;
    }
}

#[test]
fn lazy_zero_page_elision_skips_zero_pages_uploads_nonzero_and_preserves_zero_overwrites() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space =
        AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>).unwrap();

    let va0 = VA_XMEM_START;
    let va1 = VA_XMEM_START + PAGE_SIZE;
    os.register_page(va0, 1, false);
    os.register_page(va1, 2, false);

    let sec0 = SectionView::try_new_zeroed().unwrap();
    let sec1 = SectionView::try_new_zeroed().unwrap();
    let h0 = space
        .allocate_physical_frame(Some(Arc::clone(&sec0)), true, WritePolicy::CpuPreferred)
        .unwrap();
    let h1 = space
        .allocate_physical_frame(Some(Arc::clone(&sec1)), true, WritePolicy::CpuPreferred)
        .unwrap();
    space.map_va(va0, h0, 1, MAP_FLAG_IS_MEM_MAPPED).unwrap();
    space.map_va(va1, h1, 2, MAP_FLAG_IS_MEM_MAPPED).unwrap();

    // 1. Fresh all-zero mapped pages -> 0 uploaded bytes!
    let c1 = space.submit_credits().acquire().unwrap();
    let snap1 = space.capture_submission_snapshot(c1).unwrap();
    let upload_bytes_1: usize = snap1.delta.spans.iter().map(|s| s.len as usize).sum();
    assert_eq!(
        upload_bytes_1, 0,
        "fresh all-zero mapped pages must produce 0 upload bytes"
    );

    // 2. Write 2 non-zero bytes into piece #3 of sec0 -> uploads ONLY <= 256 B (not 64 KiB).
    let target_off = 3 * PIECE_SIZE + 17;
    if space.is_va_guarded(va0) {
        let _ = space.handle_veh_write_fault(va0 + target_off as u64);
    } else {
        let pin = space.begin_kernel_write(va0, PIECE_SIZE as u64).unwrap();
        pin.finish(true);
    }
    sec0.write_bytes(target_off, &[0xAB, 0xCD]).unwrap();

    let c2 = space.submit_credits().acquire().unwrap();
    let snap2 = space.capture_submission_snapshot(c2).unwrap();
    let upload_bytes_2: usize = snap2.delta.spans.iter().map(|s| s.len as usize).sum();
    assert!(
        (1..=PIECE_SIZE).contains(&upload_bytes_2),
        "partial write must upload only the touched piece, got {upload_bytes_2}"
    );

    // 3. Overwrite that piece BACK to all zeros -> MUST upload so GPU does not retain stale data!
    if space.is_va_guarded(va0) {
        let _ = space.handle_veh_write_fault(va0 + target_off as u64);
    } else {
        let pin = space.begin_kernel_write(va0, PIECE_SIZE as u64).unwrap();
        pin.finish(true);
    }
    sec0.write_bytes(target_off, &[0x00, 0x00]).unwrap();

    let c3 = space.submit_credits().acquire().unwrap();
    let snap3 = space.capture_submission_snapshot(c3).unwrap();
    let upload_bytes_3: usize = snap3.delta.spans.iter().map(|s| s.len as usize).sum();
    assert!(
        upload_bytes_3 > 0,
        "zeroing a previously non-zero piece must upload zeros to GPU"
    );
}

#[test]
fn initial_guard_flag_and_kernel_write_pin_unprotect_and_upload_written_bytes() {
    let os = Arc::new(VirtualPageProtectOps::new());
    let space =
        AddressSpace::try_new(test_config(), Arc::clone(&os) as Arc<dyn PageProtectOps>).unwrap();
    assert!(!space.initial_guard_enabled());
    space.set_initial_guard_enabled(true);
    assert!(space.initial_guard_enabled());

    let va0 = VA_XMEM_START;
    os.register_page(va0, 1, false);
    let sec0 = SectionView::try_new_zeroed().unwrap();
    let h0 = space
        .allocate_physical_frame(Some(Arc::clone(&sec0)), true, WritePolicy::CpuPreferred)
        .unwrap();
    space
        .map_va(va0, h0, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
        .unwrap();
    assert!(space.is_va_guarded(va0));

    // Kernel write pin temporarily clears guard, writes data, and marks frame dirty on finish(true).
    let pin = space.begin_kernel_write(va0, 64).unwrap();
    assert!(!space.is_va_guarded(va0));
    sec0.write_bytes(0, &[0x11, 0x22, 0x33, 0x44]).unwrap();
    pin.finish(true);

    let credit = space.submit_credits().acquire().unwrap();
    let snap = space.capture_submission_snapshot(credit).unwrap();
    let uploaded: usize = snap.delta.spans.iter().map(|s| s.len as usize).sum();
    assert!(
        (4..=PIECE_SIZE).contains(&uploaded),
        "KernelWritePin write must appear in next snapshot, got {uploaded}"
    );
}

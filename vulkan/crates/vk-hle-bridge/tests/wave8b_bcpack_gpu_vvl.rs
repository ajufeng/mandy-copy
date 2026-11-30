//! Wave 8B VVL + SyncVal bit-exact parity tests for GPU Async-Compute BCPack decompression
//! (`vk-textures::GpuBcpackHelper` + `VulkanRuntimeHost::decompress_bcpack_gpu` +
//! `vk-linux-hle::dstorage_queue::register_gpu_bcpack_hook`) across BC1, BC3, BC4, BC5, BC6H,
//! and BC7.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use vk_backend::ValidationMode;
use vk_hle_bridge::{RuntimeConfig, VulkanRuntimeHost};
use vk_linux_hle::bcpack::{decode_builtin, encode_synthetic_stream_builtin};
use vk_linux_hle::dstorage::DStorageGetFactory;
use vk_linux_hle::dstorage_abi::{
    DSTORAGE_BCPACK_MODE_BC7, DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_OPT_BCPACK_SHIFT,
    DSTORAGE_OPT_SOURCE_MEMORY, DSTORAGE_PRIORITY_NORMAL, DSTORAGE_REQUEST_SOURCE_MEMORY,
    DStorageQueueDesc, DStorageRequest, DStorageRequestOptions, IID_IDSTORAGE_FACTORY_X,
    IID_IDSTORAGE_QUEUE_X, IID_IDSTORAGE_STATUS_ARRAY_X,
};
use vk_linux_hle::dstorage_queue::{
    GPU_BCPACK_MIN_BLOCKS, register_gpu_bcpack_hook, unregister_gpu_bcpack_hook,
};
use vk_linux_hle::host_state::HleHostState;
use vk_textures::{BcPackFormat, DEFAULT_MIN_GPU_BCPACK_BLOCKS};

fn next_rand(seed: &mut u64) -> u8 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    (*seed & 0xFF) as u8
}

/// Discovers ALL valid BC7 control codes across the full `0..512` `ctrl7` table and asserts
/// coverage of all 8 BC7 modes (`0..=7`), all 3 subset counts (`1, 2, 3`), and all 4 rotations
/// (`0..=3`) using standard BC7 block bit layout.
fn discover_all_valid_bc7_ctrls() -> Vec<(u8, u8)> {
    let mut found = Vec::new();
    let mut seen_modes = [false; 8];
    let mut seen_subsets = [false; 4];
    let mut seen_rotations = [false; 4];

    for code in 0..512u16 {
        let mut rec = vec![0u8; 32];
        rec[30] = (code & 31) as u8;
        rec[31] = ((code >> 5) & 15) as u8;
        if let Ok(stream) = encode_synthetic_stream_builtin(7, &[rec]) {
            let mut tmp = [0u8; 16];
            if decode_builtin(7, &stream, &mut tmp).is_ok() {
                let raw = u128::from_le_bytes(tmp);
                let mode = raw.trailing_zeros() as usize;
                assert!(mode < 8, "decoded BC7 block has invalid mode {mode}");
                seen_modes[mode] = true;
                let subsets = match mode {
                    0 | 2 => 3,
                    1 | 3 | 7 => 2,
                    4..=6 => 1,
                    _ => unreachable!(),
                };
                seen_subsets[subsets] = true;
                if mode == 4 {
                    seen_rotations[((raw >> 5) & 3) as usize] = true;
                } else if mode == 5 {
                    seen_rotations[((raw >> 6) & 3) as usize] = true;
                }
                found.push(((code & 31) as u8, ((code >> 5) & 15) as u8));
            }
        }
    }
    assert!(
        seen_modes.iter().all(|&m| m),
        "expected all 8 BC7 modes 0..=7 in ctrl7, saw {seen_modes:?}"
    );
    assert!(
        seen_subsets[1] && seen_subsets[2] && seen_subsets[3],
        "expected BC7 subset counts {{1, 2, 3}}, saw {seen_subsets:?}"
    );
    assert!(
        seen_rotations.iter().all(|&r| r),
        "expected all 4 BC7 rotations 0..=3 in ctrl7, saw {seen_rotations:?}"
    );
    found
}

/// Builds deterministic clean-room per-block BCPack symbol records covering history references
/// (`r <= i`), dictionary references (`r > i`), all 14 BC6H modes, and ALL valid BC7 control codes
/// (modes 0..=7, subsets 1..=3, rotations 0..=3).
fn build_synthetic_records(bc: u8, count: usize) -> Vec<Vec<u8>> {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(bc).wrapping_mul(0x100_0193);
    let rec_len = match bc {
        1 | 4 => 12,
        3 | 5 => 24,
        6 | 7 => 32,
        _ => unreachable!(),
    };

    let valid_bc7_ctrls: Vec<(u8, u8)> = if bc == 7 {
        discover_all_valid_bc7_ctrls()
    } else {
        Vec::new()
    };

    let mut records = Vec::with_capacity(count);
    for i in 0..count {
        let mut rec = vec![0u8; rec_len];
        for b in &mut rec {
            *b = next_rand(&mut seed);
        }
        // Constrain lane-width-limited symbols to valid ranges matching `encode_synthetic_stream_builtin`.
        match bc {
            1 => {
                // widths: [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7]
                rec[2] &= 0x0F;
                rec[3] &= 0x1F;
                rec[4] &= 0x0F;
                rec[5] &= 0x0F;
                rec[6] &= 0x1F;
                rec[7] &= 0x0F;
            }
            3 => {
                // widths: [3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7], per=2
                rec[0] &= 0x0F;
                rec[1] &= 0x0F;
                rec[2] &= 0x0F;
                rec[3] &= 0x0F;
                for b in &mut rec[6..14] {
                    *b &= 0x3F;
                }
                rec[14] &= 0x1F;
                rec[15] &= 0x1F;
                rec[16] &= 0x3F;
                rec[17] &= 0x3F;
                rec[18] &= 0x1F;
                rec[19] &= 0x1F;
            }
            4 => {
                // widths: [7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5]
                for b in &mut rec[4..12] {
                    *b &= 0x3F;
                }
            }
            5 => {
                // widths: [3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5], per=2
                rec[0] &= 0x0F;
                rec[1] &= 0x0F;
                rec[2] &= 0x0F;
                rec[3] &= 0x0F;
                for b in &mut rec[8..24] {
                    *b &= 0x3F;
                }
            }
            6 => {
                // widths: [3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4], per=2
                rec[0] &= 0x0F;
                rec[1] &= 0x0F;
                rec[2] &= 0x0F;
                rec[3] &= 0x0F;
                for b in &mut rec[10..16] {
                    *b &= 0x1F;
                }
                for b in &mut rec[16..22] {
                    *b &= 0x3F;
                }
                // Cycle through ALL 14 valid BC6H modes (s[30] in 0..14 -> mode 1..=14).
                rec[30] = (i % 14) as u8;
                rec[31] &= 0x1F;
            }
            7 => {
                // widths: [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4], per=2
                rec[0] &= 0x0F;
                rec[1] &= 0x0F;
                rec[2] &= 0x0F;
                rec[3] &= 0x0F;
                for b in &mut rec[14..18] {
                    *b &= 0x7F;
                }
                rec[18] &= 0x1F;
                rec[19] &= 0x1F;
                rec[20] &= 0x3F;
                rec[21] &= 0x3F;
                let (c30, c31) = valid_bc7_ctrls[i % valid_bc7_ctrls.len()];
                rec[30] = c30;
                rec[31] = c31;
            }
            _ => unreachable!(),
        }
        records.push(rec);
    }
    records
}

#[test]
fn gpu_bcpack_matches_cpu_bit_for_bit_across_all_bc_formats_and_zero_vvl() {
    let cfg = RuntimeConfig {
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        ..RuntimeConfig::default()
    };
    let host = VulkanRuntimeHost::new_headless(cfg).expect("boot VulkanRuntimeHost");
    assert!(
        host.is_gpu_bcpack_ready(),
        "test Vulkan device must support GPU Async-Compute BCPack"
    );

    // 1. Bit-exact parity across ALL 6 BC formats (BC1, BC3, BC4, BC5, BC6H modes 1..14, BC7
    //    modes 0..=7 / subsets 1..=3 / rotations 0..=3) for small forced dispatches (1, 17)
    //    and multi-block streams (64, 512 blocks exercising 256-block history wraparound +
    //    every valid BC7 control code in `ctrl7`!).
    let mut bc7_gpu_modes = [false; 8];
    let mut bc7_gpu_subsets = [false; 4];
    let mut bc7_gpu_rotations = [false; 4];
    for bc in [1u8, 3, 4, 5, 6, 7] {
        let fmt = BcPackFormat::from_mode(bc).expect("valid BC format");
        for &blocks in &[1usize, 17, DEFAULT_MIN_GPU_BCPACK_BLOCKS, 512] {
            let records = build_synthetic_records(bc, blocks);
            let stream =
                encode_synthetic_stream_builtin(bc, &records).expect("encode BCPack stream");
            let out_len = blocks * fmt.block_bytes();

            let mut cpu_out = vec![0xAAu8; out_len];
            decode_builtin(bc, &stream, &mut cpu_out).expect("CPU bcpack decode");

            let mut gpu_out = vec![0x55u8; out_len];
            if blocks < DEFAULT_MIN_GPU_BCPACK_BLOCKS {
                // Below default threshold -> `decompress_bcpack_gpu` returns `Ok(None)` (CPU fallback),
                // while `decompress_bcpack_gpu_force` runs on GPU and matches bit-for-bit!
                let auto_res = host
                    .decompress_bcpack_gpu(bc, &stream, &mut gpu_out)
                    .expect("auto threshold check");
                assert!(
                    auto_res.is_none(),
                    "expected CPU fallback below threshold for bc={bc} blocks={blocks}"
                );
                let forced = host
                    .decompress_bcpack_gpu_force(bc, &stream, &mut gpu_out)
                    .expect("forced GPU BCPack decode");
                assert_eq!(forced.format, fmt);
                assert_eq!(forced.blocks, blocks);
                assert_eq!(forced.bytes_decompressed, out_len);
            } else {
                let outcome = host
                    .decompress_bcpack_gpu(bc, &stream, &mut gpu_out)
                    .expect("GPU BCPack decode")
                    .expect("blocks >= threshold must dispatch on GPU");
                assert_eq!(outcome.format, fmt);
                assert_eq!(outcome.blocks, blocks);
                assert_eq!(outcome.bytes_decompressed, out_len);
                assert!(outcome.dispatch_chunks >= 1);
            }

            assert_eq!(
                gpu_out, cpu_out,
                "GPU Async-Compute BCPack output diverged from CPU for BC{bc} ({blocks} blocks)"
            );

            if bc == 7 && blocks == 512 {
                for chunk in gpu_out.as_chunks::<16>().0 {
                    let raw = u128::from_le_bytes(*chunk);
                    let mode = raw.trailing_zeros() as usize;
                    assert!(mode < 8);
                    bc7_gpu_modes[mode] = true;
                    let subsets = match mode {
                        0 | 2 => 3,
                        1 | 3 | 7 => 2,
                        4..=6 => 1,
                        _ => unreachable!(),
                    };
                    bc7_gpu_subsets[subsets] = true;
                    if mode == 4 {
                        bc7_gpu_rotations[((raw >> 5) & 3) as usize] = true;
                    } else if mode == 5 {
                        bc7_gpu_rotations[((raw >> 6) & 3) as usize] = true;
                    }
                }
            }
        }
    }
    assert!(
        bc7_gpu_modes.iter().all(|&m| m),
        "GPU BC7 test must exercise all 8 modes 0..=7, saw {bc7_gpu_modes:?}"
    );
    assert!(
        bc7_gpu_subsets[1] && bc7_gpu_subsets[2] && bc7_gpu_subsets[3],
        "GPU BC7 test must exercise subsets {{1, 2, 3}}, saw {bc7_gpu_subsets:?}"
    );
    assert!(
        bc7_gpu_rotations.iter().all(|&r| r),
        "GPU BC7 test must exercise all 4 rotations 0..=3, saw {bc7_gpu_rotations:?}"
    );

    // 2. Malformed streams and invalid lengths must fail cleanly without touching the GPU or
    //    emitting VVL errors.
    let mut bad_dst = vec![0u8; 64 * 16];
    assert!(host.decompress_bcpack_gpu(2, &[0u8; 64], &mut bad_dst).is_err());
    assert!(host.decompress_bcpack_gpu(7, &[], &mut bad_dst).is_err());
    assert!(host.decompress_bcpack_gpu(1, &[0u8; 64], &mut bad_dst[..7]).is_err());

    let metrics = host.bcpack_metrics();
    assert!(metrics.gpu_dispatches >= 24);
    assert!(metrics.cpu_fallbacks >= 12);
    assert!(metrics.bytes_decompressed > 0);
    assert_eq!(
        host.validation_error_count(),
        0,
        "VVL/SyncVal errors: {:?}",
        host.validation_errors()
    );
}

#[test]
fn dstorage_per_host_gpu_bcpack_hook_executes_live_gpu_decompression() {
    use vk_d3d12x::{Guid, HResult};
    use vk_linux_hle::S_OK;

    let cfg = RuntimeConfig {
        validation: ValidationMode::Enabled,
        synchronization_validation: true,
        ..RuntimeConfig::default()
    };
    let vk_host = Arc::new(VulkanRuntimeHost::new_headless(cfg).expect("boot VulkanRuntimeHost"));
    let hle_host = HleHostState::new();
    let gpu_hits = Arc::new(AtomicUsize::new(0));

    let vk_ref = Arc::clone(&vk_host);
    let hits_ref = Arc::clone(&gpu_hits);
    register_gpu_bcpack_hook(
        &hle_host,
        Arc::new(move |bc_mode, src, dst| match vk_ref.decompress_bcpack_gpu(bc_mode, src, dst) {
            Ok(Some(_)) => {
                hits_ref.fetch_add(1, Ordering::Relaxed);
                Some(Ok(()))
            }
            Ok(None) => None,
            Err(_) => None,
        }),
    );

    // Encode both an above-threshold BC7 stream (128 blocks -> hits live GPU Async-Compute hook)
    // and a tiny below-threshold BC7 stream (16 blocks -> falls back cleanly to CPU bcpack).
    let large_blocks = GPU_BCPACK_MIN_BLOCKS * 2;
    let large_records = build_synthetic_records(7, large_blocks);
    let large_stream = encode_synthetic_stream_builtin(7, &large_records).expect("encode large BC7");
    let mut large_cpu = vec![0u8; large_blocks * 16];
    decode_builtin(7, &large_stream, &mut large_cpu).expect("CPU large BC7");
    let mut large_dst = vec![0x33u8; large_blocks * 16];

    let small_blocks = 16usize;
    let small_records = build_synthetic_records(7, small_blocks);
    let small_stream = encode_synthetic_stream_builtin(7, &small_records).expect("encode small BC7");
    let mut small_cpu = vec![0u8; small_blocks * 16];
    decode_builtin(7, &small_stream, &mut small_cpu).expect("CPU small BC7");
    let mut small_dst = vec![0x44u8; small_blocks * 16];

    // Drive the live `IDStorageFactoryX` -> `IDStorageQueueX` worker thread end-to-end.
    let _active_guard = hle_host.activate();

    // SAFETY: Helper to read a COM vtable slot pointer from a valid COM object.
    unsafe fn vslot(obj: *mut c_void, slot: usize) -> *const c_void {
        // SAFETY: First field of every `ComObject` is a non-null vtable pointer.
        let vtbl = unsafe { *(obj as *const *const *const c_void) };
        // SAFETY: Caller passes an in-bounds vtable slot index for the COM interface.
        unsafe { *vtbl.add(slot) }
    }

    type FnRelease = unsafe extern "win64" fn(*mut c_void) -> u32;
    type FnCreateQueue = unsafe extern "win64" fn(
        *mut c_void,
        *const DStorageQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type FnCreateStatus = unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const u8,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type FnEnqueueReq = unsafe extern "win64" fn(*mut c_void, *const DStorageRequest);
    type FnEnqueueStatus = unsafe extern "win64" fn(*mut c_void, *mut c_void, u32);
    type FnSubmit = unsafe extern "win64" fn(*mut c_void);
    type FnIsComplete = unsafe extern "win64" fn(*mut c_void, u32) -> u8;
    type FnGetHResult = unsafe extern "win64" fn(*mut c_void, u32) -> HResult;

    let mut factory: *mut c_void = ptr::null_mut();
    // SAFETY: `IID_IDSTORAGE_FACTORY_X` and `factory` are valid stack addresses.
    let hr = unsafe { DStorageGetFactory(&IID_IDSTORAGE_FACTORY_X, &mut factory) };
    assert_eq!(hr, S_OK);
    assert!(!factory.is_null());

    let qdesc = DStorageQueueDesc {
        source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
        capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
        priority: DSTORAGE_PRIORITY_NORMAL,
        _pad: [0; 5],
        name: ptr::null(),
    };
    let mut queue: *mut c_void = ptr::null_mut();
    // SAFETY: Slot 3 of `IDStorageFactoryX` is `CreateQueue`; all pointers are valid.
    let hr_q = unsafe {
        let f: FnCreateQueue = std::mem::transmute(vslot(factory, 3));
        f(factory, &qdesc, &IID_IDSTORAGE_QUEUE_X, &mut queue)
    };
    assert_eq!(hr_q, S_OK);
    assert!(!queue.is_null());

    let mut status: *mut c_void = ptr::null_mut();
    // SAFETY: Slot 5 of `IDStorageFactoryX` is `CreateStatusArray`; all pointers are valid.
    let hr_s = unsafe {
        let f: FnCreateStatus = std::mem::transmute(vslot(factory, 5));
        f(
            factory,
            2,
            ptr::null(),
            &IID_IDSTORAGE_STATUS_ARRAY_X,
            &mut status,
        )
    };
    assert_eq!(hr_s, S_OK);
    assert!(!status.is_null());

    let bc7_mem_opts = DStorageRequestOptions {
        as_u64: (DSTORAGE_BCPACK_MODE_BC7 << DSTORAGE_OPT_BCPACK_SHIFT) | DSTORAGE_OPT_SOURCE_MEMORY,
    };
    let req_large = DStorageRequest {
        options: bc7_mem_opts,
        destination: large_dst.as_mut_ptr().cast::<c_void>(),
        destination_size: large_dst.len() as u32,
        file_or_source: large_stream.as_ptr().cast::<c_void>(),
        source_size: large_stream.len() as u32,
        ..DStorageRequest::default()
    };
    let req_small = DStorageRequest {
        options: bc7_mem_opts,
        destination: small_dst.as_mut_ptr().cast::<c_void>(),
        destination_size: small_dst.len() as u32,
        file_or_source: small_stream.as_ptr().cast::<c_void>(),
        source_size: small_stream.len() as u32,
        ..DStorageRequest::default()
    };

    // SAFETY: Slots 3, 4, 6 of `IDStorageQueueX` are `EnqueueRequest`, `EnqueueStatus`, `Submit`.
    // Source and destination buffers live until after status slot 1 completes below.
    unsafe {
        let enqueue_req: FnEnqueueReq = std::mem::transmute(vslot(queue, 3));
        let enqueue_status: FnEnqueueStatus = std::mem::transmute(vslot(queue, 4));
        let submit: FnSubmit = std::mem::transmute(vslot(queue, 6));
        enqueue_req(queue, &req_large);
        enqueue_status(queue, status, 0);
        enqueue_req(queue, &req_small);
        enqueue_status(queue, status, 1);
        submit(queue);
    }

    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        // SAFETY: Slot 3 of `IDStorageStatusArrayX` is `IsComplete`.
        let done = unsafe {
            let is_complete: FnIsComplete = std::mem::transmute(vslot(status, 3));
            is_complete(status, 1) != 0
        };
        if done {
            break;
        }
        assert!(Instant::now() < deadline, "DirectStorage BCPack timed out");
        std::thread::sleep(Duration::from_millis(1));
    }

    // SAFETY: Slot 4 of `IDStorageStatusArrayX` is `GetHResult`.
    let (hr0, hr1) = unsafe {
        let get_hr: FnGetHResult = std::mem::transmute(vslot(status, 4));
        (get_hr(status, 0), get_hr(status, 1))
    };
    assert_eq!(hr0, S_OK, "large GPU BCPack request failed");
    assert_eq!(hr1, S_OK, "small CPU-fallback BCPack request failed");

    // SAFETY: Slot 2 of every COM object is `IUnknown::Release`.
    unsafe {
        let rel_q: FnRelease = std::mem::transmute(vslot(queue, 2));
        let rel_s: FnRelease = std::mem::transmute(vslot(status, 2));
        let rel_f: FnRelease = std::mem::transmute(vslot(factory, 2));
        rel_q(queue);
        rel_s(status);
        rel_f(factory);
    }

    assert_eq!(
        gpu_hits.load(Ordering::Relaxed),
        1,
        "large BC7 request must hit live GPU hook exactly once; small request must fall back to CPU"
    );
    assert_eq!(large_dst, large_cpu, "GPU-hooked DStorage BC7 diverged from CPU");
    assert_eq!(small_dst, small_cpu, "CPU-fallback DStorage BC7 diverged from CPU");

    assert!(unregister_gpu_bcpack_hook(&hle_host));
    assert_eq!(
        vk_host.validation_error_count(),
        0,
        "VVL/SyncVal errors: {:?}",
        vk_host.validation_errors()
    );
}

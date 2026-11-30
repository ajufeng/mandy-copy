//! Wave 4B Native Linux HLE Benchmark Suite (`linux-hle`, `#[cfg(target_os = "linux")]`).
//!
//! Measures all 5 Wave 4B native Linux HLE subsystems (`vk-linux-hle`):
//! - `linux-hle/bcpack_decode_bc1`: Pure-Rust BCPack BC1 decode throughput (`MiB/s`) & latency.
//! - `linux-hle/bcpack_decode_bc7`: Pure-Rust BCPack BC7 decode throughput (`MiB/s`) & latency.
//! - `linux-hle/zlib_inflate`: Pure-Rust RFC 1950/1951 DEFLATE (`BTYPE=1` fixed-Huffman + LZ77 +
//!   Adler-32) inflate throughput (`MiB/s`) & latency.
//! - `linux-hle/dstorage_uncompressed`: Live `IDStorageFactoryX2` -> `IDStorageQueueX`
//!   uncompressed file read (`EnqueueRequest` + `EnqueueStatus` + `EnqueueSetEvent` + `Submit` +
//!   `WaitForSingleObject` completion) throughput (`MiB/s`) & latency.
//! - `linux-hle/dstorage_compressed`: Live `IDStorageQueueX` ZLIB-compressed file read + inflate
//!   completion throughput (`MiB/s`) & latency.
//! - `linux-hle/xtaskqueue_threadpool_dispatch`: Live `XTaskQueue` `SubmitCallback` ->
//!   `ThreadPool` worker execution round-trip latency (`us`) & throughput (`ops/s`).
//! - `linux-hle/win64_create_thread_fsgsbase`: Live Win64 `CreateThread` -> `FSGSBASE`
//!   `gs:[0x48]` guest TID read -> `WaitForSingleObject` -> `GetExitCodeThread` -> `CloseHandle`
//!   round-trip latency (`us`) & throughput (`ops/s`).

use crate::stats::{BenchConfig, BenchResult};

pub const SUITE_LINUX_HLE: &str = "linux-hle";

#[cfg(target_os = "linux")]
mod linux_impl {
    use std::ffi::c_void;
    use std::fs;
    use std::hint::black_box;
    use std::path::PathBuf;
    use std::ptr;
    use std::sync::{Condvar, Mutex};

    use vk_d3d12x::{Guid, HResult, S_OK, VtableSlot};
    use vk_linux_hle::bcpack::{self, BcPackTables};
    use vk_linux_hle::dstorage::{
        self, DSTORAGE_BCPACK_MODE_NONE, DSTORAGE_MIN_QUEUE_CAPACITY, DSTORAGE_PRIORITY_NORMAL,
        DSTORAGE_REQUEST_SOURCE_FILE, DStorageFactoryXObject, DStorageQueueDesc,
        DStorageQueueXObject, DStorageRequest, DStorageRequestOptions, DStorageStatusArrayXObject,
        IID_IDSTORAGE_FACTORY_X2, IID_IDSTORAGE_FILE_X, IID_IDSTORAGE_QUEUE_X,
        IID_IDSTORAGE_STATUS_ARRAY_X,
    };
    use vk_linux_hle::xgameruntime::{
        self, XTASK_QUEUE_DISPATCH_MANUAL, XTASK_QUEUE_DISPATCH_THREAD_POOL, XTASK_QUEUE_PORT_WORK,
    };
    use vk_linux_hle::zlib_inflate;
    use vk_linux_hle::{HleHostState, TRUE, WAIT_OBJECT_0, kernelbase};

    #[cfg(target_arch = "x86_64")]
    use vk_linux_hle::{LinuxHleResolver, threads};
    #[cfg(target_arch = "x86_64")]
    use vk_linux_loader::{MapOptions, MappedPeModule, SyntheticPeBuilder, active_gs_mechanism};

    use super::SUITE_LINUX_HLE;
    use crate::stats::{
        BenchConfig, BenchResult, TargetSpec, Throughput, binary_bandwidth, measure_samples,
    };

    const BCPACK_BLOCKS: usize = 4_096;
    const ZLIB_PAYLOAD_BYTES: usize = 128 * 1024;
    const DSTORAGE_PAYLOAD_BYTES: usize = 64 * 1024;

    /// Clean-room LSB-first bit writer for RFC 1951 DEFLATE streams.
    struct DeflateBitWriter {
        out: Vec<u8>,
        buf: u64,
        bits: u32,
    }

    impl DeflateBitWriter {
        fn new(cap: usize) -> Self {
            Self {
                out: Vec::with_capacity(cap),
                buf: 0,
                bits: 0,
            }
        }

        fn push_lsb(&mut self, val: u32, n: u32) {
            self.buf |= u64::from(val) << self.bits;
            self.bits += n;
            while self.bits >= 8 {
                self.out.push((self.buf & 0xFF) as u8);
                self.buf >>= 8;
                self.bits -= 8;
            }
        }

        fn push_msb(&mut self, val: u32, n: u32) {
            let rev = val.reverse_bits() >> (32 - n);
            self.push_lsb(rev, n);
        }

        fn emit_fixed_lit(&mut self, sym: u16) {
            match sym {
                0..=143 => self.push_msb(0x30 + u32::from(sym), 8),
                144..=255 => self.push_msb(0x190 + u32::from(sym - 144), 9),
                256..=279 => self.push_msb(u32::from(sym - 256), 7),
                280..=287 => self.push_msb(0xC0 + u32::from(sym - 280), 8),
                _ => unreachable!("invalid DEFLATE literal/length symbol {sym}"),
            }
        }

        fn emit_fixed_match_258_dist64(&mut self) {
            self.emit_fixed_lit(285);
            self.push_msb(11, 5);
            self.push_lsb(15, 4);
        }

        fn emit_fixed_match_64_dist64(&mut self) {
            self.emit_fixed_lit(276);
            self.push_lsb(5, 3);
            self.push_msb(11, 5);
            self.push_lsb(15, 4);
        }

        fn finish_byte_aligned(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.out.push((self.buf & 0xFF) as u8);
            }
            self.out
        }
    }

    /// Constructs a deterministic synthetic compressible payload of `total_bytes` (multiple of 64)
    /// and a valid RFC 1950/1951 fixed-Huffman (`BTYPE=1`) DEFLATE zlib stream with LZ77 matches.
    fn build_synthetic_zlib_stream(total_bytes: usize) -> (Vec<u8>, Vec<u8>) {
        assert!(total_bytes >= 256 && total_bytes.is_multiple_of(64));

        let mut plain = Vec::with_capacity(total_bytes);
        let mut bw = DeflateBitWriter::new(total_bytes / 3 + 32);
        bw.out.extend_from_slice(&[0x78, 0x9C]); // CM=8, CINFO=7, FCHECK valid
        bw.push_lsb(1, 1); // BFINAL=1
        bw.push_lsb(1, 2); // BTYPE=01 (fixed Huffman)

        let mut seed = 0x51A7_9023u32;
        while plain.len() < total_bytes {
            let lit_len = (total_bytes - plain.len()).min(64);
            for k in 0..lit_len {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let b = ((seed >> 24) as u8) ^ ((k as u8).wrapping_mul(13));
                plain.push(b);
                bw.emit_fixed_lit(u16::from(b));
            }
            let mut match_budget = (total_bytes - plain.len()).min(258 + 128);
            while match_budget >= 258 && plain.len() >= 64 {
                let start = plain.len();
                for i in 0..258 {
                    plain.push(plain[start + i - 64]);
                }
                bw.emit_fixed_match_258_dist64();
                match_budget -= 258;
            }
            while match_budget >= 64 && plain.len() >= 64 {
                let start = plain.len();
                for i in 0..64 {
                    plain.push(plain[start + i - 64]);
                }
                bw.emit_fixed_match_64_dist64();
                match_budget -= 64;
            }
        }
        assert_eq!(plain.len(), total_bytes);

        bw.emit_fixed_lit(256); // End-of-block
        let mut stream = bw.finish_byte_aligned();
        stream.extend_from_slice(&zlib_inflate::adler32(&plain).to_be_bytes());
        (plain, stream)
    }

    fn build_synthetic_bc1_stream(blocks: usize) -> Vec<u8> {
        const WIDTHS: [u8; 12] = [7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7];
        let mut state = 0x1357_9BDFu32;
        let mut records = Vec::with_capacity(blocks);
        for i in 0..blocks {
            let mut rec = vec![0u8; 12];
            for (j, &w) in WIDTHS.iter().enumerate() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let mask = ((1u16 << (u16::from(w) + 1)) - 1) as u8;
                // Skewed residual distribution modeling coherent BC1 textures (mostly small
                // deltas and recent-history references with periodic larger detail jumps).
                let raw = ((state >> 20) as u8) ^ ((i & 0xF) as u8);
                rec[j] = if (state & 0x07) == 0 {
                    raw & mask
                } else {
                    raw & mask.min(0x03)
                };
            }
            records.push(rec);
        }
        bcpack::encode_synthetic_stream_builtin(1, &records)
            .expect("encode synthetic BC1 BCPack stream")
    }

    fn build_synthetic_bc7_stream(blocks: usize) -> Vec<u8> {
        const WIDTHS: [u8; 16] = [3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4];
        let mut state = 0x2468_ACE1u32;
        let mut records = Vec::with_capacity(blocks);
        for i in 0..blocks {
            let mut rec = vec![0u8; 32];
            for (lane, &w) in WIDTHS.iter().enumerate().take(15) {
                let mask = ((1u16 << (u16::from(w) + 1)) - 1) as u8;
                for k in 0..2 {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let raw = ((state >> 20) as u8) ^ (((i + k) & 0xF) as u8);
                    rec[lane * 2 + k] = if (state & 0x0F) == 0 {
                        raw & mask
                    } else {
                        raw & mask.min(0x03)
                    };
                }
            }
            records.push(rec);
        }
        bcpack::encode_synthetic_stream_builtin(7, &records)
            .expect("encode synthetic BC7 BCPack stream")
    }

    fn bench_bcpack(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        let tables = BcPackTables::builtin_cached().expect("parse built-in BCPack tables");
        for (name, bc, block_bytes) in [
            ("bcpack_decode_bc1", 1u8, 8usize),
            ("bcpack_decode_bc7", 7u8, 16usize),
        ] {
            if !cfg.matches(SUITE_LINUX_HLE, name) {
                continue;
            }
            let stream = if bc == 1 {
                build_synthetic_bc1_stream(BCPACK_BLOCKS)
            } else {
                build_synthetic_bc7_stream(BCPACK_BLOCKS)
            };
            let out_bytes = BCPACK_BLOCKS * block_bytes;
            let mut dst = vec![0xA5u8; out_bytes];
            let mut dst_zero = vec![0u8; out_bytes];

            // Pre-verify full-buffer overwrite, determinism (poisoned 0xA5 vs zeroed buffer),
            // and non-trivial block diversity before timing.
            bcpack::decode(bc, &stream, &mut dst, tables).expect("pre-verify BCPack decode (0xA5)");
            bcpack::decode(bc, &stream, &mut dst_zero, tables)
                .expect("pre-verify BCPack decode (zeroed)");
            assert_eq!(
                dst, dst_zero,
                "{name}: BCPack decode must deterministically overwrite every byte"
            );
            drop(dst_zero);

            let first_block = &dst[..block_bytes];
            let last_block = &dst[out_bytes - block_bytes..];
            assert!(
                first_block.iter().any(|&b| b != 0) && last_block.iter().any(|&b| b != 0),
                "{name}: decoded first and last blocks must be non-zero"
            );
            assert_ne!(
                first_block, last_block,
                "{name}: decoded blocks must exhibit non-trivial diversity"
            );
            let mut seen = [false; 256];
            for &b in &dst {
                seen[usize::from(b)] = true;
            }
            let distinct = seen.iter().filter(|&&v| v).count();
            assert!(
                distinct >= 16,
                "{name}: expected >= 16 distinct output byte values, got {distinct}"
            );

            let (warmup, iters) = cfg.resolve_counts(3, 50);
            let stats = measure_samples(warmup, iters, 1.0, || {
                bcpack::decode(bc, black_box(&stream), &mut dst, tables).expect("bcpack::decode");
                let _ = black_box(&dst);
                dst[0] ^ dst[out_bytes - 1]
            });

            let ratio = (out_bytes as f64) / (stream.len().max(1) as f64);
            results.push(BenchResult::from_stats(
                SUITE_LINUX_HLE,
                name,
                stats,
                binary_bandwidth(out_bytes, stats.mean_ns),
                TargetSpec::Info,
                format!(
                    "BC{bc} {BCPACK_BLOCKS} blocks ({} KiB out from {:.1} KiB, {ratio:.2}x)",
                    out_bytes / 1024,
                    stream.len() as f64 / 1024.0
                ),
            ));
        }
    }

    fn bench_zlib_inflate(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        if !cfg.matches(SUITE_LINUX_HLE, "zlib_inflate") {
            return;
        }
        let (plain, stream) = build_synthetic_zlib_stream(ZLIB_PAYLOAD_BYTES);
        let mut dst = vec![0u8; plain.len()];

        let n = zlib_inflate::zlib_decompress(&stream, &mut dst).expect("pre-verify zlib");
        assert_eq!(n, plain.len());
        assert_eq!(dst, plain, "zlib_inflate pre-verification mismatch");

        let (warmup, iters) = cfg.resolve_counts(3, 50);
        let stats = measure_samples(warmup, iters, 1.0, || {
            let written = zlib_inflate::zlib_decompress(black_box(&stream), &mut dst)
                .expect("zlib_decompress");
            let _ = black_box(&dst);
            written ^ usize::from(dst[0])
        });

        let ratio = (plain.len() as f64) / (stream.len().max(1) as f64);
        results.push(BenchResult::from_stats(
            SUITE_LINUX_HLE,
            "zlib_inflate",
            stats,
            binary_bandwidth(plain.len(), stats.mean_ns),
            TargetSpec::Info,
            format!(
                "RFC 1950/1951 BTYPE=1 + LZ77 + Adler32 ({} KiB out from {:.1} KiB, {ratio:.2}x)",
                plain.len() / 1024,
                stream.len() as f64 / 1024.0
            ),
        ));
    }

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    type FactoryCreateQueueFn = unsafe extern "win64" fn(
        *mut DStorageFactoryXObject,
        *const DStorageQueueDesc,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type FactoryOpenFileFn = unsafe extern "win64" fn(
        *mut DStorageFactoryXObject,
        *const u16,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type FactoryCreateStatusFn = unsafe extern "win64" fn(
        *mut DStorageFactoryXObject,
        u32,
        *const u8,
        *const Guid,
        *mut *mut c_void,
    ) -> HResult;
    type QueueEnqReqFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, *const DStorageRequest);
    type QueueEnqStatusFn =
        unsafe extern "win64" fn(*mut DStorageQueueXObject, *mut DStorageStatusArrayXObject, u32);
    type QueueSubmitFn = unsafe extern "win64" fn(*mut DStorageQueueXObject);
    type QueueEnqEvFn = unsafe extern "win64" fn(*mut DStorageQueueXObject, usize);
    type StatusGetHrFn = unsafe extern "win64" fn(*mut DStorageStatusArrayXObject, u32) -> HResult;

    unsafe fn com_slot<F: Copy>(obj: *mut c_void, slot: usize) -> F {
        // SAFETY: Caller passes a live COM object with valid `extern "win64"` vtable at `+0x00`.
        unsafe {
            let vtbl = *(obj as *const *const VtableSlot);
            std::mem::transmute_copy::<VtableSlot, F>(&*vtbl.add(slot))
        }
    }

    unsafe fn com_release_raw(obj: *mut c_void) {
        if obj.is_null() {
            return;
        }
        // SAFETY: COM slot 2 is `IUnknown::Release`.
        unsafe {
            let rel: unsafe extern "win64" fn(*mut c_void) -> u32 = com_slot(obj, 2);
            let _ = rel(obj);
        }
    }

    fn to_utf16_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn bench_dstorage(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        let run_uncomp = cfg.matches(SUITE_LINUX_HLE, "dstorage_uncompressed");
        let run_comp = cfg.matches(SUITE_LINUX_HLE, "dstorage_compressed");
        if !run_uncomp && !run_comp {
            return;
        }

        let root =
            std::env::temp_dir().join(format!("leonida-vk-bench-ds-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create DirectStorage bench VFS dir");
        let _dir_guard = TempDirGuard(root.clone());

        let (plain, zlib_stream) = build_synthetic_zlib_stream(DSTORAGE_PAYLOAD_BYTES);
        fs::write(root.join("raw.bin"), &plain).expect("write raw.bin");
        fs::write(root.join("zlib.bin"), &zlib_stream).expect("write zlib.bin");

        let host = HleHostState::with_vfs_root(&root).expect("HleHostState::with_vfs_root");
        let _guard = host.activate();

        let mut factory_ptr: *mut c_void = ptr::null_mut();
        // SAFETY: Passing valid IID pointer and writable output pointer with active `HleHostState`.
        let hr =
            unsafe { dstorage::DStorageGetFactory(&IID_IDSTORAGE_FACTORY_X2, &mut factory_ptr) };
        assert_eq!(hr, S_OK, "DStorageGetFactory failed: {hr:#x}");
        let factory = factory_ptr.cast::<DStorageFactoryXObject>();

        let qdesc = DStorageQueueDesc {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: DSTORAGE_MIN_QUEUE_CAPACITY,
            priority: DSTORAGE_PRIORITY_NORMAL,
            _pad: [0; 5],
            name: ptr::null(),
        };
        let mut queue_ptr: *mut c_void = ptr::null_mut();
        let mut status_ptr: *mut c_void = ptr::null_mut();
        let mut raw_file_ptr: *mut c_void = ptr::null_mut();
        let mut zlib_file_ptr: *mut c_void = ptr::null_mut();

        // SAFETY: `factory` is a live `IDStorageFactoryX2` COM object.
        unsafe {
            let create_queue: FactoryCreateQueueFn = com_slot(factory_ptr, 3);
            assert_eq!(
                create_queue(factory, &qdesc, &IID_IDSTORAGE_QUEUE_X, &mut queue_ptr),
                S_OK
            );
            let create_status: FactoryCreateStatusFn = com_slot(factory_ptr, 5);
            assert_eq!(
                create_status(
                    factory,
                    4,
                    ptr::null(),
                    &IID_IDSTORAGE_STATUS_ARRAY_X,
                    &mut status_ptr
                ),
                S_OK
            );
            let open_file: FactoryOpenFileFn = com_slot(factory_ptr, 4);
            let raw_path = to_utf16_z("D:\\raw.bin");
            assert_eq!(
                open_file(factory, raw_path.as_ptr(), &IID_IDSTORAGE_FILE_X, &mut raw_file_ptr),
                S_OK
            );
            let zlib_path = to_utf16_z("D:\\zlib.bin");
            assert_eq!(
                open_file(
                    factory,
                    zlib_path.as_ptr(),
                    &IID_IDSTORAGE_FILE_X,
                    &mut zlib_file_ptr
                ),
                S_OK
            );
        }

        let queue = queue_ptr.cast::<DStorageQueueXObject>();
        let status = status_ptr.cast::<DStorageStatusArrayXObject>();
        // SAFETY: Creating a manual-reset Win32 event on active `HleHostState`.
        let done_event = unsafe { kernelbase::CreateEventW(ptr::null(), 1, 0, ptr::null()) };
        assert_ne!(done_event, 0, "CreateEventW for DirectStorage bench");

        // SAFETY: Fetching validated COM vtable methods on live `queue` and `status` objects.
        let (enq_req, enq_status, enq_event, submit, get_hr): (
            QueueEnqReqFn,
            QueueEnqStatusFn,
            QueueEnqEvFn,
            QueueSubmitFn,
            StatusGetHrFn,
        ) = unsafe {
            (
                com_slot(queue_ptr, 3),
                com_slot(queue_ptr, 4),
                com_slot(queue_ptr, 12),
                com_slot(queue_ptr, 6),
                com_slot(status_ptr, 4),
            )
        };

        let mut dst = vec![0u8; plain.len()];

        for (enabled, name, compressed, file_ptr, src_len) in [
            (
                run_uncomp,
                "dstorage_uncompressed",
                false,
                raw_file_ptr,
                plain.len() as u32,
            ),
            (
                run_comp,
                "dstorage_compressed",
                true,
                zlib_file_ptr,
                zlib_stream.len() as u32,
            ),
        ] {
            if !enabled {
                continue;
            }
            let options = DStorageRequestOptions::new(false, compressed, DSTORAGE_BCPACK_MODE_NONE);

            let run_one = |dst_buf: &mut [u8]| -> HResult {
                assert_eq!(kernelbase::ResetEvent(done_event), TRUE);
                // Derive `destination` directly from `dst_buf` on each call so provenance stays
                // valid across borrows and `dst_buf` escapes cleanly before `WaitForSingleObject`.
                let req = DStorageRequest {
                    options,
                    destination: dst_buf.as_mut_ptr().cast::<c_void>(),
                    destination_size: dst_buf.len() as u32,
                    file_or_source: file_ptr.cast_const(),
                    file_offset: 0,
                    source_size: src_len,
                    ..DStorageRequest::default()
                };
                // SAFETY: `queue`, `status`, `file_ptr`, `done_event`, and `dst_buf` remain live
                // until `WaitForSingleObject(done_event)` returns `WAIT_OBJECT_0`.
                unsafe {
                    enq_req(queue, &req);
                    enq_status(queue, status, 0);
                    enq_event(queue, done_event);
                    submit(queue);
                    let w = kernelbase::WaitForSingleObject(done_event, 5_000);
                    assert_eq!(w, WAIT_OBJECT_0, "{name}: WaitForSingleObject failed ({w})");
                    let res_hr = get_hr(status, 0);
                    assert_eq!(res_hr, S_OK, "{name}: status HR failed ({res_hr:#x})");
                }
                let _ = black_box(dst_buf[0]);
                S_OK
            };

            dst.fill(0xA5);
            let _ = run_one(&mut dst);
            assert_eq!(dst, plain, "{name}: DirectStorage output mismatch");

            let (warmup, iters) = cfg.resolve_counts(3, 60);
            let stats = measure_samples(warmup, iters, 1.0, || run_one(&mut dst));

            let detail = if compressed {
                format!(
                    "IDStorageQueueX ZLIB read ({} KiB out from {:.1} KiB + NtSync event)",
                    plain.len() / 1024,
                    src_len as f64 / 1024.0
                )
            } else {
                format!(
                    "IDStorageQueueX raw file read ({} KiB + NtSync event)",
                    plain.len() / 1024
                )
            };
            results.push(BenchResult::from_stats(
                SUITE_LINUX_HLE,
                name,
                stats,
                binary_bandwidth(plain.len(), stats.mean_ns),
                TargetSpec::Info,
                detail,
            ));
        }

        assert_eq!(kernelbase::CloseHandle(done_event), TRUE);
        // SAFETY: Releasing COM objects in reverse creation order before dropping `HleHostState`.
        unsafe {
            com_release_raw(zlib_file_ptr);
            com_release_raw(raw_file_ptr);
            com_release_raw(status_ptr);
            com_release_raw(queue_ptr);
            com_release_raw(factory_ptr);
        }
    }

    struct TaskQueueSignal {
        done: Mutex<u64>,
        cv: Condvar,
    }

    unsafe extern "win64" fn xtaskqueue_bench_cb(context: *mut c_void, canceled: u8) {
        if canceled != 0 || context.is_null() {
            return;
        }
        // SAFETY: `context` points to a live `TaskQueueSignal` kept alive for the benchmark.
        let sig = unsafe { &*context.cast::<TaskQueueSignal>() };
        let mut guard = sig.done.lock().expect("lock TaskQueueSignal");
        *guard = guard.wrapping_add(1);
        sig.cv.notify_one();
    }

    fn bench_xtaskqueue(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        if !cfg.matches(SUITE_LINUX_HLE, "xtaskqueue_threadpool_dispatch") {
            return;
        }

        let host = HleHostState::new();
        let _guard = host.activate();

        let mut queue: usize = 0;
        // SAFETY: `queue` is an aligned writable `usize` output slot.
        let hr = unsafe {
            xgameruntime::XTaskQueueCreate(
                XTASK_QUEUE_DISPATCH_THREAD_POOL,
                XTASK_QUEUE_DISPATCH_MANUAL,
                &mut queue,
            )
        };
        assert_eq!(hr, S_OK, "XTaskQueueCreate failed: {hr:#x}");

        let signal = Box::new(TaskQueueSignal {
            done: Mutex::new(0),
            cv: Condvar::new(),
        });
        let sig_ptr = (&*signal as *const TaskQueueSignal) as *mut c_void;

        let mut expected = 0u64;
        let (warmup, iters) = cfg.resolve_counts(5, 150);
        let stats = measure_samples(warmup, iters, 1.0, || {
            expected += 1;
            // SAFETY: `sig_ptr` points to live `signal` and `xtaskqueue_bench_cb` is `extern "win64"`.
            let sub_hr = unsafe {
                xgameruntime::XTaskQueueSubmitCallback(
                    queue,
                    XTASK_QUEUE_PORT_WORK,
                    sig_ptr,
                    Some(xtaskqueue_bench_cb),
                )
            };
            assert_eq!(sub_hr, S_OK, "XTaskQueueSubmitCallback failed");

            let mut guard = signal.done.lock().expect("lock TaskQueueSignal");
            while *guard < expected {
                guard = signal.cv.wait(guard).expect("wait TaskQueueSignal");
            }
            *guard
        });

        // SAFETY: `queue` is live and `callback` is `None`; `wait = 1` drains workers before drop.
        let term_hr =
            unsafe { xgameruntime::XTaskQueueTerminate(queue, 1, ptr::null_mut(), None) };
        assert_eq!(term_hr, S_OK);
        xgameruntime::XTaskQueueCloseHandle(queue);
        drop(signal);

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_LINUX_HLE,
            "xtaskqueue_threadpool_dispatch",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            "XTaskQueueSubmitCallback -> ThreadPool worker dispatch round-trip",
        ));
    }

    #[cfg(target_arch = "x86_64")]
    fn bench_win64_create_thread(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        if !cfg.matches(SUITE_LINUX_HLE, "win64_create_thread_fsgsbase") {
            return;
        }

        let mut builder = SyntheticPeBuilder::new();
        let plan = builder.plan_layout();
        // mov rax, gs:[0x48]; ret
        let code: Vec<u8> = vec![0x65, 0x48, 0x8B, 0x04, 0x25, 0x48, 0x00, 0x00, 0x00, 0xC3];
        builder.set_text(code, 0);
        builder.add_export("GuestTidThread", plan.text_rva);
        let built = builder.build();

        let resolver = LinuxHleResolver::new();
        let module = MappedPeModule::load(
            &built.bytes,
            &resolver,
            MapOptions {
                force_relocate: true,
                ..MapOptions::default()
            },
        )
        .expect("map synthetic Win64 guest thread PE32+");
        let start_addr = module
            .resolve_export("GuestTidThread")
            .expect("GuestTidThread export") as *const c_void;

        let host = HleHostState::new();
        let _guard = host.activate();
        let main_tid = kernelbase::GetCurrentThreadId();
        assert_ne!(main_tid, 0, "main thread ID must be non-zero");

        let (warmup, iters) = cfg.resolve_counts(3, 60);
        let stats = measure_samples(warmup, iters, 1.0, || {
            let mut tid = 0u32;
            let mut exit_code = 0u32;
            // SAFETY: `start_addr` points to our W^X mapped Win64 routine `mov rax, gs:[0x48]; ret`,
            // and `module` remains mapped until after `WaitForSingleObject` completes.
            unsafe {
                let h = threads::CreateThread(
                    ptr::null(),
                    0,
                    start_addr,
                    ptr::null_mut(),
                    0,
                    &mut tid,
                );
                assert_ne!(h, 0, "CreateThread failed");
                assert_eq!(kernelbase::WaitForSingleObject(h, 5_000), WAIT_OBJECT_0);
                assert_eq!(threads::GetExitCodeThread(h, &mut exit_code), TRUE);
                assert!(
                    tid != 0 && tid != main_tid,
                    "guest child TID ({tid}) must be non-zero and distinct from main TID ({main_tid})"
                );
                assert_eq!(
                    exit_code, tid,
                    "guest thread gs:[0x48] ({exit_code}) must match OS TID ({tid})"
                );
                assert_eq!(kernelbase::CloseHandle(h), TRUE);
            }
            exit_code
        });

        drop(module);

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_LINUX_HLE,
            "win64_create_thread_fsgsbase",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!(
                "CreateThread -> gs:[0x48] TID verify -> WaitForSingleObject -> CloseHandle ({:?})",
                active_gs_mechanism()
            ),
        ));
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn bench_win64_create_thread(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        if cfg.matches(SUITE_LINUX_HLE, "win64_create_thread_fsgsbase") {
            results.push(BenchResult::skipped(
                SUITE_LINUX_HLE,
                "win64_create_thread_fsgsbase",
                "requires Linux x86-64 FSGSBASE",
            ));
        }
    }

    pub fn run(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
        bench_bcpack(cfg, results);
        bench_zlib_inflate(cfg, results);
        bench_dstorage(cfg, results);
        bench_xtaskqueue(cfg, results);
        bench_win64_create_thread(cfg, results);
    }
}

pub fn run(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    #[cfg(target_os = "linux")]
    linux_impl::run(cfg, results);

    #[cfg(not(target_os = "linux"))]
    {
        for name in [
            "bcpack_decode_bc1",
            "bcpack_decode_bc7",
            "zlib_inflate",
            "dstorage_uncompressed",
            "dstorage_compressed",
            "xtaskqueue_threadpool_dispatch",
            "win64_create_thread_fsgsbase",
        ] {
            if cfg.matches(SUITE_LINUX_HLE, name) {
                results.push(BenchResult::skipped(
                    SUITE_LINUX_HLE,
                    name,
                    "native Linux HLE suite (#[cfg(target_os = \"linux\")])",
                ));
            }
        }
    }
}

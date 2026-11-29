//! Suite 2: Memory Coherence & OS PAL Benchmarks (`vk-memory` + `vk-os-pal`).
//!
//! Measures:
//! - `vk-memory`: `capture_submission_snapshot` clean (< 25 us) vs dirty 64 KiB (< 250 us) & 1 MiB,
//!   `PieceHashStore` 256 B piece hashing (scalar vs AVX2 `x86_64-v3`) & diff throughput (GiB/s),
//!   `VaRadixTable` lock-free lookup (ns), and `TlsfAllocator` alloc/free (ops/s).
//! - `vk-os-pal`: 64 KiB `memfd_create` alias remap (us, Linux), live `SIGSEGV` write-fault
//!   recovery (us, Linux), `wait_on_address_u64` + `wake_by_address_all` round-trip (us),
//!   `/dev/ntsync` wait/signal (us), and `ScopedGuestGs` `FSGSBASE` switch (ns).

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::Duration;

use vk_memory::{
    AddressSpace, AddressSpaceConfig, FrameHandle, FrameState, MAP_FLAG_IS_MEM_MAPPED,
    PAGE_SIZE, PAGE_SIZE_USIZE, PIECE_SIZE, PIECES_PER_PAGE, PhysFrameId,
    PieceHashStore, SectionView, TitleWritePolicy, TlsfAllocator, VaLeaf, VaRadixTable,
    VirtualPageProtectOps, WritePolicy, hash_page_64k, hash_piece_256_scalar,
};
use vk_os_pal::{
    NtSyncDriver, NtWaitResult, WaitResult, wait_on_address_u64, wake_by_address_all,
};

use crate::stats::{
    BenchConfig, BenchResult, TargetSpec, Throughput, measure_samples, measure_with_setup,
};

const SUITE_MEM: &str = "memory";
const SUITE_PAL: &str = "os-pal";

const GIB_DIVISOR: f64 = 1024.0 * 1024.0 * 1024.0;

#[inline]
fn bytes_to_gib_per_sec(bytes: f64, mean_ns: f64) -> f64 {
    if mean_ns > 0.0 {
        (bytes / GIB_DIVISOR) * 1e9 / mean_ns
    } else {
        0.0
    }
}

fn make_mapped_space(num_frames: usize) -> (AddressSpace, Vec<(FrameHandle, u64, Arc<SectionView>)>) {
    let protect = Arc::new(VirtualPageProtectOps::new());
    let space = AddressSpace::try_new(
        AddressSpaceConfig {
            max_frames: num_frames.max(64),
            piece_hash_lru_cap_bytes: 16 * 1024 * 1024,
            snapshot_ring_bytes: 16 * 1024 * 1024,
            ..Default::default()
        },
        protect.clone(),
    )
    .expect("create AddressSpace");

    // Disable hot promotion (`k_promote > 8`) so dirty snapshot runs deterministically stay on
    // the cold dirty-frame path instead of switching mid-benchmark.
    space.set_write_policy(TitleWritePolicy {
        k_promote: 9,
        ..Default::default()
    });

    let base_va = 0x0000_0010_0000_0000u64;
    let mut mapped = Vec::with_capacity(num_frames);
    for i in 0..num_frames {
        let sec = SectionView::try_new_zeroed().expect("alloc SectionView");
        let handle = space
            .allocate_physical_frame(Some(Arc::clone(&sec)), true, WritePolicy::CpuPreferred)
            .expect("allocate_physical_frame");
        let va = base_va + (i as u64) * PAGE_SIZE;
        protect.register_page(va, 1, false);
        space
            .map_va(va, handle, 1, MAP_FLAG_IS_MEM_MAPPED)
            .expect("map_va");
        mapped.push((handle, va, sec));
    }

    // Drain all initially-dirty frames (arming batches of `MAX_COLD_ARM_FRAMES_PER_SUBMIT = 64`)
    // until the dirty bitset is completely empty so subsequent runs start genuinely clean!
    for _ in 0..((num_frames / 64) + 2) {
        let credit = space.submit_credits().acquire().expect("acquire credit");
        let snap = space
            .capture_submission_snapshot(credit)
            .expect("baseline snapshot");
        drop(snap);
        if space.dirty_bitset().is_empty() {
            break;
        }
    }
    assert!(
        space.dirty_bitset().is_empty(),
        "make_mapped_space must drain all initial dirty frames"
    );

    (space, mapped)
}

fn bench_vk_memory(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    // 1. capture_submission_snapshot — clean fast path (Plan §1.4 target: < 25 us).
    if cfg.matches(SUITE_MEM, "snapshot_clean") {
        let (space, _mapped) = make_mapped_space(256);
        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, 1.0, || {
            let credit = space.submit_credits().acquire().unwrap();
            let snap = space.capture_submission_snapshot(credit).unwrap();
            let seq = snap.submit_space_seq;
            drop(snap);
            seq
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "snapshot_clean",
            stats,
            Throughput::SubmitsPerSec(ops),
            TargetSpec::max_p50_us(25.0),
            "256 mapped frames, 0 dirty",
        ));
    }

    // 2. capture_submission_snapshot — dirty 64 KiB (1 dirty frame, Plan §1.4 target: < 250 us).
    if cfg.matches(SUITE_MEM, "snapshot_dirty_64k") {
        let (space, mapped) = make_mapped_space(256);
        let (handle, _va, ref sec) = mapped[0];
        let mut patch = [0u8; 256];
        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let stats = measure_with_setup(
            warmup,
            iters,
            1.0,
            |iter| {
                patch.fill(((iter ^ (iter >> 8)) & 0xFF) as u8 ^ 0xA5);
                let off = (iter % PIECES_PER_PAGE) * PIECE_SIZE;
                sec.write_bytes(off, &patch).unwrap();
                if let Some(w) = space.watch_entry(handle.id) {
                    w.set_state(FrameState::CpuDirty);
                }
                space.dirty_bitset().set(handle.id);
            },
            |&mut ()| {
                let credit = space.submit_credits().acquire().unwrap();
                let snap = space.capture_submission_snapshot(credit).unwrap();
                let n = snap.delta.spans.len();
                drop(snap);
                n
            },
        );
        let gbps = bytes_to_gib_per_sec(PAGE_SIZE_USIZE as f64, stats.mean_ns);
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "snapshot_dirty_64k",
            stats,
            Throughput::GiBPerSec(gbps),
            TargetSpec::max_p50_us(250.0),
            "1 dirty 64 KiB frame (256 B mutated)",
        ));
    }

    // 3. capture_submission_snapshot — dirty 1 MiB (16 dirty 64 KiB frames).
    if cfg.matches(SUITE_MEM, "snapshot_dirty_1m") {
        const DIRTY_FRAMES: usize = 16;
        let (space, mapped) = make_mapped_space(256);
        let mut patch = [0u8; 256];
        let (warmup, iters) = cfg.resolve_counts(3, 100);
        let stats = measure_with_setup(
            warmup,
            iters,
            1.0,
            |iter| {
                patch.fill((((iter * 13) ^ (iter >> 8)) & 0xFF) as u8 ^ 0x5A);
                for (idx, (handle, _va, sec)) in mapped.iter().take(DIRTY_FRAMES).enumerate() {
                    let off = ((iter + idx) % PIECES_PER_PAGE) * PIECE_SIZE;
                    sec.write_bytes(off, &patch).unwrap();
                    if let Some(w) = space.watch_entry(handle.id) {
                        w.set_state(FrameState::CpuDirty);
                    }
                    space.dirty_bitset().set(handle.id);
                }
            },
            |&mut ()| {
                let credit = space.submit_credits().acquire().unwrap();
                let snap = space.capture_submission_snapshot(credit).unwrap();
                let n = snap.delta.spans.len();
                drop(snap);
                n
            },
        );
        let total_bytes = (DIRTY_FRAMES * PAGE_SIZE_USIZE) as f64;
        let gbps = bytes_to_gib_per_sec(total_bytes, stats.mean_ns);
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "snapshot_dirty_1m",
            stats,
            Throughput::GiBPerSec(gbps),
            TargetSpec::max_p50_us(250.0),
            "16 dirty frames (1 MiB scanned)",
        ));
    }

    // 4. PieceHashStore / 256 B piece hashing: scalar vs AVX2 (x86_64-v3) + piece diff.
    let mut page = Box::new([0u8; PAGE_SIZE_USIZE]);
    for (i, b) in page.iter_mut().enumerate() {
        *b = ((i * 31 + 17) & 0xFF) as u8;
    }

    let mut scalar_gbps_for_ratio = 0.0f64;
    if cfg.matches(SUITE_MEM, "piece_hash_scalar_64k") {
        let mut hashes = [0u64; PIECES_PER_PAGE];
        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, 1.0, || {
            for (i, slot) in hashes.iter_mut().enumerate() {
                let start = i * PIECE_SIZE;
                let piece: &[u8; PIECE_SIZE] = page[start..start + PIECE_SIZE].try_into().unwrap();
                *slot = hash_piece_256_scalar(black_box(piece));
            }
            let _ = black_box(&hashes);
            hashes[0] ^ hashes[255]
        });
        let gbps = bytes_to_gib_per_sec(PAGE_SIZE_USIZE as f64, stats.mean_ns);
        scalar_gbps_for_ratio = gbps;
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "piece_hash_scalar_64k",
            stats,
            Throughput::GiBPerSec(gbps),
            TargetSpec::Info,
            "256 x 256 B portable scalar",
        ));
    }

    if cfg.matches(SUITE_MEM, "piece_hash_avx2_64k") {
        let mut hashes = [0u64; PIECES_PER_PAGE];
        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, 1.0, || {
            hash_page_64k(black_box(&page), &mut hashes);
            let _ = black_box(&hashes);
            hashes[0] ^ hashes[255]
        });
        let gbps = bytes_to_gib_per_sec(PAGE_SIZE_USIZE as f64, stats.mean_ns);
        let avx2_active = {
            #[cfg(target_arch = "x86_64")]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                false
            }
        };
        let note = if scalar_gbps_for_ratio > 0.0 {
            format!(
                "avx2={}, {:.2}x vs scalar",
                avx2_active,
                gbps / scalar_gbps_for_ratio
            )
        } else {
            format!("avx2={avx2_active}")
        };
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "piece_hash_avx2_64k",
            stats,
            Throughput::GiBPerSec(gbps),
            TargetSpec::Info,
            note,
        ));
    }

    if cfg.matches(SUITE_MEM, "piece_diff_store_64k") {
        let mut store = PieceHashStore::with_default_cap();
        let fh = FrameHandle::new(PhysFrameId(1), 1);
        let mut ranges = Vec::with_capacity(32);
        store.diff_frame_and_update(fh, &page, &mut ranges);

        let mut live = page.clone();
        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let mut step = 0usize;
        let stats = measure_samples(warmup, iters, 1.0, || {
            step = step.wrapping_add(1);
            // Mutate 4 distinct 256 B pieces per 64 KiB page.
            for k in 0..4 {
                let off = ((step + k * 64) % PIECES_PER_PAGE) * PIECE_SIZE;
                live[off] = live[off].wrapping_add(1);
            }
            ranges.clear();
            store.diff_frame_and_update(fh, black_box(&live), &mut ranges);
            let _ = black_box(&ranges);
            ranges.len()
        });
        let gbps = bytes_to_gib_per_sec(PAGE_SIZE_USIZE as f64, stats.mean_ns);
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "piece_diff_store_64k",
            stats,
            Throughput::GiBPerSec(gbps),
            TargetSpec::Info,
            "PieceHashStore 64 KiB diff (4/256 dirty pieces)",
        ));
    }

    // 5. VaRadixTable lock-free 3-level lookup latency (ns/lookup).
    if cfg.matches(SUITE_MEM, "va_radix_lookup") {
        const BATCH: usize = 1024;
        let table = VaRadixTable::try_new().expect("create VaRadixTable");
        let mut vas = Vec::with_capacity(BATCH);
        for i in 0..BATCH {
            // Spread across distinct L0 (bits 36..47), L1 (bits 26..36), and L2 (bits 16..26)
            // indices while keeping every VA strictly within 47-bit `MAX_GUEST_VA`.
            let l0 = ((i as u64) & 0x7) + 1;
            let l1 = (((i as u64) >> 3) & 0xF) * 17;
            let l2 = ((i as u64) * 7) & 0x3FF;
            let va = (l0 << 36) | (l1 << 26) | (l2 << 16);
            let leaf_slot = table.get_or_alloc_leaf(va).expect("alloc leaf");
            leaf_slot.store(
                VaLeaf::new(i as u32, 1, MAP_FLAG_IS_MEM_MAPPED).to_raw(),
                Ordering::Release,
            );
            vas.push(va);
        }

        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, BATCH as f64, || {
            let mut acc = 0u64;
            for &va in &vas {
                if let Some(leaf) = table.load(black_box(va)) {
                    acc = acc.wrapping_add(u64::from(leaf.frame_id));
                }
            }
            acc
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "va_radix_lookup",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::max_p50_ns(20.0),
            "3-level lock-free L0->L1->L2 lookup",
        ));
    }

    // 6. TlsfAllocator O(1) alloc/free ops/sec.
    if cfg.matches(SUITE_MEM, "tlsf_alloc_free") {
        const BATCH: usize = 256;
        let mut tlsf = TlsfAllocator::new(64 * 1024 * 1024);
        let sizes: [u64; 8] = [256, 512, 1024, 4096, 8192, 16384, 32768, 65536];
        let mut live = Vec::with_capacity(BATCH);
        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, (BATCH * 2) as f64, || {
            live.clear();
            for i in 0..BATCH {
                let sz = sizes[i & 7];
                let a = tlsf.allocate(sz, 256).expect("tlsf allocate");
                live.push(a);
            }
            // Free in interleaved order to exercise physical coalescing.
            let mut freed = 0usize;
            for idx in (0..BATCH).step_by(2).chain((1..BATCH).step_by(2)) {
                if tlsf.free(live[idx]) {
                    freed += 1;
                }
            }
            freed
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_MEM,
            "tlsf_alloc_free",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::max_p50_ns(100.0),
            "256 B..64 KiB alloc+coalescing free (per op)",
        ));
    }
}

fn bench_vk_os_pal_portable(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    // 1. wait_on_address_u64 + wake_by_address_all cross-thread ping-pong round-trip (us).
    if cfg.matches(SUITE_PAL, "wait_on_address_roundtrip") {
        let ping = Arc::new(AtomicU64::new(0));
        let pong = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let w_ping = Arc::clone(&ping);
        let w_pong = Arc::clone(&pong);
        let w_stop = Arc::clone(&stop);
        let worker = thread::spawn(move || {
            let mut expected = 0u64;
            while !w_stop.load(Ordering::Acquire) {
                let res = wait_on_address_u64(&w_ping, expected, Some(Duration::from_millis(200)));
                if w_stop.load(Ordering::Acquire) {
                    break;
                }
                if matches!(res, WaitResult::Woken | WaitResult::ValueChanged) {
                    let cur = w_ping.load(Ordering::Acquire);
                    if cur != expected {
                        expected = cur;
                        w_pong.store(cur, Ordering::Release);
                        wake_by_address_all(&w_pong);
                    }
                }
            }
        });

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let mut seq = 0u64;
        let stats = measure_samples(warmup, iters, 1.0, || {
            let prev = seq;
            seq += 1;
            ping.store(seq, Ordering::Release);
            wake_by_address_all(&ping);
            while pong.load(Ordering::Acquire) == prev {
                let _ = wait_on_address_u64(&pong, prev, Some(Duration::from_secs(2)));
            }
            pong.load(Ordering::Acquire)
        });

        stop.store(true, Ordering::Release);
        ping.store(u64::MAX, Ordering::Release);
        wake_by_address_all(&ping);
        worker.join().expect("join wait_on_address worker");

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_PAL,
            "wait_on_address_roundtrip",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            "2-thread AtomicU64 wake+wait ping-pong",
        ));
    }

    // 2. /dev/ntsync (or portable fallback) event set + wait_any latency (us).
    if cfg.matches(SUITE_PAL, "ntsync_wait_signal") {
        let driver = NtSyncDriver::open_or_fallback();
        let kind = driver.backend_kind();
        let ev = driver.create_event(false, false).expect("create auto event");

        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, 1.0, || {
            let _ = ev.set_event().expect("set_event");
            let r = driver
                .wait_any(&[&ev], 1, Some(Duration::from_millis(10)))
                .expect("wait_any");
            debug_assert_eq!(r, NtWaitResult::Signaled(0));
            r
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_PAL,
            "ntsync_wait_signal",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!("backend={kind:?}"),
        ));
    }

    // 3. ScopedGuestGs FSGSBASE / arch_prctl switch latency (ns).
    #[cfg(any(all(target_os = "linux", target_arch = "x86_64"), windows))]
    if cfg.matches(SUITE_PAL, "scoped_guest_gs_switch") {
        use vk_os_pal::{GuestTeb, ScopedGuestGs, active_gs_mechanism};

        const BATCH: usize = 256;
        let teb = GuestTeb::new_boxed();
        let mech = active_gs_mechanism();
        let (warmup, iters) = cfg.resolve_counts(10, 500);
        let stats = measure_samples(warmup, iters, BATCH as f64, || {
            let mut acc = 0u64;
            for _ in 0..BATCH {
                let guard = ScopedGuestGs::enter(&teb).expect("ScopedGuestGs::enter");
                acc = acc.wrapping_add(black_box(guard.active_gs()));
                drop(guard);
            }
            acc
        });
        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_PAL,
            "scoped_guest_gs_switch",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!("enter+restore pair, mechanism={mech:?}"),
        ));
    }
}

#[cfg(target_os = "linux")]
fn bench_vk_os_pal_linux(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    use std::ptr;
    use vk_memory::{MAP_FLAG_IS_GUARDED, PageProtectOps};
    use vk_os_pal::{
        HostPageProtectOps, HostVirtualMemory, PAGE_GRANULARITY, PageProt, PalError,
        SigAltStackGuard, SigsegvGuard, VirtualMemoryPal, map_section_shadow_view,
    };

    // 1. 64 KiB memfd_create alias map + unmap(preserve_placeholder=true) round-trip (us).
    if cfg.matches(SUITE_PAL, "memfd_alias_remap_64k") {
        let vmem = HostVirtualMemory::new();
        let ph = vmem
            .reserve_placeholder(None, PAGE_GRANULARITY)
            .expect("reserve 64 KiB placeholder");
        let section = vmem
            .create_section(PAGE_GRANULARITY)
            .expect("create 64 KiB memfd section");

        let (warmup, iters) = cfg.resolve_counts(5, 300);
        let stats = measure_samples(warmup, iters, 1.0, || {
            // SAFETY: `ph.base_va` is a live 64 KiB placeholder exclusively owned by this bench.
            let view = unsafe {
                vmem.map_section_view(&section, 0, ph.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
                    .expect("map_section_view")
            };
            let va = view.base_va;
            // SAFETY: `view` was just mapped at `ph.base_va` and has no live Rust references.
            unsafe {
                vmem.unmap_view(va, PAGE_GRANULARITY, true)
                    .expect("unmap_view preserving placeholder");
            }
            va
        });

        // SAFETY: `ph` is still a valid placeholder after `unmap_view(..., true)`.
        unsafe {
            let _ = vmem.release_placeholder(ph.base_va, PAGE_GRANULARITY);
        }

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_PAL,
            "memfd_alias_remap_64k",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            "64 KiB memfd map_section_view + unmap(preserve)",
        ));
    }

    // 2. Live SIGSEGV guarded write-fault recovery latency (us).
    if cfg.matches(SUITE_PAL, "sigsegv_fault_recovery") {
        let vmem = HostVirtualMemory::new();
        let os_protect = Arc::new(HostPageProtectOps::new());
        let space = Arc::new(
            AddressSpace::try_new(
                AddressSpaceConfig {
                    max_frames: 64,
                    piece_hash_lru_cap_bytes: 1024 * 1024,
                    snapshot_ring_bytes: 1024 * 1024,
                    ..Default::default()
                },
                Arc::clone(&os_protect) as Arc<dyn PageProtectOps>,
            )
            .expect("create AddressSpace for SIGSEGV bench"),
        );
        space.set_write_policy(TitleWritePolicy {
            k_promote: 9,
            ..Default::default()
        });

        // Keep altstack guard alive for the duration of this benchmark if not already installed.
        let _alt_stack = match SigAltStackGuard::install(65_536) {
            Ok(g) => Some(g),
            Err(PalError::AlreadyActive { .. }) => None,
            Err(err) => {
                results.push(BenchResult::skipped(
                    SUITE_PAL,
                    "sigsegv_fault_recovery",
                    format!("sigaltstack unavailable: {err}"),
                ));
                return;
            }
        };

        let guest_hint = 0x0000_002A_0000_0000usize;
        let ph = match vmem.reserve_placeholder(Some(guest_hint), PAGE_GRANULARITY) {
            Ok(p) if (p.base_va as u64) < vk_memory::MAX_GUEST_VA => p,
            Ok(p) => {
                // SAFETY: `p` is our own freshly reserved placeholder.
                unsafe {
                    let _ = vmem.release_placeholder(p.base_va, PAGE_GRANULARITY);
                }
                results.push(BenchResult::skipped(
                    SUITE_PAL,
                    "sigsegv_fault_recovery",
                    "reserved VA exceeded MAX_GUEST_VA",
                ));
                return;
            }
            Err(err) => {
                results.push(BenchResult::skipped(
                    SUITE_PAL,
                    "sigsegv_fault_recovery",
                    format!("reserve_placeholder failed: {err}"),
                ));
                return;
            }
        };

        let section = vmem.create_section(PAGE_GRANULARITY).expect("create section");
        // SAFETY: `ph` is a fresh 64 KiB placeholder owned exclusively by this benchmark.
        let view = unsafe {
            vmem.map_section_view(&section, 0, ph.base_va, PAGE_GRANULARITY, PageProt::ReadWrite)
                .expect("map section view")
        };
        let shadow = map_section_shadow_view(&section, 0, PAGE_GRANULARITY).expect("shadow view");
        let frame = space
            .allocate_physical_frame(Some(Arc::clone(&shadow)), true, WritePolicy::CpuPreferred)
            .expect("allocate frame");
        let va_u64 = view.base_va as u64;
        space
            .map_va(va_u64, frame, 1, MAP_FLAG_IS_MEM_MAPPED | MAP_FLAG_IS_GUARDED)
            .expect("map_va");

        let guard = match SigsegvGuard::install_for_address_space(Arc::clone(&space)) {
            Ok(g) => g,
            Err(err) => {
                let _ = space.unmap_va(va_u64);
                // SAFETY: `view` belongs exclusively to this benchmark.
                unsafe {
                    let _ = vmem.unmap_view(view.base_va, PAGE_GRANULARITY, false);
                }
                results.push(BenchResult::skipped(
                    SUITE_PAL,
                    "sigsegv_fault_recovery",
                    format!("SigsegvGuard unavailable: {err}"),
                ));
                return;
            }
        };

        let (warmup, iters) = cfg.resolve_counts(5, 200);
        let faults_before = space.veh_fault_count();
        let stats = measure_with_setup(
            warmup,
            iters,
            1.0,
            |_| {
                // Re-arm page ReadOnly + MAP_FLAG_IS_GUARDED before each timed write fault.
                if let Some(slot) = space.radix().leaf_slot(va_u64) {
                    let cur = VaLeaf::from_raw(slot.load(Ordering::Acquire));
                    slot.store(cur.with_guarded(true).to_raw(), Ordering::Release);
                }
                os_protect
                    .protect_read_only(va_u64, PAGE_SIZE, false)
                    .expect("protect_read_only");
            },
            |&mut ()| {
                // SAFETY: `view.base_va` is a live guarded `AddressSpace` page; the installed
                // `SigsegvGuard` handles the hardware write fault, restores RW, and resumes.
                unsafe {
                    ptr::write_volatile(view.base_va as *mut u64, 0xCAFE_BABE_1234_5678);
                }
                space.veh_fault_count()
            },
        );
        let handled = space.veh_fault_count() - faults_before;

        drop(guard);
        let _ = space.unmap_va(va_u64);
        // SAFETY: `view` belongs exclusively to this benchmark and has no live references.
        unsafe {
            let _ = vmem.unmap_view(view.base_va, PAGE_GRANULARITY, false);
        }

        let ops = if stats.mean_ns > 0.0 {
            1e9 / stats.mean_ns
        } else {
            0.0
        };
        results.push(BenchResult::from_stats(
            SUITE_PAL,
            "sigsegv_fault_recovery",
            stats,
            Throughput::OpsPerSec(ops),
            TargetSpec::Info,
            format!("{handled} live hardware write faults recovered"),
        ));
    }
}

pub fn run(cfg: &BenchConfig, results: &mut Vec<BenchResult>) {
    bench_vk_memory(cfg, results);
    bench_vk_os_pal_portable(cfg, results);
    #[cfg(target_os = "linux")]
    bench_vk_os_pal_linux(cfg, results);
}

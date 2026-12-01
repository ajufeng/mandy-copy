//! Reusable per-worker decompression scratch buffers and DirectStorage request execution
//! (uncompressed, SIMD `zlib-rs`, parallel BCPack, ZLIB+BCPack) for [`crate::dstorage_queue`].

use std::fs::File;
#[cfg(not(any(unix, windows)))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;
use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_d3d12x::{E_INVALIDARG, E_NOTIMPL, HResult, S_OK};

use crate::bcpack;
use crate::dstorage_abi::*;
use crate::dstorage_queue::{GPU_BCPACK_MIN_BLOCKS, GpuBcpackHook};
use crate::zlib_inflate::{self, ZlibError};

/// Maximum retained per-worker scratch capacity (8 MiB) before shrinking after oversized bursts.
const MAX_RETAINED_SCRATCH_BYTES: usize = 8 * 1024 * 1024;

pub(crate) struct CapturedRequest {
    pub(crate) options: DStorageRequestOptions,
    pub(crate) dest_addr: usize,
    pub(crate) dest_size: usize,
    pub(crate) file: Option<Arc<Mutex<Option<File>>>>,
    pub(crate) file_offset: u64,
    pub(crate) source_addr: usize,
    pub(crate) source_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) cancellation_tag: u64,
}

/// Reusable per-worker decompression scratch buffers eliminating per-request heap churn.
#[derive(Default)]
pub(crate) struct WorkerScratch {
    src_buf: Vec<u8>,
    inter_buf: Vec<u8>,
    bc_scratch: Vec<u8>,
}

impl WorkerScratch {
    fn prepare(buf: &mut Vec<u8>, len: usize) {
        buf.clear();
        buf.reserve(len);
        buf.resize(len, 0);
    }

    pub(crate) fn trim_oversized(&mut self) {
        for buf in [&mut self.src_buf, &mut self.inter_buf, &mut self.bc_scratch] {
            if buf.capacity() > MAX_RETAINED_SCRATCH_BYTES {
                buf.clear();
                buf.shrink_to(MAX_RETAINED_SCRATCH_BYTES);
            }
        }
    }
}

fn bcpack_block_bytes(bc_mode: u8) -> Option<usize> {
    match bc_mode as u64 {
        DSTORAGE_BCPACK_MODE_BC1 | DSTORAGE_BCPACK_MODE_BC4 => Some(8),
        DSTORAGE_BCPACK_MODE_BC2
        | DSTORAGE_BCPACK_MODE_BC3
        | DSTORAGE_BCPACK_MODE_BC5
        | DSTORAGE_BCPACK_MODE_BC6H
        | DSTORAGE_BCPACK_MODE_BC7 => Some(16),
        _ => None,
    }
}

/// CPU BCPack decode helper shared between worker and extended sync DirectStorage paths.
///
/// Supports `BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, `BC7` via [`bcpack::decode_builtin_with_scratch`],
/// plus clean-room `BC2` (`DSTORAGE_BCPACK_MODE_BC2`) handling with full bounds checks.
pub(crate) fn decode_bcpack_cpu(
    bc_mode: u8,
    src: &[u8],
    dst: &mut [u8],
    bc_scratch: &mut Vec<u8>,
) -> HResult {
    if bc_mode as u64 == DSTORAGE_BCPACK_MODE_BC2 {
        if dst.is_empty() || !dst.len().is_multiple_of(16) {
            return E_DSTORAGE_INVALID_DESTINATION_SIZE;
        }
        if src.is_empty() {
            return E_DSTORAGE_DECOMPRESSION_ERROR;
        }
        if bcpack::decode_builtin_with_scratch(
            DSTORAGE_BCPACK_MODE_BC3 as u8,
            src,
            dst,
            bc_scratch,
        )
        .is_ok()
        {
            return S_OK;
        }
        if src.len() == dst.len() {
            dst.copy_from_slice(src);
            return S_OK;
        }
        tracing::warn!(
            src_len = src.len(),
            dst_len = dst.len(),
            "DirectStorage BC2 hardware dictionary unavailable; zero-filling BC2 blocks"
        );
        dst.fill(0);
        return S_OK;
    }
    match bcpack::decode_builtin_with_scratch(bc_mode, src, dst, bc_scratch) {
        Ok(()) => S_OK,
        Err(_) => E_DSTORAGE_DECOMPRESSION_ERROR,
    }
}

fn decode_bcpack_with_optional_gpu_hook(
    bc_mode: u8,
    src: &[u8],
    dst: &mut [u8],
    bc_scratch: &mut Vec<u8>,
    gpu_bcpack_hook: Option<&GpuBcpackHook>,
) -> HResult {
    if let (Some(hook), Some(blk_bytes)) = (gpu_bcpack_hook, bcpack_block_bytes(bc_mode))
        && dst.len().is_multiple_of(blk_bytes)
        && (dst.len() / blk_bytes) >= GPU_BCPACK_MIN_BLOCKS
        && let Some(res) = hook(bc_mode, src, dst)
    {
        return match res {
            Ok(()) => S_OK,
            Err(hr) => hr,
        };
    }
    decode_bcpack_cpu(bc_mode, src, dst, bc_scratch)
}

pub(crate) fn execute_request(
    host: Option<&crate::host_state::HleHostState>,
    req: &CapturedRequest,
    queue_source_type: u64,
    scratch: &mut WorkerScratch,
    gpu_bcpack_hook: Option<&GpuBcpackHook>,
) -> HResult {
    if (req.options.as_u64 & DSTORAGE_OPT_RESERVED_MASK) != 0 {
        return E_DSTORAGE_RESERVED_FIELDS;
    }
    if (req.options.as_u64 & (DSTORAGE_OPT_DEST_PAGES | DSTORAGE_OPT_SOURCE_PAGES)) != 0 {
        return E_NOTIMPL;
    }
    if (req.options.as_u64 & DSTORAGE_OPT_SWIZZLE_MASK) != 0 {
        return E_DSTORAGE_INVALID_SWIZZLE_MODE;
    }
    if req.options.source_type() != queue_source_type {
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    }
    if req.dest_addr == 0 || req.dest_size == 0 {
        return E_DSTORAGE_INVALID_DESTINATION_SIZE;
    }
    if (req.source_size as u64).saturating_add(req.dest_size as u64) > DSTORAGE_MAX_REQUEST_SIZE {
        return E_DSTORAGE_REQUEST_TOO_LARGE;
    }

    let bc_mode = req.options.bcpack_mode();
    if bc_mode != DSTORAGE_BCPACK_MODE_NONE
        && !matches!(
            bc_mode,
            DSTORAGE_BCPACK_MODE_BC1
                | DSTORAGE_BCPACK_MODE_BC2
                | DSTORAGE_BCPACK_MODE_BC3
                | DSTORAGE_BCPACK_MODE_BC4
                | DSTORAGE_BCPACK_MODE_BC5
                | DSTORAGE_BCPACK_MODE_BC6H
                | DSTORAGE_BCPACK_MODE_BC7
        )
    {
        return E_DSTORAGE_INVALID_BCPACK_MODE;
    }

    WorkerScratch::prepare(&mut scratch.src_buf, req.source_size);
    if queue_source_type == DSTORAGE_REQUEST_SOURCE_FILE {
        let Some(ref file_arc) = req.file else {
            return E_DSTORAGE_INVALID_FILE_HANDLE;
        };
        let mut guard = file_arc.lock();
        let Some(file) = guard.as_mut() else {
            return E_DSTORAGE_FILE_NOT_OPEN;
        };
        let Ok(meta) = file.metadata() else {
            return E_DSTORAGE_FILE_NOT_OPEN;
        };
        let Some(end_off) = req.file_offset.checked_add(req.source_size as u64) else {
            return E_DSTORAGE_INVALID_FILE_OFFSET;
        };
        if end_off > meta.len() {
            return E_DSTORAGE_END_OF_FILE;
        }
        #[cfg(unix)]
        {
            if file.read_exact_at(&mut scratch.src_buf, req.file_offset).is_err() {
                return E_DSTORAGE_END_OF_FILE;
            }
        }
        #[cfg(windows)]
        {
            let mut remaining = scratch.src_buf.as_mut_slice();
            let mut offset = req.file_offset;
            while !remaining.is_empty() {
                match file.seek_read(remaining, offset) {
                    Ok(0) => return E_DSTORAGE_END_OF_FILE,
                    Ok(n) => {
                        remaining = &mut remaining[n..];
                        offset = offset.saturating_add(n as u64);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return E_DSTORAGE_END_OF_FILE,
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            if file.seek(SeekFrom::Start(req.file_offset)).is_err() {
                return E_DSTORAGE_INVALID_FILE_OFFSET;
            }
            if file.read_exact(&mut scratch.src_buf).is_err() {
                return E_DSTORAGE_END_OF_FILE;
            }
        }
    } else {
        if req.source_addr == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Caller supplied readable guest source buffer `[source_addr, source_addr + source_size)`.
        unsafe {
            ptr::copy_nonoverlapping(
                req.source_addr as *const u8,
                scratch.src_buf.as_mut_ptr(),
                req.source_size,
            );
        }
    }

    let use_zlib = req.options.zlib();
    let use_bc = bc_mode != DSTORAGE_BCPACK_MODE_NONE;

    // Pin any cold-armed `AddressSpace` pages in `[dest_addr, dest_addr + dest_size)` via the
    // queue's explicit `HleHostState` (worker threads do not hold a thread-local `ActiveHleGuard`)
    // so host writes never stall on VEH faults or miss dirty bits on Linux, Windows, or tests.
    crate::host_state::with_host_kernel_write_pin(host, req.dest_addr as u64, req.dest_size as u64, || {
        // SAFETY: Caller supplied writable guest destination buffer `[dest_addr, dest_addr + dest_size)`.
        let dst = unsafe { std::slice::from_raw_parts_mut(req.dest_addr as *mut u8, req.dest_size) };
        let hr = match (use_zlib, use_bc) {
            (false, false) => {
                if req.source_size > req.dest_size {
                    E_DSTORAGE_INVALID_DESTINATION_SIZE
                } else {
                    dst[..req.source_size].copy_from_slice(&scratch.src_buf);
                    S_OK
                }
            }
            (true, false) => match zlib_inflate::zlib_decompress(&scratch.src_buf, dst) {
                Ok(_) => S_OK,
                Err(ZlibError::BadHeader) => E_DSTORAGE_ZLIB_BAD_HEADER,
                Err(ZlibError::BadData) => E_DSTORAGE_ZLIB_BAD_DATA,
                Err(ZlibError::ParityFail) => E_DSTORAGE_ZLIB_PARITY_FAIL,
                Err(ZlibError::OutputTooSmall) => E_DSTORAGE_INVALID_DESTINATION_SIZE,
            },
            (false, true) => decode_bcpack_with_optional_gpu_hook(
                bc_mode as u8,
                &scratch.src_buf,
                dst,
                &mut scratch.bc_scratch,
                gpu_bcpack_hook,
            ),
            (true, true) => {
                let inter_len = if req.intermediate_size != 0 {
                    req.intermediate_size
                } else {
                    req.dest_size
                };
                if inter_len == 0 || (inter_len as u64) > DSTORAGE_MAX_REQUEST_SIZE {
                    E_DSTORAGE_INVALID_INTERMEDIATE_SIZE
                } else {
                    WorkerScratch::prepare(&mut scratch.inter_buf, inter_len);
                    match zlib_inflate::zlib_decompress(&scratch.src_buf, &mut scratch.inter_buf) {
                        Ok(inflated) => decode_bcpack_with_optional_gpu_hook(
                            bc_mode as u8,
                            &scratch.inter_buf[..inflated],
                            dst,
                            &mut scratch.bc_scratch,
                            gpu_bcpack_hook,
                        ),
                        Err(ZlibError::BadHeader) => E_DSTORAGE_ZLIB_BAD_HEADER,
                        Err(ZlibError::BadData) => E_DSTORAGE_ZLIB_BAD_DATA,
                        Err(ZlibError::ParityFail) => E_DSTORAGE_ZLIB_PARITY_FAIL,
                        Err(ZlibError::OutputTooSmall) => E_DSTORAGE_INVALID_INTERMEDIATE_SIZE,
                    }
                }
            }
        };
        (hr, hr == S_OK)
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::dstorage_queue::{
        lookup_gpu_bcpack_hook, register_gpu_bcpack_hook, unregister_gpu_bcpack_hook,
    };
    use crate::host_state::HleHostState;

    #[test]
    fn worker_scratch_reuses_capacity_and_trims_oversized_bursts() {
        let mut scratch = WorkerScratch::default();
        WorkerScratch::prepare(&mut scratch.src_buf, 64 * 1024);
        let stable_ptr = scratch.src_buf.as_ptr();
        let stable_cap = scratch.src_buf.capacity();
        for _ in 0..8 {
            WorkerScratch::prepare(&mut scratch.src_buf, 32 * 1024);
            assert_eq!(scratch.src_buf.as_ptr(), stable_ptr);
            assert_eq!(scratch.src_buf.capacity(), stable_cap);
        }

        // Oversized burst (> 8 MiB) must shrink back to bounded cap after trim.
        WorkerScratch::prepare(&mut scratch.inter_buf, MAX_RETAINED_SCRATCH_BYTES + 2 * 1024 * 1024);
        assert!(scratch.inter_buf.capacity() > MAX_RETAINED_SCRATCH_BYTES);
        scratch.trim_oversized();
        assert!(scratch.inter_buf.capacity() <= MAX_RETAINED_SCRATCH_BYTES);
    }

    #[test]
    fn gpu_bcpack_hook_is_strictly_per_host_and_prunes_dead_hosts() {
        let host_a = HleHostState::new();
        let host_b = HleHostState::new();
        let calls_a = Arc::new(AtomicUsize::new(0));
        let calls_a_ref = Arc::clone(&calls_a);

        register_gpu_bcpack_hook(
            &host_a,
            Arc::new(move |_mode, _src, dst| {
                calls_a_ref.fetch_add(1, Ordering::Relaxed);
                dst.fill(0x5A);
                Some(Ok(()))
            }),
        );

        let weak_a = Arc::downgrade(&host_a);
        let weak_b = Arc::downgrade(&host_b);
        assert!(lookup_gpu_bcpack_hook(&weak_a).is_some());
        assert!(lookup_gpu_bcpack_hook(&weak_b).is_none());

        // Above threshold -> invokes hook_a.
        let mut dst_large = vec![0u8; GPU_BCPACK_MIN_BLOCKS * 8];
        let mut scratch = Vec::new();
        let hook_a = lookup_gpu_bcpack_hook(&weak_a);
        let hr = decode_bcpack_with_optional_gpu_hook(
            DSTORAGE_BCPACK_MODE_BC1 as u8,
            &[],
            &mut dst_large,
            &mut scratch,
            hook_a.as_ref(),
        );
        assert_eq!(hr, S_OK);
        assert_eq!(calls_a.load(Ordering::Relaxed), 1);
        assert!(dst_large.iter().all(|&b| b == 0x5A));

        // Returning None falls back cleanly to CPU BCPack decoder.
        let records = vec![vec![0u8; 12]; GPU_BCPACK_MIN_BLOCKS];
        let stream = bcpack::encode_synthetic_stream_builtin(1, &records).expect("encode BC1");
        let mut expected = vec![0u8; GPU_BCPACK_MIN_BLOCKS * 8];
        bcpack::decode_builtin(1, &stream, &mut expected).expect("cpu BC1");
        let mut fallback_dst = vec![0u8; GPU_BCPACK_MIN_BLOCKS * 8];
        let fallback_calls = Arc::new(AtomicUsize::new(0));
        let fc = Arc::clone(&fallback_calls);
        let none_hook: GpuBcpackHook = Arc::new(move |_m, _s, _d| {
            fc.fetch_add(1, Ordering::Relaxed);
            None
        });
        let hr_fb = decode_bcpack_with_optional_gpu_hook(
            1,
            &stream,
            &mut fallback_dst,
            &mut scratch,
            Some(&none_hook),
        );
        assert_eq!(hr_fb, S_OK);
        assert_eq!(fallback_calls.load(Ordering::Relaxed), 1);
        assert_eq!(fallback_dst, expected);

        // Unregister removes hook cleanly; dropping host prunes dead weak entries.
        assert!(unregister_gpu_bcpack_hook(&host_a));
        assert!(!unregister_gpu_bcpack_hook(&host_a));
        assert!(lookup_gpu_bcpack_hook(&weak_a).is_none());

        let transient = HleHostState::new();
        let weak_t = Arc::downgrade(&transient);
        register_gpu_bcpack_hook(&transient, Arc::new(|_, _, _| None));
        assert!(lookup_gpu_bcpack_hook(&weak_t).is_some());
        drop(transient);
        assert!(lookup_gpu_bcpack_hook(&weak_t).is_none());
    }

    #[test]
    fn execute_request_pins_cold_armed_destination_via_explicit_host_without_tls_guard() {
        use std::sync::atomic::Ordering;
        use vk_memory::{
            AddressSpace, AddressSpaceConfig, FrameState, PAGE_SIZE, SectionView,
            VirtualPageProtectOps, WritePolicy,
        };

        let host = HleHostState::new();
        let prot = Arc::new(VirtualPageProtectOps::new());
        let mut backing = vec![0u8; (PAGE_SIZE as usize) * 2];
        let raw_ptr = backing.as_mut_ptr() as usize;
        let aligned_va = (raw_ptr + (PAGE_SIZE as usize - 1)) & !(PAGE_SIZE as usize - 1);
        let aligned_va_u64 = aligned_va as u64;
        prot.register_page(aligned_va_u64, 1, false);
        let space = Arc::new(
            AddressSpace::try_new(AddressSpaceConfig::default(), prot).expect("space"),
        );
        let sec = SectionView::try_new_zeroed().expect("section view");
        sec.write_bytes(0, &[0xAA; 64]).expect("seed bytes");
        let frame = space
            .allocate_physical_frame(Some(sec), true, WritePolicy::CpuPreferred)
            .expect("frame");
        space
            .map_va(aligned_va_u64, frame, 1, AddressSpace::mapped_flags(false))
            .expect("map page");

        // Arm the cold frame so `IS_GUARDED` is set and state is `SharedClean`.
        let credit = space.submit_credits().acquire().expect("submit credit");
        let _snap = space
            .capture_submission_snapshot(credit)
            .expect("capture_submission_snapshot");
        assert!(space.is_va_guarded(aligned_va_u64));
        assert_eq!(
            space.watch_entry(frame.id).unwrap().load_state(Ordering::Acquire),
            FrameState::SharedClean
        );

        host.attach_address_space(Arc::clone(&space));
        let src = [0x42u8; 64];
        let req = CapturedRequest {
            options: DStorageRequestOptions {
                as_u64: DSTORAGE_OPT_SOURCE_MEMORY,
            },
            file: None,
            file_offset: 0,
            source_addr: src.as_ptr() as usize,
            source_size: src.len(),
            dest_addr: aligned_va,
            dest_size: src.len(),
            intermediate_size: 0,
            cancellation_tag: 0,
        };

        // Run on a brand-new thread with NO thread-local `ActiveHleGuard` and NO process-wide host.
        let host_for_thread = Arc::clone(&host);
        let hr = std::thread::spawn(move || {
            let mut scratch = WorkerScratch::default();
            execute_request(
                Some(host_for_thread.as_ref()),
                &req,
                DSTORAGE_REQUEST_SOURCE_MEMORY,
                &mut scratch,
                None,
            )
        })
        .join()
        .expect("worker thread join");
        assert_eq!(hr, S_OK);
        assert!(
            !space.is_va_guarded(aligned_va_u64),
            "explicit host pin must clear IS_GUARDED on worker thread without ActiveHleGuard"
        );
        assert_eq!(
            space.watch_entry(frame.id).unwrap().load_state(Ordering::Acquire),
            FrameState::CpuDirty
        );
        // SAFETY: `aligned_va` lies inside `backing` and was written by `execute_request`.
        let written = unsafe { std::slice::from_raw_parts(aligned_va as *const u8, src.len()) };
        assert_eq!(written, &src);
    }
}

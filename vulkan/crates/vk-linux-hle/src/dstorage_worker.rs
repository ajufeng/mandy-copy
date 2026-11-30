//! Reusable per-worker decompression scratch buffers and DirectStorage request execution
//! (uncompressed, SIMD `zlib-rs`, parallel BCPack, ZLIB+BCPack) for [`crate::dstorage_queue`].

use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_d3d12x::{E_INVALIDARG, E_NOTIMPL, HResult, S_OK};

use crate::bcpack;
use crate::dstorage_abi::*;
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

pub(crate) fn execute_request(
    req: &CapturedRequest,
    queue_source_type: u64,
    scratch: &mut WorkerScratch,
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
        #[cfg(not(unix))]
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

    // SAFETY: Caller supplied writable guest destination buffer `[dest_addr, dest_addr + dest_size)`.
    let dst = unsafe { std::slice::from_raw_parts_mut(req.dest_addr as *mut u8, req.dest_size) };
    let use_zlib = req.options.zlib();
    let use_bc = bc_mode != DSTORAGE_BCPACK_MODE_NONE;

    match (use_zlib, use_bc) {
        (false, false) => {
            if req.source_size != req.dest_size {
                return E_DSTORAGE_INVALID_DESTINATION_SIZE;
            }
            dst.copy_from_slice(&scratch.src_buf);
            S_OK
        }
        (true, false) => match zlib_inflate::zlib_decompress(&scratch.src_buf, dst) {
            Ok(_) => S_OK,
            Err(ZlibError::BadHeader) => E_DSTORAGE_ZLIB_BAD_HEADER,
            Err(ZlibError::BadData) => E_DSTORAGE_ZLIB_BAD_DATA,
            Err(ZlibError::ParityFail) => E_DSTORAGE_ZLIB_PARITY_FAIL,
            Err(ZlibError::OutputTooSmall) => E_DSTORAGE_INVALID_DESTINATION_SIZE,
        },
        (false, true) => {
            match bcpack::decode_builtin_with_scratch(
                bc_mode as u8,
                &scratch.src_buf,
                dst,
                &mut scratch.bc_scratch,
            ) {
                Ok(()) => S_OK,
                Err(_) => E_DSTORAGE_DECOMPRESSION_ERROR,
            }
        }
        (true, true) => {
            let inter_len = if req.intermediate_size != 0 {
                req.intermediate_size
            } else {
                req.dest_size
            };
            if inter_len == 0 || (inter_len as u64) > DSTORAGE_MAX_REQUEST_SIZE {
                return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;
            }
            WorkerScratch::prepare(&mut scratch.inter_buf, inter_len);
            let inflated =
                match zlib_inflate::zlib_decompress(&scratch.src_buf, &mut scratch.inter_buf) {
                    Ok(n) => n,
                    Err(ZlibError::BadHeader) => return E_DSTORAGE_ZLIB_BAD_HEADER,
                    Err(ZlibError::BadData) => return E_DSTORAGE_ZLIB_BAD_DATA,
                    Err(ZlibError::ParityFail) => return E_DSTORAGE_ZLIB_PARITY_FAIL,
                    Err(ZlibError::OutputTooSmall) => return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE,
                };
            match bcpack::decode_builtin_with_scratch(
                bc_mode as u8,
                &scratch.inter_buf[..inflated],
                dst,
                &mut scratch.bc_scratch,
            ) {
                Ok(()) => S_OK,
                Err(_) => E_DSTORAGE_DECOMPRESSION_ERROR,
            }
        }
    }
}

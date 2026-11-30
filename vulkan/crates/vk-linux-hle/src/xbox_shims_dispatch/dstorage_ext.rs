//! Extended Xbox DirectStorage request execution supporting:
//! - Physical page-array destinations (`DSTORAGE_OPT_DEST_PAGES`) and sources
//!   (`DSTORAGE_OPT_SOURCE_PAGES`) resolved directly through `XMemPhysicalPool` (`SectionView`)
//! - Console texture-shuffle macro-unshuffle (`DSTORAGE_SWIZZLE_MODE_4K_4K_8K`..`4K_12K_4K_12K`)
//! - Full RFC 1950 ZLIB + BCPack + ZLIB+BCPack decompression pipelines

use std::fs::File;
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::ptr;
use std::sync::Arc;

use parking_lot::Mutex;
use vk_d3d12x::{E_INVALIDARG, HResult, S_OK};
use vk_os_pal::{PAGE_GRANULARITY, SectionBacking, map_section_shadow_view};

use crate::abi::checked_slice;
use crate::bcpack;
use crate::dstorage_abi::*;
use crate::host_state::HleHostState;
use crate::zlib_inflate::{self, ZlibError};

/// Captured extended DirectStorage request including page-array offsets and swizzle mode.
pub(crate) struct ExtendedDStorageRequest {
    pub(crate) options: DStorageRequestOptions,
    pub(crate) dest_addr: usize,
    pub(crate) dest_page_offset: u16,
    pub(crate) dest_size: usize,
    pub(crate) file: Option<Arc<Mutex<Option<File>>>>,
    pub(crate) file_offset: u64,
    pub(crate) source_addr: usize,
    pub(crate) source_size: usize,
    pub(crate) intermediate_size: usize,
}

/// Group byte size for Xbox DirectStorage swizzle modes `1..=4`.
#[inline]
pub(crate) const fn swizzle_group_size(mode: u64) -> Option<usize> {
    match mode {
        DSTORAGE_SWIZZLE_MODE_4K_4K_8K => Some(16_384),
        DSTORAGE_SWIZZLE_MODE_4K_4K_24K
        | DSTORAGE_SWIZZLE_MODE_4K_12K_4K_4K_8K
        | DSTORAGE_SWIZZLE_MODE_4K_12K_4K_12K => Some(32_768),
        _ => None,
    }
}

/// Macro-unshuffles a DirectStorage swizzled texture payload into interleaved output groups.
pub(crate) fn unshuffle_dstorage(mode: u64, input: &[u8], out: &mut [u8]) -> bool {
    const STRIPES: [&[usize]; 5] = [
        &[],
        &[1, 1, 2],
        &[1, 1, 6],
        &[1, 3, 1, 1, 2],
        &[1, 3, 1, 3],
    ];
    let Some(group) = swizzle_group_size(mode) else {
        return false;
    };
    if input.len() != out.len() || !input.len().is_multiple_of(group) {
        return false;
    }
    let groups = input.len() / group;
    let mut source = 0usize;
    let mut offset = 0usize;
    for &pages in STRIPES[mode as usize] {
        let bytes = pages * 4096;
        for i in 0..groups {
            let dst_off = i * group + offset;
            out[dst_off..dst_off + bytes].copy_from_slice(&input[source..source + bytes]);
            source += bytes;
        }
        offset += bytes;
    }
    true
}

/// Transfers `buf` to (`is_write == true`) or from (`is_write == false`) a guest physical
/// page-number array backed by `HleHostState`'s `XMemPhysicalPool`.
///
/// Pre-validates EVERY page ID under `host.xmem_phys` lock and retains `(Arc<SectionBacking>,
/// offset)` handles before mutating any page (zero partial writes on invalid page IDs), then maps,
/// transfers, and drops one 64 KiB `SectionView` at a time so peak VMA usage stays O(1).
fn transfer_physical_pages(
    host: &HleHostState,
    page_array_addr: usize,
    page_offset: u16,
    buf: &mut [u8],
    is_write: bool,
) -> HResult {
    if page_array_addr == 0 {
        return E_INVALIDARG;
    }
    if buf.is_empty() {
        return S_OK;
    }
    let offset0 = usize::from(page_offset);
    let Some(span_end) = buf.len().checked_sub(1).and_then(|v| v.checked_add(offset0)) else {
        return E_DSTORAGE_REQUEST_TOO_LARGE;
    };
    let page_count = 1 + span_end / PAGE_GRANULARITY;
    // SAFETY: Caller supplies a readable guest page-number array (`page_count` x `u64`).
    let Some(page_ids) = (unsafe { checked_slice(page_array_addr as *const u64, page_count) })
    else {
        return E_DSTORAGE_ACCESS_VIOLATION;
    };

    let targets: Vec<(Arc<SectionBacking>, u64)> = {
        let phys = host.xmem_phys.lock();
        let mut out = Vec::with_capacity(page_count);
        for &page_id in page_ids {
            if page_id == 0 {
                return E_INVALIDARG;
            }
            let Some(entry) = phys.get(page_id) else {
                return E_INVALIDARG;
            };
            out.push((Arc::clone(&entry.section), entry.offset));
        }
        out
    };

    let mut cursor = 0usize;
    let mut cur_off = offset0;
    for (section, offset) in targets {
        let Ok(view) = map_section_shadow_view(&section, offset, PAGE_GRANULARITY) else {
            return E_DSTORAGE_ACCESS_VIOLATION;
        };
        let remaining = buf.len() - cursor;
        let chunk = remaining.min(PAGE_GRANULARITY - cur_off);
        let res = if is_write {
            view.write_bytes(cur_off, &buf[cursor..cursor + chunk])
        } else {
            view.read_bytes(cur_off, &mut buf[cursor..cursor + chunk])
        };
        drop(view);
        if res.is_err() {
            return E_DSTORAGE_ACCESS_VIOLATION;
        }
        cursor += chunk;
        cur_off = 0;
    }
    S_OK
}

/// Executes an extended DirectStorage request (`DEST_PAGES`, `SOURCE_PAGES`, and/or swizzle).
pub(crate) fn execute_extended_request(
    host: Option<&Arc<HleHostState>>,
    req: &ExtendedDStorageRequest,
    queue_source_type: u64,
) -> HResult {
    if (req.options.as_u64 & DSTORAGE_OPT_RESERVED_MASK) != 0 {
        return E_DSTORAGE_RESERVED_FIELDS;
    }
    if req.options.source_type() != queue_source_type {
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    }
    let is_mem_source = queue_source_type == DSTORAGE_REQUEST_SOURCE_MEMORY;
    if !is_mem_source && req.options.source_pages() {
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

    let swizzle = req.options.swizzle_mode();
    if swizzle != DSTORAGE_SWIZZLE_MODE_NONE {
        let Some(group) = swizzle_group_size(swizzle) else {
            return E_DSTORAGE_INVALID_SWIZZLE_MODE;
        };
        if !req.dest_size.is_multiple_of(group) {
            return E_DSTORAGE_INVALID_DESTINATION_SIZE;
        }
    }

    // 1. Read source bytes into staging buffer.
    let mut src_buf = vec![0u8; req.source_size];
    if !is_mem_source {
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
            if file.read_exact_at(&mut src_buf, req.file_offset).is_err() {
                return E_DSTORAGE_END_OF_FILE;
            }
        }
        #[cfg(not(unix))]
        {
            if file.seek(SeekFrom::Start(req.file_offset)).is_err() {
                return E_DSTORAGE_INVALID_FILE_OFFSET;
            }
            if file.read_exact(&mut src_buf).is_err() {
                return E_DSTORAGE_END_OF_FILE;
            }
        }
    } else if req.options.source_pages() {
        let Some(host) = host else {
            return E_INVALIDARG;
        };
        let src_page_offset = (req.file_offset & 0xFFFF) as u16;
        let hr = transfer_physical_pages(host, req.source_addr, src_page_offset, &mut src_buf, false);
        if hr != S_OK {
            return hr;
        }
    } else {
        if req.source_addr == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: Caller supplies readable guest memory `[source_addr, source_addr + source_size)`.
        unsafe {
            ptr::copy_nonoverlapping(
                req.source_addr as *const u8,
                src_buf.as_mut_ptr(),
                req.source_size,
            );
        }
    }

    // 2. Decompress (ZLIB / BCPack / ZLIB+BCPack) into `payload`.
    let use_zlib = req.options.zlib();
    let use_bc = bc_mode != DSTORAGE_BCPACK_MODE_NONE;
    let mut payload = match (use_zlib, use_bc) {
        (false, false) => {
            if req.source_size > req.dest_size {
                return E_DSTORAGE_INVALID_DESTINATION_SIZE;
            }
            if req.source_size < req.dest_size {
                src_buf.resize(req.dest_size, 0);
            }
            src_buf
        }
        (true, false) => {
            let mut out = vec![0u8; req.dest_size];
            match zlib_inflate::zlib_decompress(&src_buf, &mut out) {
                Ok(n) if n == req.dest_size => out,
                Ok(_) => return E_DSTORAGE_DECOMPRESSION_ERROR,
                Err(ZlibError::BadHeader) => return E_DSTORAGE_ZLIB_BAD_HEADER,
                Err(ZlibError::BadData) => return E_DSTORAGE_ZLIB_BAD_DATA,
                Err(ZlibError::ParityFail) => return E_DSTORAGE_ZLIB_PARITY_FAIL,
                Err(ZlibError::OutputTooSmall) => return E_DSTORAGE_INVALID_DESTINATION_SIZE,
            }
        }
        (false, true) => {
            let mut out = vec![0u8; req.dest_size];
            let mut scratch = Vec::new();
            if bcpack::decode_builtin_with_scratch(bc_mode as u8, &src_buf, &mut out, &mut scratch)
                .is_err()
            {
                return E_DSTORAGE_DECOMPRESSION_ERROR;
            }
            out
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
            let mut inter = vec![0u8; inter_len];
            let inflated = match zlib_inflate::zlib_decompress(&src_buf, &mut inter) {
                Ok(n) => n,
                Err(ZlibError::BadHeader) => return E_DSTORAGE_ZLIB_BAD_HEADER,
                Err(ZlibError::BadData) => return E_DSTORAGE_ZLIB_BAD_DATA,
                Err(ZlibError::ParityFail) => return E_DSTORAGE_ZLIB_PARITY_FAIL,
                Err(ZlibError::OutputTooSmall) => return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE,
            };
            let mut out = vec![0u8; req.dest_size];
            let mut scratch = Vec::new();
            if bcpack::decode_builtin_with_scratch(
                bc_mode as u8,
                &inter[..inflated],
                &mut out,
                &mut scratch,
            )
            .is_err()
            {
                return E_DSTORAGE_DECOMPRESSION_ERROR;
            }
            out
        }
    };

    // 3. Apply DirectStorage swizzle macro-unshuffle when requested.
    if swizzle != DSTORAGE_SWIZZLE_MODE_NONE {
        let mut unshuffled = vec![0u8; payload.len()];
        if !unshuffle_dstorage(swizzle, &payload, &mut unshuffled) {
            return E_DSTORAGE_INVALID_DESTINATION_SIZE;
        }
        payload = unshuffled;
    }

    // 4. Publish payload into physical page array or contiguous guest buffer.
    if req.options.dest_pages() {
        let Some(host) = host else {
            return E_INVALIDARG;
        };
        transfer_physical_pages(host, req.dest_addr, req.dest_page_offset, &mut payload, true)
    } else {
        // SAFETY: Caller supplies writable guest memory `[dest_addr, dest_addr + dest_size)`.
        unsafe {
            ptr::copy_nonoverlapping(payload.as_ptr(), req.dest_addr as *mut u8, payload.len());
        }
        S_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_page_array_rejected_even_when_buffer_empty() {
        let host = HleHostState::new();
        let mut empty = [];
        assert_eq!(
            transfer_physical_pages(&host, 0, 0, &mut empty, true),
            E_INVALIDARG
        );
        assert_eq!(
            transfer_physical_pages(&host, 0, 0, &mut empty, false),
            E_INVALIDARG
        );
    }
}

//! Always-readable 64 KiB physical frame backing view (`SectionView`).
//!
//! Holding `Arc<SectionView>` across `capture_submission_snapshot` guarantees concurrent
//! `xmem` VA unmaps can never invalidate the snapshot read. Both `OwnedAtomic` and
//! `External` access backing bytes exclusively via relaxed atomic operations (`AtomicU64`
//! / `AtomicU8`) so concurrent guest mutations and snapshot reads are free of Rust
//! non-atomic data-race UB.

use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::error::MemoryError;
use crate::host_alloc::HostBox;
use crate::lock::debug_held_l6_lock_count;
use crate::va_map::PAGE_SIZE_USIZE;

const WORDS_PER_PAGE: usize = PAGE_SIZE_USIZE / 8;

enum SectionBacking {
    /// Lock-free atomic 64 KiB page backing (`8192 * AtomicU64`), permitting concurrent
    /// title-thread mutations and snapshot reads with zero Rust data-race UB.
    OwnedAtomic(HostBox<[AtomicU64; WORDS_PER_PAGE]>),
    /// External OS-mapped section view kept alive by an optional drop guard.
    External {
        ptr: NonNull<u8>,
        byte_len: usize,
        _keepalive: Option<Box<dyn Send + Sync>>,
    },
}

// SAFETY: `OwnedAtomic` uses atomic operations; `External` refers to an OS section mapping
// whose lifetime is pinned by `_keepalive` across threads and accessed exclusively via
// atomic loads/stores.
unsafe impl Send for SectionBacking {}
// SAFETY: Both variants use atomic loads/stores exclusively with no unsynchronized
// non-atomic `&mut` aliasing.
unsafe impl Sync for SectionBacking {}

/// Always-readable internal backing view for a 64 KiB physical frame (`Arc<SectionView>`).
pub struct SectionView {
    backing: SectionBacking,
}

impl SectionView {
    /// Allocates a zero-initialized 64 KiB atomic-backed section view on the private host heap.
    pub fn try_new_zeroed() -> Result<Arc<Self>, MemoryError> {
        debug_assert_eq!(
            debug_held_l6_lock_count(),
            0,
            "SectionView::try_new_zeroed must never be called while holding Level 6 protect stripes"
        );
        let words = HostBox::<[AtomicU64; WORDS_PER_PAGE]>::try_new_zeroed()?;
        Ok(Arc::new(Self {
            backing: SectionBacking::OwnedAtomic(words),
        }))
    }

    /// Wraps an external OS-mapped section view (e.g., Win32 internal `MapViewOfFile`
    /// scratch view or Linux linear `memfd` shadow mapping).
    ///
    /// # Safety
    /// - `ptr` must remain valid, readable, and writable for `byte_len >= PAGE_SIZE_USIZE`
    ///   bytes until `keepalive` is dropped.
    /// - No Rust `&mut [u8]` reference may alias `[ptr, ptr + byte_len)` while this
    ///   `SectionView` is alive; external/guest writes are synchronized via the OS mapping
    ///   protocol and atomic accesses.
    pub unsafe fn from_external(
        ptr: NonNull<u8>,
        byte_len: usize,
        keepalive: Option<Box<dyn Send + Sync>>,
    ) -> Result<Arc<Self>, MemoryError> {
        debug_assert_eq!(
            debug_held_l6_lock_count(),
            0,
            "SectionView::from_external must never be called while holding Level 6 protect stripes"
        );
        if byte_len < PAGE_SIZE_USIZE {
            return Err(MemoryError::RangeOutOfBounds {
                offset: 0,
                len: PAGE_SIZE_USIZE,
                limit: byte_len,
            });
        }
        Ok(Arc::new(Self {
            backing: SectionBacking::External {
                ptr,
                byte_len,
                _keepalive: keepalive,
            },
        }))
    }

    /// Returns the raw base host address for diagnostics / `FrameMeta::host_primary_va`.
    #[inline]
    pub fn host_va(&self) -> usize {
        match &self.backing {
            SectionBacking::OwnedAtomic(words) => words.as_ptr() as usize,
            SectionBacking::External { ptr, .. } => ptr.as_ptr() as usize,
        }
    }

    /// Copies the current 64 KiB page image into `out` using relaxed atomic loads.
    pub fn read_page_snapshot(&self, out: &mut [u8; PAGE_SIZE_USIZE]) {
        if self.read_page_snapshot_or_zero(out) {
            out.fill(0);
        }
    }

    /// Scans the 64 KiB page via relaxed atomic loads in a single pass.
    ///
    /// - Returns `true` if **every byte in the page is zero**, leaving `out` untouched (avoiding
    ///   needless cache-line dirtying during initial zero-page scans).
    /// - Returns `false` if at least one non-zero byte was observed, having written the complete
    ///   64 KiB page snapshot into `out`.
    pub fn read_page_snapshot_or_zero(&self, out: &mut [u8; PAGE_SIZE_USIZE]) -> bool {
        debug_assert_eq!(
            debug_held_l6_lock_count(),
            0,
            "SectionView::read_page_snapshot_or_zero must never dereference section memory under Level 6 stripes"
        );
        match &self.backing {
            SectionBacking::OwnedAtomic(words) => {
                let mut found_nonzero = false;
                for (i, w) in words.iter().enumerate() {
                    let word = w.load(Ordering::Relaxed);
                    if !found_nonzero {
                        if word == 0 {
                            continue;
                        }
                        out[..i * 8].fill(0);
                        found_nonzero = true;
                    }
                    let off = i * 8;
                    out[off..off + 8].copy_from_slice(&word.to_le_bytes());
                }
                !found_nonzero
            }
            SectionBacking::External { ptr, byte_len, .. } => {
                debug_assert!(*byte_len >= PAGE_SIZE_USIZE);
                // SAFETY: `from_external` guarantees `[ptr, ptr + PAGE_SIZE_USIZE)` is live.
                unsafe { atomic_read_external_or_zero(ptr.as_ptr(), out) }
            }
        }
    }

    /// Writes `data` at `offset` inside the 64 KiB frame using relaxed atomic stores.
    pub fn write_bytes(&self, offset: usize, data: &[u8]) -> Result<(), MemoryError> {
        debug_assert_eq!(
            debug_held_l6_lock_count(),
            0,
            "SectionView::write_bytes must never dereference section memory under Level 6 stripes"
        );
        let end = offset
            .checked_add(data.len())
            .ok_or(MemoryError::RangeOutOfBounds {
                offset,
                len: data.len(),
                limit: PAGE_SIZE_USIZE,
            })?;
        if end > PAGE_SIZE_USIZE {
            return Err(MemoryError::RangeOutOfBounds {
                offset,
                len: data.len(),
                limit: PAGE_SIZE_USIZE,
            });
        }
        if data.is_empty() {
            return Ok(());
        }

        match &self.backing {
            SectionBacking::OwnedAtomic(words) => {
                let mut pos = offset;
                let mut src_pos = 0;
                while pos < end {
                    let word_idx = pos / 8;
                    let byte_in_word = pos % 8;
                    let take = (8 - byte_in_word).min(end - pos);
                    if take == 8 {
                        let val = u64::from_le_bytes(
                            data[src_pos..src_pos + 8]
                                .try_into()
                                .expect("8-byte aligned word"),
                        );
                        words[word_idx].store(val, Ordering::Relaxed);
                    } else {
                        let mut old = words[word_idx].load(Ordering::Relaxed);
                        loop {
                            let mut bytes = old.to_le_bytes();
                            bytes[byte_in_word..byte_in_word + take]
                                .copy_from_slice(&data[src_pos..src_pos + take]);
                            let next = u64::from_le_bytes(bytes);
                            match words[word_idx].compare_exchange_weak(
                                old,
                                next,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            ) {
                                Ok(_) => break,
                                Err(actual) => old = actual,
                            }
                        }
                    }
                    pos += take;
                    src_pos += take;
                }
            }
            SectionBacking::External { ptr, .. } => {
                // SAFETY: `offset + data.len() <= PAGE_SIZE_USIZE <= byte_len` verified above.
                unsafe {
                    atomic_write_external(ptr.as_ptr(), offset, data);
                }
            }
        }
        Ok(())
    }

    /// Reads `dst.len()` bytes starting at `offset` from the 64 KiB frame via relaxed atomic loads.
    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> Result<(), MemoryError> {
        debug_assert_eq!(
            debug_held_l6_lock_count(),
            0,
            "SectionView::read_bytes must never dereference section memory under Level 6 stripes"
        );
        let end = offset
            .checked_add(dst.len())
            .ok_or(MemoryError::RangeOutOfBounds {
                offset,
                len: dst.len(),
                limit: PAGE_SIZE_USIZE,
            })?;
        if end > PAGE_SIZE_USIZE {
            return Err(MemoryError::RangeOutOfBounds {
                offset,
                len: dst.len(),
                limit: PAGE_SIZE_USIZE,
            });
        }
        match &self.backing {
            SectionBacking::OwnedAtomic(words) => {
                let mut pos = offset;
                let mut dst_pos = 0;
                while pos < end {
                    let word_idx = pos / 8;
                    let byte_in_word = pos % 8;
                    let take = (8 - byte_in_word).min(end - pos);
                    let bytes = words[word_idx].load(Ordering::Relaxed).to_le_bytes();
                    dst[dst_pos..dst_pos + take]
                        .copy_from_slice(&bytes[byte_in_word..byte_in_word + take]);
                    pos += take;
                    dst_pos += take;
                }
            }
            SectionBacking::External { ptr, .. } => {
                // SAFETY: `offset + dst.len() <= PAGE_SIZE_USIZE <= byte_len` verified above.
                unsafe {
                    atomic_read_external(ptr.as_ptr(), offset, dst);
                }
            }
        }
        Ok(())
    }
}

/// Single-pass 64 KiB atomic read returning `true` if all 64 KiB are zero (without writing `out`),
/// or `false` after populating `out` with the exact page snapshot.
///
/// # Safety
/// `[base, base + PAGE_SIZE_USIZE)` must be valid readable memory.
unsafe fn atomic_read_external_or_zero(base: *const u8, out: &mut [u8; PAGE_SIZE_USIZE]) -> bool {
    let mut found_nonzero = false;
    if (base as usize).is_multiple_of(8) {
        let mut pos = 0usize;
        while pos < PAGE_SIZE_USIZE {
            // SAFETY: `base` is 8-byte aligned and `pos + 8 <= PAGE_SIZE_USIZE`.
            let word = unsafe { (*(base.add(pos) as *const AtomicU64)).load(Ordering::Relaxed) };
            if !found_nonzero {
                if word == 0 {
                    pos += 8;
                    continue;
                }
                out[..pos].fill(0);
                found_nonzero = true;
            }
            out[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
            pos += 8;
        }
        return !found_nonzero;
    }
    // Unaligned fallback: populate `out` and check all bytes.
    // SAFETY: Caller guarantees `[base, base + PAGE_SIZE_USIZE)` is valid readable memory.
    unsafe {
        atomic_read_external(base, 0, out);
    }
    crate::simd_hash::is_all_zero_64k(out)
}

/// Reads `dst.len()` bytes starting at `base + offset` using aligned `AtomicU64` loads
/// where 8-byte aligned and `AtomicU8` loads on unaligned edges.
///
/// # Safety
/// `[base + offset, base + offset + dst.len())` must be valid readable memory.
unsafe fn atomic_read_external(base: *const u8, offset: usize, dst: &mut [u8]) {
    let mut pos = 0usize;
    let total = dst.len();
    // SAFETY: Caller guarantees `[base + offset, base + offset + total)` is valid.
    let start_ptr = unsafe { base.add(offset) };

    while pos < total {
        // SAFETY: `pos < total`.
        let cur = unsafe { start_ptr.add(pos) };
        if (cur as usize).is_multiple_of(8) && total - pos >= 8 {
            // SAFETY: `cur` is 8-byte aligned and at least 8 bytes remain in bounds.
            let word = unsafe { (*(cur as *const AtomicU64)).load(Ordering::Relaxed) };
            dst[pos..pos + 8].copy_from_slice(&word.to_le_bytes());
            pos += 8;
        } else {
            // SAFETY: `cur` is 1-byte aligned and in bounds.
            dst[pos] = unsafe { (*(cur as *const AtomicU8)).load(Ordering::Relaxed) };
            pos += 1;
        }
    }
}

/// Writes `src.len()` bytes starting at `base + offset` using aligned `AtomicU64` stores
/// where 8-byte aligned and `AtomicU8` stores on unaligned edges.
///
/// # Safety
/// `[base + offset, base + offset + src.len())` must be valid writable memory.
unsafe fn atomic_write_external(base: *mut u8, offset: usize, src: &[u8]) {
    let mut pos = 0usize;
    let total = src.len();
    // SAFETY: Caller guarantees `[base + offset, base + offset + total)` is valid.
    let start_ptr = unsafe { base.add(offset) };

    while pos < total {
        // SAFETY: `pos < total`.
        let cur = unsafe { start_ptr.add(pos) };
        if (cur as usize).is_multiple_of(8) && total - pos >= 8 {
            let word = u64::from_le_bytes(src[pos..pos + 8].try_into().expect("8-byte slice"));
            // SAFETY: `cur` is 8-byte aligned and at least 8 bytes remain in bounds.
            unsafe {
                (*(cur as *const AtomicU64)).store(word, Ordering::Relaxed);
            }
            pos += 8;
        } else {
            // SAFETY: `cur` is 1-byte aligned and in bounds.
            unsafe {
                (*(cur as *const AtomicU8)).store(src[pos], Ordering::Relaxed);
            }
            pos += 1;
        }
    }
}

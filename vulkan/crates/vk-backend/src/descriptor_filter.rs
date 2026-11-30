//! Dual-home filtered descriptor-heap aliasing (`vk-backend::descriptor_filter`).
//!
//! Guest RDNA2 shaders read descriptors via 32-bit offsets (`< 4 GiB`) relative to `heap_base`.
//! Writing runtime bindless `dword 6` tags directly into guest `XMem` descriptor memory would
//! corrupt title CPU readbacks or race with title updates. Instead, each registered shader-visible
//! descriptor heap gets a dedicated `< 4 GiB` filtered-alias VA range in the sparse arena
//! followed by a 64 MiB unbound sparse guard tail ([`DESCRIPTOR_FILTER_GUARD_TAIL_BYTES`]).
//!
//! Raw descriptor writes are scanned in 32-byte slots against a host-RAM shadow; valid non-zombie
//! GFX10 `T#` descriptors (`WORD3[31:28] in 8..=15`) have their bindless slot tag stamped into
//! `dword 6` ONLY in the filtered alias shadow, emitting minimal coalesced per-page patches for
//! `MemoryBackingStrategy::plan_descriptor_patch`.

use rustc_hash::FxHashMap;
use vk_memory::PAGE_SIZE;

/// Size of a single GFX10 descriptor slot (`8 * u32 = 32 B`).
pub const DESCRIPTOR_SLOT_BYTES: usize = 32;

/// Unbound sparse guard tail appended after every filtered descriptor-heap alias (64 MiB).
///
/// With `residencyNonResidentStrict`, any out-of-bounds shader descriptor fetch landing inside
/// the guard tail deterministically reads `0` instead of faulting or aliasing another heap.
pub const DESCRIPTOR_FILTER_GUARD_TAIL_BYTES: u64 = 64 * 1024 * 1024;

/// Start of the `< 4 GiB` filtered descriptor-heap VA window (`2 GiB`).
pub const FILTERED_HEAP_WINDOW_START: u64 = 0x8000_0000;

/// Exclusive end of the `< 4 GiB` filtered descriptor-heap VA window (`3.875 GiB`).
pub const FILTERED_HEAP_WINDOW_END: u64 = 0xF800_0000;

/// Runtime `dword 6` tag nibble identifying a populated bindless `T#` slot index (`0xA`).
pub const TSHARP_INDEX_TAG_NIBBLE: u32 = 0xA;

/// Registered dual-home descriptor heap mapping from guest raw VA to `< 4 GiB` filtered alias VA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FilteredHeapSpan {
    /// Original guest descriptor-heap VA in `XMem` / heap memory.
    pub raw_guest_va: u64,
    /// Filtered-alias VA strictly `< 4 GiB`, 64 KiB aligned.
    pub filtered_va: u64,
    /// Mapped byte length of the descriptor heap (rounded up to 64 KiB pages for backing).
    pub byte_len: u64,
    /// Unbound sparse guard tail reserved immediately after `filtered_va + aligned_len`.
    pub guard_tail_bytes: u64,
}

impl FilteredHeapSpan {
    /// Returns the 64 KiB-aligned backing size of this filtered alias.
    #[inline]
    pub const fn aligned_len(&self) -> u64 {
        align_up_page(self.byte_len)
    }

    /// Returns the exclusive end of the mapped alias (start of the 64 MiB unbound guard tail).
    #[inline]
    pub const fn mapped_end_va(&self) -> u64 {
        self.filtered_va.saturating_add(self.aligned_len())
    }

    /// Returns the exclusive end of the entire reservation including the 64 MiB guard tail.
    #[inline]
    pub const fn guarded_end_va(&self) -> u64 {
        self.mapped_end_va().saturating_add(self.guard_tail_bytes)
    }

    /// Returns `true` if `raw_va` lies inside `[raw_guest_va, raw_guest_va + byte_len)`.
    #[inline]
    pub const fn contains_raw_va(&self, raw_va: u64) -> bool {
        raw_va >= self.raw_guest_va
            && raw_va < self.raw_guest_va.saturating_add(self.byte_len)
    }
}

/// One coalesced page-local byte patch targeting the `< 4 GiB` filtered descriptor-heap alias.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilteredDescriptorPatch {
    /// Base filtered VA of the owning descriptor heap (`< 4 GiB`).
    pub heap_filtered_va: u64,
    /// 64 KiB-aligned filtered-alias page VA containing this patch.
    pub page_va: u64,
    /// Byte offset inside `page_va` (`0..65536`).
    pub page_offset: u32,
    /// Filtered bytes ready for `MemoryBackingStrategy::plan_descriptor_patch`.
    pub bytes: Vec<u8>,
}

/// Telemetry counters for [`DescriptorFilterEngine`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorFilterStats {
    pub heaps_registered: u64,
    pub slots_scanned: u64,
    pub tsharps_tagged: u64,
    pub patches_emitted: u64,
    pub bytes_patched: u64,
}

struct RegisteredFilteredHeap {
    span: FilteredHeapSpan,
    /// Last synced raw guest descriptor bytes (never mutated with runtime `dword 6` tags).
    raw_shadow: Vec<u8>,
    /// Last emitted filtered alias bytes (with runtime `dword 6` tags stamped on `T#` slots).
    filtered_shadow: Vec<u8>,
}

/// Manages `< 4 GiB` dual-home filtered descriptor-heap aliases and emits minimal dirty patches.
pub struct DescriptorFilterEngine {
    next_filtered_va: u64,
    window_end: u64,
    guard_tail_bytes: u64,
    heaps: FxHashMap<u64, RegisteredFilteredHeap>,
    stats: DescriptorFilterStats,
}

impl Default for DescriptorFilterEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DescriptorFilterEngine {
    /// Creates a new filter engine allocating aliases in `[2 GiB, 3.875 GiB)` with 64 MiB guard tails.
    pub fn new() -> Self {
        Self::with_window(
            FILTERED_HEAP_WINDOW_START,
            FILTERED_HEAP_WINDOW_END,
            DESCRIPTOR_FILTER_GUARD_TAIL_BYTES,
        )
    }

    /// Creates a filter engine with an explicit `< 4 GiB` window and guard-tail size.
    pub fn with_window(window_start: u64, window_end: u64, guard_tail_bytes: u64) -> Self {
        let aligned_start = align_up_page(window_start);
        let aligned_end = (window_end & !(PAGE_SIZE - 1)).min(1u64 << 32);
        let aligned_guard = align_up_page(guard_tail_bytes);
        Self {
            next_filtered_va: aligned_start,
            window_end: aligned_end,
            guard_tail_bytes: aligned_guard,
            heaps: FxHashMap::default(),
            stats: DescriptorFilterStats::default(),
        }
    }

    /// Returns cumulative filter telemetry.
    #[inline]
    pub fn stats(&self) -> DescriptorFilterStats {
        self.stats
    }

    /// Returns the number of currently registered dual-home descriptor heaps.
    #[inline]
    pub fn heap_count(&self) -> usize {
        self.heaps.len()
    }

    /// Registers a shader-visible descriptor heap `[raw_guest_va, raw_guest_va + byte_len)` and
    /// allocates its `< 4 GiB` filtered alias + 64 MiB unbound sparse guard tail.
    ///
    /// Idempotent when `raw_guest_va` is already registered with at least `byte_len` bytes;
    /// returns `None` if an existing heap at `raw_guest_va` has smaller capacity (caller must
    /// unregister first so old pinned sparse pages are never leaked/orphaned).
    pub fn register_heap(&mut self, raw_guest_va: u64, byte_len: u64) -> Option<FilteredHeapSpan> {
        if raw_guest_va == 0 || byte_len == 0 {
            return None;
        }
        if let Some(existing) = self.heaps.get(&raw_guest_va) {
            return (existing.span.byte_len >= byte_len).then_some(existing.span);
        }
        let aligned_len = align_up_page(byte_len);
        let total_reserve = aligned_len.checked_add(self.guard_tail_bytes)?;
        let filtered_va = align_up_page(self.next_filtered_va);
        let end_va = filtered_va.checked_add(total_reserve)?;
        if end_va > self.window_end {
            return None;
        }
        self.next_filtered_va = end_va;
        let span = FilteredHeapSpan {
            raw_guest_va,
            filtered_va,
            byte_len,
            guard_tail_bytes: self.guard_tail_bytes,
        };
        let shadow_len = usize::try_from(aligned_len).ok()?;
        self.heaps.insert(
            raw_guest_va,
            RegisteredFilteredHeap {
                span,
                raw_shadow: vec![0u8; shadow_len],
                filtered_shadow: vec![0u8; shadow_len],
            },
        );
        self.stats.heaps_registered += 1;
        Some(span)
    }

    /// Unregisters the filtered heap rooted at `raw_guest_va`, returning its span if present.
    pub fn unregister_heap(&mut self, raw_guest_va: u64) -> Option<FilteredHeapSpan> {
        self.heaps.remove(&raw_guest_va).map(|h| h.span)
    }

    /// Returns the registered span whose raw range contains `raw_va`, if any.
    pub fn find_span_for_raw_va(&self, raw_va: u64) -> Option<FilteredHeapSpan> {
        self.heaps
            .values()
            .find(|h| h.span.contains_raw_va(raw_va))
            .map(|h| h.span)
    }

    /// Translates a guest descriptor VA inside a registered heap to its `< 4 GiB` filtered-alias VA.
    pub fn filtered_va_for_raw(&self, raw_va: u64) -> Option<u64> {
        let span = self.find_span_for_raw_va(raw_va)?;
        Some(span.filtered_va + (raw_va - span.raw_guest_va))
    }

    /// Reads back the current filtered shadow bytes for a registered heap (diagnostic/test helper).
    pub fn filtered_shadow_bytes(&self, raw_guest_va: u64) -> Option<&[u8]> {
        self.heaps
            .get(&raw_guest_va)
            .map(|h| h.filtered_shadow.as_slice())
    }

    /// Collects `(raw_slot_va, raw_words)` for every candidate non-zombie GFX10 `T#` slot
    /// across all registered heaps overlapping `[raw_va, raw_va + raw_bytes.len())`, without
    /// mutating engine state. Allows callers to resolve `T#`s outside internal bridge locks.
    pub fn collect_candidate_tsharps(&self, raw_va: u64, raw_bytes: &[u8]) -> Vec<(u64, [u32; 8])> {
        if raw_bytes.is_empty() || self.heaps.is_empty() {
            return Vec::new();
        }
        let slice_end = raw_va.saturating_add(raw_bytes.len() as u64);
        let mut out = Vec::new();
        for heap in self.heaps.values() {
            let heap_start = heap.span.raw_guest_va;
            let heap_end = heap_start.saturating_add(heap.span.byte_len);
            let ov_start = raw_va.max(heap_start);
            let ov_end = slice_end.min(heap_end);
            if ov_start >= ov_end {
                continue;
            }
            let rel_start = (ov_start - heap_start) as usize;
            let rel_end = (ov_end - heap_start) as usize;
            let slot_start = (rel_start / DESCRIPTOR_SLOT_BYTES) * DESCRIPTOR_SLOT_BYTES;
            let slot_end = rel_end
                .div_ceil(DESCRIPTOR_SLOT_BYTES)
                .saturating_mul(DESCRIPTOR_SLOT_BYTES)
                .min(heap.span.byte_len as usize)
                .min(heap.raw_shadow.len());
            let mut off = slot_start;
            while off + DESCRIPTOR_SLOT_BYTES <= slot_end {
                let mut slot_bytes = [0u8; DESCRIPTOR_SLOT_BYTES];
                slot_bytes.copy_from_slice(&heap.raw_shadow[off..off + DESCRIPTOR_SLOT_BYTES]);
                let s_ov_start = off.max(rel_start);
                let s_ov_end = (off + DESCRIPTOR_SLOT_BYTES).min(rel_end);
                if s_ov_start < s_ov_end {
                    let src_off = (heap_start + s_ov_start as u64 - raw_va) as usize;
                    let len = s_ov_end - s_ov_start;
                    slot_bytes[s_ov_start - off..s_ov_end - off]
                        .copy_from_slice(&raw_bytes[src_off..src_off + len]);
                }
                let mut words = [0u32; 8];
                for (i, chunk) in slot_bytes.as_chunks::<4>().0.iter().enumerate() {
                    words[i] = u32::from_le_bytes(*chunk);
                }
                if is_candidate_gfx10_tsharp(&words) {
                    out.push((heap_start + off as u64, words));
                }
                off += DESCRIPTOR_SLOT_BYTES;
            }
        }
        out
    }

    /// Scans updated raw descriptor bytes `[raw_va, raw_va + raw_bytes.len())` against every
    /// overlapping registered heap (including sub-page-aligned and multi-heap 64 KiB pages),
    /// invokes `resolve_tsharp(raw_slot_va, raw_words)` for every valid non-zombie GFX10 `T#`
    /// slot, stamps `dword 6` ONLY into the filtered shadow, and returns minimal page-local patches.
    pub fn sync_raw_slice(
        &mut self,
        raw_va: u64,
        raw_bytes: &[u8],
        mut resolve_tsharp: impl FnMut(u64, [u32; 8]) -> Option<u32>,
    ) -> Vec<FilteredDescriptorPatch> {
        if raw_bytes.is_empty() || self.heaps.is_empty() {
            return Vec::new();
        }
        let slice_end = raw_va.saturating_add(raw_bytes.len() as u64);
        let matching_bases: Vec<u64> = self
            .heaps
            .values()
            .filter_map(|h| {
                let h_start = h.span.raw_guest_va;
                let h_end = h_start.saturating_add(h.span.byte_len);
                (raw_va < h_end && slice_end > h_start).then_some(h_start)
            })
            .collect();
        if matching_bases.is_empty() {
            return Vec::new();
        }

        let mut all_patches = Vec::new();
        for heap_base in matching_bases {
            let Some(heap) = self.heaps.get_mut(&heap_base) else {
                continue;
            };
            let h_start = heap.span.raw_guest_va;
            let h_end = h_start.saturating_add(heap.span.byte_len);
            let ov_start = raw_va.max(h_start);
            let ov_end = slice_end.min(h_end);
            if ov_start >= ov_end {
                continue;
            }
            let rel_start = (ov_start - h_start) as usize;
            let copy_len = (ov_end - ov_start) as usize;
            let src_start = (ov_start - raw_va) as usize;

            // Update raw shadow verbatim (guest raw memory is never mutated by runtime tags).
            heap.raw_shadow[rel_start..rel_start + copy_len]
                .copy_from_slice(&raw_bytes[src_start..src_start + copy_len]);

            let slot_start = (rel_start / DESCRIPTOR_SLOT_BYTES) * DESCRIPTOR_SLOT_BYTES;
            let slot_end = (rel_start + copy_len)
                .div_ceil(DESCRIPTOR_SLOT_BYTES)
                .saturating_mul(DESCRIPTOR_SLOT_BYTES)
                .min(heap.span.byte_len as usize)
                .min(heap.filtered_shadow.len());

            let mut dirty_pages: Vec<usize> = Vec::new();
            let mut candidate = vec![0u8; slot_end - slot_start];

            let mut off = slot_start;
            while off + DESCRIPTOR_SLOT_BYTES <= slot_end {
                self.stats.slots_scanned += 1;
                let raw_slot = &heap.raw_shadow[off..off + DESCRIPTOR_SLOT_BYTES];
                let mut words = [0u32; 8];
                for (i, chunk) in raw_slot.as_chunks::<4>().0.iter().enumerate() {
                    words[i] = u32::from_le_bytes(*chunk);
                }

                let mut filtered_words = words;
                if is_candidate_gfx10_tsharp(&words) {
                    let raw_slot_va = heap.span.raw_guest_va + off as u64;
                    if let Some(tag_word) = resolve_tsharp(raw_slot_va, words)
                        && (tag_word >> 28) == TSHARP_INDEX_TAG_NIBBLE
                    {
                        filtered_words[6] = tag_word;
                        self.stats.tsharps_tagged += 1;
                    }
                }

                let local = off - slot_start;
                for (i, w) in filtered_words.iter().enumerate() {
                    candidate[local + i * 4..local + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }

                if candidate[local..local + DESCRIPTOR_SLOT_BYTES]
                    != heap.filtered_shadow[off..off + DESCRIPTOR_SLOT_BYTES]
                {
                    let page_idx = off / (PAGE_SIZE as usize);
                    if dirty_pages.last().copied() != Some(page_idx) {
                        dirty_pages.push(page_idx);
                    }
                }
                off += DESCRIPTOR_SLOT_BYTES;
            }

            if dirty_pages.is_empty() {
                continue;
            }

            // Emit minimal coalesced patches strictly within 64 KiB page boundaries.
            let page_sz = PAGE_SIZE as usize;
            for page_idx in dirty_pages {
                let p_start = (page_idx * page_sz).max(slot_start);
                let p_end = ((page_idx + 1) * page_sz).min(slot_end);
                let mut cursor = p_start;
                while cursor < p_end {
                    let c_local = cursor - slot_start;
                    if candidate[c_local] == heap.filtered_shadow[cursor] {
                        cursor += 1;
                        continue;
                    }
                    let run_start = cursor;
                    while cursor < p_end
                        && candidate[cursor - slot_start] != heap.filtered_shadow[cursor]
                    {
                        cursor += 1;
                    }
                    let run_bytes = candidate[run_start - slot_start..cursor - slot_start].to_vec();
                    heap.filtered_shadow[run_start..cursor].copy_from_slice(&run_bytes);
                    self.stats.patches_emitted += 1;
                    self.stats.bytes_patched += run_bytes.len() as u64;
                    all_patches.push(FilteredDescriptorPatch {
                        heap_filtered_va: heap.span.filtered_va,
                        page_va: heap.span.filtered_va + (page_idx as u64) * PAGE_SIZE,
                        page_offset: (run_start - page_idx * page_sz) as u32,
                        bytes: run_bytes,
                    });
                }
            }
        }
        all_patches
    }
}

/// Returns `true` if `words` looks like a valid non-zombie GFX10 `T#` image descriptor
/// (`WORD3[31:28] in 8..=15` and not the zero-offset CPU-window zombie pattern).
#[inline]
pub const fn is_candidate_gfx10_tsharp(words: &[u32; 8]) -> bool {
    let img_type = words[3] >> 28;
    let is_zombie = words[0] == 0 && (words[1] & 0xFF) == 0x10;
    img_type >= 8 && !is_zombie
}

#[inline]
const fn align_up_page(len: u64) -> u64 {
    let mask = PAGE_SIZE - 1;
    len.saturating_add(mask) & !mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filtered_heap_allocates_below_4gib_with_64mib_guard_tail() {
        let mut eng = DescriptorFilterEngine::new();
        let h0 = eng.register_heap(0x0000_0001_2000_0000, 4096).unwrap();
        assert_eq!(h0.filtered_va, FILTERED_HEAP_WINDOW_START);
        assert_eq!(h0.aligned_len(), PAGE_SIZE);
        assert_eq!(h0.guard_tail_bytes, DESCRIPTOR_FILTER_GUARD_TAIL_BYTES);
        assert!(h0.guarded_end_va() < (1u64 << 32));

        let h1 = eng.register_heap(0x0000_0001_3000_0000, PAGE_SIZE * 2).unwrap();
        assert_eq!(h1.filtered_va, h0.guarded_end_va());
        assert_eq!(
            h1.filtered_va - h0.mapped_end_va(),
            DESCRIPTOR_FILTER_GUARD_TAIL_BYTES
        );
        assert_eq!(
            eng.filtered_va_for_raw(0x0000_0001_2000_0000 + 64),
            Some(h0.filtered_va + 64)
        );
    }

    #[test]
    fn tsharp_stamps_dword6_only_in_filtered_shadow_and_skips_zombies() {
        let mut eng = DescriptorFilterEngine::new();
        let raw_base = 0x0000_0002_0000_0000u64;
        let span = eng.register_heap(raw_base, PAGE_SIZE).unwrap();

        // Slot 0: valid 2D T# (`WORD3[31:28] == 9`), Slot 1: zombie T#, Slot 2: V# (`WORD3[31:28] == 0`).
        let mut raw = vec![0u8; DESCRIPTOR_SLOT_BYTES * 3];
        let mut w0 = [0u32; 8];
        w0[0] = 0x0010_0000;
        w0[1] = 0x0000_0001;
        w0[3] = 9u32 << 28;
        let mut w1 = [0u32; 8];
        w1[0] = 0;
        w1[1] = 0x10;
        w1[3] = 9u32 << 28;
        let mut w2 = [0u32; 8];
        w2[0] = 0xDEAD_BEEF;
        w2[3] = 0;

        for (slot_idx, words) in [w0, w1, w2].iter().enumerate() {
            for (i, w) in words.iter().enumerate() {
                let off = slot_idx * DESCRIPTOR_SLOT_BYTES + i * 4;
                raw[off..off + 4].copy_from_slice(&w.to_le_bytes());
            }
        }

        let mut seen_slots = Vec::new();
        let patches = eng.sync_raw_slice(raw_base, &raw, |slot_va, _words| {
            seen_slots.push(slot_va);
            Some((TSHARP_INDEX_TAG_NIBBLE << 28) | 42)
        });
        assert_eq!(seen_slots, vec![raw_base]);
        assert!(!patches.is_empty());
        assert_eq!(patches[0].page_va, span.filtered_va);

        let shadow = eng.filtered_shadow_bytes(raw_base).unwrap();
        let d6 = u32::from_le_bytes(shadow[24..28].try_into().unwrap());
        assert_eq!(d6, (TSHARP_INDEX_TAG_NIBBLE << 28) | 42);
        // Guest raw bytes remain untouched.
        let raw_d6 = u32::from_le_bytes(raw[24..28].try_into().unwrap());
        assert_eq!(raw_d6, 0);

        // Re-syncing identical raw bytes produces zero patches.
        let patches2 = eng.sync_raw_slice(raw_base, &raw, |_, _| {
            Some((TSHARP_INDEX_TAG_NIBBLE << 28) | 42)
        });
        assert!(patches2.is_empty());
    }

    #[test]
    fn sub_page_multi_heap_delta_and_reregister_guard() {
        let mut eng = DescriptorFilterEngine::new();
        let page_va = 0x0000_000E_0100_0000u64;
        let h1_va = page_va + 0x1000;
        let h2_va = page_va + 0x8000;
        let s1 = eng.register_heap(h1_va, 0x1000).expect("h1");
        let s2 = eng.register_heap(h2_va, 0x1000).expect("h2");
        // Larger re-registration at existing VA is rejected to prevent leaking pinned pages.
        assert!(eng.register_heap(h1_va, 0x4000).is_none());
        assert_eq!(eng.register_heap(h1_va, 0x1000), Some(s1));

        let mut page = vec![0u8; PAGE_SIZE as usize];
        let mut t = [0u32; 8];
        t[0] = 0x0010_0000;
        t[1] = 0x0000_0010;
        t[3] = 9 << 28;
        for (i, w) in t.iter().enumerate() {
            page[0x1000 + i * 4..0x1000 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            page[0x8000 + i * 4..0x8000 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let cands = eng.collect_candidate_tsharps(page_va, &page);
        assert_eq!(cands.len(), 2);
        let patches = eng.sync_raw_slice(page_va, &page, |slot_va, _| {
            Some((TSHARP_INDEX_TAG_NIBBLE << 28) | if slot_va == h1_va { 7 } else { 9 })
        });
        assert!(patches.iter().any(|p| p.heap_filtered_va == s1.filtered_va));
        assert!(patches.iter().any(|p| p.heap_filtered_va == s2.filtered_va));
    }
}

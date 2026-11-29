//! Deterministic O(1) Two-Level Segregated Fit (`TlsfAllocator`) suballocator and
//! `VK_EXT_memory_budget` headroom tracker (`MemoryBudgetTracker`).

/// Minimum allocation and split granularity (256 bytes, matching Vulkan uniform/storage/BDA alignment).
pub const TLSF_MIN_BLOCK_SIZE: u64 = 256;
const MIN_BLOCK_SHIFT: u32 = 8; // log2(256)
const SL_SHIFT: u32 = 4; // 16 second-level subdivisions per first-level class
const SL_COUNT: usize = 1 << SL_SHIFT;
const FL_COUNT: usize = 32; // covers 256 B up to 2^(8+32) = 1 TiB
const NONE: u32 = u32::MAX;

/// Opaque handle returned by [`TlsfAllocator::allocate`] and passed to [`TlsfAllocator::free`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TlsfAllocation {
    /// Byte offset inside the managed pool.
    pub offset: u64,
    /// Allocated byte size (always a multiple of [`TLSF_MIN_BLOCK_SIZE`]).
    pub size: u64,
    node_idx: u32,
    generation: u32,
}

#[derive(Clone, Copy, Debug)]
struct BlockNode {
    offset: u64,
    size: u64,
    is_free: bool,
    alive: bool,
    generation: u32,
    prev_phys: u32,
    next_phys: u32,
    prev_free: u32,
    next_free: u32,
}

/// Deterministic O(1) Two-Level Segregated Fit (TLSF) suballocator with immediate
/// physical neighbor coalescing and zero raw pointers.
pub struct TlsfAllocator {
    total_size: u64,
    used_bytes: u64,
    fl_bitmap: u32,
    sl_bitmap: [u16; FL_COUNT],
    heads: [[u32; SL_COUNT]; FL_COUNT],
    nodes: Vec<BlockNode>,
    free_node_indices: Vec<u32>,
}

impl TlsfAllocator {
    /// Creates a new TLSF suballocator managing `[0, total_size)` (rounded down to
    /// [`TLSF_MIN_BLOCK_SIZE`]).
    pub fn new(total_size: u64) -> Self {
        let aligned_total = total_size & !(TLSF_MIN_BLOCK_SIZE - 1);
        let mut alloc = Self {
            total_size: aligned_total,
            used_bytes: 0,
            fl_bitmap: 0,
            sl_bitmap: [0u16; FL_COUNT],
            heads: [[NONE; SL_COUNT]; FL_COUNT],
            nodes: Vec::with_capacity(64),
            free_node_indices: Vec::new(),
        };

        if aligned_total >= TLSF_MIN_BLOCK_SIZE {
            let root = alloc.alloc_node(0, aligned_total, true);
            alloc.insert_free(root);
        }
        alloc
    }

    /// Total pool capacity in bytes.
    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.total_size
    }

    /// Currently allocated bytes.
    #[inline]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Currently free bytes.
    #[inline]
    pub fn free_bytes(&self) -> u64 {
        self.total_size - self.used_bytes
    }

    /// Allocates a block of at least `size` bytes aligned to `align` (must be power of two).
    /// Returns `None` if no free block can satisfy the request.
    pub fn allocate(&mut self, size: u64, align: u64) -> Option<TlsfAllocation> {
        if size == 0 || !align.is_power_of_two() {
            return None;
        }
        let req_align = align.max(TLSF_MIN_BLOCK_SIZE);
        let req_size = align_up(size.max(TLSF_MIN_BLOCK_SIZE), TLSF_MIN_BLOCK_SIZE)?;
        let search_size = if req_align > TLSF_MIN_BLOCK_SIZE {
            req_size.checked_add(req_align - TLSF_MIN_BLOCK_SIZE)?
        } else {
            req_size
        };

        let block_idx = self.find_suitable_block(search_size).or_else(|| {
            if req_align > TLSF_MIN_BLOCK_SIZE {
                self.find_exact_aligned_block(req_size, req_align, search_size)
            } else {
                None
            }
        })?;
        self.remove_free(block_idx);

        // If the block's start is not aligned to `req_align`, split off a free prefix block.
        let orig_offset = self.nodes[block_idx as usize].offset;
        let aligned_offset = align_up(orig_offset, req_align)?;
        let active_idx = if aligned_offset > orig_offset {
            let prefix_len = aligned_offset - orig_offset;
            let suffix_idx = self.split_block(block_idx, prefix_len);
            // Prefix (`block_idx`) remains free; re-insert it into TLSF free lists.
            self.nodes[block_idx as usize].is_free = true;
            self.insert_free(block_idx);
            suffix_idx
        } else {
            block_idx
        };

        // Split off any trailing remainder >= TLSF_MIN_BLOCK_SIZE.
        let active_size = self.nodes[active_idx as usize].size;
        if let Some(split_threshold) = req_size.checked_add(TLSF_MIN_BLOCK_SIZE)
            && active_size >= split_threshold
        {
            let tail_idx = self.split_block(active_idx, req_size);
            self.nodes[tail_idx as usize].is_free = true;
            self.insert_free(tail_idx);
        }

        let node = &mut self.nodes[active_idx as usize];
        node.is_free = false;
        let alloc = TlsfAllocation {
            offset: node.offset,
            size: node.size,
            node_idx: active_idx,
            generation: node.generation,
        };
        self.used_bytes += alloc.size;
        Some(alloc)
    }

    /// Frees a previously allocated block and immediately coalesces adjacent free neighbors.
    /// Returns `false` if `alloc` is invalid or already freed.
    pub fn free(&mut self, alloc: TlsfAllocation) -> bool {
        let idx = alloc.node_idx as usize;
        let Some(node) = self.nodes.get(idx) else {
            return false;
        };
        if !node.alive || node.is_free || node.generation != alloc.generation {
            return false;
        }

        self.used_bytes -= node.size;
        let mut merged_idx = alloc.node_idx;
        self.nodes[merged_idx as usize].is_free = true;
        self.nodes[merged_idx as usize].generation =
            self.nodes[merged_idx as usize].generation.wrapping_add(1);

        // Coalesce with physical left neighbor if free.
        let prev = self.nodes[merged_idx as usize].prev_phys;
        if prev != NONE && self.nodes[prev as usize].is_free {
            self.remove_free(prev);
            let next = self.nodes[merged_idx as usize].next_phys;
            let added_size = self.nodes[merged_idx as usize].size;
            self.nodes[prev as usize].size += added_size;
            self.nodes[prev as usize].next_phys = next;
            if next != NONE {
                self.nodes[next as usize].prev_phys = prev;
            }
            self.release_node(merged_idx);
            merged_idx = prev;
        }

        // Coalesce with physical right neighbor if free.
        let next = self.nodes[merged_idx as usize].next_phys;
        if next != NONE && self.nodes[next as usize].is_free {
            self.remove_free(next);
            let next_next = self.nodes[next as usize].next_phys;
            let added_size = self.nodes[next as usize].size;
            self.nodes[merged_idx as usize].size += added_size;
            self.nodes[merged_idx as usize].next_phys = next_next;
            if next_next != NONE {
                self.nodes[next_next as usize].prev_phys = merged_idx;
            }
            self.release_node(next);
        }

        self.insert_free(merged_idx);
        true
    }

    /// Maps `size` to `(fl, sl)` bin for insertion.
    #[inline]
    fn mapping_insert(size: u64) -> (usize, usize) {
        let fl_raw = (63 - size.leading_zeros()).saturating_sub(MIN_BLOCK_SHIFT);
        let fl = (fl_raw as usize).min(FL_COUNT - 1);
        let sl = if fl == 0 {
            0
        } else {
            let shift = (fl as u32 + MIN_BLOCK_SHIFT).saturating_sub(SL_SHIFT);
            (((size >> shift) as usize) ^ SL_COUNT).min(SL_COUNT - 1)
        };
        (fl, sl)
    }

    /// Maps requested `size` to `(fl, sl)` bin guaranteed to contain only blocks `>= size`
    /// by rounding up to the next second-level boundary.
    #[inline]
    fn mapping_search(size: u64) -> (usize, usize) {
        let fl_raw = (63 - size.leading_zeros()).saturating_sub(MIN_BLOCK_SHIFT);
        if fl_raw == 0 {
            return (0, 0);
        }
        let round_shift = (fl_raw + MIN_BLOCK_SHIFT).saturating_sub(SL_SHIFT);
        let round = (1u64 << round_shift) - 1;
        let rounded = size.saturating_add(round);
        Self::mapping_insert(rounded)
    }

    fn find_suitable_block(&self, size: u64) -> Option<u32> {
        let (mut fl, mut sl) = Self::mapping_search(size);
        if fl >= FL_COUNT {
            return None;
        }
        let sl_map = self.sl_bitmap[fl] & (!0u16 << sl);
        if sl_map != 0 {
            sl = sl_map.trailing_zeros() as usize;
        } else {
            let fl_map = if fl + 1 < FL_COUNT {
                self.fl_bitmap & (!0u32 << (fl + 1))
            } else {
                0
            };
            if fl_map == 0 {
                // Scan the original unrounded bin in case an exact-fit block sits there
                // (also covers >1 TiB sizes sharing the top overflow bin `(FL_COUNT - 1, SL_COUNT - 1)`).
                let (efl, esl) = Self::mapping_insert(size);
                return self.scan_bin_for_size(efl, esl, size);
            }
            fl = fl_map.trailing_zeros() as usize;
            sl = self.sl_bitmap[fl].trailing_zeros() as usize;
        }
        // In the top overflow bin (pools > 1 TiB), walk the list for `node.size >= size`.
        if fl == FL_COUNT - 1 && sl == SL_COUNT - 1 {
            return self.scan_bin_for_size(fl, sl, size);
        }
        let head = self.heads[fl][sl];
        if head != NONE && self.nodes[head as usize].size >= size {
            Some(head)
        } else {
            None
        }
    }

    fn scan_bin_for_size(&self, fl: usize, sl: usize, size: u64) -> Option<u32> {
        let mut cur = self.heads[fl][sl];
        while cur != NONE {
            if self.nodes[cur as usize].size >= size {
                return Some(cur);
            }
            cur = self.nodes[cur as usize].next_free;
        }
        None
    }

    /// Fallback for aligned requests when no block of padded `search_size` exists:
    /// scans non-empty bins covering `[req_size, search_size)` for a block whose already-aligned
    /// region satisfies `align_up(offset, req_align) + req_size <= offset + size`.
    fn find_exact_aligned_block(&self, req_size: u64, req_align: u64, search_size: u64) -> Option<u32> {
        let (min_fl, min_sl) = Self::mapping_insert(req_size);
        let (max_fl, max_sl) = Self::mapping_search(search_size);
        let top_fl = max_fl.min(FL_COUNT - 1);

        for fl in min_fl..=top_fl {
            if (self.fl_bitmap & (1u32 << fl)) == 0 {
                continue;
            }
            let start_sl = if fl == min_fl { min_sl } else { 0 };
            let end_sl = if fl == top_fl {
                max_sl.min(SL_COUNT - 1)
            } else {
                SL_COUNT - 1
            };
            let mut sl_bits = self.sl_bitmap[fl] & (!0u16 << start_sl);
            while sl_bits != 0 {
                let sl = sl_bits.trailing_zeros() as usize;
                sl_bits &= sl_bits - 1;
                if sl > end_sl {
                    break;
                }
                let mut cur = self.heads[fl][sl];
                while cur != NONE {
                    let node = self.nodes[cur as usize];
                    if node.size >= req_size
                        && let Some(aligned) = align_up(node.offset, req_align)
                        && let Some(end) = aligned.checked_add(req_size)
                        && end <= node.offset + node.size
                    {
                        return Some(cur);
                    }
                    cur = node.next_free;
                }
            }
        }
        None
    }

    fn insert_free(&mut self, idx: u32) {
        let size = self.nodes[idx as usize].size;
        let (fl, sl) = Self::mapping_insert(size);
        let old_head = self.heads[fl][sl];

        self.nodes[idx as usize].prev_free = NONE;
        self.nodes[idx as usize].next_free = old_head;
        if old_head != NONE {
            self.nodes[old_head as usize].prev_free = idx;
        }
        self.heads[fl][sl] = idx;
        self.sl_bitmap[fl] |= 1u16 << sl;
        self.fl_bitmap |= 1u32 << fl;
    }

    fn remove_free(&mut self, idx: u32) {
        let size = self.nodes[idx as usize].size;
        let (fl, sl) = Self::mapping_insert(size);
        let prev = self.nodes[idx as usize].prev_free;
        let next = self.nodes[idx as usize].next_free;

        if next != NONE {
            self.nodes[next as usize].prev_free = prev;
        }
        if prev != NONE {
            self.nodes[prev as usize].next_free = next;
        } else {
            self.heads[fl][sl] = next;
            if next == NONE {
                self.sl_bitmap[fl] &= !(1u16 << sl);
                if self.sl_bitmap[fl] == 0 {
                    self.fl_bitmap &= !(1u32 << fl);
                }
            }
        }
        self.nodes[idx as usize].prev_free = NONE;
        self.nodes[idx as usize].next_free = NONE;
    }

    /// Splits `idx` at `first_len`, returning the newly created physical right-hand block index.
    fn split_block(&mut self, idx: u32, first_len: u64) -> u32 {
        let old_offset = self.nodes[idx as usize].offset;
        let old_size = self.nodes[idx as usize].size;
        let old_next = self.nodes[idx as usize].next_phys;
        debug_assert!(first_len > 0 && first_len < old_size);

        let right_idx = self.alloc_node(old_offset + first_len, old_size - first_len, false);
        self.nodes[idx as usize].size = first_len;
        self.nodes[idx as usize].next_phys = right_idx;
        self.nodes[right_idx as usize].prev_phys = idx;
        self.nodes[right_idx as usize].next_phys = old_next;
        if old_next != NONE {
            self.nodes[old_next as usize].prev_phys = right_idx;
        }
        right_idx
    }

    fn alloc_node(&mut self, offset: u64, size: u64, is_free: bool) -> u32 {
        if let Some(idx) = self.free_node_indices.pop() {
            let next_gen = self.nodes[idx as usize].generation.wrapping_add(1).max(1);
            self.nodes[idx as usize] = BlockNode {
                offset,
                size,
                is_free,
                alive: true,
                generation: next_gen,
                prev_phys: NONE,
                next_phys: NONE,
                prev_free: NONE,
                next_free: NONE,
            };
            idx
        } else {
            let idx = self.nodes.len() as u32;
            self.nodes.push(BlockNode {
                offset,
                size,
                is_free,
                alive: true,
                generation: 1,
                prev_phys: NONE,
                next_phys: NONE,
                prev_free: NONE,
                next_free: NONE,
            });
            idx
        }
    }

    fn release_node(&mut self, idx: u32) {
        self.nodes[idx as usize].alive = false;
        self.nodes[idx as usize].is_free = false;
        self.nodes[idx as usize].generation = self.nodes[idx as usize].generation.wrapping_add(1);
        self.free_node_indices.push(idx);
    }
}

#[inline]
fn align_up(value: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

// ============================================================================
// VK_EXT_memory_budget Headroom Accounting (§3.3, §3.5)
// ============================================================================

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Enforces `VK_EXT_memory_budget` VRAM headroom (`>= 15%`, min `512 MiB` or `1.5 GiB`
/// on `>= 12 GiB` cards; static `75%` `heap_size` cap when `VK_EXT_memory_budget` is absent).
#[derive(Clone, Debug)]
pub struct MemoryBudgetTracker {
    heap_size: u64,
    budget_bytes: u64,
    driver_usage_bytes: u64,
    sparse_allocated_bytes: u64,
    has_memory_budget_ext: bool,
}

impl MemoryBudgetTracker {
    /// Creates a new tracker for a VRAM heap of size `heap_size`.
    pub fn new(heap_size: u64, has_memory_budget_ext: bool) -> Self {
        Self {
            heap_size,
            budget_bytes: heap_size,
            driver_usage_bytes: 0,
            sparse_allocated_bytes: 0,
            has_memory_budget_ext,
        }
    }

    /// Updates driver-reported `VkPhysicalDeviceMemoryBudgetPropertiesEXT` values.
    pub fn update_driver_budget(&mut self, budget_bytes: u64, usage_bytes: u64) {
        self.budget_bytes = budget_bytes;
        self.driver_usage_bytes = usage_bytes;
    }

    /// Computes mandatory reserved headroom in bytes for textures, render targets, and PSOs.
    pub fn required_headroom_bytes(&self) -> u64 {
        if !self.has_memory_budget_ext {
            // Static 75% heap cap -> 25% headroom.
            return self.heap_size - (self.heap_size * 75) / 100;
        }
        let min_floor = if self.heap_size >= 12 * GIB {
            1536 * MIB
        } else {
            512 * MIB
        };
        let pct_15 = (self.budget_bytes * 15) / 100;
        pct_15.max(min_floor)
    }

    /// Returns the maximum total bytes usable by sparse backing + current driver usage.
    pub fn effective_sparse_limit(&self) -> u64 {
        if !self.has_memory_budget_ext {
            return (self.heap_size * 75) / 100;
        }
        self.budget_bytes
            .saturating_sub(self.required_headroom_bytes())
    }

    /// Returns remaining bytes available for new sparse `BackingSlot` units within headroom.
    pub fn available_for_sparse(&self) -> u64 {
        let effective_used = self.driver_usage_bytes.max(self.sparse_allocated_bytes);
        self.effective_sparse_limit().saturating_sub(effective_used)
    }

    /// Returns `true` if `bytes` can be allocated for sparse backing without violating headroom.
    #[inline]
    pub fn can_allocate_sparse(&self, bytes: u64) -> bool {
        bytes <= self.available_for_sparse()
    }

    /// Records a sparse unit allocation.
    #[inline]
    pub fn record_sparse_alloc(&mut self, bytes: u64) {
        self.sparse_allocated_bytes = self.sparse_allocated_bytes.saturating_add(bytes);
    }

    /// Records a sparse unit deallocation.
    #[inline]
    pub fn record_sparse_free(&mut self, bytes: u64) {
        self.sparse_allocated_bytes = self.sparse_allocated_bytes.saturating_sub(bytes);
    }

    /// Returns total bytes currently tracked as sparse allocations.
    #[inline]
    pub fn sparse_allocated_bytes(&self) -> u64 {
        self.sparse_allocated_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tlsf_allocate_align_free_coalesce_full_recovery() {
        let mut tlsf = TlsfAllocator::new(1024 * 1024); // 1 MiB
        assert_eq!(tlsf.free_bytes(), 1024 * 1024);

        let a = tlsf.allocate(1000, 256).unwrap();
        let b = tlsf.allocate(65_536, 65_536).unwrap();
        let c = tlsf.allocate(128 * 1024, 4096).unwrap();
        assert_eq!(a.offset % 256, 0);
        assert_eq!(b.offset % 65_536, 0);
        assert_eq!(c.offset % 4096, 0);
        assert!(tlsf.used_bytes() >= 1024 + 65_536 + 128 * 1024);

        // Free out of order (middle, first, last) and verify full coalescing back to 1 MiB!
        assert!(tlsf.free(b));
        assert!(!tlsf.free(b)); // Double-free rejected safely!
        assert!(tlsf.free(a));
        assert!(tlsf.free(c));
        assert_eq!(tlsf.used_bytes(), 0);
        assert_eq!(tlsf.free_bytes(), 1024 * 1024);

        // Full-pool allocation succeeds only if coalescing completely restored the 1 MiB block.
        let full = tlsf.allocate(1024 * 1024, 256).unwrap();
        assert_eq!(full.offset, 0);
        assert_eq!(full.size, 1024 * 1024);
    }

    #[test]
    fn memory_budget_headroom_matches_spec() {
        // 16 GiB card with VK_EXT_memory_budget: 15% of 16 GiB = 2.4 GiB (> 1.5 GiB floor).
        let mut b16 = MemoryBudgetTracker::new(16 * GIB, true);
        assert_eq!(b16.required_headroom_bytes(), (16 * GIB * 15) / 100);
        assert!(b16.can_allocate_sparse(32 * MIB));
        b16.record_sparse_alloc(32 * MIB);
        assert_eq!(b16.sparse_allocated_bytes(), 32 * MIB);

        // 8 GiB card with 2 GiB budget: 15% = 307 MiB < 512 MiB floor -> 512 MiB floor wins.
        let mut b8 = MemoryBudgetTracker::new(8 * GIB, true);
        b8.update_driver_budget(2 * GIB, 0);
        assert_eq!(b8.required_headroom_bytes(), 512 * MIB);
        assert_eq!(b8.available_for_sparse(), 1536 * MIB);

        // Without VK_EXT_memory_budget: static 75% cap.
        let b_no_ext = MemoryBudgetTracker::new(8 * GIB, false);
        assert_eq!(b_no_ext.effective_sparse_limit(), 6 * GIB);
    }
}

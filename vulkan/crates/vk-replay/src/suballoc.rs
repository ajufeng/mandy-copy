//! Block/coalescing Vulkan device-memory sub-allocator (`VulkanSubAllocator`) fixing
//! `maxMemoryAllocationCount` exhaustion across thousands of live buffers and textures.
//!
//! Separates linear buffer pools from optimal-tiling image pools (`optimal_image: bool`) so
//! `bufferImageGranularity` aliasing hazards are structurally impossible.

use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;
use vk_backend::VulkanDevice;
use vk_memory::select_memory_type;

use crate::error::{ReplayError, VkResultCtx};
use crate::gpu_alloc::{BdaMemoryBacking, OwnedBdaBuffer, checked_align_up};

/// Default `VkDeviceMemory` block size (16 MiB) for sub-allocated buffers and textures.
pub const DEFAULT_SUBALLOC_BLOCK_BYTES: u64 = 16 * 1024 * 1024;

/// Telemetry snapshot reported by [`VulkanSubAllocator::stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubAllocStats {
    /// Number of currently live `VkDeviceMemory` backing blocks.
    pub block_count: usize,
    /// Number of currently live sub-allocations across all blocks.
    pub live_allocations: usize,
    /// Total bytes reserved from Vulkan across all live `VkDeviceMemory` blocks.
    pub total_block_bytes: u64,
    /// Total bytes currently leased to live sub-allocations.
    pub live_allocated_bytes: u64,
    /// Cumulative `vkAllocateMemory` calls issued by this sub-allocator.
    pub total_vk_allocations: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SubAllocPoolKey {
    memory_type_index: u32,
    device_address: bool,
    host_mapped: bool,
    optimal_image: bool,
}

struct SubAllocBlock {
    id: usize,
    key: SubAllocPoolKey,
    memory: vk::DeviceMemory,
    size: u64,
    dedicated: bool,
    mapped_base: Option<*mut u8>,
    /// Sorted, non-overlapping free byte intervals `[start, end)`.
    free_ranges: Vec<(u64, u64)>,
    live_count: usize,
    live_bytes: u64,
}

impl SubAllocBlock {
    fn try_alloc(&mut self, size: u64, align: u64) -> Option<u64> {
        let mut best_idx: Option<usize> = None;
        let mut best_start = 0u64;
        let mut best_waste = u64::MAX;

        for (idx, &(start, end)) in self.free_ranges.iter().enumerate() {
            let Some(aligned) = checked_align_up(start, align) else {
                continue;
            };
            let Some(alloc_end) = aligned.checked_add(size) else {
                continue;
            };
            if alloc_end <= end {
                let waste = (end - start) - size;
                if waste < best_waste {
                    best_waste = waste;
                    best_idx = Some(idx);
                    best_start = aligned;
                    if waste == 0 {
                        break;
                    }
                }
            }
        }

        let idx = best_idx?;
        let (start, end) = self.free_ranges[idx];
        let alloc_end = best_start + size;
        match (best_start > start, alloc_end < end) {
            (false, false) => {
                self.free_ranges.remove(idx);
            }
            (true, false) => {
                self.free_ranges[idx] = (start, best_start);
            }
            (false, true) => {
                self.free_ranges[idx] = (alloc_end, end);
            }
            (true, true) => {
                self.free_ranges[idx] = (start, best_start);
                self.free_ranges.insert(idx + 1, (alloc_end, end));
            }
        }
        self.live_count += 1;
        self.live_bytes += size;
        Some(best_start)
    }

    fn free(&mut self, offset: u64, size: u64) {
        let end = offset.saturating_add(size);
        let pos = self.free_ranges.partition_point(|&(s, _)| s < offset);
        let merge_left = pos > 0 && self.free_ranges[pos - 1].1 == offset;
        let merge_right = pos < self.free_ranges.len() && self.free_ranges[pos].0 == end;
        match (merge_left, merge_right) {
            (true, true) => {
                let right_end = self.free_ranges.remove(pos).1;
                self.free_ranges[pos - 1].1 = right_end;
            }
            (true, false) => {
                self.free_ranges[pos - 1].1 = end;
            }
            (false, true) => {
                self.free_ranges[pos].0 = offset;
            }
            (false, false) => {
                self.free_ranges.insert(pos, (offset, end));
            }
        }
        self.live_count = self.live_count.saturating_sub(1);
        self.live_bytes = self.live_bytes.saturating_sub(size);
    }

    fn destroy(&mut self, device: &VulkanDevice) {
        if self.memory != vk::DeviceMemory::null() {
            let raw = device.raw();
            // SAFETY: All `SubAllocation`s referencing this block were released before destruction.
            unsafe {
                if self.mapped_base.is_some() {
                    raw.unmap_memory(self.memory);
                }
                raw.free_memory(self.memory, None);
            }
            self.memory = vk::DeviceMemory::null();
            self.mapped_base = None;
        }
    }
}

struct SubAllocatorInner {
    blocks: Vec<SubAllocBlock>,
    next_block_id: usize,
    total_vk_allocations: u64,
}

/// Multi-block coalescing Vulkan device-memory sub-allocator shared across live buffers and images.
pub struct VulkanSubAllocator {
    device: Arc<VulkanDevice>,
    block_size: u64,
    inner: Mutex<SubAllocatorInner>,
}

// SAFETY: `VulkanSubAllocator` synchronizes block management behind `Mutex` and only exposes
// disjoint sub-ranges of persistently mapped `VkDeviceMemory` blocks to exclusive `SubAllocation`s.
unsafe impl Send for VulkanSubAllocator {}
// SAFETY: Shared references synchronize all mutable block/free-list operations through `Mutex`.
unsafe impl Sync for VulkanSubAllocator {}

impl VulkanSubAllocator {
    /// Creates a new [`VulkanSubAllocator`] using `block_size` (clamped `>= 256 KiB`).
    pub fn new(device: Arc<VulkanDevice>, block_size: u64) -> Arc<Self> {
        Arc::new(Self {
            device,
            block_size: block_size.max(256 * 1024),
            inner: Mutex::new(SubAllocatorInner {
                blocks: Vec::new(),
                next_block_id: 1,
                total_vk_allocations: 0,
            }),
        })
    }

    /// Sub-allocates `size` bytes aligned to `alignment` from a compatible `VkDeviceMemory` block.
    ///
    /// Linear buffers (`optimal_image = false`) and optimal-tiling images (`optimal_image = true`)
    /// are segregated into separate block pools so `bufferImageGranularity` rules are never violated.
    pub fn allocate(
        self: &Arc<Self>,
        size: u64,
        alignment: u64,
        memory_type_index: u32,
        device_address: bool,
        host_mapped: bool,
        optimal_image: bool,
    ) -> Result<SubAllocation, ReplayError> {
        let size = size.max(16);
        let align = alignment.max(16).checked_next_power_of_two().ok_or_else(|| {
            ReplayError::InvalidArgument(format!("sub-allocation alignment overflow: {alignment}"))
        })?;
        let key = SubAllocPoolKey {
            memory_type_index,
            device_address,
            host_mapped,
            optimal_image,
        };

        let mut guard = self.inner.lock();
        if size <= self.block_size {
            for block in &mut guard.blocks {
                if block.key == key
                    && !block.dedicated
                    && let Some(offset) = block.try_alloc(size, align)
                {
                    let mapped_ptr = block.mapped_base.map(|base| {
                        // SAFETY: `[offset..offset + size)` lies strictly inside `0..block.size`.
                        unsafe { base.add(offset as usize) }
                    });
                    return Ok(SubAllocation {
                        allocator: Arc::clone(self),
                        block_id: block.id,
                        memory: block.memory,
                        offset,
                        size,
                        mapped_ptr,
                    });
                }
            }
        }

        let dedicated = size > self.block_size;
        let alloc_bytes = if dedicated { size } else { self.block_size };
        let raw = self.device.raw();

        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_bytes)
            .memory_type_index(memory_type_index);
        if device_address {
            alloc_info = alloc_info.push_next(&mut flags_info);
        }

        // SAFETY: `memory_type_index` was validated against device memory requirements.
        let memory = unsafe {
            raw.allocate_memory(&alloc_info, None)
                .vk_ctx("vkAllocateMemory(suballoc)")?
        };
        let mapped_base = if host_mapped {
            // SAFETY: Caller requested a `HOST_VISIBLE` memory type for persistent block mapping.
            match unsafe { raw.map_memory(memory, 0, alloc_bytes, vk::MemoryMapFlags::empty()) } {
                Ok(ptr) => Some(ptr.cast::<u8>()),
                Err(res) => {
                    // SAFETY: Free freshly allocated memory on map failure.
                    unsafe { raw.free_memory(memory, None) };
                    return Err(ReplayError::vk("vkMapMemory(suballoc)", res));
                }
            }
        } else {
            None
        };

        let block_id = guard.next_block_id;
        guard.next_block_id = guard.next_block_id.wrapping_add(1).max(1);
        guard.total_vk_allocations += 1;

        let mut block = SubAllocBlock {
            id: block_id,
            key,
            memory,
            size: alloc_bytes,
            dedicated,
            mapped_base,
            free_ranges: vec![(0, alloc_bytes)],
            live_count: 0,
            live_bytes: 0,
        };
        let offset = block.try_alloc(size, align).ok_or_else(|| {
            block.destroy(&self.device);
            ReplayError::OutOfMemory("fresh suballoc block could not satisfy request".into())
        })?;
        let mapped_ptr = block.mapped_base.map(|base| {
            // SAFETY: `[offset..offset + size)` lies strictly inside `0..block.size`.
            unsafe { base.add(offset as usize) }
        });
        guard.blocks.push(block);

        Ok(SubAllocation {
            allocator: Arc::clone(self),
            block_id,
            memory,
            offset,
            size,
            mapped_ptr,
        })
    }

    /// Returns current block and live-allocation statistics.
    pub fn stats(&self) -> SubAllocStats {
        let guard = self.inner.lock();
        let mut st = SubAllocStats {
            block_count: guard.blocks.len(),
            total_vk_allocations: guard.total_vk_allocations,
            ..SubAllocStats::default()
        };
        for b in &guard.blocks {
            st.live_allocations += b.live_count;
            st.total_block_bytes += b.size;
            st.live_allocated_bytes += b.live_bytes;
        }
        st
    }

    fn free_slice(&self, block_id: usize, offset: u64, size: u64) {
        let mut guard = self.inner.lock();
        if let Some(idx) = guard.blocks.iter().position(|b| b.id == block_id) {
            guard.blocks[idx].free(offset, size);
            if guard.blocks[idx].dedicated && guard.blocks[idx].live_count == 0 {
                let mut block = guard.blocks.swap_remove(idx);
                block.destroy(&self.device);
            }
        }
    }
}

impl Drop for VulkanSubAllocator {
    fn drop(&mut self) {
        let inner = self.inner.get_mut();
        for block in &mut inner.blocks {
            block.destroy(&self.device);
        }
        inner.blocks.clear();
    }
}

/// Owned sub-allocated slice of a [`VulkanSubAllocator`] `VkDeviceMemory` block.
///
/// Automatically returns its byte range to the parent block (coalescing adjacent free spans) on
/// [`Drop`]. Because each [`SubAllocation`] retains an `Arc<VulkanSubAllocator>`, the underlying
/// `VkDeviceMemory` always outlives every sub-allocation.
pub struct SubAllocation {
    allocator: Arc<VulkanSubAllocator>,
    block_id: usize,
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    mapped_ptr: Option<*mut u8>,
}

// SAFETY: `SubAllocation` exclusively owns its disjoint byte range `[offset..offset+size)` inside
// a persistently mapped `VkDeviceMemory` block.
unsafe impl Send for SubAllocation {}
// SAFETY: Shared references read immutable handle/offset metadata; callers synchronize GPU writes
// before reading mapped host memory.
unsafe impl Sync for SubAllocation {}

impl SubAllocation {
    /// Underlying `VkDeviceMemory` handle of the owning block.
    #[inline]
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Byte offset inside [`Self::memory`].
    #[inline]
    pub fn offset(&self) -> u64 {
        self.offset
    }

    /// Sub-allocated byte length.
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Persistently host-mapped pointer at `block_base + offset`, if allocated host-visible.
    #[inline]
    pub fn mapped_ptr(&self) -> Option<*mut u8> {
        self.mapped_ptr
    }
}

impl Drop for SubAllocation {
    fn drop(&mut self) {
        self.allocator.free_slice(self.block_id, self.offset, self.size);
    }
}

impl OwnedBdaBuffer {
    /// Allocates a BDA-enabled `VkBuffer` sub-allocated from `allocator` (instead of issuing a
    /// dedicated `vkAllocateMemory` per buffer).
    pub fn new_suballocated(
        device: Arc<VulkanDevice>,
        allocator: &Arc<VulkanSubAllocator>,
        size: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
        map_host: bool,
    ) -> Result<Self, ReplayError> {
        let size = size.max(16);
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let raw = device.raw();

        let buf_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `buf_ci` has valid size and usage flags for `device`.
        let buffer = unsafe { raw.create_buffer(&buf_ci, None).vk_ctx("vkCreateBuffer")? };

        // SAFETY: `buffer` was just created from `device`.
        let reqs = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let mem_facts = device.vulkan_memory_facts();
        let mem_type = select_memory_type(
            mem_facts,
            reqs.memory_type_bits,
            required,
            preferred,
            reqs.size,
        )
        .ok_or_else(|| {
            // SAFETY: Destroy `buffer` before returning error.
            unsafe { raw.destroy_buffer(buffer, None) };
            ReplayError::OutOfMemory(format!(
                "no memory type for sub-allocated buffer (size={}, bits=0x{:x}, req={required:?})",
                reqs.size, reqs.memory_type_bits
            ))
        })?;

        let alloc = match allocator.allocate(
            reqs.size,
            reqs.alignment,
            mem_type,
            true,
            map_host,
            false,
        ) {
            Ok(a) => a,
            Err(err) => {
                // SAFETY: Clean up `buffer` on sub-allocation failure.
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(err);
            }
        };

        // SAFETY: `alloc` satisfies `buffer`'s memory type, size, and alignment requirements.
        if let Err(res) = unsafe { raw.bind_buffer_memory(buffer, alloc.memory(), alloc.offset()) }
        {
            // SAFETY: Clean up `buffer` before `alloc` drops and returns its block range.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err(ReplayError::vk("vkBindBufferMemory(suballoc)", res));
        }

        let mapped = alloc.mapped_ptr();
        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to memory allocated
        // with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`.
        let device_address = unsafe { raw.get_buffer_device_address(&addr_info) };

        Ok(Self {
            device,
            buffer,
            backing: BdaMemoryBacking::SubAllocated(alloc),
            size,
            device_address,
            mapped,
        })
    }
}

//! Shared 64 KiB zero-filled sparse unbind page (`ZeroPage`, plan §3.5).
//!
//! On drivers exhibiting the cross-queue `VK_NULL_HANDLE` sparse unbind quirk
//! (`DriverQuirks::sparse_unbind_zero_page`), released sparse virtual ranges are
//! rebound to a single shared 64 KiB zero-filled `VkDeviceMemory` (split into
//! 64 KiB aliased binds so no bind exceeds the 64 KiB allocation) instead of
//! `VK_NULL_HANDLE`. On all other drivers, unbinding binds `VK_NULL_HANDLE` directly.

use std::sync::Arc;

use ash::vk;
use smallvec::SmallVec;
use vk_memory::{PAGE_SIZE, select_memory_type, vk_memory_allocate_flags_info};

use crate::device::VulkanDevice;
use crate::error::{BackendError, VkResultExt};

/// Fixed size of the shared sparse zero page (64 KiB, matching `vk_memory::PAGE_SIZE`).
pub const ZERO_PAGE_BYTES: u64 = PAGE_SIZE;

/// Sparse virtual byte range inside a sparse `VkBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SparseRange {
    /// Byte offset inside the sparse `VkBuffer` (must be aligned to sparse block size).
    pub resource_offset: u64,
    /// Byte length (must be non-zero and aligned to sparse block size).
    pub size: u64,
}

impl SparseRange {
    /// Creates a new [`SparseRange`].
    #[inline]
    pub const fn new(resource_offset: u64, size: u64) -> Self {
        Self {
            resource_offset,
            size,
        }
    }
}

/// Strategy used by [`build_sparse_unbind_binds`] when releasing sparse virtual ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseUnbindMode {
    /// Bind `VK_NULL_HANDLE` directly across each range.
    UnbindNull,
    /// Alias each `page_size` (64 KiB) virtual page to a shared zero-filled `VkDeviceMemory`
    /// at `memory_offset = 0`.
    RebindToZeroPage {
        /// Shared zero-filled `VkDeviceMemory` handle (must have `>= page_size` bytes).
        memory: vk::DeviceMemory,
        /// Page size of the zero-page allocation (typically [`ZERO_PAGE_BYTES`] = 64 KiB).
        page_size: u64,
    },
}

/// Shared 64 KiB zero-filled `VkDeviceMemory` backing [`SparseUnbindMode::RebindToZeroPage`].
pub struct ZeroPage {
    device: Arc<VulkanDevice>,
    memory: vk::DeviceMemory,
    memory_type_index: u32,
    size: u64,
    host_zeroed: bool,
}

impl ZeroPage {
    /// Allocates a [`ZeroPage`] only when `device.quirks().sparse_unbind_zero_page` is active
    /// and hardware supports `sparse_residency_aliased`.
    ///
    /// If allocation, memory-type lookup, or sparse-block alignment fails, logs a warning
    /// and falls back cleanly to `None` (`SparseUnbindMode::UnbindNull`).
    pub fn for_device(device: Arc<VulkanDevice>, capture_replay: bool) -> Option<Self> {
        if !device.quirks().sparse_unbind_zero_page || !device.caps().sparse_residency_aliased {
            return None;
        }
        match Self::allocate(device, capture_replay) {
            Ok(zp) => Some(zp),
            Err(err) => {
                tracing::warn!(
                    "ZeroPage allocation failed ({err}); falling back to VK_NULL_HANDLE sparse unbind"
                );
                None
            }
        }
    }

    /// Explicitly allocates and zero-initializes a shared 64 KiB `VkDeviceMemory` compatible
    /// with the device's sparse buffer `memoryTypeBits` and BDA (`DEVICE_ADDRESS`) requirements.
    pub fn allocate(device: Arc<VulkanDevice>, capture_replay: bool) -> Result<Self, BackendError> {
        if !device.caps().sparse_residency_aliased {
            return Err(BackendError::Sparse(
                "ZeroPage requires sparseResidencyAliased".into(),
            ));
        }

        let facts = device.vulkan_memory_facts();
        if facts.sparse_block_size == 0
            || facts.sparse_block_size > ZERO_PAGE_BYTES
            || !ZERO_PAGE_BYTES.is_multiple_of(facts.sparse_block_size)
        {
            return Err(BackendError::Sparse(format!(
                "sparse block size {} does not evenly divide 64 KiB ZeroPage",
                facts.sparse_block_size
            )));
        }

        let host_coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (memory_type_index, is_host_visible) = if let Some(idx) = select_memory_type(
            facts,
            facts.sparse_memory_type_bits,
            host_coherent,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ZERO_PAGE_BYTES,
        ) {
            (idx, true)
        } else if let Some(idx) = select_memory_type(
            facts,
            facts.sparse_memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ZERO_PAGE_BYTES,
        ) {
            (idx, false)
        } else {
            return Err(BackendError::Sparse(
                "no compatible sparse memory type available for 64 KiB ZeroPage".into(),
            ));
        };

        let mut alloc_flags = vk_memory_allocate_flags_info(
            capture_replay && device.caps().buffer_device_address_capture_replay,
        );
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(ZERO_PAGE_BYTES)
            .memory_type_index(memory_type_index);
        if device.caps().buffer_device_address {
            alloc_info = alloc_info.push_next(&mut alloc_flags);
        }

        // SAFETY: `alloc_info` uses a probed valid memory type and chains `DEVICE_ADDRESS`
        // flags strictly when `buffer_device_address` is enabled on `device`.
        let memory = unsafe {
            device
                .raw()
                .allocate_memory(&alloc_info, None)
                .vk_ctx("vkAllocateMemory(ZeroPage)")?
        };

        let init_res = if is_host_visible {
            zero_memory_host(device.raw(), memory, ZERO_PAGE_BYTES)
        } else {
            zero_memory_device_local(&device, memory, memory_type_index, ZERO_PAGE_BYTES)
        };

        if let Err(err) = init_res {
            // SAFETY: Free memory immediately if zero-initialization fails.
            unsafe { device.raw().free_memory(memory, None) };
            return Err(err);
        }

        Ok(Self {
            device,
            memory,
            memory_type_index,
            size: ZERO_PAGE_BYTES,
            host_zeroed: is_host_visible,
        })
    }

    /// Returns the shared zero-filled `vk::DeviceMemory` handle.
    #[inline]
    pub fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    /// Returns the Vulkan memory type index backing this zero page.
    #[inline]
    pub fn memory_type_index(&self) -> u32 {
        self.memory_type_index
    }

    /// Returns the zero page allocation size in bytes (`65536`).
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Returns `true` if zero-initialized via host `vkMapMemory`, or `false` if via GPU fill.
    #[inline]
    pub fn was_host_zeroed(&self) -> bool {
        self.host_zeroed
    }

    /// Returns the [`SparseUnbindMode`] targeting this [`ZeroPage`].
    #[inline]
    pub fn unbind_mode(&self) -> SparseUnbindMode {
        SparseUnbindMode::RebindToZeroPage {
            memory: self.memory,
            page_size: self.size,
        }
    }
}

impl Drop for ZeroPage {
    fn drop(&mut self) {
        if self.memory != vk::DeviceMemory::null() {
            // SAFETY: `self.device` outlives `self.memory`; caller ensures all sparse binds
            // referencing `ZeroPage` are idle/retired before dropping `ZeroPage`.
            unsafe {
                self.device.raw().free_memory(self.memory, None);
            }
            self.memory = vk::DeviceMemory::null();
        }
    }
}

/// Helper selecting [`SparseUnbindMode`] from an optional [`ZeroPage`].
#[inline]
pub fn unbind_mode_from(zero_page: Option<&ZeroPage>) -> SparseUnbindMode {
    match zero_page {
        Some(zp) => zp.unbind_mode(),
        None => SparseUnbindMode::UnbindNull,
    }
}

/// Builds `VkSparseMemoryBind` entries for unbinding `ranges` under `mode`, validating
/// `block_align` (`VkMemoryRequirements::alignment`), `u64` overflow, and optional exact
/// buffer tail bounds (`VUID-VkSparseMemoryBind-resourceOffset-01098` / `size-01098`).
///
/// - `block_align`: sparse buffer `memoryRequirements.alignment` (must be power of two).
/// - `buffer_size`: optional total `VkBuffer` size; when provided, a non-`block_align`-multiple
///   tail range is accepted strictly when `resource_offset + size == buffer_size`.
/// - [`SparseUnbindMode::UnbindNull`]: emits one `VK_NULL_HANDLE` bind per range.
/// - [`SparseUnbindMode::RebindToZeroPage`]: splits every range into `<= page_size` (64 KiB)
///   aliased binds all referencing `(memory, memory_offset = 0)` so no bind exceeds the
///   64 KiB zero-page allocation, supporting both sub-64 KiB `block_align`-aligned ranges
///   and exact buffer-tail ranges.
pub fn build_sparse_unbind_binds(
    ranges: &[SparseRange],
    mode: SparseUnbindMode,
    block_align: u64,
    buffer_size: Option<u64>,
) -> Result<SmallVec<[vk::SparseMemoryBind; 8]>, BackendError> {
    if block_align == 0 || !block_align.is_power_of_two() {
        return Err(BackendError::Sparse(format!(
            "sparse block_align must be a non-zero power of two (got {block_align})"
        )));
    }

    let validate_range = |r: SparseRange| -> Result<u64, BackendError> {
        if r.size == 0 {
            return Err(BackendError::Sparse(
                "sparse unbind range size must be > 0".into(),
            ));
        }
        let end = r
            .resource_offset
            .checked_add(r.size)
            .ok_or_else(|| BackendError::Sparse("sparse unbind range offset overflow".into()))?;
        if !r.resource_offset.is_multiple_of(block_align) {
            return Err(BackendError::Sparse(format!(
                "sparse unbind resource_offset {} is not {block_align}-byte aligned",
                r.resource_offset
            )));
        }
        if let Some(buf_sz) = buffer_size {
            if end > buf_sz {
                return Err(BackendError::Sparse(format!(
                    "sparse unbind range [{}, {}) exceeds buffer_size {buf_sz}",
                    r.resource_offset, end
                )));
            }
            if !r.size.is_multiple_of(block_align) && end != buf_sz {
                return Err(BackendError::Sparse(format!(
                    "sparse unbind size {} is not {block_align}-byte aligned and does not end at buffer_size {buf_sz}",
                    r.size
                )));
            }
        } else if !r.size.is_multiple_of(block_align) {
            return Err(BackendError::Sparse(format!(
                "sparse unbind size {} is not {block_align}-byte aligned",
                r.size
            )));
        }
        Ok(end)
    };

    let mut out = SmallVec::new();
    match mode {
        SparseUnbindMode::UnbindNull => {
            for &r in ranges {
                let _ = validate_range(r)?;
                out.push(
                    vk::SparseMemoryBind::default()
                        .resource_offset(r.resource_offset)
                        .size(r.size)
                        .memory(vk::DeviceMemory::null())
                        .memory_offset(0)
                        .flags(vk::SparseMemoryBindFlags::empty()),
                );
            }
        }
        SparseUnbindMode::RebindToZeroPage { memory, page_size } => {
            if memory == vk::DeviceMemory::null() {
                return Err(BackendError::Sparse(
                    "RebindToZeroPage requires a non-null VkDeviceMemory".into(),
                ));
            }
            if page_size == 0
                || !page_size.is_power_of_two()
                || !page_size.is_multiple_of(block_align)
            {
                return Err(BackendError::Sparse(format!(
                    "invalid zero-page size {page_size} for block_align {block_align}"
                )));
            }
            for &r in ranges {
                let end = validate_range(r)?;
                let mut cursor = r.resource_offset;
                while cursor < end {
                    let chunk = (end - cursor).min(page_size);
                    out.push(
                        vk::SparseMemoryBind::default()
                            .resource_offset(cursor)
                            .size(chunk)
                            .memory(memory)
                            .memory_offset(0)
                            .flags(vk::SparseMemoryBindFlags::empty()),
                    );
                    cursor += chunk;
                }
            }
        }
    }
    Ok(out)
}

/// Builds a single non-null `VkSparseMemoryBind` for binding backing memory into a sparse buffer.
pub fn build_sparse_bind(
    resource_offset: u64,
    size: u64,
    memory: vk::DeviceMemory,
    memory_offset: u64,
    block_align: u64,
) -> Result<vk::SparseMemoryBind, BackendError> {
    if memory == vk::DeviceMemory::null() {
        return Err(BackendError::Sparse(
            "build_sparse_bind requires non-null VkDeviceMemory (use build_sparse_unbind_binds for unbinds)".into(),
        ));
    }
    if size == 0 || block_align == 0 || !block_align.is_power_of_two() {
        return Err(BackendError::Sparse(
            "sparse bind size must be > 0 and block_align must be a non-zero power of two".into(),
        ));
    }
    if resource_offset.checked_add(size).is_none() || memory_offset.checked_add(size).is_none() {
        return Err(BackendError::Sparse(
            "sparse bind resource_offset or memory_offset + size overflow".into(),
        ));
    }
    if !resource_offset.is_multiple_of(block_align)
        || !size.is_multiple_of(block_align)
        || !memory_offset.is_multiple_of(block_align)
    {
        return Err(BackendError::Sparse(format!(
            "sparse bind (res={resource_offset}, size={size}, mem={memory_offset}) is not {block_align}-byte aligned"
        )));
    }
    Ok(vk::SparseMemoryBind::default()
        .resource_offset(resource_offset)
        .size(size)
        .memory(memory)
        .memory_offset(memory_offset)
        .flags(vk::SparseMemoryBindFlags::empty()))
}

fn zero_memory_host(
    device: &ash::Device,
    memory: vk::DeviceMemory,
    size: u64,
) -> Result<(), BackendError> {
    // SAFETY: `memory` is host-visible and coherent, and `size` equals its allocation size.
    let ptr = unsafe {
        device
            .map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
            .vk_ctx("vkMapMemory(ZeroPage)")?
    };
    // SAFETY: `ptr` points to `size` mapped writable bytes.
    unsafe {
        std::ptr::write_bytes(ptr.cast::<u8>(), 0, size as usize);
        device.unmap_memory(memory);
    }
    Ok(())
}

fn zero_memory_device_local(
    device: &VulkanDevice,
    memory: vk::DeviceMemory,
    memory_type_index: u32,
    size: u64,
) -> Result<(), BackendError> {
    let raw = device.raw();
    let buf_ci = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: `raw` is a valid logical device.
    let tmp_buf = unsafe { raw.create_buffer(&buf_ci, None).vk_ctx("vkCreateBuffer(ZeroPageFill)")? };
    // SAFETY: `tmp_buf` is valid.
    let req = unsafe { raw.get_buffer_memory_requirements(tmp_buf) };
    if req.size > size || (req.memory_type_bits & (1u32 << memory_type_index)) == 0 {
        // SAFETY: Clean up `tmp_buf` on incompatibility.
        unsafe { raw.destroy_buffer(tmp_buf, None) };
        return Err(BackendError::Sparse(
            "DEVICE_LOCAL ZeroPage memory cannot back temporary TRANSFER_DST fill buffer".into(),
        ));
    }
    // SAFETY: `memory` was validated against `tmp_buf`'s memory requirements above.
    if let Err(res) = unsafe { raw.bind_buffer_memory(tmp_buf, memory, 0) } {
        // SAFETY: Clean up `tmp_buf` on bind failure.
        unsafe { raw.destroy_buffer(tmp_buf, None) };
        return Err(BackendError::vk("vkBindBufferMemory(ZeroPageFill)", res));
    }

    let queue = &device.queues().direct;
    let pool_ci = vk::CommandPoolCreateInfo::default()
        .queue_family_index(queue.family_index)
        .flags(vk::CommandPoolCreateFlags::TRANSIENT);
    // SAFETY: `queue.family_index` was created on `raw`.
    let pool = match unsafe { raw.create_command_pool(&pool_ci, None) } {
        Ok(p) => p,
        Err(res) => {
            // SAFETY: Destroy `tmp_buf` before returning.
            unsafe { raw.destroy_buffer(tmp_buf, None) };
            return Err(BackendError::vk("vkCreateCommandPool(ZeroPageFill)", res));
        }
    };

    let res = (|| -> Result<(), BackendError> {
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` is valid.
        let cmd = unsafe {
            raw.allocate_command_buffers(&alloc_ci)
                .vk_ctx("vkAllocateCommandBuffers(ZeroPageFill)")?[0]
        };

        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is in initial state.
        unsafe {
            raw.begin_command_buffer(cmd, &begin_ci)
                .vk_ctx("vkBeginCommandBuffer(ZeroPageFill)")?;
            raw.cmd_fill_buffer(cmd, tmp_buf, 0, size, 0);
            raw.end_command_buffer(cmd)
                .vk_ctx("vkEndCommandBuffer(ZeroPageFill)")?;
        }

        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: `raw` is valid.
        let fence = unsafe { raw.create_fence(&fence_ci, None).vk_ctx("vkCreateFence(ZeroPageFill)")? };
        let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submits = [vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos)];
        let submit_res = queue.with_exec_lock(|vk_q| {
            // SAFETY: Queue access is serialized by the Level 1 exec lock; `cmd` and `fence` are valid.
            unsafe { raw.queue_submit2(vk_q, &submits, fence) }
        });
        let wait_res = match submit_res {
            Ok(()) => {
                // SAFETY: `fence` was submitted above.
                unsafe { raw.wait_for_fences(&[fence], true, u64::MAX) }
            }
            Err(e) => Err(e),
        };
        // SAFETY: `fence` is signaled or submission failed without enqueuing.
        unsafe { raw.destroy_fence(fence, None) };
        wait_res.vk_ctx("vkQueueSubmit2/vkWaitForFences(ZeroPageFill)")
    })();

    // SAFETY: GPU work completed (or failed before execution); safe to destroy pool & buffer.
    unsafe {
        raw.destroy_command_pool(pool, None);
        raw.destroy_buffer(tmp_buf, None);
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn unbind_null_emits_single_range_per_input_and_checks_alignment() {
        let ranges = [
            SparseRange::new(0, 4 * ZERO_PAGE_BYTES),
            SparseRange::new(8 * ZERO_PAGE_BYTES, 2 * ZERO_PAGE_BYTES),
        ];
        let binds = build_sparse_unbind_binds(
            &ranges,
            SparseUnbindMode::UnbindNull,
            ZERO_PAGE_BYTES,
            None,
        )
        .expect("unbind null");
        assert_eq!(binds.len(), 2);
        assert_eq!(binds[0].resource_offset, 0);
        assert_eq!(binds[0].size, 4 * ZERO_PAGE_BYTES);
        assert_eq!(binds[0].memory, vk::DeviceMemory::null());
        assert_eq!(binds[1].resource_offset, 8 * ZERO_PAGE_BYTES);
        assert_eq!(binds[1].size, 2 * ZERO_PAGE_BYTES);
        assert_eq!(binds[1].memory, vk::DeviceMemory::null());

        // Unaligned offset or overflow must be rejected under UnbindNull too.
        assert!(
            build_sparse_unbind_binds(
                &[SparseRange::new(4096, ZERO_PAGE_BYTES)],
                SparseUnbindMode::UnbindNull,
                ZERO_PAGE_BYTES,
                None,
            )
            .is_err()
        );
        assert!(
            build_sparse_unbind_binds(
                &[SparseRange::new(u64::MAX - 65535, ZERO_PAGE_BYTES * 2)],
                SparseUnbindMode::UnbindNull,
                ZERO_PAGE_BYTES,
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn rebind_to_zero_page_splits_multi_page_and_supports_subpage_and_tail_ranges() {
        let fake_mem = vk::DeviceMemory::from_raw(0x1234_5678);
        let mode = SparseUnbindMode::RebindToZeroPage {
            memory: fake_mem,
            page_size: ZERO_PAGE_BYTES,
        };

        // 3 full 64 KiB pages -> 3 aliased binds.
        let binds = build_sparse_unbind_binds(
            &[SparseRange::new(ZERO_PAGE_BYTES, 3 * ZERO_PAGE_BYTES)],
            mode,
            ZERO_PAGE_BYTES,
            None,
        )
        .expect("rebind zero page");
        assert_eq!(binds.len(), 3);
        for (i, bind) in binds.iter().enumerate() {
            assert_eq!(bind.resource_offset, (i as u64 + 1) * ZERO_PAGE_BYTES);
            assert_eq!(bind.size, ZERO_PAGE_BYTES);
            assert_eq!(bind.memory, fake_mem);
            assert_eq!(bind.memory_offset, 0);
        }

        // Sub-64 KiB block-aligned range (e.g., 4 KiB block alignment) emits exact chunk.
        let sub = build_sparse_unbind_binds(
            &[SparseRange::new(4096, 16384)],
            mode,
            4096,
            None,
        )
        .expect("sub-64k aligned bind");
        assert_eq!(sub.len(), 1);
        assert_eq!(sub[0].resource_offset, 4096);
        assert_eq!(sub[0].size, 16384);
        assert_eq!(sub[0].memory, fake_mem);
        assert_eq!(sub[0].memory_offset, 0);

        // Partial tail range ending strictly at `buffer_size` emits full 64 KiB + tail chunk.
        let buf_size = ZERO_PAGE_BYTES + 12_288;
        let tail = build_sparse_unbind_binds(
            &[SparseRange::new(0, buf_size)],
            mode,
            ZERO_PAGE_BYTES,
            Some(buf_size),
        )
        .expect("exact buffer tail");
        assert_eq!(tail.len(), 2);
        assert_eq!((tail[0].resource_offset, tail[0].size), (0, ZERO_PAGE_BYTES));
        assert_eq!(
            (tail[1].resource_offset, tail[1].size),
            (ZERO_PAGE_BYTES, 12_288)
        );

        // Partial range NOT reaching `buffer_size` is rejected.
        assert!(
            build_sparse_unbind_binds(
                &[SparseRange::new(0, ZERO_PAGE_BYTES + 4096)],
                mode,
                ZERO_PAGE_BYTES,
                Some(buf_size),
            )
            .is_err()
        );
    }

    #[test]
    fn sparse_bind_rejects_null_memory_unaligned_and_overflow() {
        let fake_mem = vk::DeviceMemory::from_raw(0xCAFE);
        assert!(build_sparse_bind(0, ZERO_PAGE_BYTES, vk::DeviceMemory::null(), 0, ZERO_PAGE_BYTES).is_err());
        assert!(build_sparse_bind(u64::MAX - 65535, ZERO_PAGE_BYTES * 2, fake_mem, 0, ZERO_PAGE_BYTES).is_err());
        assert!(build_sparse_bind(0, ZERO_PAGE_BYTES * 2, fake_mem, u64::MAX - 65535, ZERO_PAGE_BYTES).is_err());
        assert!(
            build_sparse_unbind_binds(
                &[SparseRange::new(4096, ZERO_PAGE_BYTES)],
                SparseUnbindMode::RebindToZeroPage {
                    memory: fake_mem,
                    page_size: ZERO_PAGE_BYTES,
                },
                ZERO_PAGE_BYTES,
                None,
            )
            .is_err()
        );
        assert!(
            build_sparse_unbind_binds(
                &[SparseRange::new(0, ZERO_PAGE_BYTES)],
                SparseUnbindMode::RebindToZeroPage {
                    memory: vk::DeviceMemory::null(),
                    page_size: ZERO_PAGE_BYTES,
                },
                ZERO_PAGE_BYTES,
                None,
            )
            .is_err()
        );
    }
}

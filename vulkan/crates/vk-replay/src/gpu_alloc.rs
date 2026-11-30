//! Owned GPU helper primitives for `vk-replay`: BDA buffers, internal compute pipelines,
//! timeline-recycled device scratch rings, and the Set 1 dynamic tail-UBO ring (`TailUbo128`).

use std::ffi::c_void;
use std::sync::Arc;

use ash::vk;
use parking_lot::Mutex;
use vk_backend::{TAIL_UBO_BYTES, VulkanDevice};
use vk_memory::select_memory_type;

use crate::error::{ReplayError, VkResultCtx};
pub use crate::suballoc::{
    DEFAULT_SUBALLOC_BLOCK_BYTES, SubAllocStats, SubAllocation, VulkanSubAllocator,
};

/// Default chunk size (2 MiB) for the timeline-recycled device-local BDA scratch pool.
pub const DEFAULT_SCRATCH_CHUNK_BYTES: u64 = 2 * 1024 * 1024;
/// Default number of dynamic tail-UBO slots in [`TailUboRing`].
pub const DEFAULT_TAIL_UBO_SLOTS: u32 = 4096;

pub(crate) enum BdaMemoryBacking {
    Dedicated(vk::DeviceMemory),
    SubAllocated(SubAllocation),
}

/// Owned `VkBuffer` + backing `VkDeviceMemory` (dedicated or sub-allocated) with
/// `bufferDeviceAddress` and optional persistent host map.
pub struct OwnedBdaBuffer {
    pub(crate) device: Arc<VulkanDevice>,
    pub(crate) buffer: vk::Buffer,
    pub(crate) backing: BdaMemoryBacking,
    pub(crate) size: u64,
    pub(crate) device_address: u64,
    pub(crate) mapped: Option<*mut u8>,
}

// SAFETY: `OwnedBdaBuffer` owns its Vulkan handles and mapped host pointer exclusively; callers
// synchronize GPU access through command-buffer submission and timeline waits.
unsafe impl Send for OwnedBdaBuffer {}
// SAFETY: Shared references read immutable metadata (`buffer`, `size`, `device_address`) and
// `read_bytes(&self)` reads `self.mapped` only after callers synchronize GPU writes via timeline
// completion while holding no concurrent `&mut Self` (`write_bytes` requires `&mut self`).
unsafe impl Sync for OwnedBdaBuffer {}

impl OwnedBdaBuffer {
    /// Allocates a buffer with `usage` (automatically including `SHADER_DEVICE_ADDRESS`) and
    /// `required` / `preferred` memory property flags.
    pub fn new(
        device: Arc<VulkanDevice>,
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
                "no memory type for buffer (size={}, bits=0x{:x}, req={required:?})",
                reqs.size, reqs.memory_type_bits
            ))
        })?;

        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(reqs.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        // SAFETY: `mem_type` was validated against `reqs.memory_type_bits` and heap size.
        let memory = match unsafe { raw.allocate_memory(&alloc_info, None) } {
            Ok(m) => m,
            Err(res) => {
                // SAFETY: Clean up `buffer` on allocation failure.
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(ReplayError::vk("vkAllocateMemory", res));
            }
        };

        // SAFETY: `memory` satisfies `buffer` requirements and offset 0 is aligned.
        if let Err(res) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up `buffer` and `memory` on bind failure.
            unsafe {
                raw.destroy_buffer(buffer, None);
                raw.free_memory(memory, None);
            }
            return Err(ReplayError::vk("vkBindBufferMemory", res));
        }

        let mapped = if map_host {
            // SAFETY: Caller requested host mapping with `HOST_VISIBLE` memory type.
            match unsafe { raw.map_memory(memory, 0, size, vk::MemoryMapFlags::empty()) } {
                Ok(ptr) => Some(ptr.cast::<u8>()),
                Err(res) => {
                    // SAFETY: Clean up `buffer` and `memory` on map failure.
                    unsafe {
                        raw.destroy_buffer(buffer, None);
                        raw.free_memory(memory, None);
                    }
                    return Err(ReplayError::vk("vkMapMemory", res));
                }
            }
        } else {
            None
        };

        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: `buffer` was created with `SHADER_DEVICE_ADDRESS` and bound to memory allocated
        // with `DEVICE_ADDRESS`.
        let device_address = unsafe { raw.get_buffer_device_address(&addr_info) };

        Ok(Self {
            device,
            buffer,
            backing: BdaMemoryBacking::Dedicated(memory),
            size,
            device_address,
            mapped,
        })
    }

    #[inline]
    pub fn raw(&self) -> vk::Buffer {
        self.buffer
    }

    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[inline]
    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    /// Returns the persistent host-mapped base pointer, if this buffer was created host-mapped.
    #[inline]
    pub fn mapped_ptr(&self) -> Option<*mut u8> {
        self.mapped
    }

    /// Returns the byte offset inside its sub-allocator block, or `None` for dedicated allocations.
    #[inline]
    pub fn suballoc_offset(&self) -> Option<u64> {
        match &self.backing {
            BdaMemoryBacking::Dedicated(_) => None,
            BdaMemoryBacking::SubAllocated(alloc) => Some(alloc.offset()),
        }
    }

    /// Writes `bytes` at `offset` into a host-mapped buffer.
    pub fn write_bytes(&mut self, offset: u64, bytes: &[u8]) -> Result<(), ReplayError> {
        let Some(ptr) = self.mapped else {
            return Err(ReplayError::InvalidArgument(
                "cannot write to non-host-mapped BDA buffer".into(),
            ));
        };
        let end = offset
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| ReplayError::InvalidArgument("buffer write offset overflow".into()))?;
        if end > self.size {
            return Err(ReplayError::InvalidArgument(format!(
                "buffer write [{offset}..{end}) exceeds size {}",
                self.size
            )));
        }
        if !bytes.is_empty() {
            // SAFETY: Range `[offset..end)` was bounds-checked against mapped allocation `self.size`.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(offset as usize), bytes.len());
            }
        }
        Ok(())
    }

    /// Reads `len` bytes starting at `offset` from a host-mapped buffer.
    pub fn read_bytes(&self, offset: u64, len: usize) -> Result<Vec<u8>, ReplayError> {
        let Some(ptr) = self.mapped else {
            return Err(ReplayError::InvalidArgument(
                "cannot read from non-host-mapped BDA buffer".into(),
            ));
        };
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| ReplayError::InvalidArgument("buffer read offset overflow".into()))?;
        if end > self.size {
            return Err(ReplayError::InvalidArgument(format!(
                "buffer read [{offset}..{end}) exceeds size {}",
                self.size
            )));
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            // SAFETY: Range `[offset..end)` was bounds-checked against mapped allocation `self.size`.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr.add(offset as usize), out.as_mut_ptr(), len);
            }
        }
        Ok(out)
    }
}

impl Drop for OwnedBdaBuffer {
    fn drop(&mut self) {
        let raw = self.device.raw();
        match &self.backing {
            BdaMemoryBacking::Dedicated(memory) => {
                // SAFETY: `self.buffer` and `memory` belong to `self.device` and are destroyed
                // before `self.device` drops.
                unsafe {
                    if self.mapped.is_some() {
                        raw.unmap_memory(*memory);
                    }
                    raw.destroy_buffer(self.buffer, None);
                    raw.free_memory(*memory, None);
                }
            }
            BdaMemoryBacking::SubAllocated(_) => {
                // SAFETY: `self.buffer` belongs to `self.device`; destroy it before `SubAllocation`
                // drops and returns its byte range to the parent persistently mapped block.
                unsafe {
                    raw.destroy_buffer(self.buffer, None);
                }
            }
        }
    }
}

/// Owned push-constant-only internal compute pipeline (zero descriptor sets).
pub struct InternalComputePipeline {
    device: Arc<VulkanDevice>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    push_constant_bytes: u32,
}

impl InternalComputePipeline {
    /// Creates a compute pipeline from validated SPIR-V words and a single compute push-constant
    /// range `[0..push_constant_bytes)`.
    pub fn new(
        device: Arc<VulkanDevice>,
        spirv: &[u32],
        push_constant_bytes: u32,
    ) -> Result<Self, ReplayError> {
        let raw = device.raw();
        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_bytes)];
        let layout_ci = if push_constant_bytes > 0 {
            vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc_range)
        } else {
            vk::PipelineLayoutCreateInfo::default()
        };
        // SAFETY: `layout_ci` specifies a valid compute push-constant range.
        let layout = unsafe {
            raw.create_pipeline_layout(&layout_ci, None)
                .vk_ctx("vkCreatePipelineLayout(internal)")?
        };

        let module_ci = vk::ShaderModuleCreateInfo::default().code(spirv);
        // SAFETY: `spirv` is a validated Vulkan 1.3 SPIR-V module.
        let module = match unsafe { raw.create_shader_module(&module_ci, None) } {
            Ok(m) => m,
            Err(res) => {
                // SAFETY: Clean up `layout` on failure.
                unsafe { raw.destroy_pipeline_layout(layout, None) };
                return Err(ReplayError::vk("vkCreateShaderModule(internal)", res));
            }
        };

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let pipe_ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        // SAFETY: `module` and `layout` are valid and match the compute shader interface.
        let pipeline = match unsafe {
            raw.create_compute_pipelines(vk::PipelineCache::null(), &pipe_ci, None)
        } {
            Ok(mut pipes) => {
                // SAFETY: Shader module is no longer needed once pipeline creation returns.
                unsafe { raw.destroy_shader_module(module, None) };
                match pipes.pop() {
                    Some(p) => p,
                    None => {
                        // SAFETY: Clean up `layout` before returning error on empty pipeline vec.
                        unsafe { raw.destroy_pipeline_layout(layout, None) };
                        return Err(ReplayError::Shader(
                            "vkCreateComputePipelines returned empty vec".into(),
                        ));
                    }
                }
            }
            Err((_, res)) => {
                // SAFETY: Clean up `module` and `layout` on failure.
                unsafe {
                    raw.destroy_shader_module(module, None);
                    raw.destroy_pipeline_layout(layout, None);
                }
                return Err(ReplayError::vk("vkCreateComputePipelines(internal)", res));
            }
        };

        Ok(Self {
            device,
            layout,
            pipeline,
            push_constant_bytes,
        })
    }

    #[inline]
    pub fn pipeline(&self) -> vk::Pipeline {
        self.pipeline
    }

    #[inline]
    pub fn layout(&self) -> vk::PipelineLayout {
        self.layout
    }

    #[inline]
    pub fn push_constant_bytes(&self) -> u32 {
        self.push_constant_bytes
    }

    /// Binds this compute pipeline, pushes `push_bytes`, and dispatches `(gx, gy, gz)`.
    ///
    /// # Safety
    /// `cmd` must be in the recording state outside any dynamic rendering instance.
    pub unsafe fn dispatch(
        &self,
        cmd: vk::CommandBuffer,
        push_bytes: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        if gx == 0 || gy == 0 || gz == 0 {
            return;
        }
        let raw = self.device.raw();
        // SAFETY: Caller guarantees `cmd` is recording outside dynamic rendering.
        unsafe {
            raw.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            if !push_bytes.is_empty() {
                raw.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes,
                );
            }
            raw.cmd_dispatch(cmd, gx, gy, gz);
        }
    }
}

impl Drop for InternalComputePipeline {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: `self.pipeline` and `self.layout` belong to `self.device`.
        unsafe {
            raw.destroy_pipeline(self.pipeline, None);
            raw.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// Sub-allocated BDA slice inside a [`DeviceScratchPool`] chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchSlice {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub device_address: u64,
}

/// Timeline-recycled device-local BDA scratch pool shared across replay subsystems
/// (`indirect_clamp`, `quad_index_expand`, `rect_list_expand`, `predicate_reduce`,
/// `statistics_sum`, overlap-safe `CopyMemory`).
pub struct DeviceScratchPool {
    device: Arc<VulkanDevice>,
    chunk_bytes: u64,
    usage: vk::BufferUsageFlags,
    spare: Mutex<Vec<OwnedBdaBuffer>>,
}

impl DeviceScratchPool {
    /// Creates a reusable scratch pool with default chunk size (`2 MiB`).
    pub fn new(device: Arc<VulkanDevice>, chunk_bytes: u64) -> Self {
        let mut usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        if device.caps().conditional_rendering {
            usage |= vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
        }
        Self {
            device,
            chunk_bytes: chunk_bytes.max(64 * 1024),
            usage,
            spare: Mutex::new(Vec::new()),
        }
    }

    /// Acquires a new [`ScratchBatch`] whose chunks are recycled back to this pool on `Drop`
    /// (retain the [`ScratchBatch`] until the submission's timeline ticket completes).
    pub fn begin_batch(self: &Arc<Self>) -> ScratchBatch {
        ScratchBatch {
            pool: Arc::clone(self),
            chunks: Vec::new(),
            current_used: 0,
        }
    }

    fn acquire_chunk(&self, min_bytes: u64) -> Result<OwnedBdaBuffer, ReplayError> {
        {
            let mut spare = self.spare.lock();
            if let Some(pos) = spare.iter().position(|c| c.size() >= min_bytes) {
                return Ok(spare.swap_remove(pos));
            }
        }
        let alloc_bytes = min_bytes.max(self.chunk_bytes);
        OwnedBdaBuffer::new(
            Arc::clone(&self.device),
            alloc_bytes,
            self.usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )
    }

    fn return_chunks(&self, mut chunks: Vec<OwnedBdaBuffer>) {
        if chunks.is_empty() {
            return;
        }
        let mut spare = self.spare.lock();
        // Bound cached spare chunks so transient spikes don't retain unbounded VRAM.
        const MAX_SPARE_CHUNKS: usize = 32;
        for chunk in chunks.drain(..) {
            if spare.len() < MAX_SPARE_CHUNKS {
                spare.push(chunk);
            }
        }
    }

    /// Number of currently idle pooled chunks ready for zero-alloc reuse.
    pub fn spare_chunk_count(&self) -> usize {
        self.spare.lock().len()
    }
}

/// Submission-scoped bump sub-allocator backed by [`DeviceScratchPool`].
///
/// Hold this value until the GPU timeline ticket for the submission completes; dropping it
/// recycles every allocated chunk back to [`DeviceScratchPool`] with zero `vkFreeMemory` churn.
pub struct ScratchBatch {
    pool: Arc<DeviceScratchPool>,
    chunks: Vec<OwnedBdaBuffer>,
    current_used: u64,
}

impl ScratchBatch {
    /// Sub-allocates `size` bytes whose GPU device address is aligned to `align` (power of two, >= 4).
    pub fn alloc(&mut self, size: u64, align: u64) -> Result<ScratchSlice, ReplayError> {
        let size = size.max(4);
        let align = align.max(4).next_power_of_two();
        if let Some(cur) = self.chunks.last() {
            let base_bda = cur.device_address();
            let cur_bda = base_bda
                .checked_add(self.current_used)
                .ok_or_else(|| ReplayError::OutOfMemory("scratch BDA overflow".into()))?;
            if let Some(aligned_bda) = checked_align_up(cur_bda, align) {
                let offset = aligned_bda - base_bda;
                if let Some(end) = offset.checked_add(size)
                    && end <= cur.size()
                {
                    self.current_used = end;
                    return Ok(ScratchSlice {
                        buffer: cur.raw(),
                        offset,
                        size,
                        device_address: aligned_bda,
                    });
                }
            }
        }
        // Request extra headroom when `align > 256` so we can align `chunk.device_address()`.
        let pad = align.saturating_sub(1);
        let req_bytes = size
            .checked_add(pad)
            .ok_or_else(|| ReplayError::OutOfMemory("scratch allocation size overflow".into()))?;
        let chunk = self.pool.acquire_chunk(req_bytes)?;
        let base_bda = chunk.device_address();
        let aligned_bda = checked_align_up(base_bda, align)
            .ok_or_else(|| ReplayError::OutOfMemory("fresh scratch BDA alignment overflow".into()))?;
        let offset = aligned_bda - base_bda;
        let end = offset
            .checked_add(size)
            .filter(|&e| e <= chunk.size())
            .ok_or_else(|| ReplayError::OutOfMemory("fresh scratch chunk too small after alignment".into()))?;
        let slice = ScratchSlice {
            buffer: chunk.raw(),
            offset,
            size,
            device_address: aligned_bda,
        };
        self.chunks.push(chunk);
        self.current_used = end;
        Ok(slice)
    }

    /// Number of device scratch chunks leased by this batch.
    #[inline]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

impl Drop for ScratchBatch {
    fn drop(&mut self) {
        let chunks = std::mem::take(&mut self.chunks);
        self.pool.return_chunks(chunks);
    }
}

/// 32-byte uniform tail block bound at Set 1 Binding 0 on the `TailUbo128` tier (plan §3.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct TailUboData {
    /// Byte `0..8`: `heap_base` GPU BDA.
    pub heap_base: u64,
    /// Byte `8..16`: `code_base` GPU BDA.
    pub code_base: u64,
    /// Byte `16..24`: `--mesh-compute` output BDA / reserved.
    pub mesh_out_va: u64,
    /// Byte `24..28`: `user_pixel_mask` (4-bit `OMSetSampleMaskX` quad mask).
    pub user_pixel_mask: u32,
    /// Byte `28..32`: runtime flags / pad.
    pub flags: u32,
}

const _: () = {
    assert!(std::mem::size_of::<TailUboData>() == TAIL_UBO_BYTES as usize);
    assert!(std::mem::offset_of!(TailUboData, user_pixel_mask) == 24);
};

/// Persistent host-visible dynamic UBO ring backing Set 1 Binding 0 on `TailUbo128` devices.
///
/// Each slot is spaced by `align_up(32, minUniformBufferOffsetAlignment)` to satisfy
/// `VUID-vkCmdBindDescriptorSets-pDynamicOffsets-01971`.
pub struct TailUboRing {
    device: Arc<VulkanDevice>,
    buffer: OwnedBdaBuffer,
    pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    stride: u64,
    capacity: u32,
    next_slot: u32,
    used_in_epoch: u32,
}

impl TailUboRing {
    /// Allocates a [`TailUboRing`] and its single `UNIFORM_BUFFER_DYNAMIC` Set 1 descriptor set.
    ///
    /// # Safety
    /// `set1_layout` must be a valid `VkDescriptorSetLayout` created from `device` with a single
    /// `UNIFORM_BUFFER_DYNAMIC` binding at binding 0.
    pub unsafe fn new(
        device: Arc<VulkanDevice>,
        set1_layout: vk::DescriptorSetLayout,
        stride: u64,
        capacity: u32,
    ) -> Result<Self, ReplayError> {
        let capacity = capacity.max(1);
        let align = device.caps().min_uniform_buffer_offset_alignment.max(1);
        let stride = checked_align_up(stride.max(TAIL_UBO_BYTES), align).ok_or_else(|| {
            ReplayError::InvalidArgument("TailUboRing stride alignment overflow".into())
        })?;
        let total_bytes = stride
            .checked_mul(u64::from(capacity))
            .ok_or_else(|| ReplayError::InvalidArgument("TailUboRing byte size overflow".into()))?;

        let buffer = OwnedBdaBuffer::new(
            Arc::clone(&device),
            total_bytes,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT,
            true,
        )?;

        let raw = device.raw();
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .descriptor_count(1)];
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        // SAFETY: `pool_ci` requests 1 dynamic UBO descriptor set.
        let pool = unsafe {
            raw.create_descriptor_pool(&pool_ci, None)
                .vk_ctx("vkCreateDescriptorPool(TailUboRing)")?
        };

        let layouts = [set1_layout];
        let alloc_ci = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `set1_layout` is guaranteed valid by caller contract and matches `pool`.
        let descriptor_set = match unsafe { raw.allocate_descriptor_sets(&alloc_ci) } {
            Ok(mut sets) => match sets.pop() {
                Some(s) => s,
                None => {
                    // SAFETY: Clean up `pool` before returning error on empty vec.
                    unsafe { raw.destroy_descriptor_pool(pool, None) };
                    return Err(ReplayError::InvalidArgument(
                        "allocate_descriptor_sets returned empty".into(),
                    ));
                }
            },
            Err(res) => {
                // SAFETY: Clean up `pool` on failure.
                unsafe { raw.destroy_descriptor_pool(pool, None) };
                return Err(ReplayError::vk("vkAllocateDescriptorSets(TailUboRing)", res));
            }
        };

        let buf_info = [vk::DescriptorBufferInfo::default()
            .buffer(buffer.raw())
            .offset(0)
            .range(TAIL_UBO_BYTES)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .buffer_info(&buf_info)];
        // SAFETY: `descriptor_set` and `buffer` are live and `range == 32`.
        unsafe { raw.update_descriptor_sets(&write, &[]) };

        Ok(Self {
            device,
            buffer,
            pool,
            descriptor_set,
            stride,
            capacity,
            next_slot: 0,
            used_in_epoch: 0,
        })
    }

    /// Resets the in-flight slot counter after the GPU has completed prior submissions using
    /// this ring, allowing all `capacity` slots to be reused safely.
    #[inline]
    pub fn reset_epoch(&mut self) {
        self.used_in_epoch = 0;
    }

    /// Writes `data` into the next ring slot and returns the dynamic byte offset (`u32`).
    ///
    /// Returns [`ReplayError::OutOfMemory`] if `capacity` slots have already been consumed in the
    /// current epoch without [`Self::reset_epoch`], preventing silent overwrite of in-flight slots.
    pub fn push(&mut self, data: TailUboData) -> Result<u32, ReplayError> {
        if self.used_in_epoch >= self.capacity {
            return Err(ReplayError::OutOfMemory(format!(
                "TailUboRing exhausted ({} slots in flight; call reset_epoch after GPU retirement)",
                self.capacity
            )));
        }
        let slot = self.next_slot % self.capacity;
        self.next_slot = self.next_slot.wrapping_add(1);
        self.used_in_epoch += 1;
        let offset = u64::from(slot) * self.stride;
        // SAFETY: `TailUboData` is `#[repr(C)]` plain-old-data with no padding holes.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&data as *const TailUboData).cast::<u8>(),
                std::mem::size_of::<TailUboData>(),
            )
        };
        self.buffer.write_bytes(offset, bytes)?;
        u32::try_from(offset)
            .map_err(|_| ReplayError::InvalidArgument("TailUboRing dynamic offset overflow".into()))
    }

    #[inline]
    pub fn descriptor_set(&self) -> vk::DescriptorSet {
        self.descriptor_set
    }

    #[inline]
    pub fn stride(&self) -> u64 {
        self.stride
    }

    #[inline]
    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

impl Drop for TailUboRing {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: `self.pool` belongs to `self.device` and freeing it frees `self.descriptor_set`.
        unsafe {
            raw.destroy_descriptor_pool(self.pool, None);
        }
    }
}

/// Checked alignment of `value` up to a power-of-two `align` (returns `None` on `u64` overflow).
#[inline]
pub const fn checked_align_up(value: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        return Some(value);
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

/// Aligns `value` up to a power-of-two `align`, saturating at `u64::MAX` on overflow rather than
/// wrapping downward.
#[inline]
pub const fn align_up(value: u64, align: u64) -> u64 {
    match checked_align_up(value, align) {
        Some(v) => v,
        None => u64::MAX,
    }
}

/// Converts a `#[repr(C)]` POD value into a byte slice for `vkCmdPushConstants`.
#[inline]
pub(crate) fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    // SAFETY: Caller only passes `#[repr(C)]` POD push-constant structs with initialized fields.
    unsafe {
        std::slice::from_raw_parts(
            (val as *const T).cast::<c_void>().cast::<u8>(),
            std::mem::size_of::<T>(),
        )
    }
}

/// Queries `limits.maxComputeWorkGroupCount` from `device`'s physical device (clamped `>= 1`).
pub(crate) fn query_max_compute_workgroup_count(device: &VulkanDevice) -> [u32; 3] {
    // SAFETY: `device.physical_device()` is a valid handle belonging to `device.instance()`.
    let props = unsafe {
        device
            .instance()
            .raw()
            .get_physical_device_properties(device.physical_device())
    };
    let lim = props.limits.max_compute_work_group_count;
    [lim[0].max(1), lim[1].max(1), lim[2].max(1)]
}

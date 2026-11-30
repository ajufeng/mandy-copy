//! High-level Async-Compute GPU detile helper (`BdaStagingBuffer`, `GpuDetileHelper`,
//! `upload_tiled_subresource_gpu`, `upload_tiled_subresource_gpu_from_bda`) with timeline
//! semaphore pipelining into `QueueRole::Direct` `vkCmdCopyBufferToImage`.

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use vk_backend::{QueueRole, VulkanDevice};
use vk_memory::select_memory_type;
use vk_scheduler::{QueueTicket, SchedulerHandle, SubmitWork};

use crate::error::{TextureError, VkResultCtx};
use crate::gpu_detile::{
    GpuDetileBarrier, GpuDetileDispatch, GpuDetileParams, GpuDetilePipeline, GpuDetileSubresource,
};
use crate::layout::SurfaceLayout;
use crate::shadow::{post_transfer_sync, pre_transfer_dst_sync};
use crate::upload::{GpuTexture, required_linear_subresource_bytes};

/// Default GPU detile / upload wait timeout.
const DEFAULT_DETILE_WAIT: Duration = Duration::from_secs(10);

/// Host-visible, host-coherent BDA staging buffer usable across `Direct` and `AsyncCompute`
/// queues without queue-family ownership transfer hazards.
pub struct BdaStagingBuffer {
    device: Arc<VulkanDevice>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    device_address: u64,
    mapped: *mut u8,
}

// SAFETY: `BdaStagingBuffer` owns its Vulkan handles and mapped pointer exclusively.
unsafe impl Send for BdaStagingBuffer {}

impl BdaStagingBuffer {
    /// Allocates and maps a `HOST_VISIBLE | HOST_COHERENT` staging buffer preferring cached
    /// sysram (`HOST_CACHED`), suitable for GPU->CPU readback or general staging.
    pub fn new(
        device: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, TextureError> {
        Self::new_readback(device, size, usage)
    }

    /// Allocates and maps a CPU->GPU upload staging buffer preferring ReBAR
    /// (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`), falling back to
    /// `HOST_VISIBLE | HOST_COHERENT`.
    pub fn new_upload(
        device: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, TextureError> {
        let required =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let preferred = required | vk::MemoryPropertyFlags::DEVICE_LOCAL;
        Self::new_with_memory_preference(device, size, usage, required, preferred)
    }

    /// Allocates and maps a GPU->CPU readback staging buffer preferring cached coherent sysram
    /// (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`), falling back to
    /// `HOST_VISIBLE | HOST_COHERENT` (requiring `HOST_COHERENT` so no explicit invalidate is needed).
    pub fn new_readback(
        device: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, TextureError> {
        let required =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let preferred = required | vk::MemoryPropertyFlags::HOST_CACHED;
        Self::new_with_memory_preference(device, size, usage, required, preferred)
    }

    fn new_with_memory_preference(
        device: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<Self, TextureError> {
        if !device.caps().buffer_device_address {
            return Err(TextureError::InvalidLayout(
                "BdaStagingBuffer requires Vulkan 1.2 bufferDeviceAddress".into(),
            ));
        }
        let alloc_size = size
            .checked_next_multiple_of(4)
            .ok_or_else(|| {
                TextureError::InvalidLayout(format!(
                    "BdaStagingBuffer size {size} overflows 4-byte alignment"
                ))
            })?
            .max(16);
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let raw = device.raw();

        let direct_fam = device.queues().direct.family_index;
        let compute_fam = device.queues().async_compute.family_index;
        let families = [direct_fam, compute_fam];
        let mut ci = vk::BufferCreateInfo::default().size(alloc_size).usage(usage);
        if direct_fam != compute_fam {
            ci = ci
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families);
        } else {
            ci = ci.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }

        // SAFETY: `ci` has valid size, usage, and distinct queue family indices when concurrent.
        let buffer = unsafe { raw.create_buffer(&ci, None).vk_ctx("vkCreateBuffer(bda)")? };
        // SAFETY: `buffer` was created from `raw`.
        let req = unsafe { raw.get_buffer_memory_requirements(buffer) };

        let Some(mem_type) = select_memory_type(
            device.vulkan_memory_facts(),
            req.memory_type_bits,
            required,
            preferred,
            req.size,
        ) else {
            // SAFETY: Clean up `buffer` before returning OOM error.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err(TextureError::OutOfMemory(
                "no HOST_VISIBLE | HOST_COHERENT memory type for BdaStagingBuffer".into(),
            ));
        };

        let mut flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type)
            .push_next(&mut flags_info);
        // SAFETY: `mem_type` satisfies `req` and `bufferDeviceAddress` is enabled on `device`.
        let memory = match unsafe { raw.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(result) => {
                // SAFETY: Clean up `buffer` on allocation failure.
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(TextureError::Vulkan {
                    op: "vkAllocateMemory(bda_staging)",
                    result,
                });
            }
        };

        // SAFETY: `memory` satisfies `buffer` requirements.
        if let Err(result) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up `buffer` and `memory` on bind failure.
            unsafe {
                raw.destroy_buffer(buffer, None);
                raw.free_memory(memory, None);
            }
            return Err(TextureError::Vulkan {
                op: "vkBindBufferMemory(bda_staging)",
                result,
            });
        }

        // SAFETY: `memory` is `HOST_VISIBLE | HOST_COHERENT` with size `>= alloc_size`.
        let mapped =
            match unsafe { raw.map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty()) } {
                Ok(ptr) => ptr.cast::<u8>(),
                Err(result) => {
                    // SAFETY: Clean up `buffer` and `memory` on map failure.
                    unsafe {
                        raw.destroy_buffer(buffer, None);
                        raw.free_memory(memory, None);
                    }
                    return Err(TextureError::Vulkan {
                        op: "vkMapMemory(bda_staging)",
                        result,
                    });
                }
            };

        let addr_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: `buffer` has `SHADER_DEVICE_ADDRESS` usage and `DEVICE_ADDRESS` memory flag.
        let device_address = unsafe { raw.get_buffer_device_address(&addr_info) };

        Ok(Self {
            device,
            buffer,
            memory,
            size: alloc_size,
            device_address,
            mapped,
        })
    }

    /// Returns the raw `vk::Buffer` handle.
    #[inline]
    pub fn raw(&self) -> vk::Buffer {
        self.buffer
    }

    /// Returns the 64-bit buffer device address (BDA).
    #[inline]
    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    /// Returns the allocated byte capacity (`>= 16`, 4-byte aligned).
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Copies `data` into the mapped buffer starting at offset `0`.
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<(), TextureError> {
        if (data.len() as u64) > self.size {
            return Err(TextureError::BufferTooSmall {
                required: data.len(),
                actual: self.size as usize,
            });
        }
        if !data.is_empty() {
            // SAFETY: `self.mapped` points to `self.size` valid host-coherent bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped, data.len());
            }
        }
        Ok(())
    }

    /// Reads `len` bytes from offset `0` of the mapped buffer.
    pub fn read_bytes(&self, len: usize) -> Result<Vec<u8>, TextureError> {
        if (len as u64) > self.size {
            return Err(TextureError::BufferTooSmall {
                required: len,
                actual: self.size as usize,
            });
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            // SAFETY: `self.mapped` points to `self.size` valid host-coherent bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(self.mapped, out.as_mut_ptr(), len);
            }
        }
        Ok(out)
    }

    /// Returns a read-only slice over the first `len` bytes of the mapped staging buffer.
    pub(crate) fn as_slice(&self, len: usize) -> &[u8] {
        assert!((len as u64) <= self.size, "BdaStagingBuffer::as_slice out of bounds");
        // SAFETY: `self.mapped` is mapped for `self.size >= len` coherent bytes.
        unsafe { std::slice::from_raw_parts(self.mapped, len) }
    }

    /// Returns a mutable slice over the first `len` bytes of the mapped staging buffer.
    pub(crate) fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        assert!((len as u64) <= self.size, "BdaStagingBuffer::as_mut_slice out of bounds");
        // SAFETY: `&mut self` guarantees exclusive access to `self.mapped[..len]`.
        unsafe { std::slice::from_raw_parts_mut(self.mapped, len) }
    }
}

impl Drop for BdaStagingBuffer {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: `memory` is mapped and both `buffer` and `memory` belong to `self.device`.
        unsafe {
            raw.unmap_memory(self.memory);
            raw.destroy_buffer(self.buffer, None);
            raw.free_memory(self.memory, None);
        }
    }
}

/// High-level GPU Xbox texture detiling & upload helper owning a [`GpuDetilePipeline`].
pub struct GpuDetileHelper {
    device: Arc<VulkanDevice>,
    pipeline: GpuDetilePipeline,
}

impl GpuDetileHelper {
    /// Creates a new [`GpuDetileHelper`] and compiles the pure-BDA detile compute pipeline.
    pub fn new(device: Arc<VulkanDevice>) -> Result<Self, TextureError> {
        let pipeline = GpuDetilePipeline::new(Arc::clone(&device))?;
        Ok(Self { device, pipeline })
    }

    /// Returns a shared reference to the underlying [`GpuDetilePipeline`].
    #[inline]
    pub fn pipeline(&self) -> &GpuDetilePipeline {
        &self.pipeline
    }

    /// Returns a mutable reference to the underlying [`GpuDetilePipeline`].
    #[inline]
    pub fn pipeline_mut(&mut self) -> &mut GpuDetilePipeline {
        &mut self.pipeline
    }

    /// Detiles `subresource` from `tiled_surface` on `QueueRole::AsyncCompute` and returns the
    /// exact tightly-packed linear bytes.
    pub fn detile_subresource_gpu(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        tiled_surface: &[u8],
        subresource: GpuDetileSubresource,
    ) -> Result<Vec<u8>, TextureError> {
        self.detile_subresource_gpu_with_max_groups(
            scheduler,
            layout,
            tiled_surface,
            subresource,
            self.pipeline.max_workgroup_count_x(),
        )
    }

    /// Same as [`Self::detile_subresource_gpu`], capping each dispatch chunk to `max_groups_x`
    /// workgroups (useful for exercising `maxComputeWorkGroupCount` chunking).
    pub fn detile_subresource_gpu_with_max_groups(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        tiled_surface: &[u8],
        subresource: GpuDetileSubresource,
        max_groups_x: u32,
    ) -> Result<Vec<u8>, TextureError> {
        let (_linear_bytes, req_dst) = GpuDetileParams::validate_subresource_input(
            layout,
            subresource,
            tiled_surface.len() as u64,
        )?;

        let mut src_buf = BdaStagingBuffer::new_upload(
            Arc::clone(&self.device),
            tiled_surface.len() as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;
        src_buf.write_bytes(tiled_surface)?;

        let dst_buf = BdaStagingBuffer::new_readback(
            Arc::clone(&self.device),
            req_dst,
            vk::BufferUsageFlags::STORAGE_BUFFER,
        )?;

        let params = GpuDetileParams::from_subresource(
            layout,
            subresource,
            src_buf.device_address(),
            tiled_surface.len() as u64,
            dst_buf.device_address(),
            dst_buf.size(),
        )?;
        let dispatch = GpuDetileDispatch::with_barrier(params, GpuDetileBarrier::HostRead);

        let shot = RoleOneShotCmd::begin(Arc::clone(&self.device), QueueRole::AsyncCompute)?;
        // SAFETY: `shot.cmd` is recording on `AsyncCompute` and `src_buf`/`dst_buf` remain live
        // until `wait_ticket` completes.
        unsafe {
            self.pipeline
                .record_detile_with_max_groups(shot.cmd, &dispatch, max_groups_x)?;
        }
        let ticket =
            shot.finish_and_submit(scheduler, vk::PipelineStageFlags2::COMPUTE_SHADER, None)?;
        let wait_res = wait_ticket_or_drain(&self.device, scheduler, ticket);
        drop(shot);
        wait_res?;

        let out = dst_buf.read_bytes(params.linear_bytes as usize)?;
        drop(dst_buf);
        drop(src_buf);
        Ok(out)
    }

    /// Detiles `subresource` from host `tiled_surface` bytes on `QueueRole::AsyncCompute` and
    /// uploads it into `texture` via `vkCmdCopyBufferToImage` on `QueueRole::Direct` with exact
    /// timeline-semaphore + `sync2` barriers.
    pub fn upload_tiled_subresource_gpu(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        tiled_surface: &[u8],
        texture: &mut GpuTexture,
        subresource: GpuDetileSubresource,
        target_layout: vk::ImageLayout,
    ) -> Result<(), TextureError> {
        upload_tiled_subresource_gpu(
            &self.device,
            scheduler,
            &self.pipeline,
            layout,
            tiled_surface,
            texture,
            subresource,
            target_layout,
        )
    }

    /// Detiles `subresource` directly from a live GPU tiled surface BDA (`src_bda`) on
    /// `QueueRole::AsyncCompute` and uploads it into `texture` via `vkCmdCopyBufferToImage` on
    /// `QueueRole::Direct`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_tiled_subresource_gpu_from_bda(
        &self,
        scheduler: &SchedulerHandle,
        layout: &SurfaceLayout,
        src_bda: u64,
        src_size_bytes: u64,
        texture: &mut GpuTexture,
        subresource: GpuDetileSubresource,
        target_layout: vk::ImageLayout,
    ) -> Result<(), TextureError> {
        upload_tiled_subresource_gpu_from_bda(
            &self.device,
            scheduler,
            &self.pipeline,
            layout,
            src_bda,
            src_size_bytes,
            texture,
            subresource,
            target_layout,
        )
    }
}

/// Detiles `subresource` from host `tiled_surface` bytes on `QueueRole::AsyncCompute` into a
/// linear BDA staging buffer and executes `vkCmdCopyBufferToImage` into `texture` on
/// `QueueRole::Direct` with exact timeline-semaphore and `synchronization2` barriers.
#[allow(clippy::too_many_arguments)]
pub fn upload_tiled_subresource_gpu(
    device: &Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
    pipeline: &GpuDetilePipeline,
    layout: &SurfaceLayout,
    tiled_surface: &[u8],
    texture: &mut GpuTexture,
    subresource: GpuDetileSubresource,
    target_layout: vk::ImageLayout,
) -> Result<(), TextureError> {
    let (_aspect, _old_layout, _extent, required_img_bytes) =
        validate_upload_target_texture(texture, subresource)?;
    let (linear_bytes, _req_dst) = GpuDetileParams::validate_subresource_input(
        layout,
        subresource,
        tiled_surface.len() as u64,
    )?;
    if (linear_bytes as usize) < required_img_bytes {
        return Err(TextureError::BufferTooSmall {
            required: required_img_bytes,
            actual: linear_bytes as usize,
        });
    }

    let mut src_buf = BdaStagingBuffer::new_upload(
        Arc::clone(device),
        tiled_surface.len() as u64,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    src_buf.write_bytes(tiled_surface)?;
    upload_tiled_subresource_gpu_from_bda(
        device,
        scheduler,
        pipeline,
        layout,
        src_buf.device_address(),
        tiled_surface.len() as u64,
        texture,
        subresource,
        target_layout,
    )
}

/// Validates target [`GpuTexture`] sample count, single-aspect mask, subresource bounds, and
/// required tightly-packed linear byte count before allocating any GPU staging buffers.
fn validate_upload_target_texture(
    texture: &GpuTexture,
    subresource: GpuDetileSubresource,
) -> Result<(vk::ImageAspectFlags, vk::ImageLayout, vk::Extent3D, usize), TextureError> {
    if texture.samples() != vk::SampleCountFlags::TYPE_1 {
        return Err(TextureError::InvalidSubresource(format!(
            "GPU detile upload requires sample count 1 (got {:?})",
            texture.samples()
        )));
    }
    let aspect = texture.aspect_mask();
    if aspect.as_raw().count_ones() != 1 {
        return Err(TextureError::InvalidSubresource(format!(
            "GPU detile upload requires exactly one aspect bit (got {aspect:?})"
        )));
    }
    let old_layout = texture.subresource_layout(subresource.mip, subresource.array_layer)?;
    let extent = texture.mip_extent(subresource.mip);
    let required_img_bytes = required_linear_subresource_bytes(texture.format(), extent)?;
    Ok((aspect, old_layout, extent, required_img_bytes))
}

/// Detiles `subresource` directly from a live GPU tiled surface BDA (`src_bda`) on
/// `QueueRole::AsyncCompute` into a linear staging buffer, then pipelines via Vulkan 1.3
/// timeline semaphore into `vkCmdCopyBufferToImage` on `QueueRole::Direct` with exact `sync2`
/// image layout transitions.
#[allow(clippy::too_many_arguments)]
pub fn upload_tiled_subresource_gpu_from_bda(
    device: &Arc<VulkanDevice>,
    scheduler: &SchedulerHandle,
    pipeline: &GpuDetilePipeline,
    layout: &SurfaceLayout,
    src_bda: u64,
    src_size_bytes: u64,
    texture: &mut GpuTexture,
    subresource: GpuDetileSubresource,
    target_layout: vk::ImageLayout,
) -> Result<(), TextureError> {
    let (aspect, old_layout, extent, required_img_bytes) =
        validate_upload_target_texture(texture, subresource)?;
    let (linear_bytes, req_dst) =
        GpuDetileParams::validate_subresource_input(layout, subresource, src_size_bytes)?;
    if src_bda == 0 || (src_bda & 3) != 0 {
        return Err(TextureError::InvalidLayout(format!(
            "src_bda {src_bda:#x} must be non-zero and 4-byte aligned"
        )));
    }
    if (linear_bytes as usize) < required_img_bytes {
        return Err(TextureError::BufferTooSmall {
            required: required_img_bytes,
            actual: linear_bytes as usize,
        });
    }

    let mip = subresource.mip;
    let array_layer = subresource.array_layer;
    let dst_staging = BdaStagingBuffer::new_upload(
        Arc::clone(device),
        req_dst,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
    )?;

    let params = GpuDetileParams::from_subresource(
        layout,
        subresource,
        src_bda,
        src_size_bytes,
        dst_staging.device_address(),
        dst_staging.size(),
    )?;

    // 1. Detile on `QueueRole::AsyncCompute` and signal timeline at `COMPUTE_SHADER`.
    let compute_shot = RoleOneShotCmd::begin(Arc::clone(device), QueueRole::AsyncCompute)?;
    let dispatch = GpuDetileDispatch::with_barrier(params, GpuDetileBarrier::None);
    // SAFETY: `compute_shot.cmd` is recording on `AsyncCompute` and `src_bda` + `dst_staging`
    // remain live until GPU completion.
    unsafe {
        pipeline.record_detile(compute_shot.cmd, &dispatch)?;
    }
    let compute_ticket =
        compute_shot.finish_and_submit(scheduler, vk::PipelineStageFlags2::COMPUTE_SHADER, None)?;

    // 2. Copy linear staging buffer into optimal `texture` on `QueueRole::Direct`, waiting on
    //    `compute_ticket` at `COPY` via Vulkan 1.3 timeline semaphore (zero CPU stall between
    //    detile and upload, zero SyncVal hazards).
    let direct_shot = match RoleOneShotCmd::begin(Arc::clone(device), QueueRole::Direct) {
        Ok(s) => s,
        Err(err) => {
            let _ = wait_ticket_or_drain(device, scheduler, compute_ticket);
            return Err(err);
        }
    };
    let raw = device.raw();
    let range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .base_mip_level(mip)
        .level_count(1)
        .base_array_layer(array_layer)
        .layer_count(1);

    let (src_stage, src_access) = pre_transfer_dst_sync(old_layout);
    let to_dst = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(old_layout)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(texture.raw())
        .subresource_range(range)];
    let dep1 = vk::DependencyInfo::default().image_memory_barriers(&to_dst);
    // SAFETY: `direct_shot.cmd` is recording and `texture` is live.
    unsafe {
        raw.cmd_pipeline_barrier2(direct_shot.cmd, &dep1);
    }

    let copy_region = [vk::BufferImageCopy::default()
        .buffer_offset(0)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect)
                .mip_level(mip)
                .base_array_layer(array_layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D::default())
        .image_extent(extent)];
    // SAFETY: `dst_staging` holds the detiled linear bytes and `texture` is in
    // `TRANSFER_DST_OPTIMAL`.
    unsafe {
        raw.cmd_copy_buffer_to_image(
            direct_shot.cmd,
            dst_staging.raw(),
            texture.raw(),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &copy_region,
        );
    }

    let (post_stage, post_access) = post_transfer_sync(target_layout);
    let to_target = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(post_stage)
        .dst_access_mask(post_access)
        .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .new_layout(target_layout)
        .image(texture.raw())
        .subresource_range(range)];
    let dep2 = vk::DependencyInfo::default().image_memory_barriers(&to_target);
    // SAFETY: `direct_shot.cmd` is recording and `texture` is live.
    unsafe {
        raw.cmd_pipeline_barrier2(direct_shot.cmd, &dep2);
    }

    let direct_ticket = match direct_shot.finish_and_submit(
        scheduler,
        vk::PipelineStageFlags2::ALL_COMMANDS,
        Some((compute_ticket, vk::PipelineStageFlags2::COPY)),
    ) {
        Ok(t) => t,
        Err(err) => {
            let _ = wait_ticket_or_drain(device, scheduler, compute_ticket);
            return Err(err);
        }
    };

    let wait_res = wait_ticket_or_drain(device, scheduler, direct_ticket);
    drop(direct_shot);
    drop(compute_shot);
    drop(dst_staging);
    wait_res?;

    texture.set_subresource_layout(mip, array_layer, target_layout)?;
    Ok(())
}

/// RAII one-shot command pool + single primary command buffer bound to one [`QueueRole`].
struct RoleOneShotCmd {
    device: Arc<VulkanDevice>,
    role: QueueRole,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

impl RoleOneShotCmd {
    fn begin(device: Arc<VulkanDevice>, role: QueueRole) -> Result<Self, TextureError> {
        let raw = device.raw();
        let family = device.queues().by_role(role).family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        // SAFETY: `family` is a valid queue family index for `role` on `device`.
        let pool = unsafe {
            raw.create_command_pool(&pool_ci, None)
                .vk_ctx("vkCreateCommandPool(gpu_detile)")?
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was created from `raw`.
        let cmd = match unsafe { raw.allocate_command_buffers(&alloc_ci) } {
            Ok(mut v) => v.remove(0),
            Err(result) => {
                // SAFETY: Clean up `pool` on allocation failure.
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(TextureError::Vulkan {
                    op: "vkAllocateCommandBuffers(gpu_detile)",
                    result,
                });
            }
        };
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is newly allocated in initial state.
        if let Err(result) = unsafe { raw.begin_command_buffer(cmd, &begin_ci) } {
            // SAFETY: Clean up `pool` on begin failure.
            unsafe { raw.destroy_command_pool(pool, None) };
            return Err(TextureError::Vulkan {
                op: "vkBeginCommandBuffer(gpu_detile)",
                result,
            });
        }
        Ok(Self {
            device,
            role,
            pool,
            cmd,
        })
    }

    fn finish_and_submit(
        &self,
        scheduler: &SchedulerHandle,
        signal_stage_mask: vk::PipelineStageFlags2,
        wait: Option<(QueueTicket, vk::PipelineStageFlags2)>,
    ) -> Result<QueueTicket, TextureError> {
        let raw = self.device.raw();
        // SAFETY: `self.cmd` is in recording state.
        unsafe {
            raw.end_command_buffer(self.cmd)
                .vk_ctx("vkEndCommandBuffer(gpu_detile)")?;
        }
        let mut work = SubmitWork::from_command_buffer(self.cmd);
        work.signal_stage_mask = signal_stage_mask;
        if let Some((ticket, stage)) = wait {
            work.extra_waits.add(ticket, stage);
        }
        // SAFETY: `self.cmd` is an executable primary command buffer allocated for `self.role`,
        // and callers keep `self` alive until the returned ticket retires (or `device.wait_idle`).
        let receipt = unsafe { scheduler.submit(self.role, work)? };
        match receipt.wait() {
            Ok(outcome) => Ok(outcome.ticket),
            Err(err) => {
                // `self.cmd` was already enqueued on `scheduler` and may be in flight on the GPU;
                // drain before callers drop `RoleOneShotCmd` and `BdaStagingBuffer` to prevent UAF.
                let _ = self.device.wait_idle();
                Err(TextureError::Scheduler(err))
            }
        }
    }
}

impl Drop for RoleOneShotCmd {
    fn drop(&mut self) {
        // SAFETY: GPU execution has retired (or never started); destroying `pool` frees `cmd`.
        unsafe {
            self.device.raw().destroy_command_pool(self.pool, None);
        }
    }
}

fn wait_ticket_or_drain(
    device: &VulkanDevice,
    scheduler: &SchedulerHandle,
    ticket: QueueTicket,
) -> Result<(), TextureError> {
    let res = match scheduler.wait_ticket(ticket, DEFAULT_DETILE_WAIT) {
        Ok(true) => Ok(()),
        Ok(false) => Err(TextureError::Vulkan {
            op: "wait_ticket(gpu_detile)",
            result: vk::Result::TIMEOUT,
        }),
        Err(err) => Err(TextureError::Scheduler(err)),
    };
    if res.is_err() {
        let _ = device.wait_idle();
    }
    res
}

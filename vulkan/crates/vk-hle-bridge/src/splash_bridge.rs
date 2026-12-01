//! GPU-resident Xbox package splash image upload and black-frame startup handoff helper for
//! [`crate::present_bridge::PresentBridge`].
//!
//! Displays the package's declared splash art (`MicrosoftGame.Config` `SplashScreenImage` or
//! `appxmanifest.xml` `SplashScreen/@Image`) immediately on boot and holds it across all initial
//! all-black title `PresentX` frames until the title produces its first non-black composed frame,
//! then releases all splash GPU resources permanently with zero steady-state overhead.

use std::ptr;
use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;
use vk_present::{PackageSplashImage, PlaneDesc, ScalingMode, SurfaceExtent, TransferFunction};
use vk_scheduler::SubmitGate;

use crate::compile_gate_adapter::PipelineSubmitGate;
use crate::error::BridgeError;

/// Minimum IEEE 754 binary16 magnitude (ignoring sign bit) treated as non-black RGB
/// (`0x1800` ≈ `0.00195` ≈ `0.5 / 255`), safely above subnormal/rounding noise and well below
/// any visible 8-bit color value (`1 / 255` ≈ `0x1C04`).
const F16_NONBLACK_THRESHOLD: u16 = 0x1800;

fn map_vk_err(op: &str, r: vk::Result) -> BridgeError {
    if r == vk::Result::ERROR_DEVICE_LOST {
        BridgeError::DeviceLost(format!("{op}: {r:?}"))
    } else {
        BridgeError::InvalidArgument(format!("{op}: {r:?}"))
    }
}

fn find_memory_type(
    device: &VulkanDevice,
    type_bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    // SAFETY: `physical_device` is valid for the lifetime of `device`.
    let mem_props = unsafe {
        device
            .instance()
            .raw()
            .get_physical_device_memory_properties(device.physical_device())
    };
    (0..mem_props.memory_type_count).find(|&i| {
        (type_bits & (1u32 << i)) != 0
            && mem_props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}

struct InspectBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *const u8,
    capacity: usize,
}

// SAFETY: Exclusively owned behind `PresentBridge::startup_splash` mutex; never dereferenced
// concurrently with GPU writes (synchronized via `inspect_fence`).
unsafe impl Send for InspectBuffer {}

/// GPU-resident package splash texture and transient startup black-frame inspection resources.
pub(crate) struct StartupSplash {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    view: vk::ImageView,
    extent: SurfaceExtent,
    inspect_fence: vk::Fence,
    inspect_fence_pending: bool,
    inspect_buf: Option<InspectBuffer>,
    last_splash_timeline: Option<(vk::Semaphore, u64)>,
}

// SAFETY: All Vulkan handles and mapped pointer are owned exclusively by `StartupSplash` behind
// a mutex and synchronized with GPU work via `inspect_fence` and `last_splash_timeline`.
unsafe impl Send for StartupSplash {}

impl StartupSplash {
    /// Uploads `img` (`RGBA8`) into a `SHADER_READ_ONLY_OPTIMAL` GPU texture ready for
    /// [`vk_present::PresentComposer`].
    pub(crate) fn upload(
        device: Arc<VulkanDevice>,
        submit_gate: &Arc<PipelineSubmitGate>,
        img: &PackageSplashImage,
    ) -> Result<Self, BridgeError> {
        let expected_len = (img.width as usize)
            .checked_mul(img.height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| BridgeError::InvalidArgument("splash image byte size overflow".into()))?;
        if img.width == 0 || img.height == 0 || img.rgba.len() < expected_len {
            return Err(BridgeError::InvalidArgument(
                "invalid splash image dimensions or pixel buffer".into(),
            ));
        }

        let raw = device.raw();
        let img_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: img.width,
                height: img.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: `device` is valid and `img_ci` has non-zero 2D extent.
        let image = unsafe {
            raw.create_image(&img_ci, None)
                .map_err(|r| map_vk_err("vkCreateImage(splash)", r))?
        };
        // SAFETY: `image` was just created from `device`.
        let img_req = unsafe { raw.get_image_memory_requirements(image) };
        let img_mem_type = find_memory_type(
            &device,
            img_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .or_else(|| find_memory_type(&device, img_req.memory_type_bits, vk::MemoryPropertyFlags::empty()))
        .ok_or_else(|| {
            // SAFETY: Roll back `image` on allocation failure.
            unsafe { raw.destroy_image(image, None) };
            BridgeError::InvalidArgument("no suitable memory type for splash image".into())
        })?;
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(img_req.size)
            .memory_type_index(img_mem_type);
        // SAFETY: `alloc_ci` matches `img_req`.
        let image_memory = match unsafe { raw.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: Roll back `image` on allocation failure.
                unsafe { raw.destroy_image(image, None) };
                return Err(map_vk_err("vkAllocateMemory(splash)", r));
            }
        };
        // SAFETY: Binding fresh `image_memory` at offset 0 to `image`.
        if let Err(r) = unsafe { raw.bind_image_memory(image, image_memory, 0) } {
            // SAFETY: Clean up `image` and `image_memory`.
            unsafe {
                raw.destroy_image(image, None);
                raw.free_memory(image_memory, None);
            }
            return Err(map_vk_err("vkBindImageMemory(splash)", r));
        }

        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        // SAFETY: `image` is bound and matches `R8G8B8A8_UNORM`.
        let view = match unsafe { raw.create_image_view(&view_ci, None) } {
            Ok(v) => v,
            Err(r) => {
                // SAFETY: Clean up `image` and `image_memory`.
                unsafe {
                    raw.destroy_image(image, None);
                    raw.free_memory(image_memory, None);
                }
                return Err(map_vk_err("vkCreateImageView(splash)", r));
            }
        };

        let fence_ci = vk::FenceCreateInfo::default();
        // SAFETY: Creating unsignaled fence for startup inspection.
        let inspect_fence = match unsafe { raw.create_fence(&fence_ci, None) } {
            Ok(f) => f,
            Err(r) => {
                // SAFETY: Clean up splash image resources on failure.
                unsafe {
                    raw.destroy_image_view(view, None);
                    raw.destroy_image(image, None);
                    raw.free_memory(image_memory, None);
                }
                return Err(map_vk_err("vkCreateFence(splash)", r));
            }
        };

        let mut splash = Self {
            device: Arc::clone(&device),
            image,
            image_memory,
            view,
            extent: SurfaceExtent::new(img.width, img.height),
            inspect_fence,
            inspect_fence_pending: false,
            inspect_buf: None,
            last_splash_timeline: None,
        };

        // Upload RGBA pixels via transient staging buffer + one-shot command buffer.
        splash.upload_rgba_pixels(submit_gate, &img.rgba[..expected_len])?;
        Ok(splash)
    }

    fn upload_rgba_pixels(
        &mut self,
        submit_gate: &Arc<PipelineSubmitGate>,
        rgba: &[u8],
    ) -> Result<(), BridgeError> {
        let device = Arc::clone(&self.device);
        let raw = device.raw();
        let size = rgba.len() as vk::DeviceSize;
        let buf_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid non-zero staging buffer create info.
        let staging = unsafe {
            raw.create_buffer(&buf_ci, None)
                .map_err(|r| map_vk_err("vkCreateBuffer(splash_stage)", r))?
        };
        // SAFETY: `staging` was just created.
        let req = unsafe { raw.get_buffer_memory_requirements(staging) };
        let mem_type = find_memory_type(
            &self.device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or_else(|| {
            // SAFETY: Clean up `staging`.
            unsafe { raw.destroy_buffer(staging, None) };
            BridgeError::InvalidArgument("no HOST_VISIBLE|HOST_COHERENT memory for splash staging".into())
        })?;
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_ci` matches `req`.
        let stage_mem = match unsafe { raw.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: Clean up `staging`.
                unsafe { raw.destroy_buffer(staging, None) };
                return Err(map_vk_err("vkAllocateMemory(splash_stage)", r));
            }
        };

        let cleanup_stage = || {
            // SAFETY: Destroying transient staging buffer and memory after GPU upload finishes.
            unsafe {
                raw.destroy_buffer(staging, None);
                raw.free_memory(stage_mem, None);
            }
        };

        // SAFETY: Binding fresh `stage_mem` to `staging`.
        if let Err(r) = unsafe { raw.bind_buffer_memory(staging, stage_mem, 0) } {
            cleanup_stage();
            return Err(map_vk_err("vkBindBufferMemory(splash_stage)", r));
        }
        // SAFETY: Mapping `stage_mem` (HOST_VISIBLE | HOST_COHERENT) to copy `rgba`.
        let mapped = match unsafe { raw.map_memory(stage_mem, 0, size, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p,
            Err(r) => {
                cleanup_stage();
                return Err(map_vk_err("vkMapMemory(splash_stage)", r));
            }
        };
        // SAFETY: `mapped` holds at least `rgba.len()` writable bytes.
        unsafe {
            ptr::copy_nonoverlapping(rgba.as_ptr(), mapped.cast::<u8>(), rgba.len());
            raw.unmap_memory(stage_mem);
        }

        let direct_q = &device.queues().direct;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(direct_q.family_index);
        // SAFETY: Creating transient upload command pool on direct queue family.
        let pool = match unsafe { raw.create_command_pool(&pool_ci, None) } {
            Ok(p) => p,
            Err(r) => {
                cleanup_stage();
                return Err(map_vk_err("vkCreateCommandPool(splash_upload)", r));
            }
        };
        let alloc_cmd = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was just created above on `direct` queue family.
        let cmd = match unsafe { raw.allocate_command_buffers(&alloc_cmd) } {
            Ok(v) => v[0],
            Err(r) => {
                // SAFETY: Clean up pool and staging on allocation error.
                unsafe { raw.destroy_command_pool(pool, None) };
                cleanup_stage();
                return Err(map_vk_err("vkAllocateCommandBuffers(splash_upload)", r));
            }
        };

        let color_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let record_and_submit: Result<(), BridgeError> = (|| {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: `cmd` is freshly allocated.
            unsafe {
                raw.begin_command_buffer(cmd, &begin)
                    .map_err(|r| map_vk_err("vkBeginCommandBuffer(splash_upload)", r))?;
            }
            let to_dst = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .image(self.image)
                .subresource_range(color_range)];
            let dep_dst = vk::DependencyInfo::default().image_memory_barriers(&to_dst);
            let region = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_offset(vk::Offset3D::default())
                .image_extent(vk::Extent3D {
                    width: self.extent.width,
                    height: self.extent.height,
                    depth: 1,
                })];
            let to_read = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(self.image)
                .subresource_range(color_range)];
            let dep_read = vk::DependencyInfo::default().image_memory_barriers(&to_read);
            // SAFETY: Recording upload barrier -> copy -> shader-read barrier on `cmd`.
            unsafe {
                raw.cmd_pipeline_barrier2(cmd, &dep_dst);
                raw.cmd_copy_buffer_to_image(
                    cmd,
                    staging,
                    self.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
                raw.cmd_pipeline_barrier2(cmd, &dep_read);
                raw.end_command_buffer(cmd)
                    .map_err(|r| map_vk_err("vkEndCommandBuffer(splash_upload)", r))?;
            }

            let cmd_infos = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let submit = vk::SubmitInfo2::default().command_buffer_infos(&cmd_infos);
            {
                let _gate = submit_gate.enter_submit();
                direct_q
                    .with_exec_lock(|vk_q| {
                        // SAFETY: `cmd`, `staging`, and `self.image` stay alive until `inspect_fence` retires.
                        unsafe { raw.queue_submit2(vk_q, &[submit], self.inspect_fence) }
                    })
                    .map_err(|r| map_vk_err("vkQueueSubmit2(splash_upload)", r))?;
            }
            self.note_inspect_fence_submitted();
            self.wait_and_reset_inspect_fence()?;
            Ok(())
        })();

        // Ensure any in-flight upload has retired (even if `wait_and_reset_inspect_fence` errored)
        // before freeing transient `pool` and `staging`/`stage_mem`.
        let _ = self.wait_and_reset_inspect_fence();
        // SAFETY: `inspect_fence` retired (or submit never queued), so `pool` and `staging` are idle.
        unsafe { raw.destroy_command_pool(pool, None) };
        cleanup_stage();
        record_and_submit
    }

    /// Returns a [`PlaneDesc`] describing this splash image (`PreserveAspectFit`, `SdrSrgb`).
    pub(crate) fn plane_desc(&self) -> PlaneDesc {
        PlaneDesc {
            image: self.image,
            view: self.view,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: self.extent,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            source_rect: None,
            scaling: ScalingMode::PreserveAspectFit,
            point_filter: false,
            input_transfer: TransferFunction::SdrSrgb,
            straight_alpha: false,
        }
    }

    /// Returns the fence used to synchronize startup black-frame inspection.
    #[inline]
    pub(crate) const fn inspect_fence(&self) -> vk::Fence {
        self.inspect_fence
    }

    /// Marks `inspect_fence` as submitted and pending retirement on the GPU.
    #[inline]
    pub(crate) fn note_inspect_fence_submitted(&mut self) {
        self.inspect_fence_pending = true;
    }

    /// Waits until a pending `inspect_fence` submission retires on the GPU (retrying across 5 s
    /// timeouts during cold shader-compile bursts, with a `vkDeviceWaitIdle` fallback on unexpected
    /// errors) and resets the fence cleanly before returning.
    pub(crate) fn wait_and_reset_inspect_fence(&mut self) -> Result<(), BridgeError> {
        if !self.inspect_fence_pending {
            return Ok(());
        }
        let raw = self.device.raw();
        let wait_res = loop {
            // SAFETY: `inspect_fence` was submitted on `direct_q` and is still live.
            match unsafe { raw.wait_for_fences(&[self.inspect_fence], true, 5_000_000_000) } {
                Ok(()) => break Ok(()),
                Err(vk::Result::TIMEOUT) => {
                    tracing::warn!(
                        "startup splash inspect fence wait exceeded 5s; continuing wait until GPU retires"
                    );
                }
                Err(r) => {
                    // Best-effort full device drain so caller/Drop teardown never frees in-flight
                    // Vulkan handles even if `vkWaitForFences` fails unexpectedly.
                    // SAFETY: `device` is live; draining before marking fence non-pending.
                    let _ = unsafe { raw.device_wait_idle() };
                    break Err(map_vk_err("vkWaitForFences(splash_inspect)", r));
                }
            }
        };
        self.inspect_fence_pending = false;
        wait_res?;
        // SAFETY: `inspect_fence` signaled above and is no longer in flight.
        unsafe {
            raw.reset_fences(&[self.inspect_fence])
                .map_err(|r| map_vk_err("vkResetFences(splash_inspect)", r))?;
        }
        Ok(())
    }

    /// Records the most recent `compose_timeline` value reading `self.image` so teardown waits
    /// until the GPU finishes reading it.
    pub(crate) fn note_splash_submitted(&mut self, sem: vk::Semaphore, value: u64) {
        self.last_splash_timeline = Some((sem, value));
    }

    /// Ensures the host-visible inspection buffer holds at least `needed_bytes` bytes.
    pub(crate) fn ensure_inspect_buffer(&mut self, needed_bytes: usize) -> Result<vk::Buffer, BridgeError> {
        let target = needed_bytes.max(64 * 1024);
        if let Some(ref existing) = self.inspect_buf
            && existing.capacity >= target
        {
            return Ok(existing.buffer);
        }
        self.destroy_inspect_buffer();

        let raw = self.device.raw();
        let buf_ci = vk::BufferCreateInfo::default()
            .size(target as vk::DeviceSize)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: Valid non-zero inspect buffer creation.
        let buffer = unsafe {
            raw.create_buffer(&buf_ci, None)
                .map_err(|r| map_vk_err("vkCreateBuffer(splash_inspect)", r))?
        };
        // SAFETY: `buffer` was just created.
        let req = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(
            &self.device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or_else(|| {
            // SAFETY: Clean up `buffer`.
            unsafe { raw.destroy_buffer(buffer, None) };
            BridgeError::InvalidArgument("no HOST_VISIBLE|HOST_COHERENT memory for splash inspect".into())
        })?;
        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_ci` matches `req`.
        let memory = match unsafe { raw.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(r) => {
                // SAFETY: Clean up `buffer`.
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(map_vk_err("vkAllocateMemory(splash_inspect)", r));
            }
        };
        // SAFETY: Binding `memory` to `buffer`.
        if let Err(r) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up `buffer` and `memory`.
            unsafe {
                raw.destroy_buffer(buffer, None);
                raw.free_memory(memory, None);
            }
            return Err(map_vk_err("vkBindBufferMemory(splash_inspect)", r));
        }
        // SAFETY: Permanently mapping `HOST_VISIBLE | HOST_COHERENT` memory for fast inspection.
        let mapped = match unsafe { raw.map_memory(memory, 0, target as vk::DeviceSize, vk::MemoryMapFlags::empty()) } {
            Ok(p) => p.cast::<u8>().cast_const(),
            Err(r) => {
                // SAFETY: Clean up `buffer` and `memory`.
                unsafe {
                    raw.destroy_buffer(buffer, None);
                    raw.free_memory(memory, None);
                }
                return Err(map_vk_err("vkMapMemory(splash_inspect)", r));
            }
        };
        self.inspect_buf = Some(InspectBuffer {
            buffer,
            memory,
            mapped,
            capacity: target,
        });
        Ok(buffer)
    }

    /// Records a copy of `slot_image` (`RGBA16F`, `TRANSFER_SRC_OPTIMAL`) into `inspect_buf`
    /// followed by a `COPY -> HOST` memory barrier.
    ///
    /// # Safety
    /// `cmd` must be recording on a transfer-capable queue, `slot_image` must be in
    /// `TRANSFER_SRC_OPTIMAL`, and `inspect_buf` must have at least `extent.width * extent.height * 8` bytes.
    pub(crate) unsafe fn record_copy_slot_for_inspect(
        &self,
        cmd: vk::CommandBuffer,
        slot_image: vk::Image,
        extent: SurfaceExtent,
        inspect_buf: vk::Buffer,
    ) {
        let raw = self.device.raw();
        let region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D::default())
            .image_extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })];
        let host_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let dep = vk::DependencyInfo::default().memory_barriers(&host_barrier);
        // SAFETY: Caller guarantees `cmd` is recording and `slot_image` is in `TRANSFER_SRC_OPTIMAL`.
        unsafe {
            raw.cmd_copy_image_to_buffer(
                cmd,
                slot_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                inspect_buf,
                &region,
            );
            raw.cmd_pipeline_barrier2(cmd, &dep);
        }
    }

    /// Inspects the host-visible `RGBA16F` copy for any non-black RGB pixel (ignoring alpha).
    ///
    /// # Safety
    /// Caller must have waited on `inspect_fence` so GPU writes to `inspect_buf` are complete.
    pub(crate) unsafe fn inspect_buffer_has_nonzero_rgb(&self, extent: SurfaceExtent) -> bool {
        let Some(ref ib) = self.inspect_buf else {
            return true;
        };
        let w = extent.width as usize;
        let h = extent.height as usize;
        let needed = w.saturating_mul(h).saturating_mul(8);
        if needed == 0 || needed > ib.capacity {
            return true;
        }
        // SAFETY: GPU copy retired via `inspect_fence`; `ib.mapped` is coherent and `>= needed` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ib.mapped, needed) };
        rgba16f_has_nonzero_rgb(bytes, w, h)
    }

    /// Waits for any previously submitted compose pass reading `self.image` before freeing handles.
    pub(crate) fn wait_in_flight_splash(&self) {
        if let Some((sem, val)) = self.last_splash_timeline
            && val > 0
        {
            let sems = [sem];
            let vals = [val];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            let raw = self.device.raw();
            loop {
                // SAFETY: `sem` belongs to `ComposeRing` which outlives `StartupSplash`.
                match unsafe { raw.wait_semaphores(&wait_info, 5_000_000_000) } {
                    Ok(()) => break,
                    Err(vk::Result::TIMEOUT) => {
                        tracing::warn!(
                            "startup splash timeline wait exceeded 5s; continuing wait before teardown"
                        );
                    }
                    Err(_) => {
                        // SAFETY: Fallback device drain so splash handles are never destroyed in flight.
                        let _ = unsafe { raw.device_wait_idle() };
                        break;
                    }
                }
            }
        }
    }

    fn destroy_inspect_buffer(&mut self) {
        if let Some(ib) = self.inspect_buf.take() {
            let raw = self.device.raw();
            // SAFETY: Caller ensures GPU copy is idle before destroying `inspect_buf`.
            unsafe {
                raw.unmap_memory(ib.memory);
                raw.destroy_buffer(ib.buffer, None);
                raw.free_memory(ib.memory, None);
            }
        }
    }
}

impl Drop for StartupSplash {
    fn drop(&mut self) {
        let _ = self.wait_and_reset_inspect_fence();
        self.wait_in_flight_splash();
        self.destroy_inspect_buffer();
        let raw = self.device.raw();
        // SAFETY: All GPU work referencing `self.image`, `self.view`, and `self.inspect_fence`
        // has completed via `wait_and_reset_inspect_fence` and `wait_in_flight_splash`.
        unsafe {
            raw.destroy_fence(self.inspect_fence, None);
            raw.destroy_image_view(self.view, None);
            raw.destroy_image(self.image, None);
            raw.free_memory(self.image_memory, None);
        }
    }
}

/// Checks an `RGBA16F` (8 B/px) frame buffer for any non-black RGB pixel (ignoring alpha).
///
/// Strides every 4th pixel of every 4th row for large frames (keeping CPU inspection < 0.1 ms),
/// and inspects every pixel for small surfaces (`< 16` texels on either axis).
/// Returns `false` safely without panicking if `bytes` is shorter than `width * height * 8`.
pub(crate) fn rgba16f_has_nonzero_rgb(bytes: &[u8], width: usize, height: usize) -> bool {
    let Some(needed) = width.checked_mul(height).and_then(|n| n.checked_mul(8)) else {
        return false;
    };
    if needed == 0 || bytes.len() < needed {
        return false;
    }
    let step_x = if width >= 16 { 4 } else { 1 };
    let step_y = if height >= 16 { 4 } else { 1 };
    for y in (0..height).step_by(step_y) {
        let row_off = y * width * 8;
        for x in (0..width).step_by(step_x) {
            let off = row_off + x * 8;
            let r = u16::from_le_bytes([bytes[off], bytes[off + 1]]) & 0x7FFF;
            let g = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]) & 0x7FFF;
            let b = u16::from_le_bytes([bytes[off + 4], bytes[off + 5]]) & 0x7FFF;
            if r > F16_NONBLACK_THRESHOLD
                || g > F16_NONBLACK_THRESHOLD
                || b > F16_NONBLACK_THRESHOLD
            {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba16f_black_detector_ignores_alpha_and_detects_visible_rgb() {
        // 4x4 RGBA16F with RGB=0 (including -0.0 = 0x8000) and A=1.0 (0x3C00) -> still black!
        let mut buf = vec![0u8; 4 * 4 * 8];
        for px in buf.as_chunks_mut::<8>().0 {
            px[0..2].copy_from_slice(&0x8000u16.to_le_bytes()); // -0.0 R
            px[6..8].copy_from_slice(&0x3C00u16.to_le_bytes()); // 1.0 A
        }
        assert!(!rgba16f_has_nonzero_rgb(&buf, 4, 4));

        // Short slices and overflowing dimensions must return `false` without panicking.
        assert!(!rgba16f_has_nonzero_rgb(&buf[..16], 4, 4));
        assert!(!rgba16f_has_nonzero_rgb(&buf, usize::MAX, 4));

        // Set one pixel's G channel to ~1/255 (f16 ~0x1C04) -> must detect non-black!
        buf[8 + 2..8 + 4].copy_from_slice(&0x1C04u16.to_le_bytes());
        assert!(rgba16f_has_nonzero_rgb(&buf, 4, 4));
    }
}

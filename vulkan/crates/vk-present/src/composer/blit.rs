//! Blit/copy command recording and host-visible readback staging buffer (`ReadbackBuffer`).

use std::sync::Arc;

use ash::vk;
use vk_backend::VulkanDevice;

use crate::error::{PresentError, VkResultExt};
use crate::mailbox::find_memory_type;
use crate::surface::SurfaceExtent;

/// Records a `vkCmdBlitImage` from `src_image` (`TRANSFER_SRC_OPTIMAL`) to `dst_image`
/// (`UNDEFINED` -> `TRANSFER_DST_OPTIMAL` -> `final_dst_layout`), with optional copy into
/// a host-visible `readback_buffer` for headless / CI pixel capture.
///
/// # Safety
/// `cmd` must be recording on a graphics/transfer queue of `device`; all handles must be valid
/// and live until the submitted batch retires; if `readback_buffer` is `Some`, its size must
/// hold `dst_extent.width * dst_extent.height * bytes_per_pixel`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn record_blit_present_target(
    device: &VulkanDevice,
    cmd: vk::CommandBuffer,
    src_image: vk::Image,
    src_extent: SurfaceExtent,
    dst_image: vk::Image,
    dst_extent: SurfaceExtent,
    final_dst_layout: vk::ImageLayout,
    readback_buffer: Option<vk::Buffer>,
) {
    let color_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    let dst_to_write = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::BLIT | vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::BLIT)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
        .image(dst_image)
        .subresource_range(color_range)];
    let dep0 = vk::DependencyInfo::default().image_memory_barriers(&dst_to_write);
    // SAFETY: Transitions destination image to `TRANSFER_DST_OPTIMAL`.
    unsafe { device.raw().cmd_pipeline_barrier2(cmd, &dep0) };

    let filter = if src_extent == dst_extent {
        vk::Filter::NEAREST
    } else {
        vk::Filter::LINEAR
    };
    let region = vk::ImageBlit {
        src_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        src_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: src_extent.width as i32,
                y: src_extent.height as i32,
                z: 1,
            },
        ],
        dst_subresource: vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        },
        dst_offsets: [
            vk::Offset3D { x: 0, y: 0, z: 0 },
            vk::Offset3D {
                x: dst_extent.width as i32,
                y: dst_extent.height as i32,
                z: 1,
            },
        ],
    };
    // SAFETY: `src_image` is in `TRANSFER_SRC_OPTIMAL` and `dst_image` is in `TRANSFER_DST_OPTIMAL`.
    unsafe {
        device.raw().cmd_blit_image(
            cmd,
            src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[region],
            filter,
        );
    }

    if let Some(buf) = readback_buffer {
        let to_read = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BLIT)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(dst_image)
            .subresource_range(color_range)];
        let dep1 = vk::DependencyInfo::default().image_memory_barriers(&to_read);
        // SAFETY: Synchronizes blit writes before copy to readback staging buffer.
        unsafe { device.raw().cmd_pipeline_barrier2(cmd, &dep1) };

        let copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: dst_extent.width,
                height: dst_extent.height,
                depth: 1,
            });
        // SAFETY: `dst_image` is in `TRANSFER_SRC_OPTIMAL`; `buf` is large enough per caller contract.
        unsafe {
            device.raw().cmd_copy_image_to_buffer(
                cmd,
                dst_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                buf,
                &[copy],
            );
        }

        let buf_barriers = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .buffer(buf)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let img_barriers = if final_dst_layout != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
            Some([vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_access_mask(vk::AccessFlags2::NONE)
                .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .new_layout(final_dst_layout)
                .image(dst_image)
                .subresource_range(color_range)])
        } else {
            None
        };
        let mut dep2 = vk::DependencyInfo::default().buffer_memory_barriers(&buf_barriers);
        if let Some(ref ib) = img_barriers {
            dep2 = dep2.image_memory_barriers(ib);
        }
        // SAFETY: Makes staging buffer copy visible to host and transitions `dst_image` to final layout.
        unsafe { device.raw().cmd_pipeline_barrier2(cmd, &dep2) };
    } else if final_dst_layout != vk::ImageLayout::TRANSFER_DST_OPTIMAL {
        let to_final = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::BLIT)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(final_dst_layout)
            .image(dst_image)
            .subresource_range(color_range)];
        let dep1 = vk::DependencyInfo::default().image_memory_barriers(&to_final);
        // SAFETY: Transitions `dst_image` to `final_dst_layout` (e.g. `PRESENT_SRC_KHR`).
        unsafe { device.raw().cmd_pipeline_barrier2(cmd, &dep1) };
    }
}

/// Owned host-visible, host-coherent readback staging buffer with RAII `Drop`.
pub struct ReadbackBuffer {
    device: Arc<VulkanDevice>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    size: u64,
}

// SAFETY: `ReadbackBuffer` owns its Vulkan buffer/memory exclusively and is only read after GPU sync.
unsafe impl Send for ReadbackBuffer {}
// SAFETY: Shared references only read metadata; pixel reads require `&self` after GPU completion.
unsafe impl Sync for ReadbackBuffer {}

impl ReadbackBuffer {
    /// Allocates and permanently maps a host-visible, host-coherent `TRANSFER_DST` staging buffer.
    pub fn new(device: Arc<VulkanDevice>, size: u64) -> Result<Self, PresentError> {
        let alloc_size = size.max(16);
        let buf_ci = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `device` is valid and `alloc_size > 0`.
        let buffer = unsafe {
            device
                .raw()
                .create_buffer(&buf_ci, None)
                .vk_ctx("vkCreateBuffer(ReadbackBuffer)")?
        };
        // SAFETY: `buffer` was just created from `device`.
        let req = unsafe { device.raw().get_buffer_memory_requirements(buffer) };
        let mem_type = find_memory_type(
            &device,
            req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )
        .or_else(|| {
            find_memory_type(
                &device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        })
        .ok_or_else(|| {
            // SAFETY: Clean up `buffer` before returning error.
            unsafe { device.raw().destroy_buffer(buffer, None) };
            PresentError::MissingCapability("no HOST_VISIBLE | HOST_COHERENT memory type".into())
        })?;

        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: `alloc_ci` matches `req`.
        let memory = match unsafe { device.raw().allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(res) => {
                // SAFETY: Clean up `buffer` on failure.
                unsafe { device.raw().destroy_buffer(buffer, None) };
                return Err(PresentError::vk("vkAllocateMemory(ReadbackBuffer)", res));
            }
        };

        // SAFETY: `memory` matches `buffer` requirements.
        unsafe { device.raw().bind_image_or_buf_err(&device, buffer, memory) }?;

        // SAFETY: `memory` is `HOST_VISIBLE | HOST_COHERENT` and stays mapped until `Drop`.
        let mapped = match unsafe {
            device
                .raw()
                .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())
        } {
            Ok(ptr) => ptr.cast::<u8>(),
            Err(res) => {
                // SAFETY: Clean up `buffer` and `memory` on failure.
                unsafe {
                    device.raw().destroy_buffer(buffer, None);
                    device.raw().free_memory(memory, None);
                }
                return Err(PresentError::vk("vkMapMemory(ReadbackBuffer)", res));
            }
        };

        Ok(Self {
            device,
            buffer,
            memory,
            mapped,
            size: alloc_size,
        })
    }

    /// Returns the raw `vk::Buffer` handle.
    #[inline]
    pub fn raw(&self) -> vk::Buffer {
        self.buffer
    }

    /// Returns the allocated byte capacity.
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Copies `byte_len` bytes out of the mapped staging buffer.
    ///
    /// # Safety
    /// Caller must ensure any GPU `vkCmdCopyImageToBuffer` writing into this buffer has completed.
    pub unsafe fn read_bytes(&self, byte_len: usize) -> Vec<u8> {
        let len = byte_len.min(self.size as usize);
        // SAFETY: `self.mapped` is valid for `self.size` bytes and GPU writes have completed.
        let slice = unsafe { std::slice::from_raw_parts(self.mapped, len) };
        slice.to_vec()
    }
}

trait BindBufExt {
    unsafe fn bind_image_or_buf_err(
        &self,
        device: &VulkanDevice,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
    ) -> Result<(), PresentError>;
}

impl BindBufExt for ash::Device {
    unsafe fn bind_image_or_buf_err(
        &self,
        device: &VulkanDevice,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
    ) -> Result<(), PresentError> {
        // SAFETY: Caller verified `memory` satisfies `buffer`'s memory requirements.
        if let Err(res) = unsafe { self.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up partially created buffer and memory on bind failure.
            unsafe {
                device.raw().destroy_buffer(buffer, None);
                device.raw().free_memory(memory, None);
            }
            return Err(PresentError::vk("vkBindBufferMemory(ReadbackBuffer)", res));
        }
        Ok(())
    }
}

impl Drop for ReadbackBuffer {
    fn drop(&mut self) {
        // SAFETY: Caller ensures GPU work referencing this buffer retired before drop.
        unsafe {
            if !self.mapped.is_null() {
                self.device.raw().unmap_memory(self.memory);
                self.mapped = std::ptr::null_mut();
            }
            if self.buffer != vk::Buffer::null() {
                self.device.raw().destroy_buffer(self.buffer, None);
            }
            if self.memory != vk::DeviceMemory::null() {
                self.device.raw().free_memory(self.memory, None);
            }
        }
    }
}


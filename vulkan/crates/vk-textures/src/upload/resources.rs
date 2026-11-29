//! RAII Vulkan image, device-memory, staging-buffer, and one-shot command-buffer wrappers
//! plus `VK_EXT_host_image_copy` layout probing (plan §3.4).

use std::sync::Arc;
use std::time::Duration;

use ash::vk;
use smallvec::SmallVec;
use vk_backend::{QueueRole, VulkanDevice};
use vk_memory::select_memory_type;
use vk_scheduler::{SchedulerHandle, SubmitWork};

use crate::error::{TextureError, VkResultCtx};
use crate::format::mutable_image_create_flags;
use crate::layout::SurfaceDimension;

/// Default GPU transfer wait timeout.
const DEFAULT_UPLOAD_WAIT: Duration = Duration::from_secs(10);

/// Creation parameters for a device-local [`GpuTexture`].
#[derive(Clone, Debug)]
pub struct GpuTextureCreateInfo {
    /// Texture dimensionality (`Tex1d`, `Tex2d`, `Tex3d`).
    pub dimension: SurfaceDimension,
    /// Base mip width in texels (`>= 1`).
    pub width: u32,
    /// Base mip height in texels (`>= 1`).
    pub height: u32,
    /// Base mip depth (for `Tex3d`) or array layers (for `Tex1d`/`Tex2d`).
    pub depth_or_layers: u32,
    /// Number of mip levels (`>= 1`).
    pub mip_levels: u32,
    /// MSAA sample count (default `TYPE_1`).
    pub samples: vk::SampleCountFlags,
    /// Primary Vulkan image format.
    pub format: vk::Format,
    /// Minimal compatible view formats for `VkImageFormatListCreateInfo` (enables
    /// `MUTABLE_FORMAT_BIT | EXTENDED_USAGE_BIT` when `len() > 1`).
    pub mutable_formats: SmallVec<[vk::Format; 6]>,
    /// Vulkan image usage flags (`TRANSFER_DST | SAMPLED`, etc.).
    pub usage: vk::ImageUsageFlags,
    /// Primary image aspect mask (`COLOR`, `DEPTH`, `DEPTH | STENCIL`).
    pub aspect_mask: vk::ImageAspectFlags,
    /// Opt in to `VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT` when the device supports
    /// `VK_EXT_host_image_copy` for `format` + optimal tiling.
    pub allow_host_image_copy: bool,
}

/// RAII owner of a device-local `vk::Image`, its `vk::DeviceMemory`, and per-subresource
/// `vk::ImageLayout` state. Destroys both Vulkan handles cleanly on `Drop`.
pub struct GpuTexture {
    device: Arc<VulkanDevice>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    dimension: SurfaceDimension,
    extent: vk::Extent3D,
    mip_levels: u32,
    array_layers: u32,
    samples: vk::SampleCountFlags,
    format: vk::Format,
    aspect_mask: vk::ImageAspectFlags,
    layouts: Vec<vk::ImageLayout>,
    host_copy_src_layouts: SmallVec<[vk::ImageLayout; 16]>,
    host_copy_dst_layouts: SmallVec<[vk::ImageLayout; 16]>,
}

impl GpuTexture {
    /// Creates a device-local `VkImage` + `VkDeviceMemory` with minimal
    /// `VkImageFormatListCreateInfo` when `info.mutable_formats.len() > 1`, and optional
    /// `VK_EXT_host_image_copy` enablement gated strictly on probed device capabilities.
    pub fn new(device: Arc<VulkanDevice>, info: &GpuTextureCreateInfo) -> Result<Self, TextureError> {
        if info.width == 0 || info.height == 0 || info.depth_or_layers == 0 || info.mip_levels == 0 {
            return Err(TextureError::InvalidLayout(
                "GpuTextureCreateInfo extents and mip_levels must be non-zero".into(),
            ));
        }
        if info.mutable_formats.len() > 1 && !info.mutable_formats.contains(&info.format) {
            return Err(TextureError::InvalidLayout(format!(
                "mutable_formats {:?} must include primary image format {:?} (VUID-00991)",
                info.mutable_formats, info.format
            )));
        }

        let (image_type, extent, array_layers) = match info.dimension {
            SurfaceDimension::Tex1d => (
                vk::ImageType::TYPE_1D,
                vk::Extent3D {
                    width: info.width,
                    height: 1,
                    depth: 1,
                },
                info.depth_or_layers,
            ),
            SurfaceDimension::Tex2d => (
                vk::ImageType::TYPE_2D,
                vk::Extent3D {
                    width: info.width,
                    height: info.height,
                    depth: 1,
                },
                info.depth_or_layers,
            ),
            SurfaceDimension::Tex3d => (
                vk::ImageType::TYPE_3D,
                vk::Extent3D {
                    width: info.width,
                    height: info.height,
                    depth: info.depth_or_layers,
                },
                1,
            ),
        };

        let mut usage = info.usage;
        // VUID-VkCopyMemoryToImageInfo-dstImage-09115: host image copy requires sample count 1.
        let (host_copy_src_layouts, host_copy_dst_layouts) =
            if info.allow_host_image_copy && info.samples == vk::SampleCountFlags::TYPE_1 {
                probe_host_image_copy_layouts(&device, info.format)
            } else {
                (SmallVec::new(), SmallVec::new())
            };
        if !host_copy_dst_layouts.is_empty() {
            usage |= vk::ImageUsageFlags::HOST_TRANSFER_EXT;
        }

        let flags = mutable_image_create_flags(&info.mutable_formats);
        let mut fmt_list =
            vk::ImageFormatListCreateInfo::default().view_formats(&info.mutable_formats);
        let mut image_ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(info.format)
            .extent(extent)
            .mip_levels(info.mip_levels)
            .array_layers(array_layers)
            .samples(info.samples)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if info.mutable_formats.len() > 1 {
            image_ci = image_ci.push_next(&mut fmt_list);
        }

        let raw = device.raw();
        // SAFETY: `image_ci` and optional `fmt_list` are valid and outlive `create_image`.
        let image = unsafe { raw.create_image(&image_ci, None).vk_ctx("vkCreateImage")? };

        // SAFETY: `image` was just created from `raw`.
        let req = unsafe { raw.get_image_memory_requirements(image) };
        let mem_type = select_memory_type(
            device.vulkan_memory_facts(),
            req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            req.size,
        )
        .or_else(|| {
            select_memory_type(
                device.vulkan_memory_facts(),
                req.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                req.size,
            )
        });
        let Some(memory_type_index) = mem_type else {
            // SAFETY: Clean up `image` before returning allocation error.
            unsafe { raw.destroy_image(image, None) };
            return Err(TextureError::OutOfMemory(format!(
                "no memory type for image requirements (bits={:#x}, size={})",
                req.memory_type_bits, req.size
            )));
        };

        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(memory_type_index);
        // SAFETY: `memory_type_index` matched `req.memory_type_bits` and heap size.
        let memory = match unsafe { raw.allocate_memory(&alloc_ci, None) } {
            Ok(mem) => mem,
            Err(res) => {
                // SAFETY: Clean up `image` on OOM to avoid VVL leaks.
                unsafe { raw.destroy_image(image, None) };
                return Err(TextureError::Vulkan {
                    op: "vkAllocateMemory(image)",
                    result: res,
                });
            }
        };

        // SAFETY: `memory` satisfies `image`'s alignment and size requirements.
        if let Err(res) = unsafe { raw.bind_image_memory(image, memory, 0) } {
            // SAFETY: Clean up `image` and `memory` on bind failure.
            unsafe {
                raw.destroy_image(image, None);
                raw.free_memory(memory, None);
            }
            return Err(TextureError::Vulkan {
                op: "vkBindImageMemory",
                result: res,
            });
        }

        let subresource_count = (info.mip_levels as usize) * (array_layers as usize);
        Ok(Self {
            device,
            image,
            memory,
            dimension: info.dimension,
            extent,
            mip_levels: info.mip_levels,
            array_layers,
            samples: info.samples,
            format: info.format,
            aspect_mask: info.aspect_mask,
            layouts: vec![vk::ImageLayout::UNDEFINED; subresource_count],
            host_copy_src_layouts,
            host_copy_dst_layouts,
        })
    }

    /// Returns the raw `vk::Image` handle.
    #[inline]
    pub fn raw(&self) -> vk::Image {
        self.image
    }

    /// Returns the primary `vk::Format`.
    #[inline]
    pub fn format(&self) -> vk::Format {
        self.format
    }

    /// Returns the primary `vk::ImageAspectFlags`.
    #[inline]
    pub fn aspect_mask(&self) -> vk::ImageAspectFlags {
        self.aspect_mask
    }

    /// Returns base mip extent.
    #[inline]
    pub fn extent(&self) -> vk::Extent3D {
        self.extent
    }

    /// Returns mip level count.
    #[inline]
    pub fn mip_levels(&self) -> u32 {
        self.mip_levels
    }

    /// Returns array layer count (`1` for 3D).
    #[inline]
    pub fn array_layers(&self) -> u32 {
        self.array_layers
    }

    /// Returns sample count flags.
    #[inline]
    pub fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    /// Returns the extent of `mip` in texels (safe for any `mip`, never panicking on shift).
    #[inline]
    pub fn mip_extent(&self, mip: u32) -> vk::Extent3D {
        let shr = |v: u32| v.checked_shr(mip).unwrap_or(0).max(1);
        vk::Extent3D {
            width: shr(self.extent.width),
            height: match self.dimension {
                SurfaceDimension::Tex1d => 1,
                _ => shr(self.extent.height),
            },
            depth: match self.dimension {
                SurfaceDimension::Tex3d => shr(self.extent.depth),
                _ => 1,
            },
        }
    }

    #[inline]
    fn subresource_index(&self, mip: u32, layer: u32) -> Result<usize, TextureError> {
        if mip >= self.mip_levels || layer >= self.array_layers {
            return Err(TextureError::InvalidSubresource(format!(
                "subresource (mip={mip}, layer={layer}) outside ({}, {})",
                self.mip_levels, self.array_layers
            )));
        }
        Ok((layer as usize) * (self.mip_levels as usize) + (mip as usize))
    }

    /// Returns the currently tracked `vk::ImageLayout` of `(mip, layer)`.
    pub fn subresource_layout(&self, mip: u32, layer: u32) -> Result<vk::ImageLayout, TextureError> {
        Ok(self.layouts[self.subresource_index(mip, layer)?])
    }

    /// Updates the tracked `vk::ImageLayout` of `(mip, layer)`.
    pub fn set_subresource_layout(
        &mut self,
        mip: u32,
        layer: u32,
        layout: vk::ImageLayout,
    ) -> Result<(), TextureError> {
        let idx = self.subresource_index(mip, layer)?;
        self.layouts[idx] = layout;
        Ok(())
    }

    /// Returns `true` if `VK_EXT_host_image_copy` can legally transition `old_layout -> target_layout`
    /// (`VUID-VkHostImageLayoutTransitionInfo-oldLayout-09229`) and copy into `target_layout`.
    #[inline]
    pub fn supports_host_image_copy(
        &self,
        old_layout: vk::ImageLayout,
        target_layout: vk::ImageLayout,
    ) -> bool {
        if self.samples != vk::SampleCountFlags::TYPE_1
            || self.device.extensions().host_image_copy.is_none()
            || !self.host_copy_dst_layouts.contains(&target_layout)
        {
            return false;
        }
        old_layout == target_layout
            || old_layout == vk::ImageLayout::UNDEFINED
            || old_layout == vk::ImageLayout::PREINITIALIZED
            || self.host_copy_src_layouts.contains(&old_layout)
    }

    /// Returns `true` if `VK_EXT_host_image_copy` can copy directly into `target_layout` from
    /// `UNDEFINED`.
    #[inline]
    pub fn supports_host_image_copy_to(&self, target_layout: vk::ImageLayout) -> bool {
        self.supports_host_image_copy(vk::ImageLayout::UNDEFINED, target_layout)
    }
}

impl Drop for GpuTexture {
    fn drop(&mut self) {
        let raw = self.device.raw();
        // SAFETY: `image` and `memory` were created from `self.device` and are destroyed once.
        unsafe {
            raw.destroy_image(self.image, None);
            raw.free_memory(self.memory, None);
        }
    }
}

/// RAII host-visible, host-coherent staging buffer (`vk::Buffer` + `vk::DeviceMemory`).
pub struct StagingBuffer {
    device: Arc<VulkanDevice>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    mapped: *mut u8,
}

// SAFETY: `StagingBuffer` owns its Vulkan handles and mapped host pointer exclusively.
unsafe impl Send for StagingBuffer {}

impl StagingBuffer {
    /// Allocates and maps a `HOST_VISIBLE | HOST_COHERENT` staging buffer of `size` bytes.
    pub fn new(
        device: Arc<VulkanDevice>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, TextureError> {
        let alloc_size = size.max(4);
        let raw = device.raw();
        let ci = vk::BufferCreateInfo::default()
            .size(alloc_size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: `ci` has valid non-zero size and usage flags.
        let buffer = unsafe { raw.create_buffer(&ci, None).vk_ctx("vkCreateBuffer")? };
        // SAFETY: `buffer` is valid.
        let req = unsafe { raw.get_buffer_memory_requirements(buffer) };

        let required =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let preferred = required | vk::MemoryPropertyFlags::HOST_CACHED;
        let Some(mem_type) = select_memory_type(
            device.vulkan_memory_facts(),
            req.memory_type_bits,
            required,
            preferred,
            req.size,
        ) else {
            // SAFETY: Destroy `buffer` before returning OOM error.
            unsafe { raw.destroy_buffer(buffer, None) };
            return Err(TextureError::OutOfMemory(
                "no HOST_VISIBLE | HOST_COHERENT memory type for staging buffer".into(),
            ));
        };

        let alloc_ci = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(mem_type);
        // SAFETY: `mem_type` satisfies `req`.
        let memory = match unsafe { raw.allocate_memory(&alloc_ci, None) } {
            Ok(m) => m,
            Err(res) => {
                // SAFETY: Clean up `buffer` on allocation failure.
                unsafe { raw.destroy_buffer(buffer, None) };
                return Err(TextureError::Vulkan {
                    op: "vkAllocateMemory(staging)",
                    result: res,
                });
            }
        };

        // SAFETY: `memory` satisfies `buffer` requirements.
        if let Err(res) = unsafe { raw.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: Clean up `buffer` and `memory` on bind failure.
            unsafe {
                raw.destroy_buffer(buffer, None);
                raw.free_memory(memory, None);
            }
            return Err(TextureError::Vulkan {
                op: "vkBindBufferMemory(staging)",
                result: res,
            });
        }

        // SAFETY: `memory` is `HOST_VISIBLE | HOST_COHERENT` with size `>= alloc_size`.
        let mapped = match unsafe { raw.map_memory(memory, 0, alloc_size, vk::MemoryMapFlags::empty()) } {
            Ok(ptr) => ptr.cast::<u8>(),
            Err(res) => {
                // SAFETY: Clean up `buffer` and `memory` on map failure.
                unsafe {
                    raw.destroy_buffer(buffer, None);
                    raw.free_memory(memory, None);
                }
                return Err(TextureError::Vulkan {
                    op: "vkMapMemory(staging)",
                    result: res,
                });
            }
        };

        Ok(Self {
            device,
            buffer,
            memory,
            size: alloc_size,
            mapped,
        })
    }

    /// Returns the raw `vk::Buffer` handle.
    #[inline]
    pub fn raw(&self) -> vk::Buffer {
        self.buffer
    }

    /// Writes `data` at offset `0` of the mapped staging buffer.
    pub fn write_bytes(&mut self, data: &[u8]) -> Result<(), TextureError> {
        if (data.len() as u64) > self.size {
            return Err(TextureError::BufferTooSmall {
                required: data.len(),
                actual: self.size as usize,
            });
        }
        // SAFETY: `self.mapped` points to `self.size` valid mapped host-coherent bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped, data.len());
        }
        Ok(())
    }

    /// Reads `len` bytes from offset `0` of the mapped host-coherent staging buffer.
    pub fn read_bytes(&self, len: usize) -> Result<Vec<u8>, TextureError> {
        if (len as u64) > self.size {
            return Err(TextureError::BufferTooSmall {
                required: len,
                actual: self.size as usize,
            });
        }
        let mut out = vec![0u8; len];
        // SAFETY: `self.mapped` points to `self.size` valid mapped host-coherent bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(self.mapped, out.as_mut_ptr(), len);
        }
        Ok(out)
    }
}

impl Drop for StagingBuffer {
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

/// RAII one-shot command pool + single primary command buffer on `QueueRole::Direct`.
pub(super) struct OneShotCmd {
    device: Arc<VulkanDevice>,
    pool: vk::CommandPool,
    pub(super) cmd: vk::CommandBuffer,
}

impl OneShotCmd {
    pub(super) fn begin(device: Arc<VulkanDevice>) -> Result<Self, TextureError> {
        let raw = device.raw();
        let family = device.queues().direct.family_index;
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        // SAFETY: `family` is a valid queue family index from `device`.
        let pool = unsafe {
            raw.create_command_pool(&pool_ci, None)
                .vk_ctx("vkCreateCommandPool")?
        };
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `pool` was just created from `raw`.
        let cmd = match unsafe { raw.allocate_command_buffers(&alloc_ci) } {
            Ok(mut v) => v.remove(0),
            Err(res) => {
                // SAFETY: Clean up `pool` on failure.
                unsafe { raw.destroy_command_pool(pool, None) };
                return Err(TextureError::Vulkan {
                    op: "vkAllocateCommandBuffers",
                    result: res,
                });
            }
        };
        let begin_ci = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is newly allocated in initial state.
        if let Err(res) = unsafe { raw.begin_command_buffer(cmd, &begin_ci) } {
            // SAFETY: Clean up `pool` (frees `cmd`) on failure.
            unsafe { raw.destroy_command_pool(pool, None) };
            return Err(TextureError::Vulkan {
                op: "vkBeginCommandBuffer",
                result: res,
            });
        }
        Ok(Self { device, pool, cmd })
    }

    pub(super) fn finish_and_submit(self, scheduler: &SchedulerHandle) -> Result<(), TextureError> {
        let raw = self.device.raw();
        // SAFETY: `self.cmd` is in recording state.
        unsafe {
            raw.end_command_buffer(self.cmd)
                .vk_ctx("vkEndCommandBuffer")?;
        }
        // SAFETY: `self.cmd` is an executable primary command buffer on `QueueRole::Direct`,
        // and `self` (its `pool`) remains alive until `wait_ticket` completes (or best-effort
        // `device.wait_idle()` drains any in-flight GPU work on timeout/error).
        let receipt = unsafe {
            scheduler.submit(QueueRole::Direct, SubmitWork::from_command_buffer(self.cmd))?
        };
        let wait_res = (|| -> Result<(), TextureError> {
            let outcome = receipt.wait()?;
            let done = scheduler.wait_ticket(outcome.ticket, DEFAULT_UPLOAD_WAIT)?;
            if !done {
                return Err(TextureError::Vulkan {
                    op: "wait_ticket(texture_transfer)",
                    result: vk::Result::TIMEOUT,
                });
            }
            Ok(())
        })();
        if wait_res.is_err() {
            // Drain GPU before dropping `OneShotCmd` (`vkDestroyCommandPool`) and caller's
            // `StagingBuffer` (`vkDestroyBuffer`/`vkFreeMemory`) to avoid GPU UAF.
            let _ = self.device.wait_idle();
        }
        wait_res
    }
}

impl Drop for OneShotCmd {
    fn drop(&mut self) {
        // SAFETY: GPU submission has already retired (or never started); destroying `pool` frees `cmd`.
        unsafe {
            self.device.raw().destroy_command_pool(self.pool, None);
        }
    }
}

/// Probes whether `format` supports `HOST_IMAGE_TRANSFER_EXT` optimal tiling on `device`
/// and returns `(pCopySrcLayouts, pCopyDstLayouts)`.
fn probe_host_image_copy_layouts(
    device: &VulkanDevice,
    format: vk::Format,
) -> (
    SmallVec<[vk::ImageLayout; 16]>,
    SmallVec<[vk::ImageLayout; 16]>,
) {
    if !device.caps().host_image_copy || device.extensions().host_image_copy.is_none() {
        return (SmallVec::new(), SmallVec::new());
    }
    let inst = device.instance().raw();
    let pd = device.physical_device();

    let mut fmt3 = vk::FormatProperties3::default();
    let mut fmt2 = vk::FormatProperties2::default().push_next(&mut fmt3);
    // SAFETY: `pd` belongs to `inst`; `FormatProperties3` is core in Vulkan 1.3.
    unsafe {
        inst.get_physical_device_format_properties2(pd, format, &mut fmt2);
    }
    if !fmt3
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags2::HOST_IMAGE_TRANSFER_EXT)
    {
        return (SmallVec::new(), SmallVec::new());
    }

    let mut hic_props = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut hic_props);
    // SAFETY: `VK_EXT_host_image_copy` is enabled on `device`.
    unsafe {
        inst.get_physical_device_properties2(pd, &mut props2);
    }
    let src_count = hic_props.copy_src_layout_count as usize;
    let dst_count = hic_props.copy_dst_layout_count as usize;
    if dst_count == 0 {
        return (SmallVec::new(), SmallVec::new());
    }
    let mut src_layouts = vec![vk::ImageLayout::UNDEFINED; src_count];
    let mut dst_layouts = vec![vk::ImageLayout::UNDEFINED; dst_count];
    let (src_filled, dst_filled) = {
        let mut hic_props2 = vk::PhysicalDeviceHostImageCopyPropertiesEXT::default()
            .copy_src_layouts(&mut src_layouts)
            .copy_dst_layouts(&mut dst_layouts);
        let mut props2_fill = vk::PhysicalDeviceProperties2::default().push_next(&mut hic_props2);
        // SAFETY: `src_layouts` and `dst_layouts` have capacities matching the first query.
        unsafe {
            inst.get_physical_device_properties2(pd, &mut props2_fill);
        }
        (
            hic_props2.copy_src_layout_count as usize,
            hic_props2.copy_dst_layout_count as usize,
        )
    };
    src_layouts.truncate(src_filled.min(src_layouts.len()));
    dst_layouts.truncate(dst_filled.min(dst_layouts.len()));
    (
        SmallVec::from_vec(src_layouts),
        SmallVec::from_vec(dst_layouts),
    )
}

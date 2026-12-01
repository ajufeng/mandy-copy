//! WSI `VkSwapchainKHR` and headless offscreen target allocation/destruction helpers.

use ash::vk;
use vk_backend::{SurfaceMaintenance1Variant, VulkanDevice};

use crate::error::{PresentError, VkResultExt};
use crate::mailbox::find_memory_type;
use crate::surface::{SurfaceColorSpace, SurfaceExtent};

use super::types::{
    OffscreenTargetImage, SwapchainState, destroy_offscreen_vec, destroy_semaphore_vec,
    negotiate_compatible_present_modes, select_composite_alpha, select_present_mode,
    select_surface_format, select_swapchain_usage,
};
use super::SwapchainManager;

impl SwapchainManager {
    pub(super) fn create_headless_targets(
        &mut self,
        extent: SurfaceExtent,
        color_space: SurfaceColorSpace,
        vsync: bool,
    ) -> Result<(), PresentError> {
        let format = if color_space == SurfaceColorSpace::Hdr10St2084 {
            vk::Format::A2B10G10R10_UNORM_PACK32
        } else if color_space == SurfaceColorSpace::ExtendedLinear {
            vk::Format::R16G16B16A16_SFLOAT
        } else {
            self.config.headless_format
        };

        let mut created = Vec::with_capacity(3);
        for _ in 0..3 {
            let img_ci = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: extent.width,
                    height: extent.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            // SAFETY: Valid device and non-zero extent.
            let image = match unsafe { self.device.raw().create_image(&img_ci, None) } {
                Ok(i) => i,
                Err(res) => {
                    destroy_offscreen_vec(&self.device, &mut created);
                    return Err(PresentError::vk("vkCreateImage(HeadlessTarget)", res));
                }
            };
            // SAFETY: `image` was just created from `self.device`.
            let req = unsafe { self.device.raw().get_image_memory_requirements(image) };
            let mem_type = find_memory_type(
                &self.device,
                req.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .or_else(|| {
                find_memory_type(
                    &self.device,
                    req.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )
            });
            let Some(mem_type) = mem_type else {
                // SAFETY: Clean up `image` and prior offscreen targets on error.
                unsafe { self.device.raw().destroy_image(image, None) };
                destroy_offscreen_vec(&self.device, &mut created);
                return Err(PresentError::UnsupportedFormat(format!(
                    "no memory type for headless target format {format:?}"
                )));
            };
            let alloc_ci = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(mem_type);
            // SAFETY: `alloc_ci` matches `req`.
            let memory = match unsafe { self.device.raw().allocate_memory(&alloc_ci, None) } {
                Ok(m) => m,
                Err(res) => {
                    // SAFETY: Clean up `image` and prior targets on error.
                    unsafe { self.device.raw().destroy_image(image, None) };
                    destroy_offscreen_vec(&self.device, &mut created);
                    return Err(PresentError::vk("vkAllocateMemory(HeadlessTarget)", res));
                }
            };
            // SAFETY: `memory` satisfies `image`'s requirements.
            if let Err(res) = unsafe { self.device.raw().bind_image_memory(image, memory, 0) } {
                // SAFETY: Clean up `image`, `memory`, and prior targets on error.
                unsafe {
                    self.device.raw().destroy_image(image, None);
                    self.device.raw().free_memory(memory, None);
                }
                destroy_offscreen_vec(&self.device, &mut created);
                return Err(PresentError::vk("vkBindImageMemory(HeadlessTarget)", res));
            }
            created.push(OffscreenTargetImage { image, memory });
        }

        self.headless_images = created;
        self.headless_cursor = 0;
        self.supports_readback_copy = true;
        self.extent = extent;
        self.format = format;
        self.color_space = color_space;
        self.requested_extent = extent;
        self.requested_color_space = color_space;
        self.vsync = vsync;
        self.available_present_modes.clear();
        self.compatible_present_modes.clear();
        self.active_present_mode = if vsync {
            vk::PresentModeKHR::FIFO
        } else {
            vk::PresentModeKHR::IMMEDIATE
        };
        self.pending_present_mode = None;
        Ok(())
    }

    pub(super) fn create_wsi_swapchain(
        &mut self,
        desired_extent: SurfaceExtent,
        desired_cs: SurfaceColorSpace,
        vsync: bool,
    ) -> Result<(), PresentError> {
        let surface_loader = self.surface_loader.as_ref().ok_or_else(|| {
            PresentError::MissingCapability("VK_KHR_surface loader missing".into())
        })?;
        let swapchain_loader = self.device.extensions().swapchain.as_ref().ok_or_else(|| {
            PresentError::MissingCapability("VK_KHR_swapchain not enabled on device".into())
        })?;
        if self.surface == vk::SurfaceKHR::null() {
            return Err(PresentError::SurfaceLost);
        }

        let pd = self.device.physical_device();
        // SAFETY: `pd` and `self.surface` are valid handles from the same `VkInstance`.
        let supported = unsafe {
            surface_loader
                .get_physical_device_surface_support(pd, self.present_queue.family_index, self.surface)
                .vk_ctx("vkGetPhysicalDeviceSurfaceSupportKHR")?
        };
        if !supported {
            return Err(PresentError::MissingCapability(
                "present queue family does not support surface presentation".into(),
            ));
        }

        // SAFETY: `pd` and `self.surface` are valid.
        let caps = unsafe {
            surface_loader
                .get_physical_device_surface_capabilities(pd, self.surface)
                .vk_ctx("vkGetPhysicalDeviceSurfaceCapabilitiesKHR")?
        };
        // SAFETY: `pd` and `self.surface` are valid.
        let formats = unsafe {
            surface_loader
                .get_physical_device_surface_formats(pd, self.surface)
                .vk_ctx("vkGetPhysicalDeviceSurfaceFormatsKHR")?
        };
        // SAFETY: `pd` and `self.surface` are valid.
        let modes = unsafe {
            surface_loader
                .get_physical_device_surface_present_modes(pd, self.surface)
                .vk_ctx("vkGetPhysicalDeviceSurfacePresentModesKHR")?
        };

        let extent = if caps.current_extent.width != u32::MAX {
            SurfaceExtent::from_vk(caps.current_extent)
        } else {
            SurfaceExtent::new(
                desired_extent
                    .width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                desired_extent
                    .height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            )
        };
        if extent.is_minimized() {
            self.state = SwapchainState::Minimized;
            return Err(PresentError::Minimized);
        }

        let (chosen_fmt, negotiated_cs) = select_surface_format(&formats, desired_cs)?;
        let present_mode = select_present_mode(&modes, vsync);
        let compatible_present_modes =
            query_compatible_present_modes(&self.device, self.surface, present_mode, &modes);
        let mut image_count = caps.min_image_count.max(3);
        if caps.max_image_count > 0 {
            image_count = image_count.min(caps.max_image_count);
        }

        let (usage, supports_readback_copy) =
            select_swapchain_usage(caps.supported_usage_flags, self.config.enable_readback)?;
        let composite_alpha = select_composite_alpha(caps.supported_composite_alpha)?;

        let mut present_modes_ci = vk::SwapchainPresentModesCreateInfoEXT::default()
            .present_modes(&compatible_present_modes);
        let mut create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(chosen_fmt.format)
            .image_color_space(chosen_fmt.color_space)
            .image_extent(extent.to_vk())
            .image_array_layers(1)
            .image_usage(usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(composite_alpha)
            .present_mode(present_mode)
            .clipped(true);
        if !compatible_present_modes.is_empty() {
            create_info = create_info.push_next(&mut present_modes_ci);
        }

        // SAFETY: All queried capabilities, format, extent, and usage flags are valid for `self.surface`.
        let swapchain = unsafe {
            swapchain_loader
                .create_swapchain(&create_info, None)
                .vk_ctx("vkCreateSwapchainKHR")?
        };
        // SAFETY: `swapchain` was just created.
        let images = match unsafe { swapchain_loader.get_swapchain_images(swapchain) } {
            Ok(imgs) => imgs,
            Err(res) => {
                // SAFETY: Clean up `swapchain` on failure.
                unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                return Err(PresentError::vk("vkGetSwapchainImagesKHR", res));
            }
        };

        let sem_ci = vk::SemaphoreCreateInfo::default();
        let mut present_ready_sems = Vec::with_capacity(images.len());
        let mut acquire_sems = Vec::with_capacity(images.len());
        for _ in 0..images.len() {
            // SAFETY: Valid device and default binary semaphore create info.
            let p_sem = match unsafe { self.device.raw().create_semaphore(&sem_ci, None) } {
                Ok(s) => s,
                Err(res) => {
                    destroy_semaphore_vec(&self.device, &mut present_ready_sems);
                    destroy_semaphore_vec(&self.device, &mut acquire_sems);
                    // SAFETY: Clean up `swapchain` on failure.
                    unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                    return Err(PresentError::vk("vkCreateSemaphore(present_ready)", res));
                }
            };
            present_ready_sems.push(p_sem);

            // SAFETY: Valid device and default binary semaphore create info.
            let a_sem = match unsafe { self.device.raw().create_semaphore(&sem_ci, None) } {
                Ok(s) => s,
                Err(res) => {
                    destroy_semaphore_vec(&self.device, &mut present_ready_sems);
                    destroy_semaphore_vec(&self.device, &mut acquire_sems);
                    // SAFETY: Clean up `swapchain` on failure.
                    unsafe { swapchain_loader.destroy_swapchain(swapchain, None) };
                    return Err(PresentError::vk("vkCreateSemaphore(acquire)", res));
                }
            };
            acquire_sems.push(a_sem);
        }

        let sem_count = acquire_sems.len();
        self.swapchain = swapchain;
        self.swapchain_images = images;
        self.present_ready_sems = present_ready_sems;
        self.acquire_sems = acquire_sems;
        self.acquire_sem_last_present_val = vec![0; sem_count];
        self.acquire_sem_cursor = 0;
        self.supports_readback_copy = supports_readback_copy;
        self.extent = extent;
        self.format = chosen_fmt.format;
        self.color_space = negotiated_cs;
        self.requested_extent = desired_extent;
        self.requested_color_space = desired_cs;
        self.vsync = vsync;
        self.available_present_modes = modes;
        self.compatible_present_modes = compatible_present_modes;
        self.active_present_mode = present_mode;
        self.pending_present_mode = None;
        Ok(())
    }

    pub(super) fn destroy_swapchain_and_targets(&mut self) {
        self.readback = None;
        self.supports_readback_copy = false;
        self.available_present_modes.clear();
        self.compatible_present_modes.clear();
        self.pending_present_mode = None;
        destroy_offscreen_vec(&self.device, &mut self.headless_images);

        // Teardown order (VUID-vkDestroySemaphore-semaphore-05149):
        // Destroy `VkSwapchainKHR` FIRST (after `present_queue` idle), so the presentation
        // engine releases all `present_ready` wait semaphores before destroying semaphores!
        if self.swapchain != vk::SwapchainKHR::null()
            && let Some(ref loader) = self.device.extensions().swapchain
        {
            // SAFETY: `present_queue` was drained idle before destroying `self.swapchain`.
            unsafe { loader.destroy_swapchain(self.swapchain, None) };
            self.swapchain = vk::SwapchainKHR::null();
        }

        self.swapchain_images.clear();
        destroy_semaphore_vec(&self.device, &mut self.present_ready_sems);
        destroy_semaphore_vec(&self.device, &mut self.acquire_sems);
        self.acquire_sem_last_present_val.clear();
    }

    pub(super) fn destroy_surface(&mut self) {
        if self.surface != vk::SurfaceKHR::null()
            && let Some(ref loader) = self.surface_loader
        {
            // SAFETY: Swapchain was already destroyed before destroying `self.surface`.
            unsafe { loader.destroy_surface(self.surface, None) };
            self.surface = vk::SurfaceKHR::null();
        }
    }
}

/// Queries compatible swapchain present modes via `VK_KHR_get_surface_capabilities2` +
/// `VK_KHR/EXT_surface_maintenance1` when `swapchain_maintenance1` is enabled on `device`.
fn query_compatible_present_modes(
    device: &VulkanDevice,
    surface: vk::SurfaceKHR,
    initial_mode: vk::PresentModeKHR,
    surface_modes: &[vk::PresentModeKHR],
) -> Vec<vk::PresentModeKHR> {
    let instance = device.instance();
    if !device.caps().swapchain_maintenance1
        || !instance.is_get_surface_capabilities2_enabled()
        || instance.surface_maintenance1() == SurfaceMaintenance1Variant::None
    {
        return Vec::new();
    }
    let caps2_loader =
        ash::khr::get_surface_capabilities2::Instance::new(instance.entry(), instance.raw());
    let pd = device.physical_device();

    let mut mode_info = vk::SurfacePresentModeEXT::default().present_mode(initial_mode);
    let surface_info = vk::PhysicalDeviceSurfaceInfo2KHR::default()
        .surface(surface)
        .push_next(&mut mode_info);

    let mut compat = vk::SurfacePresentModeCompatibilityEXT::default();
    let mut caps2 = vk::SurfaceCapabilities2KHR::default().push_next(&mut compat);
    // SAFETY: `VK_KHR_get_surface_capabilities2` and `surface_maintenance1` are enabled on
    // `instance`; step 1 queries `present_mode_count` with null `p_present_modes`.
    if unsafe {
        caps2_loader
            .get_physical_device_surface_capabilities2(pd, &surface_info, &mut caps2)
            .is_err()
    } {
        return Vec::new();
    }
    let count = compat.present_mode_count as usize;
    if count == 0 {
        return Vec::new();
    }

    let mut raw_modes = vec![vk::PresentModeKHR::FIFO; count];
    let mut mode_info2 = vk::SurfacePresentModeEXT::default().present_mode(initial_mode);
    let surface_info2 = vk::PhysicalDeviceSurfaceInfo2KHR::default()
        .surface(surface)
        .push_next(&mut mode_info2);
    let mut compat2 = vk::SurfacePresentModeCompatibilityEXT {
        present_mode_count: count as u32,
        p_present_modes: raw_modes.as_mut_ptr(),
        ..Default::default()
    };
    let mut caps2_fill = vk::SurfaceCapabilities2KHR::default().push_next(&mut compat2);
    // SAFETY: `raw_modes` has length `count` matching step 1 and stays live through the call.
    if unsafe {
        caps2_loader
            .get_physical_device_surface_capabilities2(pd, &surface_info2, &mut caps2_fill)
            .is_err()
    } {
        return Vec::new();
    }
    raw_modes.truncate((compat2.present_mode_count as usize).min(count));
    negotiate_compatible_present_modes(initial_mode, surface_modes, &raw_modes)
}

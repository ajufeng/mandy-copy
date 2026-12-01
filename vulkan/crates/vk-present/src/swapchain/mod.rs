//! Full WSI Swapchain & Headless Offscreen Target State Machine (`SwapchainManager`).

mod targets;
mod types;

pub use types::{
    AcquiredTarget, SimulatedWsiFault, SwapchainConfig, SwapchainState, SwapchainStats,
    bytes_per_pixel, can_switch_present_mode_inline, negotiate_compatible_present_modes,
};

use std::sync::Arc;

use ash::vk;
use vk_backend::{QueueHandle, VulkanDevice};

use crate::composer::ReadbackBuffer;
use crate::error::PresentError;
use crate::mailbox::submit_on_queue;
use crate::surface::{SurfaceColorSpace, SurfaceExtent, SurfaceHost};

use types::{OffscreenTargetImage, select_present_mode};

pub struct SwapchainManager {
    pub(super) device: Arc<VulkanDevice>,
    pub(super) host: Arc<dyn SurfaceHost>,
    pub(super) present_queue: QueueHandle,
    pub(super) config: SwapchainConfig,
    pub(super) state: SwapchainState,

    // Real WSI loaders & handles (only populated when `!host.is_headless()`).
    pub(super) surface_loader: Option<ash::khr::surface::Instance>,
    pub(super) surface: vk::SurfaceKHR,
    pub(super) swapchain: vk::SwapchainKHR,
    pub(super) swapchain_images: Vec<vk::Image>,
    /// Per-swapchain-image binary semaphores (`present_ready[img_idx]`, plan §3.8).
    pub(super) present_ready_sems: Vec<vk::Semaphore>,
    /// Round-robin acquire binary semaphores (one per swapchain image slot).
    pub(super) acquire_sems: Vec<vk::Semaphore>,
    /// Last `present_timeline` value whose submission waited on `acquire_sems[i]`.
    pub(super) acquire_sem_last_present_val: Vec<u64>,
    pub(super) acquire_sem_cursor: usize,

    // Headless offscreen target ring (only populated when `host.is_headless()`).
    pub(in crate::swapchain) headless_images: Vec<OffscreenTargetImage>,
    pub(super) headless_cursor: usize,
    pub(super) readback: Option<ReadbackBuffer>,
    pub(super) supports_readback_copy: bool,

    // Active negotiated target properties vs. last host-requested properties (prevents thrash!).
    pub(super) extent: SurfaceExtent,
    pub(super) format: vk::Format,
    pub(super) color_space: SurfaceColorSpace,
    pub(super) requested_extent: SurfaceExtent,
    pub(super) requested_color_space: SurfaceColorSpace,
    pub(super) vsync: bool,
    pub(super) available_present_modes: Vec<vk::PresentModeKHR>,
    pub(super) compatible_present_modes: Vec<vk::PresentModeKHR>,
    pub(super) active_present_mode: vk::PresentModeKHR,
    pub(super) pending_present_mode: Option<vk::PresentModeKHR>,
    pub(super) stats: SwapchainStats,
}

impl SwapchainManager {
    /// Creates a [`SwapchainManager`] bound to `host` and performs initial surface & target setup.
    pub fn new(
        device: Arc<VulkanDevice>,
        host: Arc<dyn SurfaceHost>,
        config: SwapchainConfig,
    ) -> Result<Self, PresentError> {
        let present_queue = device.queues().present.clone();
        let surface_loader = if host.is_headless() {
            None
        } else {
            Some(ash::khr::surface::Instance::new(
                device.instance().entry(),
                device.instance().raw(),
            ))
        };

        let mut mgr = Self {
            device,
            host,
            present_queue,
            config,
            state: SwapchainState::NeedsRecreate,
            surface_loader,
            surface: vk::SurfaceKHR::null(),
            swapchain: vk::SwapchainKHR::null(),
            swapchain_images: Vec::new(),
            present_ready_sems: Vec::new(),
            acquire_sems: Vec::new(),
            acquire_sem_last_present_val: Vec::new(),
            acquire_sem_cursor: 0,
            headless_images: Vec::new(),
            headless_cursor: 0,
            readback: None,
            supports_readback_copy: false,
            extent: SurfaceExtent::new(0, 0),
            format: config.headless_format,
            color_space: SurfaceColorSpace::SdrSrgb,
            requested_extent: SurfaceExtent::new(0, 0),
            requested_color_space: SurfaceColorSpace::SdrSrgb,
            vsync: config.vsync,
            available_present_modes: Vec::new(),
            compatible_present_modes: Vec::new(),
            active_present_mode: vk::PresentModeKHR::FIFO,
            pending_present_mode: None,
            stats: SwapchainStats::default(),
        };

        mgr.create_surface()?;
        mgr.ensure_ready(config.vsync)?;
        Ok(mgr)
    }

    /// Returns the present [`QueueHandle`].
    #[inline]
    pub fn present_queue(&self) -> &QueueHandle {
        &self.present_queue
    }

    /// Returns `true` when `present_queue` has its own dedicated `VkQueue` (lock-free present!).
    #[inline]
    pub fn is_present_queue_dedicated(&self) -> bool {
        self.present_queue.dedicated
    }

    /// Returns the current [`SwapchainState`].
    #[inline]
    pub fn state(&self) -> SwapchainState {
        self.state
    }

    /// Returns the active swapchain/target extent.
    #[inline]
    pub fn extent(&self) -> SurfaceExtent {
        self.extent
    }

    /// Returns the active swapchain/target pixel format.
    #[inline]
    pub fn format(&self) -> vk::Format {
        self.format
    }

    /// Returns the active negotiated [`SurfaceColorSpace`].
    #[inline]
    pub fn color_space(&self) -> SurfaceColorSpace {
        self.color_space
    }

    /// Returns a reference to the optional host-visible [`ReadbackBuffer`].
    #[inline]
    pub fn readback_buffer(&self) -> Option<&ReadbackBuffer> {
        self.readback.as_ref()
    }

    /// Returns accumulated WSI lifecycle statistics.
    #[inline]
    pub fn stats(&self) -> SwapchainStats {
        self.stats
    }

    /// Returns the compatible swapchain present modes passed to `vkCreateSwapchainKHR` via
    /// `VkSwapchainPresentModesCreateInfoEXT/KHR` (empty when `swapchain_maintenance1` is off).
    #[inline]
    pub fn compatible_present_modes(&self) -> &[vk::PresentModeKHR] {
        &self.compatible_present_modes
    }

    /// Returns the currently active `VkPresentModeKHR`.
    #[inline]
    pub fn active_present_mode(&self) -> vk::PresentModeKHR {
        self.active_present_mode
    }

    /// Returns the pending inline `VkPresentModeKHR` switch queued for the next `queue_present`.
    #[inline]
    pub fn pending_present_mode(&self) -> Option<vk::PresentModeKHR> {
        self.pending_present_mode
    }

    /// Marks the swapchain needing recreation (e.g. after resize or color-space event).
    pub fn mark_needs_recreate(&mut self) {
        if self.state != SwapchainState::DeviceLost && self.state != SwapchainState::SurfaceLost {
            self.state = SwapchainState::NeedsRecreate;
        }
    }

    /// Transitions into `SurfaceLost` state: drains `present_queue`, destroys swapchain,
    /// per-image semaphores, and native `VkSurfaceKHR`.
    pub fn handle_surface_lost(&mut self) {
        self.stats.surface_lost_count += 1;
        self.drain_present_queue_idle();
        self.destroy_swapchain_and_targets();
        self.destroy_surface();
        self.state = SwapchainState::SurfaceLost;
    }

    /// Transitions into `FullScreenExclusiveLost` state and schedules swapchain recreation.
    pub fn handle_full_screen_exclusive_lost(&mut self) {
        self.stats.fse_lost_count += 1;
        self.drain_present_queue_idle();
        self.destroy_swapchain_and_targets();
        self.state = SwapchainState::FullScreenExclusiveLost;
    }

    /// Transitions into `OutOfDate` recovery: drains `present_queue`, destroys old swapchain
    /// and per-image semaphores, ready for immediate recreation.
    pub fn handle_out_of_date(&mut self) {
        self.stats.out_of_date_count += 1;
        self.drain_present_queue_idle();
        self.destroy_swapchain_and_targets();
        self.state = SwapchainState::NeedsRecreate;
    }

    /// Latches `DeviceLost` permanently.
    pub fn mark_device_lost(&mut self) {
        self.state = SwapchainState::DeviceLost;
    }

    /// Ensures the surface and swapchain/offscreen target match the host's current extent,
    /// color space, and `vsync` setting.
    ///
    /// Returns `Ok(true)` if ready to acquire/present, `Ok(false)` if minimized (`0x0` extent).
    pub fn ensure_ready(&mut self, vsync: bool) -> Result<bool, PresentError> {
        if self.state == SwapchainState::DeviceLost {
            return Err(PresentError::DeviceLost("swapchain manager latched device lost".into()));
        }

        if self.state == SwapchainState::SurfaceLost {
            self.create_surface()?;
            self.state = SwapchainState::NeedsRecreate;
        }

        let desired_extent = self.host.client_extent();
        if desired_extent.is_minimized() {
            if self.state != SwapchainState::Minimized {
                self.drain_present_queue_idle();
                self.destroy_swapchain_and_targets();
                self.extent = SurfaceExtent::new(0, 0);
                self.state = SwapchainState::Minimized;
            }
            self.stats.minimized_skips += 1;
            return Ok(false);
        }

        let desired_cs = self.host.color_space();
        // When `VK_KHR/EXT_swapchain_maintenance1` is active and ONLY `vsync` changed to a
        // compatible present mode, switch inline via `VkSwapchainPresentModeInfoEXT/KHR` without
        // recreating the swapchain!
        if !self.host.is_headless()
            && self.state == SwapchainState::Ready
            && desired_extent == self.requested_extent
            && desired_cs == self.requested_color_space
            && vsync != self.vsync
        {
            let desired_mode = select_present_mode(&self.available_present_modes, vsync);
            if can_switch_present_mode_inline(
                self.device.caps().swapchain_maintenance1,
                desired_mode,
                &self.compatible_present_modes,
            ) {
                self.vsync = vsync;
                self.pending_present_mode =
                    (desired_mode != self.active_present_mode).then_some(desired_mode);
                return Ok(true);
            }
        }

        let (needs_recreate, cs_changed) = should_recreate_for_request(
            self.state,
            desired_extent,
            self.requested_extent,
            desired_cs,
            self.requested_color_space,
            vsync,
            self.vsync,
        );

        if needs_recreate {
            if cs_changed {
                self.stats.color_space_switches += 1;
            }
            self.recreate_targets(desired_extent, desired_cs, vsync)?;
        }

        Ok(true)
    }

    /// Records the `present_timeline` value whose submission waited on `acquire_sem_index`,
    /// guaranteeing `acquire_sems[acquire_sem_index]` is never reused before that wait retires
    /// (`VUID-vkAcquireNextImageKHR-semaphore-01779`).
    pub fn record_acquire_sem_present_val(
        &mut self,
        acquire_sem_index: Option<usize>,
        present_val: u64,
    ) {
        if let Some(idx) = acquire_sem_index
            && let Some(slot) = self.acquire_sem_last_present_val.get_mut(idx)
        {
            *slot = (*slot).max(present_val);
        }
    }

    /// Returns the `present_timeline` wait value tracked for `acquire_sem_index`.
    #[inline]
    pub fn acquire_sem_last_present_val(&self, acquire_sem_index: usize) -> u64 {
        self.acquire_sem_last_present_val
            .get(acquire_sem_index)
            .copied()
            .unwrap_or(0)
    }

    /// Acquires the next swapchain or headless offscreen image, applying an optional
    /// `injected_fault` (for deterministic WSI lifecycle testing).
    ///
    /// On real WSI swapchains, waits on `present_timeline` until the previous submission using
    /// the selected binary `acquire_sem` has retired before passing it to `vkAcquireNextImageKHR`.
    pub fn acquire_next_target(
        &mut self,
        timeout_ns: u64,
        present_timeline: vk::Semaphore,
        injected_fault: Option<SimulatedWsiFault>,
    ) -> Result<AcquiredTarget, PresentError> {
        if self.state == SwapchainState::DeviceLost {
            return Err(PresentError::DeviceLost("device lost".into()));
        }
        if self.state == SwapchainState::Minimized || self.extent.is_minimized() {
            self.stats.minimized_skips += 1;
            return Err(PresentError::Minimized);
        }

        if let Some(fault) = injected_fault {
            match fault {
                SimulatedWsiFault::OutOfDate => {
                    self.handle_out_of_date();
                    return Err(PresentError::OutOfDate);
                }
                SimulatedWsiFault::SurfaceLost => {
                    self.handle_surface_lost();
                    return Err(PresentError::SurfaceLost);
                }
                SimulatedWsiFault::FullScreenExclusiveModeLost => {
                    self.handle_full_screen_exclusive_lost();
                    return Err(PresentError::FullScreenExclusiveModeLost);
                }
                SimulatedWsiFault::DeviceLost => {
                    self.mark_device_lost();
                    return Err(PresentError::DeviceLost("injected WSI device lost".into()));
                }
                SimulatedWsiFault::Suboptimal => {}
            }
        }

        if self.host.is_headless() {
            if self.headless_images.is_empty() {
                return Err(PresentError::OutOfDate);
            }
            let idx = self.headless_cursor % self.headless_images.len();
            self.headless_cursor = self.headless_cursor.wrapping_add(1);
            let suboptimal = matches!(injected_fault, Some(SimulatedWsiFault::Suboptimal));
            if suboptimal {
                self.stats.suboptimal_count += 1;
                self.state = SwapchainState::NeedsRecreate;
            }
            return Ok(AcquiredTarget {
                image_index: idx as u32,
                image: self.headless_images[idx].image,
                extent: self.extent,
                format: self.format,
                color_space: self.color_space,
                acquire_sem: None,
                acquire_sem_index: None,
                present_ready_sem: None,
                final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                suboptimal,
            });
        }

        if self.swapchain == vk::SwapchainKHR::null() || self.acquire_sems.is_empty() {
            self.mark_needs_recreate();
            return Err(PresentError::OutOfDate);
        }

        let swapchain_loader = self.device.extensions().swapchain.as_ref().ok_or_else(|| {
            PresentError::MissingCapability("VK_KHR_swapchain not enabled on device".into())
        })?;
        let sem_idx = self.acquire_sem_cursor % self.acquire_sems.len();
        let prev_present_val = self
            .acquire_sem_last_present_val
            .get(sem_idx)
            .copied()
            .unwrap_or(0);
        if prev_present_val > 0 && present_timeline != vk::Semaphore::null() {
            let sems = [present_timeline];
            let vals = [prev_present_val];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            // SAFETY: `present_timeline` is a live timeline semaphore owned by `self.device`;
            // waiting guarantees the previous submission waiting on `acquire_sems[sem_idx]` has
            // retired (`VUID-vkAcquireNextImageKHR-semaphore-01779`).
            if let Err(res) = unsafe { self.device.raw().wait_semaphores(&wait_info, timeout_ns) } {
                if res == vk::Result::ERROR_DEVICE_LOST {
                    self.mark_device_lost();
                }
                return Err(PresentError::vk("vkWaitSemaphores(acquire_sem_reuse)", res));
            }
        }
        self.acquire_sem_cursor = self.acquire_sem_cursor.wrapping_add(1);
        let acquire_sem = self.acquire_sems[sem_idx];

        // NOTE: Per Plan v5 §3.8, `vkAcquireNextImageKHR` is NEVER called under `exec_lock`!
        // SAFETY: `self.swapchain` and `acquire_sem` are live; `acquire_sem` is unsignaled and
        // any prior submission waiting on it has retired above.
        let acq = unsafe {
            swapchain_loader.acquire_next_image(
                self.swapchain,
                timeout_ns,
                acquire_sem,
                vk::Fence::null(),
            )
        };
        match acq {
            Ok((image_index, suboptimal)) => {
                if suboptimal {
                    self.stats.suboptimal_count += 1;
                    self.state = SwapchainState::NeedsRecreate;
                }
                let idx = image_index as usize;
                Ok(AcquiredTarget {
                    image_index,
                    image: self.swapchain_images[idx],
                    extent: self.extent,
                    format: self.format,
                    color_space: self.color_space,
                    acquire_sem: Some(acquire_sem),
                    acquire_sem_index: Some(sem_idx),
                    present_ready_sem: Some(self.present_ready_sems[idx]),
                    final_layout: vk::ImageLayout::PRESENT_SRC_KHR,
                    suboptimal,
                })
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.handle_out_of_date();
                Err(PresentError::OutOfDate)
            }
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                self.handle_surface_lost();
                Err(PresentError::SurfaceLost)
            }
            Err(vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                self.handle_full_screen_exclusive_lost();
                Err(PresentError::FullScreenExclusiveModeLost)
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.mark_device_lost();
                Err(PresentError::DeviceLost(
                    "vkAcquireNextImageKHR returned VK_ERROR_DEVICE_LOST".into(),
                ))
            }
            Err(res) => Err(PresentError::vk("vkAcquireNextImageKHR", res)),
        }
    }

    /// Queues `vkQueuePresentKHR` for an acquired WSI target (or accounts a headless present),
    /// synchronizing via the unified Level 1 `exec_lock` only when `present_queue` is shared.
    pub fn queue_present(
        &mut self,
        target: &AcquiredTarget,
        injected_fault: Option<SimulatedWsiFault>,
    ) -> Result<bool, PresentError> {
        if let Some(fault) = injected_fault {
            match fault {
                SimulatedWsiFault::OutOfDate => {
                    self.handle_out_of_date();
                    return Err(PresentError::OutOfDate);
                }
                SimulatedWsiFault::SurfaceLost => {
                    self.handle_surface_lost();
                    return Err(PresentError::SurfaceLost);
                }
                SimulatedWsiFault::FullScreenExclusiveModeLost => {
                    self.handle_full_screen_exclusive_lost();
                    return Err(PresentError::FullScreenExclusiveModeLost);
                }
                SimulatedWsiFault::DeviceLost => {
                    self.mark_device_lost();
                    return Err(PresentError::DeviceLost(
                        "injected present VK_ERROR_DEVICE_LOST".into(),
                    ));
                }
                SimulatedWsiFault::Suboptimal => {
                    self.stats.suboptimal_count += 1;
                    self.stats.presented_frames += 1;
                    self.state = SwapchainState::NeedsRecreate;
                    return Ok(true);
                }
            }
        }

        if self.host.is_headless() {
            self.stats.presented_frames += 1;
            return Ok(target.suboptimal);
        }

        let swapchain_loader = self.device.extensions().swapchain.as_ref().ok_or_else(|| {
            PresentError::MissingCapability("VK_KHR_swapchain not enabled on device".into())
        })?;
        let wait_sems = [target.present_ready_sem.unwrap_or(vk::Semaphore::null())];
        let swapchains = [self.swapchain];
        let image_indices = [target.image_index];
        let switching_mode = self.pending_present_mode.filter(|&mode| {
            can_switch_present_mode_inline(
                self.device.caps().swapchain_maintenance1,
                mode,
                &self.compatible_present_modes,
            )
        });
        let switch_modes = [switching_mode.unwrap_or(self.active_present_mode)];
        let mut present_mode_info =
            vk::SwapchainPresentModeInfoEXT::default().present_modes(&switch_modes);
        let mut present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_sems)
            .swapchains(&swapchains)
            .image_indices(&image_indices);
        if switching_mode.is_some() {
            present_info = present_info.push_next(&mut present_mode_info);
        }

        let res = if self.present_queue.dedicated {
            // SAFETY: Dedicated present queue requires no cross-role host lock; `present_info`
            // references live swapchain and per-image `present_ready` binary semaphore.
            unsafe { swapchain_loader.queue_present(self.present_queue.queue, &present_info) }
        } else {
            self.present_queue.with_exec_lock(|vk_q| {
                // SAFETY: Unified Level 1 per-`VkQueue` host lock held across `vkQueuePresentKHR`.
                unsafe { swapchain_loader.queue_present(vk_q, &present_info) }
            })
        };

        match res {
            Ok(suboptimal) => {
                self.stats.presented_frames += 1;
                if let Some(new_mode) = switching_mode {
                    self.active_present_mode = new_mode;
                    self.pending_present_mode = None;
                    self.stats.present_mode_switches += 1;
                }
                if suboptimal {
                    self.stats.suboptimal_count += 1;
                    self.state = SwapchainState::NeedsRecreate;
                }
                Ok(suboptimal)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.handle_out_of_date();
                Err(PresentError::OutOfDate)
            }
            Err(vk::Result::ERROR_SURFACE_LOST_KHR) => {
                self.handle_surface_lost();
                Err(PresentError::SurfaceLost)
            }
            Err(vk::Result::ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) => {
                self.handle_full_screen_exclusive_lost();
                Err(PresentError::FullScreenExclusiveModeLost)
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.mark_device_lost();
                Err(PresentError::DeviceLost(
                    "vkQueuePresentKHR returned VK_ERROR_DEVICE_LOST".into(),
                ))
            }
            Err(r) => Err(PresentError::vk("vkQueuePresentKHR", r)),
        }
    }

    /// Drains an acquired WSI binary semaphore with an empty `vkQueueSubmit2` if a frame fails
    /// after `vkAcquireNextImageKHR` before its blit was submitted.
    ///
    /// # Safety
    /// - `sem` must be either `vk::Semaphore::null()` or a valid, live binary `VkSemaphore`
    ///   owned by `self.device` with a pending or completed signal operation, remaining alive
    ///   until the drain submission completes on `present_queue`.
    /// - If `self.present_queue.dedicated == true`, caller must uphold single-owner host access.
    pub unsafe fn drain_acquire_semaphore(
        &mut self,
        sem: vk::Semaphore,
    ) -> Result<(), PresentError> {
        if sem == vk::Semaphore::null() {
            return Ok(());
        }
        let waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(sem)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let submit = vk::SubmitInfo2::default().wait_semaphore_infos(&waits);
        submit_on_queue(&self.device, &self.present_queue, &[submit])?;
        self.mark_needs_recreate();
        Ok(())
    }

    /// Waits for `present_queue` to drain idle (holding unified Level 1 lock if shared).
    pub fn drain_present_queue_idle(&self) {
        if self.present_queue.dedicated {
            // SAFETY: Dedicated present queue; errors ignored during drain/teardown.
            let _ = unsafe { self.device.raw().queue_wait_idle(self.present_queue.queue) };
        } else {
            self.present_queue.with_exec_lock(|vk_q| {
                // SAFETY: Unified Level 1 lock held across `vkQueueWaitIdle`.
                let _ = unsafe { self.device.raw().queue_wait_idle(vk_q) };
            });
        }
    }

    fn create_surface(&mut self) -> Result<(), PresentError> {
        self.destroy_surface();
        if let Some(surface) = self.host.create_vk_surface(self.device.instance())? {
            self.surface = surface;
        }
        Ok(())
    }

    fn recreate_targets(
        &mut self,
        desired_extent: SurfaceExtent,
        desired_cs: SurfaceColorSpace,
        vsync: bool,
    ) -> Result<(), PresentError> {
        self.drain_present_queue_idle();
        self.destroy_swapchain_and_targets();

        if self.host.is_headless() {
            self.create_headless_targets(desired_extent, desired_cs, vsync)?;
        } else {
            self.create_wsi_swapchain(desired_extent, desired_cs, vsync)?;
        }

        // Only allocate ReadbackBuffer when headless or WSI swapchain enabled `TRANSFER_SRC`
        // (prevents `VUID-vkCmdCopyImageToBuffer-srcImage-00171` on surfaces lacking TRANSFER_SRC).
        if self.config.enable_readback && self.supports_readback_copy {
            let bpp = bytes_per_pixel(self.format);
            let byte_size = u64::from(self.extent.width)
                .saturating_mul(u64::from(self.extent.height))
                .saturating_mul(u64::from(bpp));
            self.readback = Some(ReadbackBuffer::new(self.device.clone(), byte_size)?);
        }

        self.stats.recreate_count += 1;
        self.state = SwapchainState::Ready;
        Ok(())
    }
}

impl Drop for SwapchainManager {
    fn drop(&mut self) {
        self.drain_present_queue_idle();
        self.destroy_swapchain_and_targets();
        self.destroy_surface();
    }
}

/// Pure helper deciding whether host-requested properties changed relative to the last
/// swapchain creation request (avoids thrashing when negotiated fallback differs from requested).
#[inline]
pub(super) fn should_recreate_for_request(
    state: SwapchainState,
    desired_extent: SurfaceExtent,
    requested_extent: SurfaceExtent,
    desired_cs: SurfaceColorSpace,
    requested_cs: SurfaceColorSpace,
    vsync: bool,
    current_vsync: bool,
) -> (bool, bool) {
    let cs_changed = state == SwapchainState::Ready && desired_cs != requested_cs;
    let extent_changed = state == SwapchainState::Ready && desired_extent != requested_extent;
    let vsync_changed = state == SwapchainState::Ready && vsync != current_vsync;
    (
        state != SwapchainState::Ready || cs_changed || extent_changed || vsync_changed,
        cs_changed,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requested_vs_negotiated_fallback_does_not_thrash_recreate() {
        // Suppose host requested HDR10 + 1920x1080, while driver negotiated SDR + clamped 1280x720.
        // Because `should_recreate_for_request` diffs against `requested_*` (not negotiated),
        // subsequent frames with the same host request must NOT recreate!
        let (recreate, cs_changed) = should_recreate_for_request(
            SwapchainState::Ready,
            SurfaceExtent::new(1920, 1080),
            SurfaceExtent::new(1920, 1080),
            SurfaceColorSpace::Hdr10St2084,
            SurfaceColorSpace::Hdr10St2084,
            true,
            true,
        );
        assert!(!recreate);
        assert!(!cs_changed);

        // Changing host color space back to SDR DOES trigger recreate + cs_changed.
        let (recreate2, cs_changed2) = should_recreate_for_request(
            SwapchainState::Ready,
            SurfaceExtent::new(1920, 1080),
            SurfaceExtent::new(1920, 1080),
            SurfaceColorSpace::SdrSrgb,
            SurfaceColorSpace::Hdr10St2084,
            true,
            true,
        );
        assert!(recreate2);
        assert!(cs_changed2);
    }

    #[test]
    fn acquire_sem_present_val_tracker_is_monotonic_per_slot() {
        let mut tracker = [0u64; 2];
        // Simulate two acquire semaphores cycling independently of 3 compose slots.
        tracker[0] = tracker[0].max(5);
        tracker[1] = tracker[1].max(6);
        tracker[0] = tracker[0].max(3); // stale lower value must not regress
        assert_eq!(tracker[0], 5);
        assert_eq!(tracker[1], 6);
        tracker[0] = tracker[0].max(9);
        assert_eq!(tracker[0], 9);
    }
}


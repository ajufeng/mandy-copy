//! Full WSI Swapchain & Headless Offscreen Target State Machine (`SwapchainManager`).
//!
//! Explicitly models and handles every WSI lifecycle event (Plan v5 §3.8–§3.9 & v4.1 §1.9):
//! - `VK_SUCCESS` / `VK_SUBOPTIMAL_KHR` / `VK_ERROR_OUT_OF_DATE_KHR`
//! - `VK_ERROR_SURFACE_LOST_KHR` (retire swapchain + surface, recreate via [`SurfaceHost`])
//! - `VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT`
//! - `0x0` minimized extent (destroy/pause active swapchain without error; resume on restore)
//! - HDR10 / SDR color-space switch (recreate swapchain with updated `VkColorSpaceKHR`)
//! - `VK_ERROR_DEVICE_LOST`
//! - Per-swapchain-image binary semaphores (`present_ready[img_idx]`) and per-acquire binary
//!   semaphores (`acquire_sems`), strictly destroyed on recreate and `Drop` (0 VVL leaks!).
//! - Unified per-`VkQueue` synchronization when `present_queue` shares a `VkQueue` with
//!   `direct_queue` (or lock-free when `present_queue.dedicated == true`).


use ash::vk;
use vk_backend::VulkanDevice;

use crate::error::PresentError;
use crate::surface::{SurfaceColorSpace, SurfaceExtent};


/// Configuration for [`crate::SwapchainManager`].
#[derive(Clone, Copy, Debug)]
pub struct SwapchainConfig {
    /// Prefer `FIFO` (vsync) over `MAILBOX` / `IMMEDIATE`.
    pub vsync: bool,
    /// Enable offscreen frame readback staging (always enabled for headless capture tests).
    pub enable_readback: bool,
    /// Preferred headless/offscreen target pixel format (`R8G8B8A8_UNORM` by default).
    pub headless_format: vk::Format,
}

impl Default for SwapchainConfig {
    fn default() -> Self {
        Self {
            vsync: true,
            enable_readback: true,
            headless_format: vk::Format::R8G8B8A8_UNORM,
        }
    }
}

/// Current lifecycle state of [`crate::SwapchainManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainState {
    /// Active swapchain or headless offscreen target is ready for acquire/present.
    Ready,
    /// Window client extent is `0x0`; acquire/present is skipped cleanly.
    Minimized,
    /// Swapchain reported `SUBOPTIMAL` or `OUT_OF_DATE` / extent or color-space changed.
    NeedsRecreate,
    /// Surface reported `VK_ERROR_SURFACE_LOST_KHR`; surface + swapchain must be rebuilt.
    SurfaceLost,
    /// Exclusive fullscreen ownership was lost (`VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT`).
    FullScreenExclusiveLost,
    /// Logical Vulkan device was lost (`VK_ERROR_DEVICE_LOST`).
    DeviceLost,
}

/// Fault injection kinds used by headless WSI lifecycle tests to exercise real recovery paths
/// deterministically without needing a live display compositor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimulatedWsiFault {
    /// Simulate `VK_SUBOPTIMAL_KHR` on acquire or present.
    Suboptimal,
    /// Simulate `VK_ERROR_OUT_OF_DATE_KHR` on acquire or present.
    OutOfDate,
    /// Simulate `VK_ERROR_SURFACE_LOST_KHR` (triggers full surface destroy + recreate callback).
    SurfaceLost,
    /// Simulate `VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT`.
    FullScreenExclusiveModeLost,
    /// Simulate `VK_ERROR_DEVICE_LOST`.
    DeviceLost,
}

/// Acquired swapchain or headless offscreen image ready for blit + present.
#[derive(Clone, Copy, Debug)]
pub struct AcquiredTarget {
    /// Swapchain image index (`0..image_count`, or `0..3` for headless ring).
    pub image_index: u32,
    /// Target `VkImage` handle.
    pub image: vk::Image,
    /// Target extent in pixels.
    pub extent: SurfaceExtent,
    /// Target `VkFormat`.
    pub format: vk::Format,
    /// Active [`SurfaceColorSpace`].
    pub color_space: SurfaceColorSpace,
    /// Binary semaphore signaled by `vkAcquireNextImageKHR` (`None` in headless mode).
    pub acquire_sem: Option<vk::Semaphore>,
    /// Index into `SwapchainManager::acquire_sems` (for tracking `present_timeline` retirement).
    pub acquire_sem_index: Option<usize>,
    /// Per-swapchain-image binary semaphore waited on by `vkQueuePresentKHR` (`None` in headless mode).
    pub present_ready_sem: Option<vk::Semaphore>,
    /// Final layout required before `vkQueuePresentKHR` (`PRESENT_SRC_KHR` for WSI, `TRANSFER_SRC_OPTIMAL` for headless).
    pub final_layout: vk::ImageLayout,
    /// `true` if acquire returned `VK_SUBOPTIMAL_KHR`.
    pub suboptimal: bool,
}

/// Counters tracking every WSI recovery and recreation event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SwapchainStats {
    /// Total swapchain / offscreen target recreations performed.
    pub recreate_count: u64,
    /// Total `VK_SUBOPTIMAL_KHR` observations.
    pub suboptimal_count: u64,
    /// Total `VK_ERROR_OUT_OF_DATE_KHR` recoveries.
    pub out_of_date_count: u64,
    /// Total `VK_ERROR_SURFACE_LOST_KHR` recoveries (surface destroyed & recreated).
    pub surface_lost_count: u64,
    /// Total `VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT` recoveries.
    pub fse_lost_count: u64,
    /// Total frames skipped cleanly due to `0x0` minimized extent.
    pub minimized_skips: u64,
    /// Total HDR/SDR color-space switches performed.
    pub color_space_switches: u64,
    /// Total inline per-present mode switches performed via `swapchain_maintenance1`.
    pub present_mode_switches: u64,
    /// Total successfully presented frames.
    pub presented_frames: u64,
}

pub(super) struct OffscreenTargetImage {
    pub(super) image: vk::Image,
    pub(super) memory: vk::DeviceMemory,
}

/// Returns bytes per pixel for supported swapchain/headless capture formats.
#[inline]
pub const fn bytes_per_pixel(format: vk::Format) -> u32 {
    match format {
        vk::Format::R16G16B16A16_SFLOAT => 8,
        _ => 4,
    }
}

pub(super) fn select_surface_format(
    formats: &[vk::SurfaceFormatKHR],
    desired_cs: SurfaceColorSpace,
) -> Result<(vk::SurfaceFormatKHR, SurfaceColorSpace), PresentError> {
    if formats.is_empty() {
        return Err(PresentError::UnsupportedFormat(
            "surface advertised zero formats".into(),
        ));
    }
    if desired_cs == SurfaceColorSpace::Hdr10St2084
        && let Some(&fmt) = formats.iter().find(|f| {
            f.color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT
                && matches!(
                    f.format,
                    vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32
                )
        })
    {
        return Ok((fmt, SurfaceColorSpace::Hdr10St2084));
    }
    if desired_cs == SurfaceColorSpace::ExtendedLinear
        && let Some(&fmt) = formats.iter().find(|f| {
            f.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
                && f.format == vk::Format::R16G16B16A16_SFLOAT
        })
    {
        return Ok((fmt, SurfaceColorSpace::ExtendedLinear));
    }
    if let Some(&fmt) = formats.iter().find(|f| {
        f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            && matches!(
                f.format,
                vk::Format::B8G8R8A8_UNORM | vk::Format::R8G8B8A8_UNORM
            )
    }) {
        return Ok((fmt, SurfaceColorSpace::SdrSrgb));
    }
    if let Some(&fmt) = formats.iter().find(|f| {
        f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            && matches!(
                f.format,
                vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB
            )
    }) {
        return Ok((fmt, SurfaceColorSpace::SdrSrgb));
    }
    Ok((formats[0], SurfaceColorSpace::SdrSrgb))
}

pub(super) fn select_present_mode(modes: &[vk::PresentModeKHR], vsync: bool) -> vk::PresentModeKHR {
    if !vsync {
        if modes.contains(&vk::PresentModeKHR::MAILBOX) {
            return vk::PresentModeKHR::MAILBOX;
        }
        if modes.contains(&vk::PresentModeKHR::IMMEDIATE) {
            return vk::PresentModeKHR::IMMEDIATE;
        }
    }
    vk::PresentModeKHR::FIFO
}

/// Returns `true` for standard core-WSI swapchain present modes that carry no extra device
/// feature or `minImageCount == 1` prerequisites (`IMMEDIATE`, `MAILBOX`, `FIFO`, `FIFO_RELAXED`).
///
/// Explicitly excludes `VK_PRESENT_MODE_FIFO_LATEST_READY_KHR` (`1000361000`, which requires the
/// `presentModeFifoLatestReady` feature per `VUID-VkSwapchainPresentModesCreateInfoKHR-presentModeFifoLatestReady-10160`)
/// and `SHARED_*_REFRESH_KHR` (which conflict with `minImageCount >= 3` per `VUID-01383`).
#[inline]
const fn is_core_swapchain_present_mode(mode: vk::PresentModeKHR) -> bool {
    matches!(
        mode,
        vk::PresentModeKHR::IMMEDIATE
            | vk::PresentModeKHR::MAILBOX
            | vk::PresentModeKHR::FIFO
            | vk::PresentModeKHR::FIFO_RELAXED
    )
}

/// Filters and deduplicates `queried_compatible` modes returned by
/// `VkSurfacePresentModeCompatibilityKHR/EXT` against `surface_modes` and standard core-WSI
/// present modes, ensuring `initial_mode` is present per
/// `VUID-VkSwapchainPresentModesCreateInfoEXT-None-07762` while never smuggling extension-gated
/// modes (e.g. `FIFO_LATEST_READY_KHR` or `SHARED_*_REFRESH_KHR`).
///
/// Returns an empty vector if `initial_mode` is not a core mode or is absent from either
/// `surface_modes` or `queried_compatible` (caller then omits `VkSwapchainPresentModesCreateInfoEXT`).
pub fn negotiate_compatible_present_modes(
    initial_mode: vk::PresentModeKHR,
    surface_modes: &[vk::PresentModeKHR],
    queried_compatible: &[vk::PresentModeKHR],
) -> Vec<vk::PresentModeKHR> {
    if !is_core_swapchain_present_mode(initial_mode)
        || !surface_modes.contains(&initial_mode)
        || !queried_compatible.contains(&initial_mode)
    {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(queried_compatible.len());
    out.push(initial_mode);
    for &mode in queried_compatible {
        if is_core_swapchain_present_mode(mode)
            && surface_modes.contains(&mode)
            && !out.contains(&mode)
        {
            out.push(mode);
        }
    }
    out
}

/// Returns `true` when `desired_mode` can be switched inline via `VkSwapchainPresentModeInfoEXT/KHR`
/// without recreating the swapchain (`VUID-VkSwapchainPresentModeInfoEXT-pPresentModes-07761`).
#[inline]
pub fn can_switch_present_mode_inline(
    swapchain_maintenance1: bool,
    desired_mode: vk::PresentModeKHR,
    compatible_modes: &[vk::PresentModeKHR],
) -> bool {
    swapchain_maintenance1 && compatible_modes.contains(&desired_mode)
}

/// Selects a spec-valid `VkCompositeAlphaFlagBitsKHR` from `supported` (VUID-01280):
/// prefers `OPAQUE` -> `PRE_MULTIPLIED` -> `INHERIT` -> `POST_MULTIPLIED`.
pub(super) fn select_composite_alpha(
    supported: vk::CompositeAlphaFlagsKHR,
) -> Result<vk::CompositeAlphaFlagsKHR, PresentError> {
    for candidate in [
        vk::CompositeAlphaFlagsKHR::OPAQUE,
        vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
        vk::CompositeAlphaFlagsKHR::INHERIT,
        vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
    ] {
        if supported.contains(candidate) {
            return Ok(candidate);
        }
    }
    Err(PresentError::MissingCapability(
        "surface advertises no supported composite alpha mode".into(),
    ))
}

/// Computes spec-valid `VkSwapchainCreateInfoKHR::imageUsage` from `supported` (VUID-01274),
/// returning `(usage, supports_readback_copy)`.
pub(super) fn select_swapchain_usage(
    supported: vk::ImageUsageFlags,
    want_readback: bool,
) -> Result<(vk::ImageUsageFlags, bool), PresentError> {
    if !supported.contains(vk::ImageUsageFlags::TRANSFER_DST) {
        return Err(PresentError::UnsupportedFormat(
            "surface does not support VK_IMAGE_USAGE_TRANSFER_DST_BIT".into(),
        ));
    }
    let mut usage = vk::ImageUsageFlags::TRANSFER_DST;
    if supported.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
    }
    let supports_readback = want_readback && supported.contains(vk::ImageUsageFlags::TRANSFER_SRC);
    if supports_readback {
        usage |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    Ok((usage, supports_readback))
}

pub(super) fn destroy_semaphore_vec(device: &VulkanDevice, sems: &mut Vec<vk::Semaphore>) {
    for sem in sems.drain(..) {
        if sem != vk::Semaphore::null() {
            // SAFETY: Queue was drained idle prior to destroying semaphores.
            unsafe { device.raw().destroy_semaphore(sem, None) };
        }
    }
}

pub(super) fn destroy_offscreen_vec(device: &VulkanDevice, targets: &mut Vec<OffscreenTargetImage>) {
    for t in targets.drain(..) {
        // SAFETY: Queue was drained idle prior to destroying offscreen images & memory.
        unsafe {
            if t.image != vk::Image::null() {
                device.raw().destroy_image(t.image, None);
            }
            if t.memory != vk::DeviceMemory::null() {
                device.raw().free_memory(t.memory, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_selector_picks_hdr10_linear_and_sdr_cleanly() {
        let formats = [
            vk::SurfaceFormatKHR {
                format: vk::Format::B8G8R8A8_UNORM,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::A2B10G10R10_UNORM_PACK32,
                color_space: vk::ColorSpaceKHR::HDR10_ST2084_EXT,
            },
            vk::SurfaceFormatKHR {
                format: vk::Format::R16G16B16A16_SFLOAT,
                color_space: vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT,
            },
        ];

        let (hdr, cs) = select_surface_format(&formats, SurfaceColorSpace::Hdr10St2084).unwrap();
        assert_eq!(hdr.format, vk::Format::A2B10G10R10_UNORM_PACK32);
        assert_eq!(cs, SurfaceColorSpace::Hdr10St2084);

        let (lin, cs_lin) =
            select_surface_format(&formats, SurfaceColorSpace::ExtendedLinear).unwrap();
        assert_eq!(lin.format, vk::Format::R16G16B16A16_SFLOAT);
        assert_eq!(cs_lin, SurfaceColorSpace::ExtendedLinear);

        let (sdr, cs_sdr) = select_surface_format(&formats, SurfaceColorSpace::SdrSrgb).unwrap();
        assert_eq!(sdr.format, vk::Format::B8G8R8A8_UNORM);
        assert_eq!(cs_sdr, SurfaceColorSpace::SdrSrgb);
    }

    #[test]
    fn present_mode_selector_respects_vsync() {
        let modes = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::IMMEDIATE,
            vk::PresentModeKHR::MAILBOX,
        ];
        assert_eq!(select_present_mode(&modes, true), vk::PresentModeKHR::FIFO);
        assert_eq!(
            select_present_mode(&modes, false),
            vk::PresentModeKHR::MAILBOX
        );
    }

    #[test]
    fn composite_alpha_and_usage_selectors_respect_surface_capabilities() {
        assert_eq!(
            select_composite_alpha(vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED | vk::CompositeAlphaFlagsKHR::INHERIT)
                .unwrap(),
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED
        );
        assert_eq!(
            select_composite_alpha(vk::CompositeAlphaFlagsKHR::INHERIT).unwrap(),
            vk::CompositeAlphaFlagsKHR::INHERIT
        );
        assert!(select_composite_alpha(vk::CompositeAlphaFlagsKHR::empty()).is_err());

        // TRANSFER_DST only (no COLOR_ATTACHMENT, no TRANSFER_SRC): valid, readback disabled!
        let (usage, can_rb) =
            select_swapchain_usage(vk::ImageUsageFlags::TRANSFER_DST, true).unwrap();
        assert_eq!(usage, vk::ImageUsageFlags::TRANSFER_DST);
        assert!(!can_rb);

        // Missing TRANSFER_DST must be rejected cleanly.
        assert!(select_swapchain_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT, false).is_err());

        // Full caps with readback requested enables TRANSFER_SRC.
        let (usage_full, can_rb_full) = select_swapchain_usage(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::TRANSFER_SRC,
            true,
        )
        .unwrap();
        assert!(usage_full.contains(vk::ImageUsageFlags::TRANSFER_SRC));
        assert!(can_rb_full);
    }

    #[test]
    fn swapchain_maintenance1_present_mode_negotiation_and_inline_switch() {
        let surface_modes = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::IMMEDIATE,
        ];
        // Duplicates and unsupported surface modes are filtered; initial mode comes first.
        let queried = [
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            vk::PresentModeKHR::FIFO_RELAXED, // not in surface_modes -> dropped
        ];
        let compat = negotiate_compatible_present_modes(
            vk::PresentModeKHR::FIFO,
            &surface_modes,
            &queried,
        );
        assert_eq!(
            compat,
            vec![vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX]
        );
        assert!(can_switch_present_mode_inline(
            true,
            vk::PresentModeKHR::MAILBOX,
            &compat
        ));
        assert!(!can_switch_present_mode_inline(
            false,
            vk::PresentModeKHR::MAILBOX,
            &compat
        ));
        assert!(!can_switch_present_mode_inline(
            true,
            vk::PresentModeKHR::IMMEDIATE,
            &compat
        ));

        // If queried_compatible omits initial_mode, returns empty (clean fallback without pNext).
        let missing_initial = negotiate_compatible_present_modes(
            vk::PresentModeKHR::IMMEDIATE,
            &surface_modes,
            &[vk::PresentModeKHR::FIFO],
        );
        assert!(missing_initial.is_empty());

        // Extension-gated modes (`FIFO_LATEST_READY_KHR` = 1000361000, `SHARED_*_REFRESH_KHR`)
        // MUST be filtered out even when advertised in both `surface_modes` and `queried_compatible`
        // (`VUID-VkSwapchainPresentModesCreateInfoKHR-presentModeFifoLatestReady-10160`, `VUID-01383`).
        let fifo_latest_ready = vk::PresentModeKHR::from_raw(1_000_361_000);
        let extended_surface_modes = [
            vk::PresentModeKHR::FIFO,
            vk::PresentModeKHR::MAILBOX,
            fifo_latest_ready,
            vk::PresentModeKHR::SHARED_DEMAND_REFRESH,
            vk::PresentModeKHR::SHARED_CONTINUOUS_REFRESH,
        ];
        let filtered = negotiate_compatible_present_modes(
            vk::PresentModeKHR::FIFO,
            &extended_surface_modes,
            &extended_surface_modes,
        );
        assert_eq!(
            filtered,
            vec![vk::PresentModeKHR::FIFO, vk::PresentModeKHR::MAILBOX]
        );
        assert!(!filtered.contains(&fifo_latest_ready));
        assert!(!filtered.contains(&vk::PresentModeKHR::SHARED_DEMAND_REFRESH));
        assert!(!filtered.contains(&vk::PresentModeKHR::SHARED_CONTINUOUS_REFRESH));
    }
}
